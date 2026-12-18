# SPDX-License-Identifier: Apache-2.0
"""Decode-time expert cache hit accounting for expert offload."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from vllm.logger import logger

from vllm_ascend.utils import parse_layer_idx

NAME_WIDTH = 28
FIELD_WIDTH = 12
COLUMNS = 5
TABLE_WIDTH = NAME_WIDTH + COLUMNS * FIELD_WIDTH
# Rates are tallied at the precision the table prints, which bounds the key set of a
# series whose values would otherwise be dense, such as a mean over layers.
RATE_DIGITS = 4


class Tally:
    """Count, total, mean, median, minimum and maximum of one series of samples.

    Samples are counted by value rather than appended, so the median is exact and the
    memory follows the number of distinct values rather than the length of the run.
    """

    def __init__(self):
        self._samples: dict[float, int] = {}
        self.count = 0
        self.total = 0

    def add(self, value: float) -> None:
        self._samples[value] = self._samples.get(value, 0) + 1
        self.count += 1
        self.total += value

    @property
    def mean(self) -> float:
        return self.total / self.count

    @property
    def minimum(self) -> float:
        return min(self._samples)

    @property
    def maximum(self) -> float:
        return max(self._samples)

    @property
    def median(self) -> float:
        """Average the two central samples, which coincide on an odd count."""
        return (self._at_rank((self.count - 1) // 2) + self._at_rank(self.count // 2)) / 2

    def _at_rank(self, rank: int) -> float:
        """The sample at this rank in sorted order, counting repeats."""
        seen = 0
        for value in sorted(self._samples):
            seen += self._samples[value]
            if seen > rank:
                return value
        raise AssertionError(f"rank {rank} is beyond the {self.count} samples tallied")


@dataclass
class DemandCounter:
    """One demand series, summarised both over layer-steps and over whole decode steps."""

    label: str
    per_layer_step: Tally = field(default_factory=Tally)
    per_step: Tally = field(default_factory=Tally)
    open_total: int = 0

    def close_step(self) -> None:
        self.per_step.add(self.open_total)
        self.open_total = 0


class ExpertCacheStats:
    """Per-layer and overall decode cache hit rates and demand counts, reported on request.

    Samples arrive from two paths on different threads: eager decode from the
    main thread, and graph replay from a host callback on a report thread.
    Recording is therefore locked, and does nothing but arithmetic so it never
    stalls the stream a callback blocks.

    A decode step has no identity either path can supply, because a replayed
    callback carries the arguments baked into the graph at capture time. The
    boundary is derived instead: every layer is visited once per forward, so a
    layer appearing a second time opens the next step.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._layers: dict[str, Tally] = {}
        self._cross_layer = Tally()
        self._open_step: dict[str, float] = {}
        self._routed = DemandCounter("routed")
        # Hits and on-demand loads partition routed, and both are counted after substitution.
        # Upstream's own per-layer counters take their hits from the routed set as the gate
        # produced it, before any rewrite, so the two accountings are not comparable.
        self._hits = DemandCounter("hits")
        self._loaded = DemandCounter("on-demand loads")
        self._substituted = DemandCounter("substituted")
        self._demands = (self._routed, self._hits, self._loaded, self._substituted)
        self._eager_layer_steps = 0
        self._graph_layer_steps = 0
        self._overflow_layer_steps = 0
        self._layout: tuple[str, ...] = ()

    def record_layout(
        self,
        *,
        num_slots: int,
        num_experts: int,
        top_k: int,
        num_layers: int,
        excluded_layers: int,
        substitution_threshold: float | None,
        substituting_layers: int,
    ) -> None:
        """Describe the configuration the numbers were measured under, for the table head."""
        substitution = (
            "off, so every route is exact and substituted stays 0"
            if substitution_threshold is None
            else f"threshold={substitution_threshold:g} on {substituting_layers} layers"
        )
        self._layout = (
            f"offloaded layers={num_layers}   measured={num_layers - excluded_layers}   "
            f"hash-routed={excluded_layers} (share the cache, routed by token id)",
            f"slot cache={num_slots} of {num_experts} experts resident per layer   top_k={top_k} routed per token",
            f"resident substitution: {substitution}",
        )

    def record_overflow(self) -> None:
        """Count a decode layer-step whose routed set exceeded slot capacity."""
        with self._lock:
            self._overflow_layer_steps += 1

    def record_layer(self, layer_name: str, routed: int, loaded: int, *, substituted: int, from_graph: bool) -> None:
        """Hold one layer's hit rate until the step closes, and tally its demand.

        `loaded` is the number of routed experts the plan has to fetch, so the
        rest of the routed set was served from a slot and is counted as hits.
        Both are post-substitution, as is `routed` itself. `substituted` counts
        the step's rewritten routes, which is zero without resident substitution.

        Whether a batch is one to record is the caller's decision, taken per step from the
        token count, so a step is recorded for every layer or for none. Deciding it here
        instead would mean a step could be closed out from under a callback still in flight,
        counting its layer-step samples while discarding their contribution to the step.
        """
        if routed == 0:
            return
        with self._lock:
            if layer_name in self._open_step:
                self._close_step()
            self._open_step[layer_name] = (routed - loaded) / routed
            # Written out rather than looped: this runs once per layer per decode step,
            # inside the host callback whose duration the compute stream waits for.
            self._routed.per_layer_step.add(routed)
            self._routed.open_total += routed
            self._hits.per_layer_step.add(routed - loaded)
            self._hits.open_total += routed - loaded
            self._loaded.per_layer_step.add(loaded)
            self._loaded.open_total += loaded
            self._substituted.per_layer_step.add(substituted)
            self._substituted.open_total += substituted
            if from_graph:
                self._graph_layer_steps += 1
            else:
                self._eager_layer_steps += 1

    def _close_step(self) -> None:
        """Reduce the open step to one sample of each series. The caller holds the lock."""
        self._cross_layer.add(round(sum(self._open_step.values()) / len(self._open_step), RATE_DIGITS))
        for layer_name, hit_rate in self._open_step.items():
            tally = self._layers.get(layer_name)
            if tally is None:
                tally = self._layers[layer_name] = Tally()
            tally.add(hit_rate)
        self._open_step.clear()
        for counter in self._demands:
            counter.close_step()

    def report(self) -> str | None:
        """Log the table and return it.

        The caller synchronizes the device first, so a graph callback still recording
        lands in the step it belongs to rather than being left out of the table.
        """
        with self._lock:
            if self._open_step:
                self._close_step()
            if self._cross_layer.count == 0:
                logger.info(
                    "Expert offload cache statistics: no decode step used the slot cache "
                    "(prefill-only run, or every decode layer-step exceeded capacity, %d of them)",
                    self._overflow_layer_steps,
                )
                return None
            table = self._format()
        logger.info("\n%s", table)
        return table

    def _format(self) -> str:
        rule = "-" * TABLE_WIDTH
        layer_steps = self._eager_layer_steps + self._graph_layer_steps
        notes = []
        if self._substituted.per_layer_step.total:
            # Substitution changes what routed and hit mean, and its own count is in routes
            # rather than experts, so neither caveat applies until it has actually fired.
            notes = [
                "routed, hits and on-demand loads are post-substitution: a stand-in counts as a hit",
                "substituted counts rewritten routes, so it can exceed routed",
                "the periodic [EXPERT-OFFLOAD-CACHE] line is NOT: its hits and misses come from the",
                "routed set before any rewrite, and its substituted_misses is the part of those",
                "misses a stand-in served, so hits + substituted_misses is its transfer-avoided set",
            ]
        lines = [
            rule,
            "expert offload cache hit rate (decode, slot cache in use)".center(TABLE_WIDTH).rstrip(),
            rule,
            f"decode steps={self._cross_layer.count}",
            *self._layout,
            f"layer-steps={layer_steps}, one offloaded layer served once in one decode step:",
            f"  graph-replayed={self._graph_layer_steps}   eager={self._eager_layer_steps}   "
            f"over-capacity={self._overflow_layer_steps}",
            "hit = |routed experts already in a slot| / |routed experts|",
            "a layer row reduces over that layer's steps; \"all\" averages a step's layers first",
            *notes,
            rule,
            _row("layer", ("mean", "median", "min", "max", "steps")),
        ]
        lines.extend(_row(_layer_label(name), _rate_cells(tally)) for name, tally in self._layers.items())
        lines.extend((rule, _row("all", _rate_cells(self._cross_layer)), rule))
        lines.append(_row("", ("total", "mean", "median", "min", "max")))
        for counter in self._demands:
            # The two rows share one total, so only the first carries it.
            lines.append(_row(f"{counter.label} /layer-step", _count_cells(counter.per_layer_step, counter.label)))
            lines.append(_row(f"{counter.label} /step", _count_cells(counter.per_step, None)))
        lines.append(rule)
        return "\n".join(lines)


def _row(label: str, cells: tuple[str, ...]) -> str:
    return f"{label:<{NAME_WIDTH}}" + "".join(f"{cell:>{FIELD_WIDTH}}" for cell in cells)


def _rate_cells(tally: Tally) -> tuple[str, ...]:
    return (
        f"{tally.mean:.4f}",
        f"{tally.median:.4f}",
        f"{tally.minimum:.4f}",
        f"{tally.maximum:.4f}",
        str(tally.count),
    )


def _count_cells(tally: Tally, total_for: str | None) -> tuple[str, ...]:
    return (
        f"{tally.total:.0f}" if total_for else "",
        f"{tally.mean:.2f}",
        f"{tally.median:.2f}",
        f"{tally.minimum:.0f}",
        f"{tally.maximum:.0f}",
    )


def _layer_label(layer_name: str) -> str:
    layer_index = parse_layer_idx(layer_name)
    return f"L{layer_index}" if layer_index is not None else layer_name.rsplit(".", 1)[-1]
