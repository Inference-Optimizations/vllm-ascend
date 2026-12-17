"""Host LRC history and eviction ordering for single-worker expert paging."""

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass
class LRCLayerState:
    # One observed token row's valid routes, oldest row first. Repeats are kept: an indexed count
    # applies once per occurrence, so a row credits an expert the same way entering the window and
    # leaving it, and neither end has to tally the row first.
    recent_queue: deque[np.ndarray] = field(default_factory=deque)
    # One entry per expert, in the dtypes the victim ranking is decided in: the window counts and
    # the age term are exact in int64, and the router score needs float64 to keep two scores that
    # differ in their last bits apart.
    freq: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    ema: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    router_score: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    last_used: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    step: int = 0


class LRCExpertCachePolicy:
    """Keep routing history only; expert transfers remain owned by the binding."""

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        cache_size: int,
        topk: int,
        recent_window: int = 32,
        ema_beta: float = 0.9,
        recent_weight: float = 1.0,
        ema_weight: float = 0.5,
        router_weight: float = 0.3,
        age_weight: float = 0.01,
    ) -> None:
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        if cache_size < 1:
            raise ValueError("cache_size must be >= 1")
        if topk < 1:
            raise ValueError("topk must be >= 1")
        if recent_window < 1:
            raise ValueError("recent_window must be >= 1")
        if not 0.0 <= ema_beta < 1.0:
            raise ValueError("ema_beta must be in [0, 1)")

        self.num_experts = num_experts
        self.cache_size = cache_size
        self.topk = topk
        self.recent_window = recent_window
        self.ema_beta = ema_beta
        self._one_minus_beta = 1.0 - ema_beta
        self.recent_weight = recent_weight
        self.ema_weight = ema_weight
        self.router_weight = router_weight
        self.age_weight = age_weight
        self.layer_states = [self._new_state() for _ in range(num_layers)]

    def _new_state(self) -> LRCLayerState:
        return LRCLayerState(
            recent_queue=deque(),
            freq=np.zeros(self.num_experts, dtype=np.int64),
            ema=np.zeros(self.num_experts, dtype=np.float32),
            router_score=np.zeros(self.num_experts, dtype=np.float64),
            last_used=np.full(self.num_experts, -1, dtype=np.int64),
        )

    def observe(
        self,
        layer_idx: int,
        topk_ids: Sequence[Sequence[int]] | np.ndarray,
        router_scores: Sequence[Sequence[float]] | np.ndarray | None = None,
    ) -> set[int]:
        """Update per-layer routing statistics and return unique routed ids.

        ``topk_ids`` is a rectangular [rows, top_k] of routed ids and ``router_scores`` their
        scores in the same positions; either may be an array or a nested sequence. The routes are
        copied, so a caller is free to overwrite or rewrite its own buffer once this returns. A
        repeated id takes the last row that routed to it, and that row's score at its own
        position.
        """
        state = self.layer_states[layer_idx]
        if router_scores is not None:
            if isinstance(topk_ids, np.ndarray) and isinstance(router_scores, np.ndarray):
                mismatched = topk_ids.shape != router_scores.shape
            else:
                mismatched = len(router_scores) != len(topk_ids) or any(
                    len(scores) != len(ids) for ids, scores in zip(topk_ids, router_scores)
                )
            if mismatched:
                raise ValueError("router scores must have the same shape as topk IDs")
        # A copy, not a view: the window keeps one row of this array per observed row, and the
        # graph callback hands over the pinned route buffer that a later replay overwrites.
        routes = np.array(topk_ids, dtype=np.intp)
        if routes.shape[0] == 0:
            return set()
        rows = routes.shape[0]

        # Retain original positions so invalid IDs cannot shift scores.
        valid = (routes >= 0) & (routes < self.num_experts)
        if valid.all():
            # What a router produces: every route is in range, so the rows are the routes
            # themselves and crediting them needs no index arithmetic.
            per_row = routes
            experts = routes.reshape(-1)
            state.last_used[routes] = (state.step + 1 + np.arange(rows, dtype=np.int64))[:, None]
            if router_scores is not None:
                state.router_score[routes] = np.asarray(router_scores, dtype=np.float64)
        else:
            row_of, _ = np.nonzero(valid)
            experts = routes[valid]
            bounds = np.searchsorted(row_of, np.arange(rows + 1)).tolist()
            per_row = [experts[bounds[row] : bounds[row + 1]] for row in range(rows)]
            state.last_used[experts] = state.step + 1 + row_of
            if router_scores is not None:
                state.router_score[experts] = np.asarray(router_scores, dtype=np.float64)[valid]

        # A step credits an expert once per route, repeats included, which is what the window
        # subtracts again when the row ages out of it.
        state.freq += np.bincount(experts, minlength=self.num_experts)
        for row_experts in per_row:
            # Decayed once a row and credited at that row's distinct experts: numpy's indexed
            # addition does not accumulate duplicate indices, so a repeated route adds no more.
            state.ema *= self.ema_beta
            state.ema[row_experts] += self._one_minus_beta
            state.recent_queue.append(row_experts)

        state.step += rows
        excess = len(state.recent_queue) - self.recent_window
        if excess > 0:
            # One subtraction for every row that aged out at once. Nothing between the rows reads
            # freq, and an indexed count lands per occurrence however the rows are grouped.
            evicted = [state.recent_queue.popleft() for _ in range(excess)]
            state.freq -= np.bincount(np.concatenate(evicted), minlength=self.num_experts)
        return set(experts.tolist())

    def choose_victims(
        self,
        layer_idx: int,
        slot_owner: Mapping[int, int] | Sequence[int],
        protected: set[int],
        count: int,
    ) -> list[int]:
        """Return up to ``count`` resident experts ordered coldest first.

        ``slot_owner`` is the residency, either as a slot-to-expert mapping or as the
        slot-ordered expert ids themselves; only the experts it holds are read.
        Compute scores in bulk, breaking ties by last-used step and expert ID.
        """
        if count < 0:
            raise ValueError("victim count must be >= 0")
        if count == 0:
            return []

        residents = slot_owner.values() if isinstance(slot_owner, Mapping) else slot_owner
        candidates = [eid for eid in residents if eid not in protected]
        if not candidates:
            return []

        state = self.layer_states[layer_idx]
        last_used = state.last_used
        age = np.where(last_used < 0, 0, state.step - last_used)
        scores = (
            state.freq * self.recent_weight
            + state.ema.astype(np.float64) * self.ema_weight
            + state.router_score * self.router_weight
            - age.astype(np.float64) * self.age_weight
        )

        candidate_ids = np.asarray(candidates, dtype=np.intp)
        candidate_scores = scores[candidate_ids]
        if not np.all(np.isfinite(candidate_scores)):
            # Preserve Python's existing ordering for non-finite scores.
            candidates.sort(key=lambda eid: self._victim_key(layer_idx, eid))
            return candidates[:count]
        if count == 1:
            tied = candidate_ids[candidate_scores == candidate_scores.min()]
            tied = tied[last_used[tied] == last_used[tied].min()]
            return [int(tied.min())]

        order = np.lexsort((candidate_ids, last_used[candidate_ids], candidate_scores))
        return candidate_ids[order[:count]].tolist()

    def hotness(self, layer_idx: int, expert_id: int) -> float:
        state = self.layer_states[layer_idx]
        age = 0 if state.last_used[expert_id] < 0 else state.step - state.last_used[expert_id]
        return float(
            self.recent_weight * state.freq[expert_id]
            + self.ema_weight * float(state.ema[expert_id])
            + self.router_weight * state.router_score[expert_id]
            - self.age_weight * age
        )

    def layer_step(self, layer_idx: int) -> int:
        return self.layer_states[layer_idx].step

    def _victim_key(self, layer_idx: int, expert_id: int) -> tuple[float, int, int]:
        state = self.layer_states[layer_idx]
        return (self.hotness(layer_idx, expert_id), int(state.last_used[expert_id]), expert_id)
