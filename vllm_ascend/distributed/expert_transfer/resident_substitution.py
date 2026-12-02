# SPDX-License-Identifier: Apache-2.0
"""Serve missing routed experts from resident slots during offloaded decode.

Unrelated to vLLM's ``expert_substitution``, which is checkpoint compression: the experts it
lists are absent from the checkpoint and each is replaced by one constant output. This
substitutes one real expert for another real one, only on the expert offload path, and only to
spare a host-to-device transfer the step would otherwise wait for.

The scores experts are ranked by are computed where the logits are, which for a captured decode
step is the device, and reach the host as one asynchronous copy. What the host does with them —
the boundary, the band and the pairing — is a selection and a search, which it is better at.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from vllm.logger import logger

SUPPORTED_SCORING_FUNCS = ("softmax", "sigmoid", "sqrtsoftplus")


def biased_routing_scores(logits: torch.Tensor, scoring_func: str, bias: torch.Tensor | None) -> torch.Tensor:
    """The fp32 scores experts are ranked by, correction bias included.

    Runs wherever the logits already are. For a captured decode step that is the device, so the
    chain is recorded once and a replay executes a few elementwise kernels over
    ``[rows, num_experts]`` fp32 rather than leaving the arithmetic to the host callback, which
    runs with the compute stream waiting on it.
    """
    scores = logits.float()
    if scoring_func == "sqrtsoftplus":
        scores = torch.nn.functional.softplus(scores).sqrt()
    elif scoring_func == "sigmoid":
        scores = scores.sigmoid()
    elif scoring_func == "softmax":
        scores = scores.softmax(dim=-1)
    else:
        raise ValueError(f"resident substitution does not support scoring function {scoring_func!r}")
    return scores if bias is None else scores + bias


@dataclass(eq=False, repr=False)
class SubstitutionPlan:
    """One step's missing routes and its resident stand-in band, before any route is rewritten.

    ``apply`` consumes the plan, writing back into ``blocked``, so a caller that wants the
    confident misses reads them through ``early_loads`` first. The band fields are unset when no
    route is replaceable, which is exactly the step on which every miss is confident.
    """

    miss: np.ndarray
    eligible: np.ndarray
    selected: np.ndarray
    blocked: np.ndarray
    resident_ids: np.ndarray | None = None
    candidate_scores: np.ndarray | None = None
    in_band: np.ndarray | None = None

    def early_loads(self, topk_ids: np.ndarray, expert_to_slot: np.ndarray) -> tuple[tuple[int, int], ...]:
        """Pair the misses no stand-in can spare, ascending, with slots this step cannot read.

        A slot is free when its expert is neither routed-and-resident nor a possible stand-in, so
        issuing these copies first can overwrite nothing the step still has to look at. Fewer free
        slots than confident misses simply leaves the remainder to the late batch, unoverlapped.
        Reads ``blocked`` before pairing writes to it, where it holds the confident misses alone.
        """
        confident_ids = np.flatnonzero(self.blocked)
        if not confident_ids.size:
            return ()
        # Residency belongs to the expert, so a repeated route id carries the same value.
        readable = np.zeros(expert_to_slot.shape[0], dtype=bool)
        readable[topk_ids] = ~self.miss
        if self.in_band is not None:
            readable[self.resident_ids[self.in_band.any(axis=0)]] = True
        # Every slot holds one distinct expert, so the occupants' slots are a permutation.
        free_slots = expert_to_slot[(expert_to_slot >= 0) & ~readable]
        return tuple(zip(confident_ids.tolist(), free_slots.tolist()))

    def apply(self, topk_ids: np.ndarray) -> int:
        """Pair replaceable routes with stand-ins and rewrite ``topk_ids`` in place.

        With fewer stand-ins than replaceable routes, the least important routes are replaced and
        the strongest of them takes the best stand-in. A source expert is replaced at every
        reference or at none, since one kept reference still needs its transfer. Routing weights
        are untouched. Returns the number of replaced routes.
        """
        if not self.eligible.any():
            return 0
        top_k = topk_ids.shape[1]
        # Best stand-ins first; columns ascend by expert id, so equal scores keep the lower id first.
        stand_in_order = np.argsort(np.where(self.in_band, -self.candidate_scores, np.inf), axis=1, kind="stable")
        stand_ins = self.resident_ids[stand_in_order[:, :top_k]]
        num_stand_ins = np.count_nonzero(self.in_band, axis=1)
        # Replaceable routes strongest first; equal scores keep the lower position first.
        order = np.argsort(np.where(self.eligible, -self.selected, np.inf), axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(top_k), axis=1)
        num_eligible = np.count_nonzero(self.eligible, axis=1)
        # The weakest min(eligible, stand-ins) routes are replaced, paired with stand-ins by rank.
        pick = rank - (num_eligible - np.minimum(num_eligible, num_stand_ins))[:, None]
        replaced = self.eligible & (pick >= 0)
        self.blocked[topk_ids[self.miss & ~replaced]] = True
        replaced &= ~self.blocked[topk_ids]
        stand_in = np.take_along_axis(stand_ins, np.clip(pick, 0, stand_ins.shape[1] - 1), axis=1)
        topk_ids[replaced] = stand_in[replaced]
        return int(np.count_nonzero(replaced))


def plan_substitution(
    scores: np.ndarray,
    topk_ids: np.ndarray,
    expert_to_slot: np.ndarray,
    threshold: float,
    *,
    miss: np.ndarray | None = None,
    work: np.ndarray | None = None,
) -> SubstitutionPlan | None:
    """Classify one step's routes against residency, rewriting none of them.

    ``scores`` is [rows, E] fp32 biased routing scores, ``topk_ids`` [rows, k] routed ids with
    ``k < E``, and ``expert_to_slot`` [E] holds -1 for experts that are not resident. ``boundary``
    is a row's (k+1)-th score clamped at 0. A missing route is replaceable when its score is below
    ``boundary * (1 + threshold)``; stand-ins are resident experts the row has not selected that
    score within ``[boundary * (1 - threshold), boundary]``. ``None`` means every route is
    resident, and then the scores are never read.
    """
    top_k = topk_ids.shape[1]
    num_experts = expert_to_slot.shape[0]
    if miss is None:
        miss = expert_to_slot[topk_ids] < 0
        if not miss.any():
            return None
    boundary_rank = num_experts - top_k - 1
    # Selecting the (k+1)-th score reorders its input, so it runs on a copy.
    if work is None:
        work = scores.copy()
    else:
        np.copyto(work, scores)
    work.partition(boundary_rank, axis=1)
    boundary = np.maximum(work[:, boundary_rank], np.float32(0.0))
    upper = boundary * np.float32(1.0 + threshold)
    lower = boundary * np.float32(1.0 - threshold)
    selected = np.take_along_axis(scores, topk_ids, axis=1)
    # A confident miss is transferred anyway, so its source is kept in every row.
    blocked = np.zeros(num_experts, dtype=bool)
    blocked[topk_ids[miss & ~(selected < upper[:, None])]] = True
    eligible = miss & ~blocked[topk_ids]
    if not eligible.any():
        # Nothing is replaceable, so no resident is held back as a stand-in.
        return SubstitutionPlan(miss, eligible, selected, blocked)
    resident_ids = np.flatnonzero(expert_to_slot >= 0)
    candidate_scores = scores[:, resident_ids]
    in_band = (candidate_scores >= lower[:, None]) & (candidate_scores <= boundary[:, None])
    # A row's resident picks cannot also stand in for its missing ones.
    hit_rows, hit_cols = np.nonzero(~miss)
    in_band[hit_rows, np.searchsorted(resident_ids, topk_ids[hit_rows, hit_cols])] = False
    return SubstitutionPlan(miss, eligible, selected, blocked, resident_ids, candidate_scores, in_band)


def substitute_with_resident_experts(
    scores: np.ndarray,
    topk_ids: np.ndarray,
    expert_to_slot: np.ndarray,
    threshold: float,
    *,
    miss: np.ndarray | None = None,
    work: np.ndarray | None = None,
) -> int:
    """Classify and pair in one call, which is the whole rule and the reference for its phases.

    ``plan_substitution`` states which routes are replaceable and which residents may stand in;
    ``SubstitutionPlan.apply`` pairs them and rewrites ``topk_ids`` in place. Callers that need to
    act between the two phases drive them separately. Returns the number of replaced routes.
    """
    plan = plan_substitution(scores, topk_ids, expert_to_slot, threshold, miss=miss, work=work)
    return 0 if plan is None else plan.apply(topk_ids)


class ResidentSubstitution:
    """Scores and staging one offloaded layer needs to substitute missing experts during decode."""

    def __init__(self, router, threshold: float, num_experts: int, top_k: int, max_rows: int, device: torch.device):
        self.threshold = threshold
        self.scoring_func = router.scoring_func
        self.num_experts = num_experts
        bias = router.e_score_correction_bias
        # One cast at startup: the checkpoint stores the bias in the model dtype, and the scores it
        # is added to are fp32. Copied so the layer's own parameter cannot change underneath it.
        self.bias = None if bias is None else bias.detach().to(device=device, dtype=torch.float32).clone()
        self._pin_memory = device.type == "npu"
        # Captured copies bake these addresses, so they are allocated once and never replaced.
        self.scores_cpu = torch.empty(
            (max_rows, num_experts), dtype=torch.float32, device="cpu", pin_memory=self._pin_memory
        )
        self.slot_ids_cpu = torch.empty(max_rows * top_k, dtype=torch.int32, device="cpu", pin_memory=self._pin_memory)
        self.slot_ids = torch.empty(max_rows * top_k, dtype=torch.int32, device=device)
        self._scores = self.scores_cpu.numpy()
        self._slot_ids = self.slot_ids_cpu.numpy()
        # Eager decode can exceed the graph row bound, so it stages into its own growable buffer.
        self._eager_scores_cpu: torch.Tensor | None = None
        # Scratch for the (k+1)-th selection, which reorders its input and so cannot run on the
        # staged scores; the rule's masks and orderings are allocated per call.
        self._work = np.empty((max_rows, num_experts), dtype=np.float32)

    @classmethod
    def for_layer(
        cls, layer, threshold: float | None, num_experts: int, top_k: int, num_slots: int, device: torch.device
    ) -> ResidentSubstitution | None:
        """Return substitution state for a learned-routing layer, or None when it does not apply."""
        if threshold is None:
            return None
        if getattr(layer, "expert_substitution", None) is not None:
            # TODO: support experts substituted by a constant upstream. Their routes are compact
            # physical rows, which no longer index the scores a stand-in is chosen by.
            logger.info_once("expert offload stays exact on layers whose experts are constant-substituted")
            return None
        router = getattr(layer, "router", None)
        if (
            router is None
            or getattr(router, "scoring_func", None) not in SUPPORTED_SCORING_FUNCS
            or getattr(router, "tid2eid", None) is not None
            or getattr(router, "bias_vl", None) is not None
        ):
            # Hash-routed and vision-biased layers do not rank every row by one shared score.
            logger.info_once("resident-expert substitution needs one routing score per expert; disabled for this layer")
            return None
        # Group selection narrows the router to its best expert groups, so neither the stand-in
        # band nor the (top_k+1)-th score it is measured against spans the experts it ranked.
        if (getattr(router, "topk_group", None) or 1) < (getattr(router, "num_expert_group", None) or 1):
            logger.info_once("resident-expert substitution is disabled for group-selected routing")
            return None
        # A captured decode step has at most num_slots // top_k rows.
        return cls(router, threshold, num_experts, top_k, num_slots // top_k, device)

    def _device_scores(self, router_logits: torch.Tensor | None) -> torch.Tensor:
        if router_logits is None:
            raise RuntimeError("resident substitution requires the router logits of the offloaded layer")
        return biased_routing_scores(router_logits, self.scoring_func, self.bias)

    def _workspace(self, rows: int) -> np.ndarray:
        """The (k+1)-th selection's workspace for this many rows, grown only by a wider eager step."""
        if self._work.shape[0] < rows:
            self._work = np.empty((rows, self.num_experts), dtype=np.float32)
        return self._work[:rows]

    def stage_scores(self, router_logits: torch.Tensor | None) -> None:
        """Queue this step's biased routing scores into the graph staging buffer on the current stream."""
        scores = self._device_scores(router_logits)
        self.scores_cpu[: scores.shape[0]].copy_(scores, non_blocking=True)

    def stage_eager_scores(self, router_logits: torch.Tensor | None) -> np.ndarray:
        """Queue this step's scores for eager decode; readable once the stream reaches this point."""
        scores = self._device_scores(router_logits)
        rows = scores.shape[0]
        if self._eager_scores_cpu is None or self._eager_scores_cpu.shape[0] < rows:
            self._eager_scores_cpu = torch.empty(
                (rows, scores.shape[1]), dtype=torch.float32, device="cpu", pin_memory=self._pin_memory
            )
        staged = self._eager_scores_cpu[:rows]
        staged.copy_(scores, non_blocking=True)
        return staged.numpy()

    def plan(self, scores: np.ndarray, routes: np.ndarray, expert_to_slot: np.ndarray) -> SubstitutionPlan | None:
        """Classify this step's routes, reading the staged scores only if something is missing."""
        miss = expert_to_slot[routes] < 0
        if not miss.any():
            return None
        return plan_substitution(
            scores, routes, expert_to_slot, self.threshold, miss=miss, work=self._workspace(routes.shape[0])
        )

    def substitute(self, scores: np.ndarray, routes: np.ndarray, expert_to_slot: np.ndarray) -> int:
        """Rewrite this step's missing routes in place, reading the scores only if something is missing."""
        plan = self.plan(scores, routes, expert_to_slot)
        return 0 if plan is None else plan.apply(routes)

    def plan_staged(self, routes: np.ndarray, expert_to_slot: np.ndarray) -> SubstitutionPlan | None:
        """Classify graph routes against the scores staged for the same replay."""
        return self.plan(self._scores[: routes.shape[0]], routes, expert_to_slot)

    def stage_slot_ids(self, routes: np.ndarray, expert_to_slot: np.ndarray) -> None:
        """Write each route's slot for the device copy queued after the callback."""
        self._slot_ids[: routes.size] = expert_to_slot[routes.reshape(-1)]

    def slot_ids_like(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """Device slot ids published by the callback, shaped and typed like ``topk_ids``."""
        num_routes = topk_ids.numel()
        slot_ids = self.slot_ids[:num_routes]
        slot_ids.copy_(self.slot_ids_cpu[:num_routes], non_blocking=True)
        return slot_ids.view(topk_ids.shape).to(topk_ids.dtype)
