# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_ascend.distributed.expert_transfer.expert_cache_stats import ExpertCacheStats
from vllm_ascend.distributed.expert_transfer.resident_substitution import (
    ResidentSubstitution,
    SubstitutionPlan,
    biased_routing_scores,
    plan_substitution,
    substitute_with_resident_experts,
)

NUM_EXPERTS = 256
TOP_K = 6
# The binding cases route a six-expert layer with two slots. LOGITS is the logit of the scores
# a sigmoid gate emits, so the staged scores read back as the probabilities themselves: experts
# 4 and 5 are routed, 5 is replaceable and resident expert 1 is its stand-in.
ROUTER = SimpleNamespace(scoring_func="sigmoid", e_score_correction_bias=None)
LOGITS = torch.logit(torch.tensor([[0.10, 0.50, 0.10, 0.10, 0.90, 0.52]]))
ROUTES = [[4, 5]]
# One eight-expert row for the hand-traced rule cases, strongest score first.
ROW = [0.90, 0.55, 0.52, 0.50, 0.49, 0.10, 0.10, 0.10]


def test_biased_routing_scores_match_their_definitions():
    logits = torch.randn(3, 8, generator=torch.Generator().manual_seed(3))
    bias = torch.randn(8, generator=torch.Generator().manual_seed(4))
    torch.testing.assert_close(
        biased_routing_scores(logits, "sqrtsoftplus", bias),
        torch.logaddexp(logits, torch.zeros_like(logits)).sqrt() + bias,
    )
    torch.testing.assert_close(biased_routing_scores(logits, "sigmoid", None), 1.0 / (1.0 + (-logits).exp()))
    exponentials = logits.exp()
    torch.testing.assert_close(
        biased_routing_scores(logits, "softmax", None), exponentials / exponentials.sum(dim=1, keepdim=True)
    )
    # The band's arithmetic is fp32 whatever dtype the gate emits.
    assert biased_routing_scores(logits.bfloat16(), "sigmoid", None).dtype is torch.float32
    with pytest.raises(ValueError, match="scoring function"):
        biased_routing_scores(logits, "custom", None)


def reference_substitution(scores, topk_ids, expert_to_slot, threshold):
    """Row-by-row statement of the substitution rule, written for clarity rather than speed."""
    rows, top_k = topk_ids.shape
    resident = np.flatnonzero(expert_to_slot >= 0).tolist()
    miss = expert_to_slot[topk_ids] < 0
    boundary = [max(np.sort(scores[r])[-top_k - 1], np.float32(0.0)) for r in range(rows)]
    upper = [b * np.float32(1.0 + threshold) for b in boundary]
    lower = [b * np.float32(1.0 - threshold) for b in boundary]
    confident = {
        int(topk_ids[r, c])
        for r in range(rows)
        for c in range(top_k)
        if miss[r, c] and not scores[r, topk_ids[r, c]] < upper[r]
    }
    out = topk_ids.copy()
    for r in range(rows):
        picks = set(topk_ids[r].tolist())
        stand_ins = sorted(
            (e for e in resident if e not in picks and lower[r] <= scores[r, e] <= boundary[r]),
            key=lambda e: (-scores[r, e], e),
        )[:top_k]
        eligible = sorted(
            (c for c in range(top_k) if miss[r, c] and int(topk_ids[r, c]) not in confident),
            key=lambda c: (-scores[r, topk_ids[r, c]], c),
        )
        taken = min(len(eligible), len(stand_ins))
        for stand_in, c in zip(stand_ins, eligible[len(eligible) - taken :]):
            out[r, c] = stand_in
    replaced = out != topk_ids
    still_routed = set(topk_ids[miss & ~replaced].tolist())
    for r, c in zip(*np.nonzero(replaced)):
        if int(topk_ids[r, c]) in still_routed:
            out[r, c] = topk_ids[r, c]
    return out


def random_step(rng, rows, num_slots):
    # Correlated rows, so sources repeat across rows and atomicity is exercised.
    logits = rng.standard_normal(NUM_EXPERTS) + 0.3 * rng.standard_normal((rows, NUM_EXPERTS))
    bias = 0.05 * rng.standard_normal(NUM_EXPERTS)
    scores = (np.sqrt(np.logaddexp(0.0, logits)) + bias).astype(np.float32)
    topk_ids = np.argsort(-scores, axis=1, kind="stable")[:, :TOP_K].astype(np.int32)
    expert_to_slot = np.full(NUM_EXPERTS, -1, dtype=np.int64)
    expert_to_slot[rng.choice(NUM_EXPERTS, num_slots, replace=False)] = np.arange(num_slots)
    return scores, topk_ids, expert_to_slot


def hand_step(row_scores, routes, resident):
    scores = np.array(row_scores, dtype=np.float32)
    expert_to_slot = np.full(scores.shape[1], -1, dtype=np.int64)
    expert_to_slot[resident] = np.arange(len(resident))
    return scores, np.array(routes, dtype=np.int32), expert_to_slot


@pytest.mark.parametrize("rows,num_slots,threshold", [(1, 36, 0.02), (3, 36, 0.08), (6, 84, 0.04), (8, 84, 0.08)])
def test_matches_reference_rule(rows, num_slots, threshold):
    rng = np.random.default_rng(rows * 1000 + num_slots)
    for _ in range(25):
        scores, topk_ids, expert_to_slot = random_step(rng, rows, num_slots)
        expected = reference_substitution(scores, topk_ids, expert_to_slot, threshold)
        routes = topk_ids.copy()
        plan = plan_substitution(scores, routes, expert_to_slot, threshold)
        # The classify phase rewrites nothing, so copies issued after it see the gate's ids.
        np.testing.assert_array_equal(routes, topk_ids)
        count = 0 if plan is None else plan.apply(routes)
        np.testing.assert_array_equal(routes, expected)
        assert count == np.count_nonzero(routes != topk_ids)


@pytest.mark.parametrize("rows", [1, 4, 11])
def test_substituted_routes_keep_offload_invariants(rows):
    rng = np.random.default_rng(rows)
    total = 0
    for _ in range(100):
        scores, topk_ids, expert_to_slot = random_step(rng, rows, 24)
        routes = topk_ids.copy()
        total += substitute_with_resident_experts(scores, routes, expert_to_slot, 0.25)
        changed = routes != topk_ids
        assert (expert_to_slot[topk_ids[changed]] < 0).all()
        assert (expert_to_slot[routes[changed]] >= 0).all()
        assert all(len(set(row)) == TOP_K for row in routes.tolist())
        assert not set(topk_ids[changed].tolist()) & set(topk_ids[~changed].tolist())
    assert total > 0


def test_a_fully_resident_step_is_untouched():
    scores, routes, expert_to_slot = hand_step([ROW], [[0, 1]], [0, 1, 3, 4])
    assert substitute_with_resident_experts(np.full_like(scores, np.nan), routes, expert_to_slot, 0.2) == 0
    assert routes.tolist() == [[0, 1]]


def test_scarce_stand_ins_replace_the_least_important_routes_rank_matched():
    # Expert 0 is confident; 1 and 2 are replaceable; 3 is the boundary.
    scores, routes, expert_to_slot = hand_step([ROW], [[0, 1, 2]], [3, 4])
    assert substitute_with_resident_experts(scores, routes, expert_to_slot, 0.2) == 2
    assert routes.tolist() == [[0, 3, 4]]
    scores, routes, expert_to_slot = hand_step([ROW], [[0, 1, 2]], [3])
    assert substitute_with_resident_experts(scores, routes, expert_to_slot, 0.2) == 1
    assert routes.tolist() == [[0, 1, 3]]


def test_confident_miss_blocks_its_source_in_every_row():
    rows = [ROW, [0.10, 0.95, 0.60, 0.10, 0.10, 0.58, 0.10, 0.10]]
    scores, routes, expert_to_slot = hand_step(rows, [[0, 1, 2], [1, 2, 5]], [3, 4])
    assert substitute_with_resident_experts(scores, routes, expert_to_slot, 0.2) == 0
    assert routes.tolist() == [[0, 1, 2], [1, 2, 5]]


def test_source_without_a_stand_in_in_one_row_is_kept_everywhere():
    rows = [ROW, [0.10, 0.55, 0.10, 0.10, 0.10, 0.60, 0.58, 0.54]]
    scores, routes, expert_to_slot = hand_step(rows, [[0, 1, 2], [5, 6, 1]], [3, 4])
    assert substitute_with_resident_experts(scores, routes, expert_to_slot, 0.2) == 1
    assert routes.tolist() == [[0, 1, 4], [5, 6, 1]]


def test_resident_pick_never_stands_in_for_its_own_row():
    scores, routes, expert_to_slot = hand_step([ROW], [[0, 1, 3]], [3, 4])
    assert substitute_with_resident_experts(scores, routes, expert_to_slot, 0.2) == 1
    assert routes.tolist() == [[0, 4, 3]]


def learned_router(**overrides):
    router = {"scoring_func": "sqrtsoftplus", "e_score_correction_bias": None, "tid2eid": None}
    return SimpleNamespace(**(router | overrides))


def test_only_globally_ranked_learned_routing_substitutes():
    cpu = torch.device("cpu")
    for layer in (
        SimpleNamespace(router=learned_router(e_score_correction_bias=torch.zeros(8))),
        # Every group selected, or no grouping at all, leaves the ranking global.
        SimpleNamespace(router=learned_router(num_expert_group=8, topk_group=8)),
        SimpleNamespace(router=learned_router(num_expert_group=None, topk_group=None)),
    ):
        assert ResidentSubstitution.for_layer(layer, 0.04, 8, 2, 4, cpu) is not None
        # An unset threshold is what keeps offload exact.
        assert ResidentSubstitution.for_layer(layer, None, 8, 2, 4, cpu) is None
    for layer in (
        # Hash-routed and vision-biased layers do not rank every row by one shared score.
        SimpleNamespace(router=learned_router(tid2eid=torch.zeros(1))),
        SimpleNamespace(router=learned_router(bias_vl=torch.zeros(8))),
        SimpleNamespace(router=learned_router(scoring_func="custom")),
        # Selecting fewer groups than exist ranks a row against a subset of the experts.
        SimpleNamespace(router=learned_router(num_expert_group=8, topk_group=4)),
        # Constant-substituted experts route through compact physical rows.
        SimpleNamespace(router=learned_router(), expert_substitution=SimpleNamespace(substituted_expert_ids=(1,))),
        SimpleNamespace(),
    ):
        assert ResidentSubstitution.for_layer(layer, 0.04, 8, 2, 4, cpu) is None


def attach_substitution(layer, *, cache_stats=None):
    binding = layer._expert_offload_binding
    binding.resident_substitution = ResidentSubstitution(
        ROUTER, 0.5, binding.num_experts, binding.top_k, binding.num_slots // binding.top_k, binding.device
    )
    # Publish the initial residency. Storage initialization leaves the expert map zero-filled, so
    # until the first slot load every expert reads as resident and no route is ever seen to miss.
    binding.load_resident(binding.slot_to_expert, ())
    binding.cache_stats = cache_stats
    return binding


def test_graph_replay_substitutes_before_loading(expert_factory, manager_factory, native_runtime):
    layer, _ = expert_factory()
    manager = manager_factory(layer)
    binding = attach_substitution(layer)
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    reference = {name: tensor.clone() for name, tensor in manager.full_pool.tensors.items()}
    physical = binding.prepare_graph(torch.tensor(ROUTES, dtype=torch.int32), LOGITS)
    assert binding.slot_to_expert == (4, 1)
    assert physical.tolist() == [[0, 1]]
    for name in binding.adapter.output_names:
        torch.testing.assert_close(binding.resident[name][physical.long()], reference[name][torch.tensor([[4, 1]])])


def test_eager_decode_substitutes_before_loading(expert_factory, manager_factory):
    layer, _ = expert_factory()
    manager = manager_factory(layer)
    manager.has_prefill = False
    binding = attach_substitution(layer)
    reference = {name: tensor.clone() for name, tensor in manager.full_pool.tensors.items()}
    layer.ascend_router_logits = LOGITS
    routes = torch.tensor(ROUTES, dtype=torch.int32)
    view, physical, _, _ = binding.prepare(layer, routes, torch.ones_like(routes, dtype=torch.float32))
    assert binding.slot_to_expert == (4, 1)
    for name in binding.adapter.output_names:
        torch.testing.assert_close(
            getattr(view, name)[physical.long()].float(), reference[name][torch.tensor([[4, 1]])].float()
        )


def test_hit_rate_is_measured_after_substitution(expert_factory, manager_factory):
    layer, _ = expert_factory()
    manager = manager_factory(layer)
    manager.has_prefill = False
    stats = ExpertCacheStats()
    stats.arm(True)
    binding = attach_substitution(layer, cache_stats=stats)
    layer.ascend_router_logits = LOGITS
    routes = torch.tensor(ROUTES, dtype=torch.int32)
    binding.prepare(layer, routes, torch.ones_like(routes, dtype=torch.float32))
    # Slots held experts (0, 1), and expert 5 was served by resident expert 1, so of the two
    # routes the step finally issued only expert 4 had to be transferred.
    assert stats._open_step == {layer.layer_name: 0.5}
    assert stats._routed.per_layer_step.total == 2
    assert stats._loaded.per_layer_step.total == 1
    assert stats._substituted.per_layer_step.total == 1


@pytest.mark.parametrize("rows", [1, 4, 8])
def test_early_loads_never_claim_a_slot_the_step_reads(rows):
    rng = np.random.default_rng(rows + 17)
    confident_steps = 0
    for _ in range(40):
        scores, topk_ids, expert_to_slot = random_step(rng, rows, 36)
        routes = topk_ids.copy()
        plan = plan_substitution(scores, routes, expert_to_slot, 0.08)
        if plan is None:
            continue
        early = plan.early_loads(routes, expert_to_slot)
        confident_steps += bool(early)
        assert len({slot for _, slot in early}) == len(early)
        occupants = np.flatnonzero(expert_to_slot >= 0)
        expert_of_slot = dict(zip(expert_to_slot[occupants].tolist(), occupants.tolist()))
        evicted = {expert_of_slot[slot] for _, slot in early}
        plan.apply(routes)
        final_ids = set(routes.reshape(-1).tolist())
        # Nothing the step finally reads was evicted to make room for a confident miss.
        assert evicted.isdisjoint(final_ids)
        assert {expert for expert, _ in early} <= final_ids
    # The invariant is vacuous unless some step actually had an early batch to issue.
    assert confident_steps > 0


def test_graph_issues_confident_misses_before_the_stand_in_search(
    expert_factory, manager_factory, native_runtime, monkeypatch
):
    layer, _ = expert_factory()
    manager_factory(layer)
    binding = attach_substitution(layer)
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    native_runtime.calls.clear()
    issued_at_search = []
    apply = SubstitutionPlan.apply

    def record(self, topk_ids):
        issued_at_search.append(len(native_runtime.calls))
        return apply(self, topk_ids)

    monkeypatch.setattr(SubstitutionPlan, "apply", record)
    binding.prepare_graph(torch.tensor(ROUTES, dtype=torch.int32), LOGITS)
    # Expert 4 is confident, so all of its tensors are queued before pairing, and nothing after.
    assert issued_at_search == [len(binding.adapter.output_names)]
    assert native_runtime.calls[-1] == "sync"
    assert len([call for call in native_runtime.calls if call != "sync"]) == len(binding.adapter.output_names)
    assert binding.slot_to_expert == (4, 1)


def test_a_fully_resident_graph_step_still_records_its_hit_rate(expert_factory, manager_factory, native_runtime):
    layer, _ = expert_factory()
    manager_factory(layer)
    stats = ExpertCacheStats()
    stats.arm(True)
    binding = attach_substitution(layer, cache_stats=stats)
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    native_runtime.calls.clear()
    host_map = binding.mapping.host_map.clone()
    binding.topk_ids_cpu[:2].copy_(torch.tensor([0, 1], dtype=torch.int32))
    binding.update_graph(2)
    assert native_runtime.calls == []
    assert binding.slot_to_expert == (0, 1)
    torch.testing.assert_close(binding.mapping.host_map, host_map)
    assert binding.resident_substitution.slot_ids_cpu[:2].tolist() == [0, 1]
    assert stats._open_step == {layer.layer_name: 1.0}
    # Nothing was fetched and nothing was rewritten, but the step is still one of the run's.
    assert stats._routed.per_layer_step.total == 2
    assert stats._loaded.per_layer_step.total == 0
    assert stats._substituted.per_layer_step.total == 0
    assert (stats._graph_layer_steps, stats._eager_layer_steps) == (1, 0)


def test_graph_statistics_survive_the_overlap(expert_factory, manager_factory, native_runtime):
    layer, _ = expert_factory()
    manager_factory(layer)
    stats = ExpertCacheStats()
    stats.arm(True)
    binding = attach_substitution(layer, cache_stats=stats)
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    binding.prepare_graph(torch.tensor(ROUTES, dtype=torch.int32), LOGITS)
    # Two routes finally issued, expert 4 fetched by the early batch and expert 5 served by
    # resident expert 1, recorded once as one graph layer-step: the triple the eager path records
    # for the same routes.
    assert stats._open_step == {layer.layer_name: 0.5}
    assert stats._routed.per_layer_step.total == 2
    assert stats._loaded.per_layer_step.total == 1
    assert stats._substituted.per_layer_step.total == 1
    assert (stats._graph_layer_steps, stats._eager_layer_steps) == (1, 0)


def test_graph_substitution_failure_cannot_publish_residency(
    expert_factory, manager_factory, native_runtime, monkeypatch
):
    import acl  # type: ignore[import-not-found]

    layer, _ = expert_factory()
    manager_factory(layer)
    binding = attach_substitution(layer)
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    before = binding.slot_to_expert
    host_map = binding.mapping.host_map.clone()
    monkeypatch.setattr(acl.rt, "memcpy_async", lambda *args: 1)
    monkeypatch.setattr(os, "_exit", Mock(side_effect=SystemExit(1)))
    binding.resident_substitution.stage_scores(LOGITS)
    binding.topk_ids_cpu[:2].copy_(torch.tensor([4, 5], dtype=torch.int32))
    with pytest.raises(SystemExit):
        binding.update_graph(2)
    assert native_runtime.calls[-1] == "sync"
    assert binding.slot_to_expert == before
    torch.testing.assert_close(binding.mapping.host_map, host_map)
