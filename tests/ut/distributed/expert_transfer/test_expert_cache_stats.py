# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch

from vllm_ascend.distributed.expert_transfer.expert_cache_stats import ExpertCacheStats, Tally

# A six-expert layer whose sigmoid gate emits these probabilities. Of the routed pair, expert 4
# is confident and transfers; expert 5 is replaceable by resident expert 1, which scores inside
# the band. Four slots, so the graph holds two rows and a one-token step is padded.
ROUTER = SimpleNamespace(scoring_func="sigmoid", e_score_correction_bias=None)
LOGITS = torch.logit(torch.tensor([[0.10, 0.50, 0.10, 0.45, 0.90, 0.52]]))
ROUTES = [[4, 5]]
WEIGHTS = torch.tensor([[0.90, 0.52]])


def test_tally_is_exact_over_repeated_samples():
    tally = Tally()
    for value in (3, 1, 1, 2, 9):
        tally.add(value)
    assert (tally.count, tally.total, tally.minimum, tally.maximum) == (5, 16, 1, 9)
    assert tally.mean == 16 / 5
    assert tally.median == 2
    # An even count averages the two central samples rather than picking one.
    tally.add(4)
    assert tally.median == 2.5


def test_a_layer_seen_twice_opens_the_next_decode_step():
    """No path can supply a step identity, so the boundary is derived from the revisit."""
    stats = ExpertCacheStats()
    # Two layers, two steps: the second visit to layer 0 is what closes the first step.
    for _ in range(2):
        stats.record_layer("model.layers.0.mlp.experts", 4, 1, substituted=2, from_graph=True)
        stats.record_layer("model.layers.1.mlp.experts", 4, 3, substituted=0, from_graph=False)
    table = stats.report()
    assert "decode steps=2" in table
    assert "graph-replayed=2   eager=2" in table
    # Hit rates are per layer: 3/4 for layer 0 and 1/4 for layer 1, so "all" averages to 0.5.
    assert "L0" in table and "L1" in table
    assert "0.5000" in table
    # Every layer-step sample reaches its step, so the two rows of a series agree and hits
    # and on-demand loads partition routed. Recording whole steps only is what guarantees it.
    for counter in (stats._routed, stats._hits, stats._loaded, stats._substituted):
        assert counter.per_layer_step.total == counter.per_step.total
    assert stats._hits.per_layer_step.total + stats._loaded.per_layer_step.total == 16


def test_a_padded_graph_step_counts_only_the_rows_a_request_produced(expert_factory, manager_factory, native_runtime):
    """A padded row carries the first row's routes, so rewriting it would count them twice."""
    layer, _ = expert_factory(slots=4, router=ROUTER, resident_substitution=True, substitution_band=0.5)
    manager = manager_factory(layer)
    binding = layer._expert_offload_binding
    binding.cache_stats = manager.cache_stats = ExpertCacheStats()
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu")
    manager.prepare_cache_observation(1, has_prefill=False)
    # One real row padded out to the graph's two, as the capture path stages it.
    physical = binding.prepare_graph(
        torch.tensor(ROUTES + ROUTES, dtype=torch.int32),
        torch.cat([WEIGHTS, WEIGHTS]),
        router_logits=torch.cat([LOGITS, LOGITS]),
    )

    # One route was replaced, in the one row a request produced -- not once per graph row.
    assert manager.cache_stats._substituted.per_layer_step.total == 1
    assert manager.cache_stats._routed.per_layer_step.count == 1
    # The padded row follows the real one, so both publish the stand-in's slot.
    assert physical.tolist() == [physical[0].tolist()] * 2
