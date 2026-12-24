# SPDX-License-Identifier: Apache-2.0
"""Adapter registry contracts: which schemes are servable, and with which tensors."""

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ascend_config import ExpertOffloadConfig
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import (
    EXPERT_ADAPTERS,
    LayerOffloadBinding,
    MXFPExpertAdapter,
    W4A8ExpertAdapter,
    W8A8ExpertAdapter,
)
from vllm_ascend.distributed.expert_transfer.expert_offload_method import ExpertOffloadMoEMethod
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import PreparedExpertTensor
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import TorchExpertTransfer
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD, COMPRESSED_TENSORS_METHOD

EXPERTS = 4
SLOTS = 2
HIDDEN = 8
INTERMEDIATE = 4


def test_registry_covers_the_four_servable_schemes():
    assert dict(EXPERT_ADAPTERS) == {
        QuantType.W4A8MXFP: MXFPExpertAdapter,
        QuantType.W8A8MXFP: MXFPExpertAdapter,
        QuantType.W4A8: W4A8ExpertAdapter,
        QuantType.W8A8: W8A8ExpertAdapter,
    }


def test_an_unregistered_quant_type_has_no_offload_method():
    """Admission is registry membership, so a scheme with no adapter is refused up front."""
    native = object.__new__(AscendFusedMoEMethod)
    native.quant_method = SimpleNamespace(quant_type=QuantType.W4A16)
    with pytest.raises(ValueError, match="no expert adapter for"):
        ExpertOffloadMoEMethod(native, None, ExpertOffloadConfig(enabled=True, num_device_experts=SLOTS))


def test_w8a8_separates_conversion_inputs_from_published_outputs():
    """The offsets are reshaped during conversion; only the fp32 scale copy is read by apply."""
    assert "w13_weight_scale_fp32" in W8A8ExpertAdapter.output_names
    assert "w13_weight_scale_fp32" not in W8A8ExpertAdapter.tensor_names
    for name in ("w13_weight", "w2_weight", "w2_weight_scale"):
        assert name in W8A8ExpertAdapter.tensor_names
        assert name in W8A8ExpertAdapter.output_names
    for name in ("w13_weight_offset", "w2_weight_offset", "w13_weight_scale"):
        assert name in W8A8ExpertAdapter.tensor_names
        assert name not in W8A8ExpertAdapter.output_names


def test_w4a8_drops_the_scale_biases_for_compressed_tensors():
    """LLM-Compressor derives both biases, so they are an output and never an input."""
    modelslim = W4A8ExpertAdapter(
        SimpleNamespace(activation="silu"), SimpleNamespace(quant_method=ASCEND_QUANTIZATION_METHOD)
    )
    compressed = W4A8ExpertAdapter(
        SimpleNamespace(activation="silu"), SimpleNamespace(quant_method=COMPRESSED_TENSORS_METHOD)
    )
    assert "w13_scale_bias" in modelslim.tensor_names
    assert "w13_scale_bias" not in compressed.tensor_names
    assert "w2_scale_bias" not in compressed.tensor_names
    # Both still reach a device slot: the conversion is what produces them.
    assert compressed.output_names == modelslim.output_names == W4A8ExpertAdapter.tensor_names


def _moe_layer(scheme, shapes):
    """A CPU module holding the checkpoint parameters an adapter slices, plus its binding."""
    layer = torch.nn.Module()
    layer.layer_name = "model.layers.0.mlp.experts"
    layer.local_num_experts, layer.top_k, layer.activation = EXPERTS, 2, "silu"
    layer.moe_config = SimpleNamespace(
        device="cpu",
        is_sequence_parallel=False,
        has_bias=False,
        has_hash_routing=False,
    )
    layer.router = None
    for name, (shape, dtype) in shapes.items():
        layer.register_parameter(name, torch.nn.Parameter(torch.ones(shape, dtype=dtype), requires_grad=False))
    layer._expert_offload_binding = LayerOffloadBinding(
        layer, scheme, ExpertOffloadConfig(enabled=True, num_device_experts=SLOTS)
    )
    return layer


def _w8a8_layer():
    """A ModelSlim W8A8 layer with a scheme double standing in for its conversion.

    The double reproduces only the shape contract the real
    ``AscendW8A8DynamicFusedMoEMethod.process_weights_after_loading`` imposes on the
    adapter's two tuples: it flattens the scales, reshapes both offsets in place and
    derives ``w13_weight_scale_fp32``. The tuples themselves are checked against the
    scheme's own declared parameters on the box, not here.
    """

    def process_weights_after_loading(layer):
        for name in ("w13_weight_scale", "w13_weight_offset", "w2_weight_scale", "w2_weight_offset"):
            parameter = getattr(layer, name)
            parameter.data = parameter.data.view(parameter.data.shape[0], -1)
        layer.w13_weight_scale_fp32 = layer.w13_weight_scale.data.to(torch.float32)

    scheme = SimpleNamespace(
        quant_type=QuantType.W8A8,
        quant_method=ASCEND_QUANTIZATION_METHOD,
        use_expert_weight_list=False,
        process_weights_after_loading=process_weights_after_loading,
    )
    return _moe_layer(
        scheme,
        {
            "w13_weight": ((EXPERTS, 2 * INTERMEDIATE, HIDDEN), torch.int8),
            "w2_weight": ((EXPERTS, HIDDEN, INTERMEDIATE), torch.int8),
            "w13_weight_scale": ((EXPERTS, 2 * INTERMEDIATE, 1), torch.bfloat16),
            "w13_weight_offset": ((EXPERTS, 2 * INTERMEDIATE, 1), torch.bfloat16),
            "w2_weight_scale": ((EXPERTS, HIDDEN, 1), torch.bfloat16),
            "w2_weight_offset": ((EXPERTS, HIDDEN, 1), torch.bfloat16),
        },
    )


def _w4a8_layer(quant_method):
    """A W4A8 layer whose scheme double derives both scale biases on the compressed-tensors path.

    ModelSlim loads them, so there they are checkpoint parameters the adapter slices.
    LLM-Compressor attaches them during conversion through ``replace_parameter``, so
    there they exist only on the converted layer and the publication loop has nothing
    to rebind.
    """
    derived = quant_method == COMPRESSED_TENSORS_METHOD

    def process_weights_after_loading(layer):
        if not derived:
            return
        for bias, scale in (("w13_scale_bias", "w13_weight_scale"), ("w2_scale_bias", "w2_weight_scale")):
            shape = getattr(layer, scale).shape
            setattr(layer, bias, torch.nn.Parameter(torch.zeros(shape, dtype=torch.float32), requires_grad=False))

    scheme = SimpleNamespace(
        quant_type=QuantType.W4A8,
        quant_method=quant_method,
        use_expert_weight_list=False,
        process_weights_after_loading=process_weights_after_loading,
    )
    shapes = {
        "w13_weight": ((EXPERTS, 2 * INTERMEDIATE, HIDDEN), torch.int8),
        "w2_weight": ((EXPERTS, HIDDEN, INTERMEDIATE), torch.int8),
        "w13_weight_scale": ((EXPERTS, 2 * INTERMEDIATE), torch.bfloat16),
        "w2_weight_scale": ((EXPERTS, HIDDEN), torch.bfloat16),
        "w13_scale_bias": ((EXPERTS, 2 * INTERMEDIATE), torch.float32),
        "w2_scale_bias": ((EXPERTS, HIDDEN), torch.float32),
    }
    if derived:
        # No bias in the checkpoint is exactly why it is not in tensor_names.
        del shapes["w13_scale_bias"], shapes["w2_scale_bias"]
    return _moe_layer(scheme, shapes)


def test_initialize_storage_attaches_a_derived_output_without_a_parameter():
    layer = _w8a8_layer()
    binding = layer._expert_offload_binding
    assert isinstance(binding.adapter, W8A8ExpertAdapter)

    binding.initialize_storage(layer)

    # The derived scale copy has no parameter to rebind, so it lands as a plain tensor.
    assert "w13_weight_scale_fp32" not in dict(layer.named_parameters())
    assert layer.w13_weight_scale_fp32.shape == (SLOTS, 2 * INTERMEDIATE)
    assert layer.w13_weight_scale_fp32.dtype == torch.float32
    # A loaded output keeps its Parameter object and its loader metadata.
    assert isinstance(layer.w13_weight, torch.nn.Parameter)
    assert layer.w13_weight.shape[0] == SLOTS
    # A conversion input that apply never reads keeps the whole checkpoint.
    assert layer.w13_weight_offset.shape[0] == EXPERTS


@pytest.mark.parametrize("quant_method", [ASCEND_QUANTIZATION_METHOD, COMPRESSED_TENSORS_METHOD])
def test_initialize_storage_publishes_both_w4a8_scale_biases(quant_method):
    layer = _w4a8_layer(quant_method)
    binding = layer._expert_offload_binding
    assert "w13_scale_bias" in binding.adapter.output_names

    binding.initialize_storage(layer)

    loaded = quant_method == ASCEND_QUANTIZATION_METHOD
    for name in ("w13_scale_bias", "w2_scale_bias"):
        published = getattr(layer, name)
        assert published.shape[0] == SLOTS
        # ModelSlim loaded it, so its Parameter and loader metadata survive; the
        # compressed-tensors conversion produced it, so there is no parameter to keep.
        assert isinstance(published, torch.nn.Parameter) is loaded
    assert ("w13_scale_bias" in dict(layer.named_parameters())) is loaded


def test_validate_pool_names_the_tensor_a_stride_cannot_address():
    pool = torch.empty(SLOTS, 6, dtype=torch.uint8)
    TorchExpertTransfer._validate_pool("w13_weight", pool, 6, (0, 1), "destination")
    with pytest.raises(ValueError, match="geometry mismatch for w13_weight"):
        TorchExpertTransfer._validate_pool("w13_weight", pool, 24, (), "destination")
    with pytest.raises(ValueError, match="resident slot 2 out of range"):
        TorchExpertTransfer._validate_pool("w13_weight", pool, 6, (2,), "resident")


def test_validate_pool_refuses_a_pool_that_starts_inside_its_storage():
    """A stride derived from the whole storage satisfies the equality and still points early."""
    pool = torch.empty(SLOTS + 1, 6, dtype=torch.uint8)[1:]
    assert pool.storage_offset() == 6
    # The caller derives the stride from the whole allocation, which is exactly what lets an
    # offset pool satisfy the geometry equality.
    expert_bytes = pool.untyped_storage().nbytes() // SLOTS
    assert SLOTS * expert_bytes == pool.untyped_storage().nbytes()
    with pytest.raises(ValueError, match="destination pool for w13_weight starts at storage offset 6"):
        TorchExpertTransfer._validate_pool("w13_weight", pool, expert_bytes, (0,), "destination")


def _prepared(expert_bytes, *, experts=EXPERTS, chunk_bytes=None):
    """A host store double carrying one prepared tensor of `experts` rows."""
    data = torch.empty(experts, chunk_bytes or expert_bytes, dtype=torch.uint8)
    return SimpleNamespace(prepared={"w13_weight": PreparedExpertTensor(data=data, expert_bytes=expert_bytes)})


def test_copy_parameters_checks_every_allocation_it_indexes():
    pool = torch.empty(SLOTS, 6, dtype=torch.uint8)
    ragged = {"w13_weight": torch.empty(SLOTS, 7, dtype=torch.uint8)}
    store = _prepared(6)

    # Two adjacent slots out of one host chunk still merge into one descriptor.
    parameters = TorchExpertTransfer._copy_parameters(store, {"w13_weight": pool}, [(0, 0), (1, 1)], None, ())
    assert [size for _, _, size, _ in parameters] == [12]

    with pytest.raises(ValueError, match="destination pool geometry mismatch"):
        TorchExpertTransfer._copy_parameters(store, ragged, [(0, 0)], None, ())
    with pytest.raises(ValueError, match="resident pool geometry mismatch"):
        TorchExpertTransfer._copy_parameters(store, {"w13_weight": pool}, [], ragged, [(0, 1)])
    # A host row the prepared chunk cannot hold is caught before any pointer is built.
    short = _prepared(8, experts=SLOTS, chunk_bytes=6)
    wide = {"w13_weight": torch.empty(SLOTS, 8, dtype=torch.uint8)}
    with pytest.raises(ValueError, match="host source out of range"):
        TorchExpertTransfer._copy_parameters(short, wide, [(1, 0)], None, ())


def _byte_counting_storage_size(monkeypatch):
    """Report get_storage_size in bytes, as a FRACTAL_NZ tensor is reported on 2.10."""
    monkeypatch.setattr(sys.modules["torch_npu"], "get_storage_size", lambda t: t.untyped_storage().nbytes())


def test_convert_to_native_layout_reads_the_stride_from_the_pool(native_runtime, monkeypatch):
    _byte_counting_storage_size(monkeypatch)
    layer = _w8a8_layer()
    binding = layer._expert_offload_binding
    binding.host_store.copy_from_layer(layer, pin_memory=False)
    # The pool holds SLOTS experts, not the EXPERTS the host store converts.
    resident = binding.adapter.load_experts(binding.host_store, range(SLOTS), "cpu")

    binding.host_store.convert_to_native_layout(binding.adapter, "cpu", resident)

    assert set(binding.host_store.prepared) == set(W8A8ExpertAdapter.output_names)
    for name, prepared in binding.host_store.prepared.items():
        assert prepared.expert_bytes == resident[name].untyped_storage().nbytes() // SLOTS


def test_convert_to_native_layout_without_a_pool_falls_back_to_the_source_formula(native_runtime, monkeypatch):
    """Which the same byte-counting runtime makes wrong, and is the reason the pool is passed."""
    _byte_counting_storage_size(monkeypatch)
    layer = _w8a8_layer()
    binding = layer._expert_offload_binding
    binding.host_store.copy_from_layer(layer, pin_memory=False)

    # float32 is the first published tensor whose element size is not one.
    with pytest.raises(ValueError, match="invalid native storage size for w13_weight_scale_fp32"):
        binding.host_store.convert_to_native_layout(binding.adapter, "cpu")


def test_convert_to_native_layout_refuses_a_pool_without_a_whole_stride(native_runtime):
    layer = _w8a8_layer()
    binding = layer._expert_offload_binding
    binding.host_store.copy_from_layer(layer, pin_memory=False)
    resident = binding.adapter.load_experts(binding.host_store, range(SLOTS), "cpu")
    # A view into a larger buffer: an odd byte count over two slots has no stride.
    resident["w13_weight"] = torch.empty(SLOTS * HIDDEN + 1, dtype=torch.uint8)[:-1].view(SLOTS, HIDDEN)

    with pytest.raises(ValueError, match="not a whole number of bytes per expert"):
        binding.host_store.convert_to_native_layout(binding.adapter, "cpu", resident)


@pytest.mark.parametrize("disagreement", ["dtype", "format"])
def test_convert_to_native_layout_refuses_a_pool_of_another_layout(native_runtime, monkeypatch, disagreement):
    """One stride fits two layouts, and a slot read as the wrong one fails silently."""
    _byte_counting_storage_size(monkeypatch)
    layer = _w8a8_layer()
    binding = layer._expert_offload_binding
    binding.host_store.copy_from_layer(layer, pin_memory=False)
    resident = binding.adapter.load_experts(binding.host_store, range(SLOTS), "cpu")
    if disagreement == "dtype":
        # The same bytes and the same shape, read as a different type.
        resident["w13_weight"] = resident["w13_weight"].view(torch.uint8)
    else:
        # The pool stayed ND while the single-expert conversion came back FRACTAL_NZ.
        monkeypatch.setattr(
            sys.modules["torch_npu"], "get_npu_format", lambda tensor: 2 if tensor.shape[0] == 1 else 29
        )

    with pytest.raises(ValueError, match="disagree on the layout of w13_weight for expert 0"):
        binding.host_store.convert_to_native_layout(binding.adapter, "cpu", resident)


def test_convert_to_native_layout_refuses_a_pool_that_starts_inside_its_storage(native_runtime, monkeypatch):
    _byte_counting_storage_size(monkeypatch)
    layer = _w8a8_layer()
    binding = layer._expert_offload_binding
    binding.host_store.copy_from_layer(layer, pin_memory=False)
    resident = binding.adapter.load_experts(binding.host_store, range(SLOTS), "cpu")
    pool = resident["w13_weight"]
    # One slot further in, so the stride read from the whole storage is a slot too wide.
    resident["w13_weight"] = torch.empty((SLOTS + 1, *pool.shape[1:]), dtype=pool.dtype)[1:]

    with pytest.raises(ValueError, match="pool for w13_weight starts at storage offset"):
        binding.host_store.convert_to_native_layout(binding.adapter, "cpu", resident)


def test_convert_to_native_layout_requires_one_physical_size_across_experts(native_runtime, monkeypatch):
    """Padding is produced per conversion, so the loop cannot assume expert 0 speaks for the rest."""
    _byte_counting_storage_size(monkeypatch)
    layer = _w8a8_layer()
    binding = layer._expert_offload_binding
    binding.host_store.copy_from_layer(layer, pin_memory=False)
    resident = binding.adapter.load_experts(binding.host_store, range(SLOTS), "cpu")
    convert = binding.adapter.quant_scheme.process_weights_after_loading
    conversions = []

    def pad_after_the_first_expert(temporary_layer):
        convert(temporary_layer)
        conversions.append(None)
        if len(conversions) > 1:
            # One logical tensor over a larger allocation, which is what native padding
            # looks like from here: shape and dtype still agree with the pool's.
            weight = temporary_layer.w13_weight.data
            padded = torch.ones((1, weight.shape[1] + 1, *weight.shape[2:]), dtype=weight.dtype)
            temporary_layer.w13_weight.data = padded[:, : weight.shape[1]]

    monkeypatch.setattr(binding.adapter.quant_scheme, "process_weights_after_loading", pad_after_the_first_expert)

    with pytest.raises(ValueError, match="inconsistent native expert storage size for w13_weight of expert 1"):
        binding.host_store.convert_to_native_layout(binding.adapter, "cpu", resident)


def test_copy_parameters_refuses_an_expert_the_host_store_does_not_hold():
    """Expert -1 is the quiet one: it divides into a real row of a real chunk."""
    pool = torch.empty(SLOTS, 6, dtype=torch.uint8)
    # Three chunks of two rows, so divmod(-1, 2) reaches extra_data[-2], which exists
    # here, and names the last row of the first extra chunk -- in bounds, wrong expert.
    chunks = tuple(torch.empty(2, 6, dtype=torch.uint8) for _ in range(3))
    store = SimpleNamespace(
        prepared={"w13_weight": PreparedExpertTensor(data=chunks[0], expert_bytes=6, extra_data=chunks[1:])}
    )
    assert store.prepared["w13_weight"].num_experts == 6

    # 6 would raise IndexError off the end of extra_data instead; both become one error.
    for expert_id in (-1, 6):
        with pytest.raises(ValueError, match=f"host source expert {expert_id} out of range"):
            TorchExpertTransfer._copy_parameters(store, {"w13_weight": pool}, [(expert_id, 0)], None, ())


@pytest.mark.parametrize(
    "build_layer",
    [_w8a8_layer, lambda: _w4a8_layer(COMPRESSED_TENSORS_METHOD)],
    ids=["w8a8", "w4a8-compressed-tensors"],
)
def test_allocate_weights_builds_the_pool_from_the_retired_prototypes(native_runtime, monkeypatch, build_layer):
    """The pool every stride is read from: one prototype per checkpoint tensor, through the scheme."""
    _byte_counting_storage_size(monkeypatch)
    layer = build_layer()
    binding = layer._expert_offload_binding
    binding.host_store.copy_from_layer(layer, pin_memory=False)
    resident = binding.adapter.load_experts(binding.host_store, range(SLOTS), "cpu")
    binding.host_store.convert_to_native_layout(binding.adapter, "cpu", resident)
    # Conversion retires the checkpoint tensors and keeps one expert of each.
    assert not binding.host_store.tensors
    assert set(binding.host_store.prototypes) == set(binding.adapter.tensor_names)

    pool = binding.adapter.allocate_weights(binding.host_store, SLOTS, "cpu")

    # Including an output the scheme derives, which no prototype carries.
    assert set(pool) == set(binding.adapter.output_names)
    for name, tensor in pool.items():
        assert tensor.shape == resident[name].shape
        assert tensor.dtype == resident[name].dtype
