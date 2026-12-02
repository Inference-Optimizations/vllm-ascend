# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
from dataclasses import replace
from functools import partial
from itertools import takewhile
from typing import TYPE_CHECKING, cast

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from .expert_cache_stats import ExpertCacheStats
from .expert_offload_config import validate_expert_offload_layer
from .expert_offload_utils import ExpertMapBuffer, ExpertWeightView, PreparedExpertTensor
from .expert_weight_transfer import TorchExpertTransfer
from .resident_substitution import ResidentSubstitution

if TYPE_CHECKING:
    from vllm_ascend.distributed.expert_transfer.dspark_expert_pool import DSparkExpertPool
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

ACL_MEMCPY_DEVICE_TO_HOST = 2
EXPERTS_PER_HOST_CHUNK = 32


class MXFPExpertAdapter:
    """Reuse native MXFP post-processing for bounded expert chunks."""

    tensor_names: tuple[str, ...] = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    output_names: tuple[str, ...] = tensor_names

    def __init__(self, layer, quant_scheme):
        self.quant_scheme = quant_scheme
        self.activation = layer.activation

    def load_experts(self, host_store, expert_ids, device) -> dict[str, torch.Tensor]:
        expert_indices = torch.tensor(expert_ids, dtype=torch.long, device="cpu")
        temporary_layer = torch.nn.Module()
        temporary_layer.activation = self.activation
        for name in self.tensor_names:
            # One bounded chunk, never all layers' experts on the NPU.
            checkpoint_tensor = host_store.tensors[name].index_select(0, expert_indices).to(device)
            setattr(temporary_layer, name, torch.nn.Parameter(checkpoint_tensor, requires_grad=False))
        self.quant_scheme.process_weights_after_loading(temporary_layer)
        return {name: getattr(temporary_layer, name).detach() for name in self.output_names}

    def allocate_weights(self, host_store, num_experts, device) -> dict[str, torch.Tensor]:
        """Allocate once through the native scheme using a bounded raw prototype."""
        if not host_store.prepared:
            return self.load_experts(host_store, range(num_experts), device)
        temporary_layer = torch.nn.Module()
        temporary_layer.activation = self.activation
        for name in self.tensor_names:
            prototype = host_store.prototypes[name]
            checkpoint_tensor = prototype.expand(num_experts, *prototype.shape[1:]).contiguous().to(device)
            setattr(temporary_layer, name, torch.nn.Parameter(checkpoint_tensor, requires_grad=False))
        self.quant_scheme.process_weights_after_loading(temporary_layer)
        return {name: getattr(temporary_layer, name).detach() for name in self.output_names}


class HostExpertStore:
    """Owned checkpoint tensors and prepared physical bytes."""

    def __init__(self, layer, names: tuple[str, ...]):
        self.names = names
        self.num_experts = layer.local_num_experts
        self.tensors: dict[str, torch.Tensor] = {}
        self.prepared: dict[str, PreparedExpertTensor] = {}
        self.prototypes: dict[str, torch.Tensor] = {}

    def copy_from_layer(self, layer, *, pin_memory: bool = True) -> None:
        for name in self.names:
            tensor = getattr(layer, name).detach()
            # Own the CPU bytes independently of the checkpoint mmap.
            self.tensors[name] = tensor.pin_memory() if pin_memory else tensor.clone()

    def convert_to_native_layout(self, adapter, device) -> None:
        """Convert each expert once, retaining its complete physical storage on CPU.

        Only one conversion bundle is live on the NPU. Physical copies bypass
        ND interpretation of NZ padding and preserve packed scale strides.
        Native tensors must start at their storage base and have a consistent
        physical size across experts; zero-offset layout views are supported.
        Raw checkpoint tensors are retired after the complete layer succeeds.
        """
        import acl  # type: ignore[import-not-found]
        import torch_npu

        prepared: dict[str, PreparedExpertTensor] = {}
        for expert_id in range(self.num_experts):
            expert_weights = adapter.load_experts(self, (expert_id,), device)
            # Loading only: complete format conversion before reading its storage.
            torch.npu.current_stream(device).synchronize()
            for name, tensor in expert_weights.items():
                # Include native padding in weights and packed scale storage.
                # A shifted pointer cannot copy the complete physical allocation.
                if tensor.storage_offset() != 0:
                    raise ValueError(
                        f"expert offload requires zero-offset native tensors; {name} for expert {expert_id} "
                        f"has storage offset {tensor.storage_offset()}"
                    )
                expert_bytes = int(torch_npu.get_storage_size(tensor)) * tensor.element_size()
                if not 0 < expert_bytes <= tensor.untyped_storage().nbytes():
                    raise ValueError(f"invalid native storage size for {name} of expert {expert_id}: {expert_bytes}")
                if expert_id > 0 and expert_bytes != prepared[name].expert_bytes:
                    raise ValueError(f"inconsistent native expert storage size for {name} of expert {expert_id}")
                if expert_id == 0:
                    # The host allocator rounds large pinned allocations up to a
                    # power of two. Splitting 288 experts into 32-expert chunks
                    # avoids reserving space for 512 experts in every GLM layer.
                    host_chunks = tuple(
                        torch.empty(
                            (min(EXPERTS_PER_HOST_CHUNK, self.num_experts - start), expert_bytes),
                            dtype=torch.uint8,
                            device="cpu",
                            pin_memory=True,
                        )
                        for start in range(0, self.num_experts, EXPERTS_PER_HOST_CHUNK)
                    )
                    prepared[name] = PreparedExpertTensor(
                        data=host_chunks[0],
                        expert_bytes=expert_bytes,
                        extra_data=host_chunks[1:],
                    )
                # ACL reads the storage as bytes, never interpreting NZ as ND.
                chunk, row = prepared[name].source_chunk(expert_id)
                error = acl.rt.memcpy(
                    chunk[row].data_ptr(),
                    expert_bytes,
                    tensor.data_ptr(),
                    expert_bytes,
                    ACL_MEMCPY_DEVICE_TO_HOST,
                )
                if error:
                    raise RuntimeError(f"expert preparation device-to-host copy failed: ACL error {error}")
            del tensor, expert_weights
        # A single raw expert is sufficient to allocate a full pool through the
        # exact quantization scheme, including native semantic dtype metadata.
        self.prototypes = {name: tensor[:1].clone() for name, tensor in self.tensors.items()}
        self.prepared = prepared
        self.tensors.clear()


class LayerOffloadBinding:
    """Constructed with its target layer; the runner adopts it after loading."""

    # Both optional features are off unless something attaches them: substitution at storage
    # initialization, for layers that substitute missing experts during decode, and the
    # collector when the manager adopts its bindings.
    resident_substitution: ResidentSubstitution | None = None
    cache_stats: ExpertCacheStats | None = None

    def __init__(self, layer, quant_scheme, expert_offload_config):
        validate_expert_offload_layer(expert_offload_config, layer.local_num_experts, layer.top_k)
        if layer.moe_config.is_sequence_parallel or layer.moe_config.has_bias:
            raise ValueError(
                "expert offload has no slot transfer/dispatch support for sequence-parallel or biased experts"
            )
        self.layer_name = layer.layer_name
        self.num_experts = layer.local_num_experts
        self.num_slots = expert_offload_config.num_device_experts
        self.top_k = layer.top_k
        # Hash-routed layers share the slot cache but route by token id, so they
        # are measured separately from gate-routed demand.
        self.reports_cache_stats = not layer.moe_config.has_hash_routing
        self.substitution_threshold = expert_offload_config.resident_substitution_threshold
        self.device = torch.device(layer.moe_config.device)
        self.adapter = MXFPExpertAdapter(layer, quant_scheme)
        self.host_store = HostExpertStore(layer, self.adapter.tensor_names)
        self.slot_to_expert: tuple[int, ...]
        self.manager: ExpertOffloadManager | None = None
        self._uses_dspark_expert_pool = False
        self.resident: dict[str, torch.Tensor] = {}
        self.mapping: ExpertMapBuffer | None = None
        self.topk_ids_cpu: torch.Tensor

    @property
    def dspark_expert_pool(self) -> DSparkExpertPool | None:
        if self._uses_dspark_expert_pool and self.manager is not None:
            return self.manager.dspark_expert_pool
        return None

    def initialize_storage(self, layer) -> None:
        self.host_store.copy_from_layer(layer, pin_memory=self.device.type == "npu")
        self.resident = self.adapter.load_experts(self.host_store, range(self.num_slots), self.device)
        if self.device.type == "npu":
            torch.npu.current_stream(self.device).synchronize()
            self.host_store.convert_to_native_layout(self.adapter, self.device)
        self.mapping = ExpertMapBuffer(self.num_experts, self.device)
        # Capturable descriptors bound route entries by the resident capacity.
        self.topk_ids_cpu = torch.empty(
            self.num_slots, dtype=torch.int32, device="cpu", pin_memory=self.device.type == "npu"
        )
        # Substitution rewrites the staged routes through this view.
        self._topk_ids_array = self.topk_ids_cpu.numpy()
        # Preserve Parameter objects and their loader metadata.
        for name, tensor in self.resident.items():
            getattr(layer, name).data = tensor
        self.slot_to_expert = tuple(range(self.num_slots))
        self.resident_substitution = ResidentSubstitution.for_layer(
            layer, self.substitution_threshold, self.num_experts, self.top_k, self.num_slots, self.device
        )

    def prepare(self, layer, topk_ids, topk_weights):
        # Loading attaches the manager and creates the map before any forward.
        manager = cast(ExpertOffloadManager, self.manager)
        mapping = cast(ExpertMapBuffer, self.mapping)
        router_logits = getattr(layer, "ascend_router_logits", None)
        if self.device.type == "npu" and torch.npu.is_current_stream_capturing():
            padding = get_forward_context().is_padding
            if padding is not None:
                padding = padding[: topk_ids.shape[0], None]
                # Real rows form the prefix. Reuse the first row's IDs so padding
                # needs no extra expert loads and still maps to valid slots.
                topk_ids = torch.where(padding, topk_ids[:1], topk_ids)
                topk_weights = topk_weights.masked_fill(padding, 0)
            return (
                ExpertWeightView(layer, self.resident),
                self.prepare_graph(topk_ids, router_logits),
                topk_weights,
                manager.get_comm(self, layer.moe_config, self.num_slots),
            )
        if not manager.has_prefill:
            substitution = self.resident_substitution
            scores = None if substitution is None else substitution.stage_eager_scores(router_logits)
            # Only resident selection needs routes on the CPU; prefill loads all experts.
            routes = topk_ids.detach().to(device="cpu", dtype=torch.long)
            selected_expert_ids = set(routes.reshape(-1).tolist())
            substituted = 0
            replaced = 0 if scores is None else substitution.substitute(scores, routes.numpy(), mapping.expert_to_slot)
            # A step that replaced nothing keeps the routed set it already built.
            if replaced:
                substituted_expert_ids = set(routes.reshape(-1).tolist())
                # Substituted routes are used only when they still fit the resident slots.
                if len(substituted_expert_ids) <= self.num_slots:
                    selected_expert_ids = substituted_expert_ids
                    topk_ids = routes.to(device=topk_ids.device, dtype=topk_ids.dtype)
                    substituted = replaced
            if len(selected_expert_ids) <= self.num_slots:
                # The blocking route D2H above also fences the previous use of this host map.
                slot_to_expert, expert_loads = self.plan_expert_loads(selected_expert_ids)
                self._record_layer(len(selected_expert_ids), len(expert_loads), substituted, from_graph=False)
                self.load_resident(slot_to_expert, expert_loads)
                return (
                    ExpertWeightView(layer, self.resident),
                    mapping.remap(topk_ids),
                    topk_weights,
                    manager.get_comm(self, layer.moe_config, self.num_slots),
                )
            elif self.cache_stats is not None:
                # A step wider than the slots has no hit rate; only this path can
                # reach it, since a captured graph is admitted only within capacity.
                self.cache_stats.record_overflow()
        # Prefill and decode batches exceeding resident capacity use all experts.
        return (
            ExpertWeightView(layer, manager.full_pool.load_layer(self)),
            topk_ids,
            topk_weights,
            manager.get_comm(self, layer.moe_config, self.num_experts),
        )

    def plan_expert_loads(
        self, selected_expert_ids: set[int], slot_to_expert: tuple[int, ...] | list[int] | None = None
    ) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        """Fill the slots this step is missing, from the committed residency or a given one."""
        slot_to_expert = list(self.slot_to_expert if slot_to_expert is None else slot_to_expert)
        missing_expert_ids = sorted(selected_expert_ids - set(slot_to_expert))
        # Keep hits and replace unneeded experts in slot order. Pairing stops at the last missing
        # expert, so a step that needs none never scans the slots for a victim.
        replaceable_slots = (
            slot for slot, expert_id in enumerate(slot_to_expert) if expert_id not in selected_expert_ids
        )
        expert_loads = tuple(zip(missing_expert_ids, replaceable_slots))
        for expert_id, slot in expert_loads:
            slot_to_expert[slot] = expert_id
        return tuple(slot_to_expert), expert_loads

    def load_resident(self, slot_to_expert, expert_loads) -> None:
        """Update slots and their map after every weight/scale copy completes."""
        TorchExpertTransfer.copy_experts(self.adapter, self.host_store, self.resident, expert_loads, self.device)
        self.slot_to_expert = slot_to_expert
        cast(ExpertMapBuffer, self.mapping).update(slot_to_expert)

    def _record_layer(self, routed: int, loaded: int, substituted: int, *, from_graph: bool) -> None:
        """Add one layer-step to the decode cache statistics, when they are being collected."""
        if self.cache_stats is not None:
            self.cache_stats.record_layer(
                self.layer_name, routed, loaded, substituted=substituted, from_graph=from_graph
            )

    def _graph_routes(self, num_topk_ids):
        """This replay's staged routes as [rows, top_k], sharing the pinned route buffer."""
        return self._topk_ids_array[:num_topk_ids].reshape(-1, self.top_k)

    @torch.inference_mode()
    def update_graph(self, num_topk_ids) -> None:
        try:
            manager = cast(ExpertOffloadManager, self.manager)
            substitution = self.resident_substitution
            # Report threads have their own current device/stream state.
            torch.npu.set_device(self.device)
            with torch.npu.stream(manager.graph_load_stream):
                if substitution is not None:
                    self.load_substituted_routes(substitution, self._graph_routes(num_topk_ids))
                    return
                # Each graph supplies its own fixed length; unused tail entries are stale.
                selected_expert_ids = set(self.topk_ids_cpu[:num_topk_ids].tolist())
                slot_to_expert, expert_loads = self.plan_expert_loads(selected_expert_ids)
                self._record_layer(len(selected_expert_ids), len(expert_loads), 0, from_graph=True)
                self.load_resident(slot_to_expert, expert_loads)
        except Exception:
            # torch_npu reports and clears callback exceptions. Do not let the
            # graph continue with partially overwritten weights and an old map.
            logger.exception("Expert offload graph callback failed for %s; terminating worker", self.layer_name)
            os._exit(1)

    def load_substituted_routes(self, substitution: ResidentSubstitution, routes) -> None:
        """Substitute, load and publish one captured step on the current stream.

        The misses no stand-in can spare are copied while the stand-in search runs. Slots and the
        map change only once every copy has completed.
        """
        mapping = cast(ExpertMapBuffer, self.mapping)
        expert_to_slot = mapping.expert_to_slot
        plan = substitution.plan_staged(routes, expert_to_slot)
        if plan is None:
            # Every route is resident: nothing transfers, nothing is rewritten, and the committed
            # map already fits.
            self._record_layer(len(set(routes.reshape(-1).tolist())), 0, 0, from_graph=True)
            substitution.stage_slot_ids(routes, expert_to_slot)
            return
        # Read before the pairing phase, which blocks the sources it could not place.
        early_loads = plan.early_loads(routes, expert_to_slot)
        late_loads: tuple[tuple[int, int], ...] = ()
        # The early experts count as resident for the late batch, which must not evict them.
        slot_to_expert = list(self.slot_to_expert)
        for expert_id, slot in early_loads:
            slot_to_expert[slot] = expert_id
        # Naming the stream keeps both batches unfenced until the end, so the early copies
        # proceed while the stand-in search runs instead of blocking it.
        stream = torch.npu.current_stream(self.device)
        try:
            TorchExpertTransfer.copy_experts(
                self.adapter, self.host_store, self.resident, early_loads, self.device, stream=stream
            )
            substituted = plan.apply(routes)
            selected_expert_ids = set(routes.reshape(-1).tolist())
            published, late_loads = self.plan_expert_loads(selected_expert_ids, slot_to_expert)
            # Both batches are this step's demand, and the routed set is the rewritten one.
            self._record_layer(
                len(selected_expert_ids), len(early_loads) + len(late_loads), substituted, from_graph=True
            )
            TorchExpertTransfer.copy_experts(
                self.adapter, self.host_store, self.resident, late_loads, self.device, stream=stream
            )
        finally:
            # Drain whatever was submitted, a partial batch included, before anything is published.
            if early_loads or late_loads:
                stream.synchronize()
        if early_loads or late_loads:
            # Neither batch loaded when every miss found a stand-in, and then the slots and the
            # committed map are the ones this step already read.
            self.slot_to_expert = published
            mapping.update(published)
        substitution.stage_slot_ids(routes, expert_to_slot)

    def prepare_graph(self, topk_ids, router_logits=None):
        num_topk_ids = topk_ids.numel()
        # Convert on the device so D2H writes directly into pinned storage.
        self.topk_ids_cpu[:num_topk_ids].copy_(topk_ids.reshape(-1).to(self.topk_ids_cpu.dtype), non_blocking=True)
        substitution = self.resident_substitution
        if substitution is not None:
            # Scored before the callback is launched, so the callback classifies finished scores
            # instead of computing them with the launching stream stalled on it.
            substitution.stage_scores(router_logits)
        torch.npu._launch_host_func(torch.npu.current_stream(self.device), self.update_graph, num_topk_ids)
        if substitution is not None:
            # The callback publishes the slot of every substituted route.
            return substitution.slot_ids_like(topk_ids)
        return cast(ExpertMapBuffer, self.mapping).remap(topk_ids)


class FullExpertPool:
    """Reuse two full-layer buffers, prefetching on a separate stream."""

    def __init__(self):
        self.tensors: dict[str, torch.Tensor] = {}
        self.buffers: list[dict[str, torch.Tensor]] = []
        self.owners: list[LayerOffloadBinding | None] = []
        self.bindings: list[LayerOffloadBinding] = []
        self.load_stream = None
        self.compute_stream = None
        self.inflight = False
        self.has_prefill = True
        self.graph_residency_pending = False

    def allocate(self, bindings) -> None:
        self.bindings = list(bindings)
        first_binding, *remaining_bindings = self.bindings
        expert_layout = self._expert_layout(first_binding)
        for binding in remaining_bindings:
            if self._expert_layout(binding) != expert_layout:
                raise ValueError(
                    "expert offload requires identical expert layouts for the shared full pool; "
                    f"{binding.layer_name} differs from {first_binding.layer_name}"
                )
        # Allocate in the scheme's native format, including scale strides.
        self.buffers = [
            first_binding.adapter.allocate_weights(
                first_binding.host_store, first_binding.num_experts, first_binding.device
            )
            for _ in range(2)
        ]
        self.tensors = self.buffers[0]
        if first_binding.device.type == "npu":
            self.load_stream = torch.npu.Stream(device=first_binding.device)
        self.owners = [None] * len(self.buffers)

    @staticmethod
    def _expert_layout(binding):
        if binding.device.type == "npu":
            import torch_npu

        return (
            binding.num_experts,
            binding.adapter.quant_scheme.quant_type,
            {
                name: (
                    tuple(tensor.shape[1:]),
                    tuple(tensor.stride()),
                    tensor.dtype,
                    torch_npu.get_npu_format(tensor) if binding.device.type == "npu" else None,
                    binding.host_store.prepared[name].expert_bytes if binding.host_store.prepared else None,
                )
                for name, tensor in binding.resident.items()
            },
        )

    def set_batch_phase(self, has_prefill):
        if not has_prefill:
            # Decode can replace resident bytes that a look-ahead copy still reads.
            self.drain()
        self.has_prefill = has_prefill

    def drain(self):
        if self.inflight:
            assert self.load_stream is not None
            self.load_stream.synchronize()
            self.inflight = False

    def load_layer(self, binding):
        if binding.device.type == "npu":
            # Join graph callbacks before reading their resident bytes and slot map.
            if binding.manager.graph_streams and self.graph_residency_pending:
                torch.npu.synchronize(binding.device)
                self.graph_residency_pending = False
            compute = torch.npu.current_stream(binding.device)
            if self.compute_stream is not None and self.compute_stream != compute:
                compute.wait_stream(self.compute_stream)
            if self.inflight:
                compute.wait_stream(self.load_stream)
            self.compute_stream = compute

        index = self.bindings.index(binding)
        slot = index % len(self.buffers)
        self._load(binding, slot)
        following = index + 1
        if self.load_stream is not None and self.has_prefill and following < len(self.bindings):
            # Snapshot past computation before the caller submits this layer's
            # MoE. Load the next layer into the other buffer concurrently.
            if self.owners[1 - slot] is not self.bindings[following]:
                self.load_stream.wait_stream(self.compute_stream)
                self.inflight = True
                self._load(self.bindings[following], 1 - slot, stream=self.load_stream)
        return self.buffers[slot]

    def _load(self, binding, slot, *, stream=None):
        if self.owners[slot] is binding:
            return
        resident_ids = set(binding.slot_to_expert)
        host_loads = tuple(
            (expert_id, expert_id) for expert_id in range(binding.num_experts) if expert_id not in resident_ids
        )
        # Invalidate before submission: even a partial transfer destroys the old layer.
        self.owners[slot] = None
        TorchExpertTransfer.copy_experts(
            binding.adapter,
            binding.host_store,
            self.buffers[slot],
            host_loads,
            binding.device,
            resident_weights=binding.resident,
            resident_loads=tuple(enumerate(binding.slot_to_expert)),
            stream=stream,
        )
        self.owners[slot] = binding


class ExpertOffloadManager:
    """Own expert storage and transfers for serialized MRV2 eager/graph execution."""

    def __init__(self):
        self.bindings: dict[str, LayerOffloadBinding] = {}
        self.dspark_expert_pool: DSparkExpertPool | None = None
        self.full_pool = FullExpertPool()
        self.comm_methods = {}
        self.verify_graph_eligible = True
        self.graph_load_stream = None
        self.graph_streams = set()
        self.cache_stats: ExpertCacheStats | None = None

    @property
    def has_prefill(self):
        return self.full_pool.has_prefill

    @has_prefill.setter
    def has_prefill(self, value):
        self.full_pool.set_batch_phase(value)

    @staticmethod
    def _verify_graph_eligible(batch_state, *, num_speculative_tokens: int) -> bool:
        rows = batch_state.num_scheduled_tokens
        drafts = batch_state.num_draft_tokens_np
        verify_width = num_speculative_tokens + 1
        return (
            drafts is not None
            and len(rows) == len(drafts) > 0
            and not any(batch_state.is_prefilling_np)
            and all(count == num_speculative_tokens for count in drafts)
            and all(count == verify_width for count in rows)
        )

    def prepare_batch(self, batch_state) -> None:
        # Dummy batches have no request state and use the full expert pool.
        self.has_prefill = batch_state is None or batch_state.has_prefill
        if self.cache_stats is not None:
            # A replayed graph runs no Python, so its callback cannot see the batch
            # kind; only one with request state carries real routes.
            self.cache_stats.arm(batch_state is not None)
        pool = self.dspark_expert_pool
        if pool is not None:
            # Both real and dummy forwards pass this hook before input staging.
            # Capture preparation may explicitly enable the pool again.
            pool.active = False
        self.verify_graph_eligible = (
            pool is None
            or batch_state is None
            or self._verify_graph_eligible(batch_state, num_speculative_tokens=pool.num_speculative_tokens)
        )

    def can_dispatch_graph(self, uniform_token_count: int | None) -> bool:
        return self.dspark_expert_pool is None or uniform_token_count in (None, 1) or self.verify_graph_eligible

    def dispatch_graph(
        self,
        dispatch_fn,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        # Pool graphs capture pure verification routing. Recheck the current
        # batch before selecting one, including prefill promoted to decode.
        if not self.can_dispatch_graph(uniform_token_count):
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
                num_ubatches=num_ubatches,
            )
        return dispatch_fn(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len=max_query_len,
            num_ubatches=num_ubatches,
        )

    def prepare_inputs(self, input_batch) -> None:
        if self.dspark_expert_pool is not None:
            self.dspark_expert_pool.prepare(input_batch)

    def prepare_capture(self, input_batch) -> None:
        if self.dspark_expert_pool is not None:
            self.dspark_expert_pool.prepare_capture(input_batch)

    def shutdown(self) -> None:
        self.unsubscribe_graph_streams()
        self.dspark_expert_pool = None

    def capture_stream(self, _desc):
        # Use the actual NPU stream rather than torch_cuda_wrapper's CUDA cache.
        stream = torch.npu.current_stream(self.device)
        if stream not in self.graph_streams:
            torch.npu._subscribe_report(stream)
            self.graph_streams.add(stream)
        return stream

    def unsubscribe_graph_streams(self) -> None:
        torch.npu.synchronize()
        for stream in self.graph_streams:
            torch.npu._unsubscribe_report(stream)
        self.graph_streams.clear()

    def _supports_graph_descriptor(self, desc) -> bool:
        """Bound distinct routes by the padded size, including dummy/padding rows."""
        return (
            bool(self.bindings)
            and desc.uniform_token_count is not None
            and desc.uniform_token_count > 0
            and desc.num_tokens % desc.uniform_token_count == 0
            and all(0 < desc.num_tokens * binding.top_k <= binding.num_slots for binding in self.bindings.values())
        )

    def prepare_graph_capture(self, graph_manager, needs_capture) -> None:
        if self.dspark_expert_pool is not None:
            dispatch_fn = graph_manager.dispatch
            # Keep the policy local to this target graph manager. Repeated
            # initialization must not add another check to every dispatch.
            if not isinstance(dispatch_fn, partial) or dispatch_fn.func != self.dispatch_graph:
                graph_manager.dispatch = partial(self.dispatch_graph, dispatch_fn)
        # Capture and dispatch must use the same padded descriptor capacity.
        graph_manager._capture_descs = {
            mode: [desc for desc in descs if self._supports_graph_descriptor(desc)]
            for mode, descs in graph_manager._capture_descs.items()
        }
        graph_manager._candidates = {
            key: [desc for desc in descs if self._supports_graph_descriptor(desc)]
            for key, descs in graph_manager._candidates.items()
        }
        # Main also dispatches uniform decode through a request-indexed table.
        # Capacity excludes a suffix; keep the surviving indices unchanged.
        if hasattr(graph_manager, "_decode_descs"):
            graph_manager._decode_descs = {
                key: list(takewhile(self._supports_graph_descriptor, descs))
                for key, descs in graph_manager._decode_descs.items()
            }
        if needs_capture():
            self.device = graph_manager.device
            self.graph_load_stream = torch.npu.Stream(device=graph_manager.device)
            graph_manager._capture_stream = self.capture_stream
            graph_manager.capture = partial(self.capture, graph_manager.capture)
            graph_manager.run_fullgraph = partial(self.run_fullgraph, graph_manager.run_fullgraph)

    def run_fullgraph(self, replay_fn, *args, **kwargs):
        # A prompt tail can replay a decode graph even when has_prefill is True.
        self.full_pool.drain()
        self.full_pool.graph_residency_pending = True
        return replay_fn(*args, **kwargs)

    def capture(self, capture_fn, *args, **kwargs):
        self.has_prefill = False
        self.full_pool.graph_residency_pending = True
        if self.cache_stats is not None:
            # Warm-up and capture route dummy tokens through the same planner.
            self.cache_stats.arm(False)
        return capture_fn(*args, **kwargs)

    def initialize(self, model) -> None:
        self.bindings = {
            binding.layer_name: binding
            for layer in model.modules()
            if (binding := getattr(layer, "_expert_offload_binding", None)) is not None
        }
        if not self.bindings:
            raise ValueError("expert offload is enabled but found no layers with expert offload bindings")
        for binding in self.bindings.values():
            binding.manager = self
            binding.cache_stats = self.cache_stats if binding.reports_cache_stats else None
        self.full_pool.allocate(self.bindings.values())
        if not self.bindings:
            return
        # The full pool has just verified that every layer shares this layout.
        first_binding = next(iter(self.bindings.values()))
        excluded_layers = sum(not binding.reports_cache_stats for binding in self.bindings.values())
        substituting_layers = sum(binding.resident_substitution is not None for binding in self.bindings.values())
        threshold = first_binding.substitution_threshold
        # Layer counts and both optional features, so a server's log states what it is running.
        logger.info(
            "Expert offload on %d layers: slots=%d/%d top_k=%d, hash-routed %d, "
            "resident substitution %s, cache statistics %s",
            len(self.bindings),
            first_binding.num_slots,
            first_binding.num_experts,
            first_binding.top_k,
            excluded_layers,
            "off" if threshold is None else f"threshold={threshold:g} on {substituting_layers} layers",
            "off" if self.cache_stats is None else "armed",
        )
        if self.cache_stats is not None:
            self.cache_stats.record_layout(
                num_slots=first_binding.num_slots,
                num_experts=first_binding.num_experts,
                top_k=first_binding.top_k,
                num_layers=len(self.bindings),
                excluded_layers=excluded_layers,
                substitution_threshold=threshold,
                substituting_layers=substituting_layers,
            )

    def initialize_dspark_expert_pool(self, runner: NPUModelRunner) -> None:
        """Allocate one optional pool inside the offload loading-memory window."""
        self.dspark_expert_pool = None
        for binding in self.bindings.values():
            binding._uses_dspark_expert_pool = False
        offload_config = runner.ascend_config.expert_offload_config
        protected_positions = offload_config.protected_positions
        suffix_experts = offload_config.suffix_experts
        if protected_positions is None and suffix_experts is None:
            return

        # Substitution ranks a row's routes against its own (top_k+1)-th score, which the pool's
        # shared candidate set no longer bounds. Configuration refuses the pair, so reaching here
        # means the bindings were built without it; substitution attaches first, so this is the
        # earliest point that can see both.
        if any(binding.resident_substitution is not None for binding in self.bindings.values()):
            raise ValueError(
                "DSpark expert-pool routing cannot be combined with resident substitution: "
                "the two rank a row against different candidate sets"
            )

        # Import only for enabled pools; router compatibility imports MoE code.
        from vllm_ascend.distributed.expert_transfer.dspark_expert_pool import DSparkExpertPool, supports_router

        layers = [
            layer
            for layer in runner.model.modules()
            if getattr(layer, "_expert_offload_binding", None) is not None and supports_router(layer)
        ]
        if not layers:
            raise ValueError("dspark_expert_pool found no supported target routed expert layer")
        assert protected_positions is not None and suffix_experts is not None
        assert runner.speculative_config is not None and runner.speculative_config.num_speculative_tokens is not None
        assert offload_config.num_device_experts is not None
        self.dspark_expert_pool = DSparkExpertPool(
            runner.device,
            runner.max_num_tokens,
            protected_positions,
            suffix_experts,
            num_speculative_tokens=runner.speculative_config.num_speculative_tokens,
            num_device_experts=offload_config.num_device_experts,
        )
        for layer in layers:
            binding = layer._expert_offload_binding
            binding._uses_dspark_expert_pool = True
            layer.router._expert_pool_binding = binding

    def get_comm(self, binding, moe_config, num_physical_experts):
        # Lazy import avoids an initialization cycle with quantization and routed experts.
        from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl

        comm_key = (binding.layer_name, num_physical_experts)
        if comm_key not in self.comm_methods:
            execution_moe_config = replace(
                moe_config, num_experts=num_physical_experts, num_local_experts=num_physical_experts
            )
            self.comm_methods[comm_key] = AllGatherCommImpl(execution_moe_config)
        return self.comm_methods[comm_key]


def initialize_expert_offload(runner: NPUModelRunner) -> None:
    """Attach the manager and account for the shared pool after native loading."""
    expert_offload_manager = ExpertOffloadManager()
    if runner.ascend_config.expert_offload_config.cache_stats_enabled:
        # The bindings adopt the collector in initialize, so it exists first.
        expert_offload_manager.cache_stats = ExpertCacheStats()
    memory_allocated_before = torch.npu.memory_allocated(runner.device)
    expert_offload_manager.initialize(runner.model)
    expert_offload_manager.initialize_dspark_expert_pool(runner)
    runner.model._expert_offload_manager = expert_offload_manager
    # The shared pool is allocated after the parent's loading profiler.
    runner.model_memory_usage += torch.npu.memory_allocated(runner.device) - memory_allocated_before
