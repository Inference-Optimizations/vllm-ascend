# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch

ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_DEVICE = 3


class TorchExpertTransfer:
    """Batch native expert copies on the caller's stream, fencing before publication."""

    @staticmethod
    def copy_experts(
        adapter,
        host_store,
        destination_weights,
        expert_loads,
        device,
        *,
        resident_weights=None,
        resident_loads=(),
        stream=None,
    ) -> None:
        if not expert_loads and not resident_loads:
            return
        if resident_loads and resident_weights is None:
            raise ValueError("resident weights are required for device-to-device expert copies")
        is_npu = torch.device(device).type == "npu"
        if is_npu:
            # Keep ACL optional for disabled offload and CPU-only tests.
            import acl  # type: ignore[import-not-found]

            copy_parameters = TorchExpertTransfer._copy_parameters(
                host_store, destination_weights, expert_loads, resident_weights, resident_loads
            )
            synchronize = stream is None
            stream = stream if stream is not None else torch.npu.current_stream(device)
            try:
                for dst_ptr, src_ptr, expert_bytes, direction in copy_parameters:
                    error = acl.rt.memcpy_async(
                        dst_ptr, expert_bytes, src_ptr, expert_bytes, direction, stream.npu_stream
                    )
                    if error:
                        kind = "host" if direction == ACL_MEMCPY_HOST_TO_DEVICE else "device"
                        raise RuntimeError(f"asynchronous expert {kind} copy failed: ACL error {error}")
            except BaseException:
                # A failed partial batch must be drained before the pool can be reused.
                stream.synchronize()
                raise
            if synchronize:
                stream.synchronize()
            return

        # CPU contract tests use the exact scheme without NPU native storage.
        for expert_id, slot in expert_loads:
            expert_weights = adapter.load_experts(host_store, (expert_id,), device)
            for name, tensor in expert_weights.items():
                destination_weights[name][slot].copy_(tensor[0])
        if resident_loads:
            for source_slot, destination_slot in resident_loads:
                for name, tensor in resident_weights.items():
                    destination_weights[name][destination_slot].copy_(tensor[source_slot])

    @staticmethod
    def _validate_pool(name, pool, expert_bytes, indices, role) -> None:
        """Refuse a pool that ``index * expert_bytes`` cannot address.

        ``role`` names the pool in the error: the destination of this batch's
        copies, or the resident pool a device-to-device copy reads from.
        """
        slots = pool.shape[0]
        pool_bytes = pool.untyped_storage().nbytes()
        # Both ends are addressed from the storage base rather than from the tensor,
        # so a pool that begins further into its storage has every copy land early.
        if pool.storage_offset() != 0:
            raise ValueError(
                f"expert offload {role} pool for {name} starts at storage offset {pool.storage_offset()}; "
                f"copies address it from the storage base"
            )
        if slots * expert_bytes != pool_bytes:
            raise ValueError(
                f"expert offload {role} pool geometry mismatch for {name}: "
                f"{slots} slots x {expert_bytes} B = {slots * expert_bytes} B, but the pool holds {pool_bytes} B "
                f"(shape={tuple(pool.shape)} dtype={pool.dtype} stride={tuple(pool.stride())}); "
                f"index * expert_bytes does not address this allocation"
            )
        for index in indices:
            if not 0 <= index < slots:
                raise ValueError(f"expert offload {role} slot {index} out of range for {name} with {slots} slots")

    @staticmethod
    def _copy_parameters(host_store, destination_weights, expert_loads, resident_weights, resident_loads):
        parameters: list[tuple[int, int, int, int]] = []
        for name, prepared in host_store.prepared.items():
            destination = destination_weights[name].untyped_storage().data_ptr()
            expert_bytes = prepared.expert_bytes
            # Both ends are computed as base + index * expert_bytes, so the slot
            # count and the stride have to address the allocation exactly.
            TorchExpertTransfer._validate_pool(
                name,
                destination_weights[name],
                expert_bytes,
                [slot for _, slot in expert_loads] + [dst for _, dst in resident_loads],
                "destination",
            )
            if resident_loads:
                # The same expert_bytes indexes the resident pool, so it has to
                # share the destination's stride, not merely its shape.
                TorchExpertTransfer._validate_pool(
                    name, resident_weights[name], expert_bytes, [src for src, _ in resident_loads], "resident"
                )
            for expert_id, _ in expert_loads:
                # divmod maps an out-of-range id onto a real row of the wrong chunk,
                # which the byte-range check below cannot tell from a correct one.
                if not 0 <= expert_id < prepared.num_experts:
                    raise ValueError(
                        f"expert offload host source expert {expert_id} out of range for {name} "
                        f"with {prepared.num_experts} experts"
                    )
                chunk, row = prepared.source_chunk(expert_id)
                if (row + 1) * expert_bytes > chunk.untyped_storage().nbytes():
                    raise ValueError(
                        f"expert offload host source out of range for {name} expert {expert_id}: "
                        f"row {row} ends at {(row + 1) * expert_bytes} B, past a chunk of "
                        f"{chunk.untyped_storage().nbytes()} B"
                    )
            copies = []
            for expert_id, slot in expert_loads:
                chunk, row = prepared.source_chunk(expert_id)
                copies.append((slot, chunk.data_ptr() + row * expert_bytes, ACL_MEMCPY_HOST_TO_DEVICE, chunk))
            if resident_loads:
                resident = resident_weights[name]
                source = resident.untyped_storage().data_ptr()
                copies.extend(
                    (dst, source + src * expert_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, resident)
                    for src, dst in resident_loads
                )
            previous_source = None
            for slot, source, direction, allocation in copies:
                destination_ptr = destination + slot * expert_bytes
                # Merge only adjacent slots within one source allocation and tensor.
                if (
                    allocation is previous_source
                    and parameters[-1][0] + parameters[-1][2] == destination_ptr
                    and parameters[-1][1] + parameters[-1][2] == source
                    and parameters[-1][3] == direction
                ):
                    dst, src, size, _ = parameters[-1]
                    parameters[-1] = (dst, src, size + expert_bytes, direction)
                else:
                    parameters.append((destination_ptr, source, expert_bytes, direction))
                previous_source = allocation
        return parameters
