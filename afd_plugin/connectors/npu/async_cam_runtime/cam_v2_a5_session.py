# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Connect the A5 CAM V2 transport to the existing eager Flash executor."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import IntEnum
from time import monotonic, monotonic_ns
from typing import TYPE_CHECKING

import torch

from afd_plugin.connectors.metadata import (
    AFDA2FTransferPayload,
    AFDTransferContext,
    AFDTransferMetadata,
)
from afd_plugin.connectors.npu.async_cam_runtime.io_log import cam_logger
from afd_plugin.connectors.npu.async_cam_runtime.registered_buffer_session import (
    RegisteredBufferSession,
    RegisteredBufferSlice,
)
from afd_plugin.connectors.npu.async_cam_runtime.transaction_layout import LayerRows

if TYPE_CHECKING:
    from afd_plugin.connectors.npu.async_cam import AFDAsyncTopology
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
        AsyncCAMGraphStartup,
    )


CAM_V2_HIDDEN_SIZE = 4096
MXFP8_BLOCK_SIZE = 32
CAM_V2_TOPK = 6
CAM_V2_ACTIVE_EXPERTS = 256
CAM_V2_SOURCE_ROWS = 32768
EXPERT_ALIGNMENT = 32
CAM_V2_TIMEOUT_SECONDS = 120
DA_WINDOWS = 2
DA_MAX_WINDOWS = 3
FFN_ACTIVE_OFFSET = 9 * 1024 * 1024
DA_DUAL_EPOCHS_OFFSET = FFN_ACTIVE_OFFSET + 16384


class CamV2SourceMode(IntEnum):
    PREFILL = 2
    DECODE = 3


@dataclass(slots=True)
class CamV2Source:
    context: AFDTransferContext
    x: torch.Tensor
    indices: torch.Tensor
    weights: torch.Tensor
    scratch: tuple[torch.Tensor, torch.Tensor]
    generation: int
    logical_rows: int
    output_rows: int
    window: int = 0
    # Keep both operands alive across asynchronous sends and window retirement.
    wire: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass(slots=True)
class CamV2Slice(RegisteredBufferSlice):
    rank_prefix: torch.Tensor
    weights: torch.Tensor
    metadata: torch.Tensor
    device_layer_index: torch.Tensor | None = None
    device_group_list: torch.Tensor | None = None
    da_members: str = ""
    dispatch_scale: torch.Tensor | None = None


def cam_v2_expert_groups(
    expert_prefix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert unpadded expert ends to padded physical count-type groups on device."""
    ends = (
        (expert_prefix.to(dtype=torch.int64) + EXPERT_ALIGNMENT - 1) // EXPERT_ALIGNMENT
    ) * EXPERT_ALIGNMENT
    return torch.diff(ends, prepend=ends.new_zeros(1)), ends[-1]


class CamV2A5Session(RegisteredBufferSession):
    """The Flash eager solver uses one full source batch and one F slice."""

    requires_drain = True
    # Native allocates fixed-size source windows. PA and DA can have different
    # vLLM scheduling limits while their registered allocation agrees.
    shares_scheduler_batch_limit = False
    signature_prefix = "native_a5_single_batch:"

    def allocation_signature(self, hccl_mib: str) -> tuple[int | str, ...]:
        return (CAM_V2_SOURCE_ROWS, self.qalloc, hccl_mib)

    def __init__(
        self,
        startup: AsyncCAMGraphStartup,
        topology: AFDAsyncTopology,
        hidden: int,
        topk: int,
        capacity: int,
        tp: int,
        backend_rows: int,
    ) -> None:
        super().__init__(startup, topology, hidden, topk, capacity, tp, backend_rows)
        if (hidden, topk, topology.expert_per_rank * topology.ffn_size) != (
            CAM_V2_HIDDEN_SIZE,
            CAM_V2_TOPK,
            CAM_V2_ACTIVE_EXPERTS,
        ):
            raise ValueError(
                "The CAM V2 Flash package requires H4096, K6 and 256 routed experts"
            )
        if (topology.attn_size, topology.ffn_size) not in {(2, 2), (4, 4)}:
            raise ValueError("The CAM V2 Flash package requires 2A2F or 4A4F")
        self._cam_v2_pending: CamV2Source | None = None
        self.dispatch_fp8 = False
        self.da_dual_enabled = os.environ.get("AFD_CAM_V2_A5_DA_DUAL_WINDOW") == "1"
        self.da_dual_trace = os.environ.get("AFD_CAM_V2_A5_DA_DUAL_TRACE") == "1"
        self._da_pending: dict[int, CamV2Source] = {}
        self.da_window_count = DA_WINDOWS
        self._da_arenas: tuple[dict[str, torch.Tensor], ...] = ()
        if self.da_dual_enabled:
            self.signature_prefix += "da-dual:"
        self.arena: dict[str, torch.Tensor] = {}
        self.receiver_finished = False
        self.device_layered = os.environ.get("AFD_CAM_V2_A5_DEVICE_LAYERED") == "1"
        self.qalloc = (
            min(
                backend_rows,
                topology.attn_size * CAM_V2_SOURCE_ROWS * CAM_V2_TOPK
                + topology.expert_per_rank * (EXPERT_ALIGNMENT - 1),
            )
            // EXPERT_ALIGNMENT
            * EXPERT_ALIGNMENT
        )
        if self.qalloc <= 0:
            raise ValueError(
                "The CAM V2 Flash package requires positive F row capacity"
            )

    def initialize(self, device: str, group_name: str) -> None:
        from afd_plugin import _C_ascend

        if self.startup.mode != "eager":
            raise ValueError("CAM V2 Flash uses the eager execution path")
        self.device = torch.device(device)
        self.ops = torch.ops.afd_ascend
        self.comm_ops = torch.ops.afd_async_op_lib
        self.stream = torch.npu.current_stream(device)
        self.store = self.startup._store
        if self.store is None:
            raise RuntimeError("CAM V2 requires the connector startup Store")
        self.layers = self.startup.layer_ids
        if not self.layers:
            raise RuntimeError("CAM V2 requires negotiated model layer IDs")
        self.layer_slot = {layer: slot for slot, layer in enumerate(self.layers)}
        topology = self.topology
        self.owner = _C_ascend.CamV2Owner.create(
            self.store,
            f"flash-{self.startup.session_epoch}",
            topology.world_rank,
            topology.world_size,
            False,
            CAM_V2_TIMEOUT_SECONDS,
            False,
            DA_WINDOWS if self.da_dual_enabled else 1,
        )
        self.owner.wait_peer_ready(self.store)
        audit = self.owner.audit()
        if audit["network_layer"] != 1 or audit["capacity"] != CAM_V2_SOURCE_ROWS:
            raise RuntimeError(f"Unexpected CAM V2 Flash owner: {audit}")
        self.arena = self.owner.tensors()
        if self.da_dual_enabled:
            self._bind_da_arenas(self.owner, self.arena, audit)
        self.sf = torch.empty((1, 1), dtype=torch.int16, device=self.device)
        cam_logger.info(
            "CAM V2 Flash transport registered rank=%d physical_device=%d "
            "network_layer=%d qalloc=%d",
            topology.world_rank,
            audit["physical_device"],
            audit["network_layer"],
            self.qalloc,
        )

    @property
    def has_pending_attention(self) -> bool:
        return self._cam_v2_pending is not None or bool(self._da_pending)

    @property
    def source_uses_da_windows(self) -> bool:
        return (
            self.da_dual_enabled and self.topology.world_rank < self.topology.attn_size
        )

    def _bind_da_arenas(
        self, owner, first: dict[str, torch.Tensor], audit: dict
    ) -> None:
        if audit["window_count"] != self.da_window_count:
            raise RuntimeError("CAM V2 DA window count does not match the owner")
        stride = audit["window_stride_bytes"]
        windows = [first]
        for slot in range(1, self.da_window_count):
            arena = owner.tensors(slot=slot)
            if first["workspace"].data_ptr() != arena["workspace"].data_ptr() or any(
                arena[field].data_ptr() - first[field].data_ptr() != slot * stride
                for field in ("control", "return_control", "buffer")
            ):
                raise RuntimeError(
                    f"CAM V2 DA window {slot} does not match the owner stride"
                )
            windows.append(arena)
        self._da_arenas = tuple(windows)

    def _da_mask(self, physical_mask: int) -> int:
        if self.da_dual_enabled:
            return sum(
                physical_mask << (slot * self.topology.attn_size)
                for slot in range(self.da_window_count)
            )
        return physical_mask

    def _trace_dual_members(self, arena: dict[str, torch.Tensor], mask: int) -> str:
        if not self.da_dual_enabled or not self.da_dual_trace:
            return ""
        workspace = arena["workspace"]
        end = DA_DUAL_EPOCHS_OFFSET + self.topology.world_size * 8
        epochs = workspace[DA_DUAL_EPOCHS_OFFSET:end].view(torch.int64).tolist()
        return ",".join(
            f"{member}:{epoch}"
            for member, epoch in enumerate(epochs)
            if mask & (1 << member)
        )

    def _source_for_combine(
        self, stage: int, context: AFDTransferContext | None
    ) -> CamV2Source:
        source = (
            self._da_pending.get(stage)
            if self.source_uses_da_windows
            else self._cam_v2_pending
        )
        if (
            source is None
            or source.context.metadata.stage_idx != stage
            or (context is not None and source.context is not context)
        ):
            raise RuntimeError("CAM V2 return has no matching source batch")
        return source

    def _check_owner(self) -> None:
        owner = self.owner
        assert owner is not None
        status = owner.last_error()
        if status:
            raise RuntimeError(f"CAM V2 operation failed with device status {status}")

    def dispatch_operands(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.dispatch_fp8:
            return x, self.sf
        # Eager worker only. Transport expects 64 pairs of E8M0 bytes per
        # H4096 row. View the bytes as packed SF without numerical conversion.
        import torch_npu

        data, scales = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
        expected = (x.size(0), self.hidden // MXFP8_BLOCK_SIZE)
        if scales.element_size() != 1 or scales.numel() != expected[0] * expected[1]:
            raise RuntimeError("CAM V2 expected one E8M0 byte per MXFP8 block")
        sf = scales.contiguous().view(torch.uint8).view(expected).view(torch.int16)
        return data, sf

    def dispatch(
        self,
        context: AFDTransferContext,
        x: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
        valid_rows: int,
    ) -> None:
        stage = context.metadata.stage_idx
        window = stage if self.source_uses_da_windows else 0
        if self.source_uses_da_windows:
            if not 0 <= stage < self.da_window_count or stage in self._da_pending:
                raise RuntimeError(f"CAM V2 DA window {stage} is unavailable")
        elif self._cam_v2_pending is not None:
            raise RuntimeError("CAM V2 source still owns an outstanding return")
        rows = x.size(0)
        if x.shape != (rows, self.hidden) or x.dtype != torch.bfloat16:
            raise ValueError("CAM V2 Flash expects a BF16 activation matrix")
        if not 0 <= valid_rows <= rows <= self.capacity:
            raise ValueError("CAM V2 Flash batch exceeds its admitted source window")
        if indices.shape != (rows, self.topk) or weights.shape != indices.shape:
            raise ValueError("CAM V2 Flash routes must match the source rows")
        current = torch.npu.current_stream(self.device)
        if current != self.stream:
            self.stream.wait_stream(current)
        with torch.npu.stream(self.stream):
            if valid_rows:
                x_input = x[:valid_rows].contiguous()
                active_indices = indices[:valid_rows]
                topk = torch.where(
                    active_indices >= 0,
                    active_indices + CAM_V2_ACTIVE_EXPERTS,
                    active_indices,
                )
                topk_weights = weights[:valid_rows].contiguous()
            else:
                x_input = x.new_zeros((1, self.hidden))
                topk = indices.new_full((1, self.topk), -1)
                topk_weights = weights.new_zeros((1, self.topk))
            t = self.topology
            arena = (
                self._da_arenas[window] if self.source_uses_da_windows else self.arena
            )
            generation = self.sequence + 1
            wire = self.dispatch_operands(x_input)
            scratch = self.comm_ops.afd_async_dispatch_send_arch35_v2(
                *wire,
                topk,
                topk_weights,
                arena["buffer"],
                arena["workspace"],
                arena["device_context"],
                arena["control"],
                None,
                t.world_size,
                t.world_rank,
                valid_rows,
                generation,
                self.layer_slot[context.metadata.layer_idx],
            )
            pending = CamV2Source(
                context,
                x_input,
                topk,
                topk_weights,
                scratch,
                generation,
                valid_rows,
                rows,
                window,
                wire=wire if self.dispatch_fp8 else None,
            )
            if self.source_uses_da_windows:
                self._da_pending[stage] = pending
                if self.da_dual_trace:
                    cam_logger.info(
                        "CAM V2 DA posted rank=%d window=%d epoch=%d "
                        "layer=%d rows=%d at_ns=%d",
                        t.world_rank,
                        window,
                        generation,
                        context.metadata.layer_idx,
                        valid_rows,
                        monotonic_ns(),
                    )
            else:
                self._cam_v2_pending = pending
            self.sequence = generation

    def combine(self, stage: int, context: AFDTransferContext | None) -> torch.Tensor:
        pending = self._source_for_combine(stage, context)
        t = self.topology
        arena = (
            self._da_arenas[pending.window]
            if self.source_uses_da_windows
            else self.arena
        )
        with torch.npu.stream(self.stream):
            values, _ = self.comm_ops.afd_async_combine_recv_arch35_v2(
                pending.indices,
                arena["buffer"],
                arena["device_context"],
                arena["return_control"],
                None,
                t.world_size,
                t.world_rank,
                pending.logical_rows,
                (1 << t.ffn_size) - 1,
                pending.generation,
            )
            if pending.logical_rows == pending.output_rows:
                output = values[: pending.output_rows]
            else:
                output = values.new_zeros((pending.output_rows, self.hidden))
                output[: pending.logical_rows].copy_(values[: pending.logical_rows])
            self.stream.synchronize()
            self._check_owner()
            if self.source_uses_da_windows:
                del self._da_pending[stage]
                if self.da_dual_trace:
                    cam_logger.info(
                        "CAM V2 DA retired rank=%d window=%d epoch=%d "
                        "layer=%d rows=%d at_ns=%d",
                        t.world_rank,
                        pending.window,
                        pending.generation,
                        pending.context.metadata.layer_idx,
                        pending.logical_rows,
                        monotonic_ns(),
                    )
            else:
                self._cam_v2_pending = None
        current = torch.npu.current_stream(self.device)
        if current != self.stream:
            current.wait_stream(self.stream)
        return output

    def receive(self, *, wait: bool) -> AFDA2FTransferPayload | None:
        if self.current_slice is not None:
            raise RuntimeError("CAM V2 FFN slice already owns this execution")
        t, arena = self.topology, self.arena
        deadline = monotonic() + CAM_V2_TIMEOUT_SECONDS
        with torch.npu.stream(self.stream):
            while True:
                self.startup.check_failure()
                observation = self.ops.afd_ffn_poll_v2(arena["control"], t.world_size)
                pick, index = self.ops.afd_ffn_scheduler_layered_v2(
                    arena["control"],
                    arena["workspace"],
                    observation,
                    t.world_size,
                    t.world_rank,
                    self._da_mask((1 << t.attn_size) - 1),
                    self.qalloc,
                    len(self.layers),
                )
                generation, selected, _, status = pick.tolist()
                if status == 1:
                    break
                if status != 0:
                    raise RuntimeError(f"CAM V2 scheduler returned {status}")
                if not wait:
                    return None
                if monotonic() >= deadline:
                    raise TimeoutError("CAM V2 timed out waiting for FFN work")
            rank_prefix = torch.empty(
                (t.world_size,), dtype=torch.int32, device=self.device
            )
            expert_prefix = torch.empty(
                (t.expert_per_rank,), dtype=torch.int32, device=self.device
            )
            recv_x, _, weights, metadata = (
                self.comm_ops.afd_async_dispatch_recv_arch35_v2(
                    arena["buffer"],
                    arena["workspace"],
                    rank_prefix,
                    expert_prefix,
                    arena["device_context"],
                    arena["control"],
                    None,
                    t.world_size,
                    t.world_rank,
                    self.qalloc,
                    False,
                    CamV2SourceMode.DECODE,
                )
            )
            if self.device_layered:
                group_list, physical_rows = cam_v2_expert_groups(expert_prefix)
                # Eager tensors retain the selected extent. No selected layer or
                # per-expert count crosses to the host to choose the FFN weights.
                rows = int(physical_rows.item())
                self._check_owner()
                if not 0 <= rows <= self.qalloc:
                    raise RuntimeError("CAM V2 returned an invalid physical extent")
                members = self._trace_dual_members(arena, selected)
                state = CamV2Slice(
                    generation,
                    0,
                    (),
                    rank_prefix,
                    weights,
                    metadata,
                    index,
                    group_list,
                    members,
                )
                self.current_slice = AFDTransferContext(
                    AFDTransferMetadata(-1, 0, [rows]),
                    state,
                )
                return AFDA2FTransferPayload(recv_x[:rows], self.current_slice)
            layer = self.layers[
                index.item()
            ]  # The existing stock Flash executor uses a host layer key.
            ends = [
                (int(end) + EXPERT_ALIGNMENT - 1) // EXPERT_ALIGNMENT * EXPERT_ALIGNMENT
                for end in expert_prefix.tolist()
            ]
            self._check_owner()
        counts = tuple(
            right - left for left, right in zip((0, *ends[:-1]), ends, strict=True)
        )
        rows = ends[-1]
        if any(count < 0 for count in counts) or not 0 <= rows <= self.qalloc:
            raise RuntimeError("CAM V2 returned invalid expert counts")
        groups = (LayerRows(layer, 0, counts),) if rows else ()
        state = CamV2Slice(generation, 0, groups, rank_prefix, weights, metadata)
        self.current_slice = AFDTransferContext(
            AFDTransferMetadata(layer, 0, [rows]), state
        )
        return AFDA2FTransferPayload(recv_x[:rows], self.current_slice)

    def result_buffer(self, context: AFDTransferContext) -> torch.Tensor:
        if context is not self.current_slice:
            raise RuntimeError("CAM V2 FFN result must belong to the selected slice")
        return torch.empty(
            (context.metadata.total_tokens, self.hidden),
            dtype=torch.bfloat16,
            device=self.device,
        )

    def send_ffn(self, result: torch.Tensor, context: AFDTransferContext) -> None:
        state = context.states
        if context is not self.current_slice or not isinstance(state, CamV2Slice):
            raise RuntimeError("CAM V2 CS has no matching frozen slice")
        rows = context.metadata.total_tokens
        if result.shape != (rows, self.hidden) or result.dtype != torch.bfloat16:
            raise ValueError("Expected BF16 rows for the CAM V2 return")
        current = torch.npu.current_stream(self.device)
        if current != self.stream:
            self.stream.wait_stream(current)
        with torch.npu.stream(self.stream):
            weighted = result.new_empty((self.qalloc, self.hidden))
            weighted[:rows] = (result.float() * state.weights[:rows, None]).bfloat16()
            t, arena = self.topology, self.arena
            self.comm_ops.afd_async_combine_send_arch35_v2(
                weighted,
                state.weights,
                state.metadata,
                state.rank_prefix,
                arena["buffer"],
                arena["workspace"],
                arena["device_context"],
                arena["return_control"],
                t.world_size,
                t.world_rank,
                CamV2SourceMode.DECODE,
            )
            self.stream.synchronize()
            self._check_owner()
        if state.da_members and self.da_dual_trace:
            assert state.device_layer_index is not None
            cam_logger.info(
                "CAM V2 DA ffn_done rank=%d layer_slot=%d selected=%s rows=%d at_ns=%d",
                self.topology.world_rank,
                state.device_layer_index.item(),
                state.da_members,
                rows,
                monotonic_ns(),
            )
        self.current_slice = None

    def keep_serving(self, shutdown_requested: bool) -> bool:
        if not shutdown_requested or self.current_slice is not None:
            return True
        self.startup.check_failure()
        store = self.store
        assert store is not None
        return not store.check(
            self.startup._keys("native_a5_source_quiet", range(self.topology.attn_size))
        )

    def finish_receiver(self) -> None:
        if self.receiver_finished:
            return
        if self.current_slice is not None:
            raise RuntimeError("Outstanding CAM V2 FFN slice during shutdown")
        self.startup._wait(
            self.startup._keys("native_a5_source_quiet", range(self.topology.attn_size))
        )
        self.stream.synchronize()
        self._check_owner()
        self.startup._publish("native_a5_receiver_stopped")
        self.receiver_finished = True
        cam_logger.info(
            "CAM V2 Flash receiver drained rank=%d", self.topology.world_rank
        )

    def prepare_close(self, initialized: bool) -> None:
        if self.owner is None:
            return
        if self.has_pending_attention or self.current_slice is not None:
            raise RuntimeError("Outstanding CAM V2 transaction during shutdown")
        rank = self.topology.world_rank
        if initialized and rank < self.topology.attn_size:
            # Complete the final CR before allowing any receiver to stop.
            self.stream.synchronize()
            self._check_owner()
            self.startup._publish("native_a5_source_quiet")
            cam_logger.info("CAM V2 Flash source drained rank=%d", rank)
            self.startup._wait(
                self.startup._keys(
                    "native_a5_receiver_stopped",
                    range(self.topology.attn_size, self.topology.world_size),
                )
            )
        elif initialized and not self.receiver_finished:
            raise RuntimeError("CAM V2 receiver must exit before owner shutdown")
        for arena in self._da_arenas:
            arena.clear()
        self._da_arenas = ()
        self.arena.clear()
        self.owner.close(self.store)
        self.owner = None
        cam_logger.info("CAM V2 Flash owner released rank=%d", rank)
