# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Connect the A5 CAM V2 transport to the existing eager Flash executor."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Sequence

import torch

from afd_plugin.connectors.metadata import AFDTransferContext
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
    GRAPH_STARTUP_TIMEOUT_SECONDS,
    POLL_SECONDS,
)
from afd_plugin.connectors.npu.async_cam_runtime.io_log import cam_logger
from afd_plugin.connectors.npu.async_cam_runtime.registered_buffer_session import (
    RegisteredBufferSession,
    RegisteredBufferSlice,
)
from afd_plugin.distributed.cam_v2_pd import cam_v2_layout_id, cam_v2_source_slots

if TYPE_CHECKING:
    from collections.abc import Iterator

    from torch.distributed import Store

    from afd_plugin.connectors.npu.async_cam import AFDAsyncTopology
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
        AsyncCAMGraphStartup,
    )


# Transport specializations in afd_native_capacity.h, independent of the model
# adapter. A kernel shape alone does not imply end-to-end model support.
CAM_V2_TRANSPORT_SHAPES = frozenset({(4096, 256, 6), (5120, 384, 6)})
CAM_V2_SIMT_THREADS = 512
MXFP8_BLOCK_SIZE = 32
CAM_V2_SOURCE_ROWS = 32768
EXPERT_ALIGNMENT = 32
CAM_V2_TIMEOUT_SECONDS = 120
_VALID_TOKENS_CPU_RING_SLOTS = 8
# Module knob so tests bound the shutdown wait without patching time.
SOURCE_QUIET_TIMEOUT_SECONDS = GRAPH_STARTUP_TIMEOUT_SECONDS


def _npu_events_supported(device: torch.device) -> bool:
    """CPU tests use a fake torch.npu without .Event; copies are synchronous.

    Device type is deliberately not checked: CPU unit tests monkeypatch
    ``torch.npu.Event`` while passing CPU tensors, and NPU runtime always
    exposes the real event type.
    """
    return callable(getattr(getattr(torch, "npu", None), "Event", None))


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
    consumer_stream: torch.npu.Stream | None = None

    def restore_output(self, values: torch.Tensor) -> torch.Tensor:
        """Keep the native CR tensor on full batches and clear padding otherwise."""
        if self.logical_rows == self.output_rows:
            if values.size(0) == self.output_rows:
                return values
            # An empty source still submits a one-row transport placeholder.
            return values[: self.output_rows]
        output = values.new_zeros((self.output_rows, values.size(1)))
        output[: self.logical_rows].copy_(values[: self.logical_rows])
        return output


@dataclass(slots=True)
class CamV2Slice(RegisteredBufferSlice):
    rank_prefix: torch.Tensor
    weights: torch.Tensor
    metadata: torch.Tensor
    device_layer_index: torch.Tensor | None = None
    device_group_list: torch.Tensor | None = None
    dispatch_scale: torch.Tensor | None = None


class CamV2A5Session(RegisteredBufferSession):
    """Shared Attention submission, DA windows and receiver shutdown."""

    requires_drain = True
    # Native allocates fixed-size source windows. PA and DA can have different
    # vLLM scheduling limits while their registered allocation agrees.
    shares_scheduler_batch_limit = False
    # Bound by CamV2A5PDSession.initialize() before the first submission.
    stream: torch.npu.Stream
    comm_ops: Any
    layer_slot: dict[int, int]
    store: Store | None

    def __init__(
        self,
        startup: AsyncCAMGraphStartup,
        topology: AFDAsyncTopology,
        hidden: int,
        topk: int,
        capacity: int,
        tp: int,
        backend_rows: int,
        *,
        role_sources: int | None = None,
        use_graph_cam_ops: bool = False,
    ) -> None:
        super().__init__(startup, topology, hidden, topk, capacity, tp, backend_rows)
        self._graph_cam_ops = bool(use_graph_cam_ops)
        self._graph_issue_domain: torch.Tensor | None = None
        self._graph_txn_cells: list[torch.Tensor] = []
        self._graph_valid_tokens: list[torch.Tensor] = []
        self._graph_valid_tokens_packed: torch.Tensor | None = None
        self._graph_valid_tokens_cpu: torch.Tensor | None = None
        # One event per CPU ring slot, recorded on the stream that issued the
        # slot's last H2D copy. They only protect the CPU source staging
        # buffer from being overwritten mid-copy; they say nothing about
        # graph replay completion.
        self._graph_valid_tokens_cpu_events: list[torch.npu.Event] = []
        self._graph_valid_tokens_cpu_recorded: list[bool] = []
        self._graph_valid_tokens_ring_idx = 0
        self.ops: Any = None
        self.routed_experts = topology.expert_per_rank * topology.ffn_size
        if not 0 < self.routed_experts < CAM_V2_SIMT_THREADS:
            raise ValueError("CAM V2 requires fewer than 512 routed experts")
        geometry = (hidden, self.routed_experts, topk)
        if geometry not in CAM_V2_TRANSPORT_SHAPES:
            raise ValueError(
                f"Unsupported CAM V2 (hidden, routed experts, top-k) {geometry}, "
                f"compiled shapes are {sorted(CAM_V2_TRANSPORT_SHAPES)}"
            )
        # The native device tables have source slots before the FFN ranks.
        # Unoccupied slots never allocate windows or participate in startup.
        self.source_slots = cam_v2_source_slots(
            topology.attn_size if role_sources is None else role_sources,
            topology.ffn_size,
        )
        self.transport_ranks = cam_v2_layout_id(self.source_slots, topology.ffn_size)
        self.transport_rank = topology.world_rank
        self._force_eplb_ids: torch.Tensor | None = None
        if topology.world_rank >= topology.attn_size:
            self.transport_rank += self.source_slots - topology.attn_size
        self._pa_pending: dict[int, CamV2Source] = {}
        self._attention_step_active = False
        self._attention_failed = False
        self.dispatch_fp8 = True
        self._da_pending: dict[int, CamV2Source] = {}
        self.da_window_count = 1
        self._da_arenas: tuple[dict[str, torch.Tensor], ...] = ()
        self.arena: dict[str, torch.Tensor] = {}
        self.receiver_finished = False

    @property
    def has_pending_attention(self) -> bool:
        return bool(self._pa_pending or self._da_pending)

    def _use_graph_cam_ops(self) -> bool:
        return self._graph_cam_ops

    def ensure_graph_txn_state(
        self,
        device: torch.device,
        num_windows: int = 1,
        num_stages: int | None = None,
    ) -> None:
        if (
            self._graph_issue_domain is not None
            and len(self._graph_txn_cells) >= num_windows
            and len(self._graph_valid_tokens) >= max(num_windows, num_stages or 0)
        ):
            return
        if self._graph_issue_domain is None:
            self._graph_issue_domain = torch.zeros(128, dtype=torch.uint8, device=device)
            self._graph_issue_domain.view(torch.int64)[0] = 1
        while len(self._graph_txn_cells) < num_windows:
            self._graph_txn_cells.append(torch.zeros(128, dtype=torch.uint8, device=device))
        while len(self._graph_valid_tokens) < max(num_windows, num_stages or 0):
            self._graph_valid_tokens.append(
                torch.zeros(1, dtype=torch.int32, device=device)
            )
        needed = max(num_windows, num_stages or 0)
        if (
            self._graph_valid_tokens_packed is None
            or self._graph_valid_tokens_packed.numel() < needed
        ):
            old_packed = self._graph_valid_tokens_packed
            packed = torch.zeros(needed, dtype=torch.int32, device=device)
            if old_packed is not None:
                packed[: old_packed.numel()].copy_(old_packed)
            self._graph_valid_tokens_packed = packed
            self._graph_valid_tokens = [packed[i : i + 1] for i in range(needed)]
        if (
            self._graph_valid_tokens_cpu is None
            or self._graph_valid_tokens_cpu.ndim != 2
            or self._graph_valid_tokens_cpu.shape[1] < needed
        ):
            # Retire every outstanding H2D before dropping the old CPU ring.
            for event, recorded in zip(
                self._graph_valid_tokens_cpu_events,
                self._graph_valid_tokens_cpu_recorded,
                strict=True,
            ):
                if recorded:
                    event.synchronize()
            self._graph_valid_tokens_cpu_events = (
                [torch.npu.Event() for _ in range(_VALID_TOKENS_CPU_RING_SLOTS)]
                if _npu_events_supported(device)
                else [None] * _VALID_TOKENS_CPU_RING_SLOTS
            )
            self._graph_valid_tokens_cpu_recorded = [False] * _VALID_TOKENS_CPU_RING_SLOTS
            try:
                self._graph_valid_tokens_cpu = torch.zeros(
                    (_VALID_TOKENS_CPU_RING_SLOTS, needed),
                    dtype=torch.int32,
                    pin_memory=True,
                )
            except Exception:
                self._graph_valid_tokens_cpu = torch.zeros(
                    (_VALID_TOKENS_CPU_RING_SLOTS, needed),
                    dtype=torch.int32,
                )
            self._graph_valid_tokens_ring_idx = 0

    def set_graph_valid_tokens(self, valid_tokens: int, stage: int = 0) -> None:
        if not self._use_graph_cam_ops():
            return
        self.ensure_graph_txn_state(
            self.device,
            num_windows=(
                self.dispatch_limits.window_count if self.dispatch_limits else 1
            ),
            num_stages=stage + 1,
        )
        if not torch.npu.is_current_stream_capturing():
            self._graph_valid_tokens[stage].fill_(int(valid_tokens))

    def set_graph_valid_tokens_per_stage(
        self, valid_tokens_by_stage: Sequence[int]
    ) -> None:
        """Allocate one independent valid-token scalar per stage.

        ``valid_tokens`` is indexed by stage (microbatch index), completely
        decoupled from ``window``. Graph capture bakes tensor writes into the
        captured graph, so every host-side update must be skipped while the
        current stream is capturing.
        """
        if not self._use_graph_cam_ops():
            return
        self.ensure_graph_txn_state(
            self.device,
            num_windows=(
                self.dispatch_limits.window_count if self.dispatch_limits else 1
            ),
            num_stages=len(valid_tokens_by_stage),
        )
        if torch.npu.is_current_stream_capturing():
            return
        n = len(valid_tokens_by_stage)
        if (
            n > 0
            and self._graph_valid_tokens_packed is not None
            and self._graph_valid_tokens_cpu is not None
        ):
            slot = self._graph_valid_tokens_ring_idx
            self._graph_valid_tokens_ring_idx = (slot + 1) % _VALID_TOKENS_CPU_RING_SLOTS
            event = self._graph_valid_tokens_cpu_events[slot]
            if event is not None and self._graph_valid_tokens_cpu_recorded[slot]:
                # The slot is about to be rewritten; its previous H2D copy
                # must have finished reading the staged CPU bytes first.
                event.synchronize()
            cpu_view = self._graph_valid_tokens_cpu[slot, :n]
            for stage, valid_tokens in enumerate(valid_tokens_by_stage):
                cpu_view[stage] = int(valid_tokens)
            self._graph_valid_tokens_packed[:n].copy_(cpu_view, non_blocking=True)
            if event is not None:
                # Records on the current stream, the one that issued the copy.
                event.record()
                self._graph_valid_tokens_cpu_recorded[slot] = True
            return
        for stage, valid_tokens in enumerate(valid_tokens_by_stage):
            self._graph_valid_tokens[stage].fill_(int(valid_tokens))

    def set_graph_valid_tokens_per_window(
        self, valid_tokens_by_window: Sequence[int]
    ) -> None:
        """Compatibility wrapper for per-window callers.

        ``valid_tokens`` is per-stage and decoupled from ``window``; this
        forwards to :meth:`set_graph_valid_tokens_per_stage`.
        """
        self.set_graph_valid_tokens_per_stage(valid_tokens_by_window)

    def _bind_da_arenas(
        self, owner, first: dict[str, torch.Tensor], audit: dict
    ) -> None:
        self._da_arenas = self._role_arenas(
            owner, first, audit, self.da_window_count, "DA"
        )

    @staticmethod
    def _role_arenas(
        owner, first: dict[str, torch.Tensor], audit: dict, count: int, role: str
    ) -> tuple[dict[str, torch.Tensor], ...]:
        if audit["window_count"] != count:
            raise RuntimeError(f"CAM V2 {role} window count does not match the owner")
        stride = audit["window_stride_bytes"]
        windows = [first]
        for slot in range(1, count):
            arena = owner.tensors(slot=slot)
            if first["workspace"].data_ptr() != arena["workspace"].data_ptr() or any(
                arena[field].data_ptr() - first[field].data_ptr() != slot * stride
                for field in ("control", "return_control", "buffer")
            ):
                raise RuntimeError(
                    f"CAM V2 {role} window {slot} does not match the owner stride"
                )
            windows.append(arena)
        return tuple(windows)

    def _da_mask(self, physical_mask: int) -> int:
        return sum(
            physical_mask << (slot * self.source_slots)
            for slot in range(self.da_window_count)
        )

    def _source_for_combine(
        self, stage: int, context: AFDTransferContext | None
    ) -> CamV2Source:
        source = self._da_pending.get(stage)
        if (
            source is None
            or source.context.metadata.stage_idx != stage
            or (context is not None and source.context is not context)
        ):
            raise RuntimeError("CAM V2 return has no matching source batch")
        return source

    def _require_usable_attention(self) -> None:
        if self._attention_failed:
            raise RuntimeError("CAM V2 attention forward failed; close the session")

    @contextmanager
    def attention_step(self) -> Iterator[None]:
        self._require_usable_attention()
        if self._attention_step_active or self.has_pending_attention:
            raise RuntimeError("CAM V2 attention forward already owns a source batch")
        self._attention_step_active = True
        try:
            yield
            if self.has_pending_attention:
                raise RuntimeError("CAM V2 attention forward ended before CombineRecv")
        except BaseException:
            # CR can still be in flight even with an empty pending table.
            # Keep the original error and defer the stream drain to teardown.
            self._attention_failed = True
            raise
        finally:
            self._attention_step_active = False

    def _submit_attention_return(
        self, output: torch.Tensor, consumer: torch.npu.Stream | None = None
    ) -> None:
        # A later DS for this window is ordered after CR on self.stream.
        # Only the consuming stream needs a dependency on the output.
        current = (
            consumer if consumer is not None else torch.npu.current_stream(self.device)
        )
        if current != self.stream:
            current.wait_stream(self.stream)
            output.record_stream(current)

    def prepare_force_eplb(self) -> None:
        """Stage synthetic IDs once per Attention source, outside the send loop."""
        # Lazy imports: CPU-only transport tests do not install vLLM-Ascend.
        from vllm_ascend.ascend_config import get_ascend_config

        if not get_ascend_config().enable_force_eplb:
            return
        from vllm_ascend.ops.fused_moe.force_eplb import _build_round_robin_topk

        # Include one full period for any source offset. V2 DS and CR use
        # int64 logical expert IDs, independent of the transport rank layout.
        extra = (self.routed_experts + self.topk - 1) // self.topk
        self._force_eplb_ids = _build_round_robin_topk(
            num_tokens=self.capacity + extra,
            top_k=self.topk,
            num_logical_experts=self.routed_experts,
            ep_size=self.topology.ffn_size,
            ep_rank=0,
            dtype=torch.int64,
            device=self.device,
        ).flatten()

    def dispatch_ids(self, indices: torch.Tensor, valid_rows: int) -> torch.Tensor:
        """DS and the matching CR must use identical routes, including padding."""
        rows = indices.size(0)
        if self._force_eplb_ids is not None and valid_rows:
            start = (valid_rows * self.topk + 1) * self.topology.world_rank
            offset = start % self.routed_experts
            indices = self._force_eplb_ids.narrow(0, offset, indices.numel()).view_as(
                indices
            )
        if valid_rows == rows:
            return indices.contiguous()
        routes = indices.clone(memory_format=torch.contiguous_format)
        routes[valid_rows:] = -1
        return routes

    def dispatch_operands(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.dispatch_fp8:
            return x, self.sf
        # View E8M0 bytes in pairs without numerical conversion.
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
        limits = self.dispatch_limits
        if limits is None:
            raise RuntimeError("Source dispatch requires bound window limits")
        window = 0 if limits.window_count == 1 else stage
        if (
            stage < 0
            or window >= limits.window_count
            or stage in self._da_pending
            or len(self._da_pending) >= limits.max_inflight
        ):
            raise RuntimeError(f"CAM V2 DA window {stage} is unavailable")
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
            for tensor in (x, indices, weights):
                tensor.record_stream(self.stream)
        with torch.npu.stream(self.stream):
            if self._use_graph_cam_ops():
                if self.dispatch_fp8:
                    raise RuntimeError("CAM V2 graph ops currently require BF16 dispatch")
                self.ensure_graph_txn_state(
                    self.device,
                    num_windows=limits.window_count,
                    num_stages=stage + 1,
                )
                x_input = x.contiguous()
                topk = indices.contiguous()
                topk_weights = weights.contiguous()
                if not torch.npu.is_current_stream_capturing():
                    self._graph_valid_tokens[stage].fill_(int(valid_rows))
                dispatch_op = getattr(self.ops, "afd_cam_v2_dispatch_send_graph", None)
                if dispatch_op is None:
                    raise RuntimeError("afd_cam_v2_dispatch_send_graph is not loaded")
                arena = self._da_arenas[window]
                scratch = dispatch_op(
                    x_input,
                    self.sf,
                    topk,
                    topk_weights,
                    arena["buffer"],
                    arena["workspace"],
                    arena["device_context"],
                    arena["control"],
                    self._graph_issue_domain,
                    self._graph_txn_cells[window],
                    self._graph_valid_tokens[stage],
                    self.transport_ranks,
                    self.transport_rank,
                    rows,
                    0,
                    0,
                    0,
                    self.layer_slot[context.metadata.layer_idx],
                    0,
                )
                pending = CamV2Source(
                    context,
                    x_input,
                    topk,
                    topk_weights,
                    scratch,
                    0,
                    valid_rows,
                    rows,
                    window,
                    wire=None,
                    consumer_stream=current,
                )
                self._da_pending[stage] = pending
            else:
                if valid_rows:
                    if valid_rows < rows:
                        x = x[:valid_rows]
                        indices = indices[:valid_rows]
                        weights = weights[:valid_rows]
                    x_input = x.contiguous()
                    topk = self.dispatch_ids(indices, valid_rows)
                    topk_weights = weights.contiguous()
                else:
                    x_input = x.new_zeros((1, self.hidden))
                    topk = indices.new_full((1, self.topk), -1)
                    topk_weights = weights.new_zeros((1, self.topk))
                arena = self._da_arenas[window]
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
                    self.transport_ranks,
                    self.transport_rank,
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
                    consumer_stream=current,
                )
                self._da_pending[stage] = pending
                self.sequence = generation

    def combine(self, stage: int, context: AFDTransferContext | None) -> torch.Tensor:
        pending = self._source_for_combine(stage, context)
        t = self.topology
        arena = self._da_arenas[pending.window]
        with torch.npu.stream(self.stream):
            if self._use_graph_cam_ops():
                self.ensure_graph_txn_state(self.device, num_windows=pending.window + 1)
                combine_op = getattr(self.ops, "afd_cam_v2_combine_recv_graph", None)
                if combine_op is None:
                    raise RuntimeError("afd_cam_v2_combine_recv_graph is not loaded")
                values, _ = combine_op(
                    pending.indices,
                    arena["buffer"],
                    arena["device_context"],
                    arena["return_control"],
                    self._graph_txn_cells[pending.window],
                    self.transport_ranks,
                    self.transport_rank,
                    pending.output_rows,
                    (1 << t.ffn_size) - 1,
                    0,
                    0,
                )
                output = (
                    values
                    if values.size(0) == pending.output_rows
                    else values[: pending.output_rows]
                )
            else:
                values, _ = self.comm_ops.afd_async_combine_recv_arch35_v2(
                    pending.indices,
                    arena["buffer"],
                    arena["device_context"],
                    arena["return_control"],
                    None,
                    self.transport_ranks,
                    self.transport_rank,
                    pending.logical_rows,
                    (1 << t.ffn_size) - 1,
                    pending.generation,
                )
                output = pending.restore_output(values)
        # Same-window successors use the same stream, after CR has retired
        # the device generation. DS scratch and CR inputs were allocated or
        # recorded on that stream and can drop their Python references here.
        # A peer may submit the receive on behalf of the original consumer.
        self._submit_attention_return(output, pending.consumer_stream)
        del self._da_pending[stage]
        return output

    def result_buffer(self, context: AFDTransferContext) -> torch.Tensor:
        if context is not self.current_slice:
            raise RuntimeError("CAM V2 FFN result must belong to the selected slice")
        return torch.empty(
            (context.metadata.total_tokens, self.hidden),
            dtype=torch.bfloat16,
            device=self.device,
        )

    def wait_for_source_quiet(self, timeout_seconds: float | None = None) -> str:
        """Block until every A rank can no longer dispatch new source work.

        Returns "quiet", "failed" (a peer published a startup error), or
        "timeout". A ranks publish their quiet key in prepare_close only
        after their compute stream has synchronized, so "quiet" means no
        new dispatch can enter the transport — the safe point to publish a
        MegaFFN Stop without rejecting tail traffic.
        """
        deadline = time.monotonic() + (
            SOURCE_QUIET_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
        )
        keys = self.startup._keys(
            "native_a5_source_quiet", range(self.topology.attn_size)
        )
        while True:
            try:
                self.startup.check_failure()
            except Exception:
                return "failed"
            store = self.store
            assert store is not None
            if store.check(keys):
                return "quiet"
            if time.monotonic() >= deadline:
                return "timeout"
            time.sleep(POLL_SECONDS)

    def keep_serving(self, shutdown_requested: bool) -> bool:
        if not shutdown_requested or self.current_slice is not None:
            return True
        self.startup.check_failure()
        store = self.store
        assert store is not None
        return not store.check(
            self.startup._keys("native_a5_source_quiet", range(self.topology.attn_size))
        )

    def _check_owner(self) -> None:
        # Only the PD session owns devices, and it overrides this.
        raise NotImplementedError("CAM V2 owner check needs the PD session")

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
