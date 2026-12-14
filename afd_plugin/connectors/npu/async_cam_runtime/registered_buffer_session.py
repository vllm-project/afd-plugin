# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Eager Ascend 950 Attention/FFN communication using registered AFD_ASYNC storage."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from struct import Struct
from time import monotonic
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import torch

from afd_plugin.connectors.metadata import (
    AFDA2FTransferPayload,
    AFDTransferContext,
    AFDTransferMetadata,
    AFDTransferState,
)
from afd_plugin.connectors.npu.async_cam_runtime.backend import (
    CAMSession,
    RegisteredExpertBatch,
    RegisteredFFNWork,
)
from afd_plugin.connectors.npu.async_cam_runtime.io_log import (
    cam_logger,
    log_cam_op_values,
)
from afd_plugin.connectors.npu.async_cam_runtime.transaction_layout import (
    AFD_ASYNC_MAX_SOURCE_ROWS,
    COMPLETE,
    IDLE,
    SELECTED,
    SLICE,
    TRANSACTION_MAGIC,
    LayerRows,
    TransactionLayout,
)

if TYPE_CHECKING:
    from deep_ep import AFDBuffer

    from afd_plugin.connectors.npu.async_cam import (
        AFDAsyncTopology,
        CAMAsyncAFDConnector,
    )
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_layout import (
        CAMDispatchLayout,
    )
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
        AsyncCAMGraphStartup,
    )

_TASK = Struct("<16I")
_TASK_ROUNDS_WORD = 6
_STATUS_WORDS = 8
_ABI_VERSION = 2
_LOCAL_ROUNDS = 1
_EXPERT_ALIGNMENT = 32
_AIV_CORES = 32
_TIMEOUT_SECONDS = 120
_TRANSPORT_RESERVE = 256 << 20
_TRANSFER_DONE = [2, 0]


def megaffn_source_window(
    capacity: int, topk: int, local_experts: int, physical_rows: int
) -> int:
    """Largest whole source publication safe for every legal expert routing.

    Dispatch deduplicates transport records by destination rank, not expert
    references. Each token contributes at most min(topk, local_experts) rows.
    Managed BatchSchedule splits sources into departures, never within one
    source; therefore each source must fit Q and expert-padded Q_alloc alone.
    Q = capacity * topk already bounds logical rows for window <= capacity.
    """
    if any(
        type(n) is not int or n <= 0
        for n in (capacity, topk, local_experts, physical_rows)
    ):
        raise ValueError("MegaFFN source geometry must contain positive integers")
    alignment = _EXPERT_ALIGNMENT
    low, high = 0, capacity
    while low < high:
        window = (low + high + 1) // 2
        routes = window * min(topk, local_experts)
        groups = min(local_experts, routes)
        # A positive group costs one route for its first aligned block, then
        # alignment routes per extra block; no expert can exceed window rows.
        blocks = min(
            groups * ((window + alignment - 1) // alignment),
            groups + (routes - groups) // alignment,
        )
        if blocks * alignment <= physical_rows:
            low = window
        else:
            high = window - 1
    if low == 0:
        raise ValueError("MegaFFN receive capacity cannot fit one source token")
    return low


@dataclass(slots=True)
class RegisteredBufferSlice(AFDTransferState):
    transaction: int
    index: int
    groups: tuple[LayerRows, ...]


@dataclass(slots=True)
class SourceRound:
    context: AFDTransferContext
    x: torch.Tensor
    indices: torch.Tensor
    weights: torch.Tensor
    mask: torch.Tensor
    task: torch.Tensor
    output: torch.Tensor
    inputs_ready: torch.npu.Event
    sent: torch.npu.Event
    rows: int
    rounds: int
    stream: torch.npu.Stream
    status: torch.Tensor | None


class RegisteredBufferSession(CAMSession):
    signature_prefix = "afd_async_v2:"
    comm_id = 0
    comm_args = None
    allow_row_slicing = False
    supports_megaffn_service = True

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
        megaffn: bool = False,
    ):
        self.startup, self.topology = startup, topology
        self.hidden, self.topk, self.capacity, self.tp = hidden, topk, capacity, tp
        if not 0 < capacity <= AFD_ASYNC_MAX_SOURCE_ROWS:
            raise ValueError(
                f"CombineRecv admits 1..{AFD_ASYNC_MAX_SOURCE_ROWS} source rows"
            )
        if megaffn:
            self.window = megaffn_source_window(
                capacity,
                topk,
                topology.expert_per_rank,
                backend_rows,
            )
        else:
            self.window = min(
                capacity,
                (backend_rows // _EXPERT_ALIGNMENT * _EXPERT_ALIGNMENT)
                // topology.attn_size,
            )
        if self.window < 1:
            raise ValueError("AFD_ASYNC receive capacity cannot fit one row per source")
        self.megaffn = megaffn
        self.service_leased = False
        self.backend_rows = backend_rows
        self.owner: AFDBuffer | None = None
        self.pending: SourceRound | None = None
        self._defer_status = False
        self._step_status: list[tuple[int, torch.Tensor]] = []
        self._return_stream: torch.npu.Stream | None = None
        self.current_slice: AFDTransferContext | None = None
        self.continuation = False
        self.sequence = 0

    @property
    def registered_work(self) -> RegisteredFFNWork:
        return self

    @property
    def topk_dtype(self) -> torch.dtype:
        return torch.int64

    def allocation_signature(self, hccl_mib: str) -> tuple[int | str, ...]:
        from afd_plugin import __version__

        return (
            _ABI_VERSION,
            __version__,
            self.window,
            self.backend_rows,
            hccl_mib,
            int(self.megaffn),
        )

    def await_registration(self, timeout_seconds: int) -> None:
        self.startup.phase("afd_async-registered", timeout_seconds=timeout_seconds)

    def send_attention(
        self,
        connector: CAMAsyncAFDConnector,
        context: AFDTransferContext,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        layout: CAMDispatchLayout | None,
    ) -> None:
        if layout is None:
            raise ValueError("Registered-buffer dispatch requires dispatch_layout")
        if layout.local_tokens != hidden_states.shape[0] or layout.tp_size != self.tp:
            raise ValueError(
                "dispatch_layout does not match the rank-local CAM payload"
            )
        self.dispatch(
            context, hidden_states, topk_ids, topk_weights, layout.valid_local_tokens
        )

    def combine_attention(
        self,
        connector: CAMAsyncAFDConnector,
        ref_tensor: torch.Tensor,
        ubatch_idx: int,
        context: AFDTransferContext | None,
    ) -> torch.Tensor:
        return self.combine(ubatch_idx, context)

    def receive_ffn(
        self, connector: CAMAsyncAFDConnector, ubatch_idx: int, **kwargs: Any
    ) -> AFDA2FTransferPayload:
        payload = self.receive(wait=True)
        assert payload is not None
        return payload

    def return_ffn(
        self,
        connector: CAMAsyncAFDConnector,
        ffn_output: torch.Tensor,
        context: AFDTransferContext,
        **kwargs: Any,
    ) -> None:
        self.send_ffn(ffn_output, context)

    def poll_experts(self) -> RegisteredExpertBatch | None:
        payload = self.receive(wait=False)
        if payload is None:
            return None
        context = payload.context
        output = self.result_buffer(context)
        state = cast(RegisteredBufferSlice, context.states)
        return RegisteredExpertBatch(
            context, payload.hidden_states, state.groups, output
        )

    @property
    def _registered_owner(self) -> AFDBuffer:
        if self.owner is None:
            raise RuntimeError("AFD async buffers have not been initialized")
        return self.owner

    @property
    def has_pending_attention(self) -> bool:
        return self.pending is not None or (
            not self._defer_status and bool(self._step_status)
        )

    @contextmanager
    def attention_step(self) -> Iterator[None]:
        if self._defer_status:
            yield
            return
        if self.pending is not None or self._step_status:
            raise RuntimeError("AFD_ASYNC source slot still owns a pending return")
        self._defer_status = True
        try:
            yield
            if self.pending is not None:
                raise RuntimeError("AFD_ASYNC attention step ended before CombineRecv")
            if self._step_status:
                # Returns are ordered across streams. Read every pair once,
                # reporting the original failure before any rejected successor.
                self._wait_for_return(torch.npu.current_stream(self.device))
                statuses = torch.stack([pair for _, pair in self._step_status]).tolist()
                for (layer, _), (sent, received) in zip(
                    self._step_status, statuses, strict=True
                ):
                    self._validate_status(layer, sent, received)
                self._step_status.clear()
                self._return_stream = None
        finally:
            # An aborted or failed step retains its slot and registered storage.
            self._defer_status = False

    def _wait_for_return(self, stream: torch.npu.Stream) -> None:
        if self._return_stream is not None and stream != self._return_stream:
            stream.wait_stream(self._return_stream)

    def _guard_task(self, task: torch.Tensor, status: torch.Tensor) -> None:
        # Both arch35 kernels reject num_comm_rounds == 0 at admission, before
        # publishing work or waiting on a ledger. Keep this decision on device.
        failed = (status[:, :2] != self.transfer_done).any()
        rounds = task.view(torch.int32).narrow(0, _TASK_ROUNDS_WORD, 1)
        rounds.masked_fill_(failed.reshape(1), 0)

    def keep_serving(self, shutdown_requested: bool) -> bool:
        return (
            not shutdown_requested
            or self.continuation
            or self.current_slice is not None
        )

    def initialize(self, device: str, group_name: str) -> None:
        import deep_ep

        t = self.topology
        if self.startup.mode != "eager":
            raise ValueError("AFD_ASYNC transaction selection requires eager execution")
        self.device, self.group = torch.device(device), group_name
        self.ops = torch.ops.afd_async_op_lib
        sources = list(range(t.attn_size))
        receivers = list(range(t.attn_size, t.world_size))
        lanes = [[a, 0, a // self.tp, a % self.tp, 0, self.window] for a in sources]
        self.layout = TransactionLayout(
            len(lanes), t.expert_per_rank, self.startup.layer_ids, _EXPERT_ALIGNMENT
        )
        self.owner = deep_ep.AFDBuffer(
            t.world_rank,
            group_name,
            sources,
            receivers,
            lanes,
            list(self.layout.layers),
            self.hidden,
            0,
            self.topk,
            t.expert_per_rank * t.ffn_size,
            self.capacity,
            False,
            8 if self.megaffn else _AIV_CORES,
            _TIMEOUT_SECONDS,
            _TIMEOUT_SECONDS,
            torch.npu.mem_get_info(self.device)[0],
            _TRANSPORT_RESERVE,
        )
        o = self._registered_owner
        o.enable_local_rounds()
        if t.world_rank < t.attn_size:
            o.prepare_combine_recv(round_step=False, fair_round_robin=False)
            self.send_stream = torch.npu.Stream(device=self.device)
            self.transfer_done = torch.tensor(
                _TRANSFER_DONE, dtype=torch.int32, device=self.device
            )
            self.sf = torch.empty(1, dtype=torch.int16, device=device)
            self.progress = torch.empty(0, dtype=torch.uint8, device=device)
        else:
            q = self.capacity * self.topk if self.megaffn else self.window * t.attn_size
            qa = (
                self.backend_rows
                if self.megaffn
                else (q + _EXPERT_ALIGNMENT - 1)
                // _EXPERT_ALIGNMENT
                * _EXPERT_ALIGNMENT
            )
            o.prepare_recv(
                q,
                qa,
                _EXPERT_ALIGNMENT,
                ffn_transaction=True,
                backend_max_rows=self.backend_rows,
            )
            o.prepare_ffn(False)
            self.sf = torch.empty((qa, 0), dtype=torch.int16, device=device)
            if not self.megaffn:
                o.compileFFNPollOnly(False)
                o.compileFFNSchedulerOnly()
                o.compileComputeReadyOnly()
        self.cfg = o.camConfig()
        cam_logger.info(
            "AFD_ASYNC AFD registered buffers: role=%s world_rank=%d schema=%s "
            "lane_rows=%d layers=%d",
            t.role,
            t.world_rank,
            self.ops.afd_async_dispatch_send_arch35.default._schema.name,
            self.window,
            len(self.layout.layers),
        )

    def prepare_megaffn_service(self, layer_ids, local_experts, device):
        from afd_plugin.connectors.npu.async_cam import MegaFFNServiceBinding

        if (
            not self.megaffn
            or self.topology.world_rank < self.topology.attn_size
            or self.device != device
            or tuple(layer_ids) != self.layout.layers
            or local_experts != self.topology.expert_per_rank
        ):
            raise ValueError(
                "MegaFFN binding requires matching FFN registered resources"
            )
        if self.service_leased:
            raise RuntimeError("MegaFFN registered resources are already leased")
        allocation = self._registered_owner
        cfg = dict(allocation.camConfig())
        if cfg["num_hidden_bytes"] != self.hidden * allocation.recv_x.element_size():
            raise ValueError("Registered BF16 hidden width differs from the model")
        cfg["num_hidden"] = self.hidden
        # MegaKernel's owner ABI uses cfg plus fixed Tensor fields. Keep the
        # AFDBuffer alive too. Tensor references do not own its HCCL registration.
        owner = SimpleNamespace(
            allocation=allocation,
            cfg=cfg,
            **{
                name: getattr(allocation, name)
                for name in (
                    "payload",
                    "control_buffer",
                    "active",
                    "execution_state",
                    "context",
                    "recv_x",
                    "recv_src_metadata",
                    "combine_x",
                    "completion",
                    "recv_workspace",
                    "combine_send_workspace",
                    "scheduler_workspace",
                    "jetty_ptrs",
                )
            },
        )
        self.service_leased = True
        return MegaFFNServiceBinding(
            owner, self.group, self.topk, self.topology.role_rank, self.device
        )

    def release_megaffn_service(self):
        # Called only before any launch or after verified Persistent stop.
        self.service_leased = False

    def dispatch(
        self,
        context: AFDTransferContext,
        x: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
        valid_rows: int,
    ) -> None:
        if self.has_pending_attention:
            raise RuntimeError("AFD_ASYNC source slot still owns a pending return")
        rows = x.size(0)
        if not 0 <= valid_rows <= rows <= self.capacity or x.shape != (
            rows,
            self.hidden,
        ):
            raise ValueError("AFD_ASYNC source rows exceed the admitted geometry")
        if (
            x.dtype != torch.bfloat16
            or context.metadata.layer_idx not in self.layout.layers
        ):
            raise ValueError(
                "AFD_ASYNC needs BF16 activations and a negotiated FFN layer"
            )
        o, c = self._registered_owner, self.cfg
        rounds = max(1, (valid_rows + self.window - 1) // self.window)
        header = _TASK.pack(
            _ABI_VERSION,
            self.topology.world_rank,
            0,
            self.sequence,
            context.metadata.layer_idx,
            valid_rows,
            rounds,
            _LOCAL_ROUNDS,
            *([0] * 8),
        )
        # A blocking H2D here would fence the previous layer's queued return.
        task = torch.tensor(
            list(header),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=self.device.type == "npu",
        ).to(self.device, non_blocking=True)
        current = torch.npu.current_stream(self.device)
        status = None
        if self._defer_status:
            if self._step_status:
                self._wait_for_return(current)
                self._guard_task(task, self._step_status[-1][1])
            # Native status outputs are caller-owned. A separate pair per
            # transfer prevents later layers overwriting an earlier failure.
            status = torch.empty(
                (2, _STATUS_WORDS), dtype=torch.int32, device=self.device
            )
        idx = torch.full(
            (self.capacity, self.topk), -1, dtype=torch.int64, device=self.device
        )
        weight = torch.zeros_like(idx, dtype=torch.float32)
        idx[:valid_rows].copy_(indices[:valid_rows])
        weight[:valid_rows].copy_(weights[:valid_rows])
        mask = torch.arange(self.capacity, device=self.device) < valid_rows
        output = torch.zeros(
            (self.capacity, self.hidden), dtype=torch.bfloat16, device=self.device
        )
        hidden = x.contiguous() if rows else output[:1]
        ready, sent = torch.npu.Event(), torch.npu.Event()
        ready.record(current)
        self.pending = SourceRound(
            context=context,
            x=hidden,
            indices=idx,
            weights=weight,
            mask=mask,
            task=task,
            output=output,
            inputs_ready=ready,
            sent=sent,
            rows=rows,
            rounds=rounds,
            stream=current,
            status=status,
        )
        # MegaFFN's source identity reserves 16 bits for microbatch_idx.
        # The previous return gates publication even across a wrapped ID.
        self.sequence = (self.sequence + 1) % (1 << (16 if self.megaffn else 32))
        with torch.npu.stream(self.send_stream):
            self.send_stream.wait_event(ready)
            n = hidden.size(0)
            log_cam_op_values(
                "afd_async_dispatch_send_arch35",
                "inputs",
                x=hidden,
                task_info=task,
                valid_rows=valid_rows,
                rounds=rounds,
            )
            self.ops.afd_async_dispatch_send_arch35(
                hidden,
                self.sf,
                idx[:n],
                weight[:n],
                mask[:n],
                task,
                o.context,
                o.control_buffer,
                o.round_ledger,
                o.workspace,
                o.jetty_ptrs,
                status[0] if status is not None else o.send_status.view(torch.int32),
                self.group,
                c["num_ranks"],
                c["num_experts"],
                self.topk,
                c["num_tokens_per_tile"],
                0,
                0,
                0,
                c["timeout_cycles"],
                _STATUS_WORDS,
                c["num_vec_cores"],
            )
            sent.record(self.send_stream)

    def combine(self, stage: int, context: AFDTransferContext | None) -> torch.Tensor:
        p = self.pending
        if (
            p is None
            or p.context.metadata.stage_idx != stage
            or (context is not None and p.context is not context)
        ):
            raise RuntimeError(
                "AFD_ASYNC return does not match the outstanding source slot"
            )
        o, c = self._registered_owner, self.cfg
        # A single round publishes its ledger and returns independently. If it
        # rejects the task, there is no ledger for a blocking receive to consume.
        # A multi-round send can need credit from this receive to reuse its slot.
        if p.status is not None:
            if not self._defer_status:
                raise RuntimeError("Cannot resume an aborted AFD_ASYNC attention step")
            current = torch.npu.current_stream(self.device)
            current.wait_event(p.sent if p.rounds == 1 else p.inputs_ready)
            if p.rounds == 1:
                self._guard_task(p.task, p.status[:1])
        elif p.rounds == 1:
            self._check_dispatch_status(p)
        else:
            torch.npu.current_stream(self.device).wait_event(p.inputs_ready)
        log_cam_op_values(
            "afd_async_combine_recv_arch35",
            "inputs",
            task_info=p.task,
            combined_x=p.output,
            stage=stage,
        )
        self.ops.afd_async_combine_recv_arch35(
            o.payload,
            p.task,
            o.context,
            o.control_buffer,
            o.round_ledger,
            o.combine_recv_workspace,
            p.mask,
            p.output,
            p.indices,
            p.weights,
            p.status[1] if p.status is not None else o.recv_status.view(torch.int32),
            self.progress,
            self.group,
            c["num_experts"],
            c["num_ranks"],
            self.topk,
            0,
            0,
            self.hidden,
            self.capacity,
            _STATUS_WORDS,
            0,
            c["timeout_cycles"],
            c["num_vec_cores"],
        )
        if p.status is not None:
            if p.rounds > 1:
                current.wait_event(p.sent)
            # The allocation stream must not recycle the source tensors while
            # a receive hook on another stream is still consuming them.
            if p.stream != current:
                p.stream.wait_stream(current)
                p.output.record_stream(current)
            self._return_stream = current
            self._step_status.append((p.context.metadata.layer_idx, p.status))
        else:
            recv_status = o.recv_status.view(torch.int32)[:2].tolist()
            if p.rounds > 1:
                self._check_dispatch_status(p)
            self._validate_status(p.context.metadata.layer_idx, None, recv_status)
        combined = p.output[: p.rows]
        log_cam_op_values(
            "afd_async_combine_recv_arch35", "outputs", combined_x=combined
        )
        self.pending = None
        return combined

    def _check_dispatch_status(self, pending: SourceRound) -> None:
        rank = self.topology.world_rank
        layer = pending.context.metadata.layer_idx
        try:
            pending.sent.synchronize()
            status = self._registered_owner.send_status.view(torch.int32)[:3].tolist()
        except RuntimeError as exc:
            raise RuntimeError(
                f"AFD_ASYNC DispatchSend synchronization failed on rank {rank}, "
                f"layer {layer}, rounds={pending.rounds}: {exc}"
            ) from exc
        self._validate_status(layer, status, None)

    def _validate_status(
        self, layer: int, sent: list[int] | None, received: list[int] | None
    ) -> None:
        rank = self.topology.world_rank
        if sent is not None and sent[:2] != _TRANSFER_DONE:
            raise RuntimeError(
                f"AFD_ASYNC DispatchSend failed on rank {rank}, layer {layer}: "
                f"state={sent[0]}, error={sent[1]}, round={sent[2]}"
            )
        if received is not None and received[:2] != _TRANSFER_DONE:
            raise RuntimeError(
                f"AFD_ASYNC CombineRecv failed on rank {rank}, "
                f"layer {layer}: {received[:2]}"
            )

    def _transaction(self) -> list[int]:
        return (
            self._registered_owner.active.narrow(0, self.layout.transaction_offset, 32)
            .view(torch.int32)
            .tolist()
        )

    def receive(self, *, wait: bool) -> AFDA2FTransferPayload | None:
        o, c = self._registered_owner, self.cfg
        if self.current_slice is not None:
            raise RuntimeError("Previous AFD_ASYNC slice has not been returned")
        if not self.continuation:
            deadline = monotonic() + _TIMEOUT_SECONDS
            while True:
                self.startup.check_failure()
                o.ffnPoll()
                o.ffnScheduler(
                    o.context,
                    o.control_buffer,
                    o.scheduler_workspace,
                    o.active,
                    o.execution_state,
                    o.completion,
                    o.psum_num_recv_tokens_per_expert,
                    o.num_unaligned_recv_tokens_per_expert,
                )
                state = self._transaction()[0]
                if state == SELECTED:
                    break
                if state != IDLE:
                    raise RuntimeError(
                        f"AFD_ASYNC scheduler returned transaction state {state}"
                    )
                if not wait:
                    return None
                if monotonic() >= deadline:
                    raise TimeoutError(
                        "AFD_ASYNC timed out waiting for an FFN transaction"
                    )
        log_cam_op_values(
            "afd_async_dispatch_recv_arch35",
            "inputs",
            active=o.active,
            execution_state=o.execution_state,
        )
        self.ops.afd_async_dispatch_recv_arch35(
            o.payload,
            o.context,
            o.active,
            o.execution_state,
            o.recv_workspace,
            o.control_buffer,
            o.recv_x,
            self.sf,
            o.recv_src_metadata,
            self.group,
            c["num_ranks"],
            c["num_experts"],
            self.topk,
            c["num_source_lanes"],
            c["num_layers"],
            c["recv_q"],
            c["recv_q_alloc"],
            c["recv_alignment"],
            c["recv_tile"],
            c["recv_rank"],
            0,
            0,
            c["payload_bytes"],
            c["control_bytes"],
            c["context_bytes"],
            self.hidden,
            0,
            c["num_vec_cores"],
        )
        tx = self._transaction()
        stage, error = o.execution_state[:8].view(torch.int32).tolist()
        header = o.active[:40].view(torch.int32).tolist()
        if tx[0] != SLICE or (stage, error) != (2, 0) or header[9] != TRANSACTION_MAGIC:
            raise RuntimeError(
                f"AFD_ASYNC DispatchRecv failed: tx={tx}, execution={(stage, error)}"
            )
        first, end = tx[2:4]
        if not 0 <= first <= end <= len(self.layout.layers) * self.layout.experts:
            raise ValueError("AFD_ASYNC returned an invalid group interval")
        counts = (
            o.active.narrow(0, self.layout.group_offset + first * 4, (end - first) * 4)
            .view(torch.int32)
            .tolist()
        )
        groups = self.layout.layer_rows(first, end, counts, header[7], header[8])
        if not 0 <= header[8] <= c["recv_q_alloc"]:
            raise ValueError("AFD_ASYNC physical slice exceeds registered FFN storage")
        metadata = AFDTransferMetadata(
            groups[0].layer_id if len(groups) == 1 else -1, tx[7], [header[8]]
        )
        self.current_slice = AFDTransferContext(
            metadata, RegisteredBufferSlice(tx[1], tx[7], groups)
        )
        log_cam_op_values(
            "afd_async_dispatch_recv_arch35",
            "outputs",
            transaction=tx[1],
            slice_index=tx[7],
            valid_rows=header[7],
            physical_rows=header[8],
        )
        return AFDA2FTransferPayload(o.recv_x[: header[8]], self.current_slice)

    def result_buffer(self, context: AFDTransferContext) -> torch.Tensor:
        if context is not self.current_slice or not isinstance(
            context.states, RegisteredBufferSlice
        ):
            raise RuntimeError(
                "AFD_ASYNC CombineSend requires the outstanding FFN slice"
            )
        return self._registered_owner.combine_x[: context.metadata.total_tokens]

    def send_ffn(self, result: torch.Tensor, context: AFDTransferContext) -> None:
        target = self.result_buffer(context)
        # result_buffer validates the type and identity of the outstanding slice.
        state = cast(RegisteredBufferSlice, context.states)
        o, c = self._registered_owner, self.cfg
        if (
            result.shape != target.shape
            or result.dtype != target.dtype
            or result.device != target.device
        ):
            raise ValueError(
                "AFD_ASYNC FFN output must match the registered BF16 slice"
            )
        if not result.is_set_to(target):
            target.copy_(result)
        o.computeReady()
        log_cam_op_values(
            "afd_async_combine_send_arch35",
            "inputs",
            combine_x=target,
            transaction=state.transaction,
            slice_index=state.index,
        )
        self.ops.afd_async_combine_send_arch35(
            o.combine_x,
            o.recv_src_metadata,
            o.context,
            o.active,
            o.control_buffer,
            o.execution_state,
            o.combine_send_workspace,
            o.jetty_ptrs,
            o.completion,
            self.group,
            c["num_src_ranks"],
            c["num_ranks"],
            c["num_experts"],
            self.topk,
            c["num_source_lanes"],
            c["num_layers"],
            c["recv_q_alloc"],
            c["combine_tile"],
            c["recv_rank"],
            c["timeout_cycles"],
            c["completion_bytes"],
            c["num_vec_cores"],
        )
        tx = self._transaction()
        if tx[0] not in (SELECTED, COMPLETE) or (tx[1], tx[7]) != (
            state.transaction,
            state.index + 1,
        ):
            raise RuntimeError(
                f"AFD_ASYNC CombineSend did not commit the expected slice: {tx}"
            )
        self.continuation = tx[0] == SELECTED
        self.current_slice = None

    def prepare_close(self, initialized: bool) -> None:
        if self.service_leased:
            raise RuntimeError(
                "MegaFFN still owns registered resources; stop Persistent first"
            )
        if (
            self.pending is not None
            or self._step_status
            or self.current_slice is not None
            or self.continuation
        ):
            raise RuntimeError("Outstanding AFD_ASYNC transaction during shutdown")
        if self.owner is not None:
            self.owner.destroy()
            self.owner = None

    def release(self) -> None:
        self.owner = None
