# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Push/Pull CAM transactions, communication state and FFN lifecycle."""

from __future__ import annotations

import time
from abc import abstractmethod
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from threading import Condition
from typing import TYPE_CHECKING, Any, cast

from afd_plugin.connectors.npu.async_cam_runtime.backend import CAMSession

if TYPE_CHECKING:
    import torch
    from torch import Tensor

    from afd_plugin.connectors.metadata import AFDA2FTransferPayload, AFDTransferContext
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
    from afd_plugin.connectors.npu.async_cam_runtime.compact_payload import (
        AFDAsyncTransferState,
    )

CAM_COMM_ID = 0
PUSH_CANCEL_FP16_ELEMENTS = 2
PULL_COMM_ID = 0x41464401
PULL_INBOX_STRIDE_INDEX = 10
PULL_HEADER_LINES = 7
PULL_ALIGNMENT = 64
PULL_ROW_PADDING = 512
PULL_FAILURE_INDEX = 24
PULL_SOURCE_INDEX = 32
PULL_IDLE_BUDGET_INDEX = 64
PULL_IDLE_SCANS = 8
# Cam::Pull::State offsets count int64 words, including the dedicated STOP line.
PULL_STOP_INDEX = 104
PULL_CANCELLED = -10


class CAMReceiverStoppedError(RuntimeError):
    """Results from a fenced CAM session cannot be consumed."""

    def __init__(self, session: CompactCAMSession) -> None:
        self.session = session
        super().__init__("AFD receive cancelled")


def _compact_args(
    connector: CAMAsyncAFDConnector, states: AFDAsyncTransferState
) -> dict[str, Tensor | int | str | None]:
    """Fields shared by the compact CAM operator schemas."""
    return dict(
        comm_args=connector.comm_args,
        comm_id=connector.comm_id,
        hidden_size=states.hidden_size,
        top_k=states.topk,
        moe_rank_num=connector.ffn_size,
        attn_rank_num=connector.attn_size,
        route_expert_num_per_moe=connector.expert_per_rank,
        world_size=connector.topology.world_size,
        group_name=connector.group_name,
    )


class CompactCAMSession(CAMSession):
    """Compact Push and Pull share routing metadata and use distinct native calls."""

    def __init__(self, *, recovery: bool) -> None:
        self.recovery = recovery
        self._condition = Condition()
        self._active = 0
        self._stopped = False
        self._copy_started = self._copy_issued = False
        self._cancel_stream: torch.npu.Stream | None = None
        self._cancel_word: Tensor | None = None
        self.comm_args: Tensor | None = None
        self._cancel_target: Tensor | None = None

    def _arm_cancel(self, device: str, target: Tensor, dtype: torch.dtype) -> None:
        import torch

        self._cancel_target = target
        self._cancel_word = torch.ones((1,), dtype=dtype, device="cpu", pin_memory=True)
        self._cancel_stream = torch.npu.Stream(device=device)

    def release(self) -> None:
        self.comm_args = self._cancel_target = self._cancel_word = None
        self._cancel_stream = None

    def submission(self) -> AbstractContextManager[bool]:
        if not self.recovery:
            return nullcontext(True)
        return self._tracked_submission()

    @contextmanager
    def _tracked_submission(self) -> Iterator[bool]:
        # Never keep the condition across a launch or a blocking stream wait.
        with self._condition:
            admitted = not self._stopped
            if admitted:
                self._active += 1
        try:
            yield admitted
        finally:
            if admitted:
                with self._condition:
                    self._active -= 1
                    if not self._active:
                        self._condition.notify_all()

    def stop_submitting(self) -> None:
        with self._condition:
            if not self.recovery or self._stopped or self.comm_args is None:
                raise RuntimeError("CAM session unavailable for recovery")
            self._stopped = True

    def issue_cancel_copy(self) -> torch.npu.Stream:
        """Enqueue once on a dedicated stream. Worker owns the device fence."""
        import torch

        with self._condition:
            if not self._stopped or self._cancel_stream is None or self._copy_started:
                raise RuntimeError("CAM session must be fenced before cancellation")
            self._copy_started = True
            stream = self._cancel_stream
        assert self._cancel_target is not None and self._cancel_word is not None
        with torch.inference_mode(), torch.npu.stream(stream):
            self._cancel_target.copy_(self._cancel_word, non_blocking=True)
        with self._condition:
            self._copy_issued = True
        return stream

    def wait_submissions_stopped(self, deadline: float) -> bool:
        """Drain host calls only. Empty pending queues prove no device progress."""
        with self._condition:
            if not self._copy_issued:
                return False
            while self._active:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return time.monotonic() < deadline

    def _require_cancelled_idle(self) -> None:
        # The executor separately joins execution and fences the device.
        if not self._stopped or not self._copy_issued or self._active:
            raise RuntimeError("Cannot discard live CAM transactions")

    @abstractmethod
    def pending_for(
        self, stage: int
    ) -> tuple[AFDTransferContext, Tensor, Tensor] | None: ...

    @abstractmethod
    def dispatch(
        self,
        payload: tuple[AFDTransferContext, Tensor, Tensor],
        **args: Tensor | int | str | None,
    ) -> None: ...

    @abstractmethod
    def combine(self, stage: int, **args: Tensor | int | str | None) -> Tensor: ...

    @property
    def topk_dtype(self) -> torch.dtype:
        import torch

        return torch.int32

    def send_attention(
        self,
        connector: CAMAsyncAFDConnector,
        context: AFDTransferContext,
        hidden_states: Tensor,
        topk_ids: Tensor,
        topk_weights: Tensor,
        layout: CAMDispatchLayout | None,
    ) -> None:
        from afd_plugin.connectors.npu.async_cam_runtime.compact_payload import (
            _require_async_transfer_state,
        )
        from afd_plugin.connectors.npu.async_cam_runtime.io_log import log_cam_op_values

        states = _require_async_transfer_state(context)
        args = _compact_args(connector, states) | dict(
            x=hidden_states,
            expert_ids=topk_ids,
            max_seq_len=connector.max_num_batched_tokens,
            batch_size=states.batch_size,
            attn_rank_id=connector.world_rank,
            layer_index=states.layer_idx,
            tp_size=connector.tp_size,
            dynamic_quant=connector.dynamic_quant,
        )
        log_cam_op_values("afd_async_dispatch_send", "inputs", **args)
        self.dispatch((context, topk_ids, topk_weights), **args)

    def combine_attention(
        self,
        connector: CAMAsyncAFDConnector,
        ref_tensor: Tensor,
        ubatch_idx: int,
        context: AFDTransferContext | None,
    ) -> Tensor:
        from afd_plugin.connectors.npu.async_cam_runtime.compact_payload import (
            _require_async_transfer_state,
            _validate_topk_payload,
        )
        from afd_plugin.connectors.npu.async_cam_runtime.io_log import log_cam_op_values

        payload = self.pending_for(ubatch_idx)
        if payload is None:
            raise RuntimeError(
                "CAMAsyncAFDConnector recv_ffn_output is missing pending "
                "Attention metadata",
            )
        if context is not None and context is not payload[0]:
            raise RuntimeError(
                "CAMAsyncAFDConnector recv_ffn_output context does not match "
                "the next pending Attention dispatch",
            )
        context, topk_ids, topk_weights = payload

        states = _require_async_transfer_state(context)
        _validate_topk_payload(
            topk_ids,
            topk_weights,
            batch_size=states.batch_size,
            topk=states.topk,
        )
        placeholder = ref_tensor.new_empty((1,))
        args = _compact_args(connector, states) | dict(
            expand_x=placeholder,
            expert_ids=topk_ids,
            expert_scales=topk_weights,
            batch_size=states.batch_size,
            attn_rank_id=connector.world_rank,
        )
        log_cam_op_values("afd_async_combine_recv", "inputs", **args)
        output = self.combine(ubatch_idx, **args)
        log_cam_op_values("afd_async_combine_recv", "outputs", output=output)
        return output


class PushCAMSession(CompactCAMSession):
    """Push owns per-stage routing queues; FFN uses separate receive/send calls."""

    comm_id = CAM_COMM_ID
    signature_prefix = ""
    allow_row_slicing = False

    def __init__(self, dtype: torch.dtype, *, recovery: bool = False) -> None:
        self.dtype = dtype
        super().__init__(recovery=recovery)
        self.placeholder: Tensor | None = None
        self._shutdown_drained = False
        self.pending: dict[int, list[tuple[AFDTransferContext, Tensor, Tensor]]] = {}

    @property
    def has_pending_attention(self) -> bool:
        return bool(self.pending)

    def initialize(self, device: str, group_name: str, *, online: bool = False) -> None:
        import torch

        if self.recovery:
            # The native schema is fp16. Reserve one aligned int32 cancellation
            # word and finish zeroing it before any receiver can start polling.
            shape = (PUSH_CANCEL_FP16_ELEMENTS,)
            if online:
                # A resident DR can block a device fill on another stream.
                # Hold the pinned source through the same readiness fence.
                zero = torch.zeros(
                    (1,), dtype=torch.int32, device="cpu", pin_memory=True
                )
                self.comm_args = torch.empty(shape, dtype=torch.float16, device=device)
                self.comm_args.view(torch.int32).copy_(zero, non_blocking=True)
            else:
                self.comm_args = torch.zeros(shape, dtype=torch.float16, device=device)
            self._arm_cancel(device, self.comm_args.view(torch.int32), torch.int32)
            torch.npu.current_stream(device).synchronize()
        else:
            self.comm_args = torch.empty((1,), dtype=torch.float16, device=device)
        self.placeholder = torch.empty((1,), dtype=self.dtype, device=device)

    def check_receiver(self) -> None:
        """Wait inside the submission, then reject cancelled device output."""
        import torch

        if self.recovery:
            torch.npu.current_stream().synchronize()
            with self._condition:
                if self._stopped:
                    raise CAMReceiverStoppedError(self)

    def pending_for(
        self, stage: int
    ) -> tuple[AFDTransferContext, Tensor, Tensor] | None:
        queue = self.pending.get(stage)
        return queue[0] if queue else None

    def dispatch(
        self,
        payload: tuple[AFDTransferContext, Tensor, Tensor],
        **args: Tensor | int | str | None,
    ) -> None:
        import torch

        with self.submission() as admitted:
            if admitted:
                torch.ops.afd_ascend.afd_async_dispatch_send(**args)
            # Even a refused dispatch has a matching combine in this forward.
            self.pending.setdefault(payload[0].metadata.stage_idx, []).append(payload)

    def combine(self, stage: int, **args: Tensor | int | str | None) -> Tensor:
        import torch

        with self.submission() as admitted:
            if admitted:
                output = torch.ops.afd_ascend.afd_async_combine_recv(**args)
            else:
                output = cast("Tensor", args["expand_x"]).new_zeros(
                    (cast(int, args["batch_size"]), cast(int, args["hidden_size"]))
                )
            queue = self.pending[stage]
            queue.pop(0)
            if not queue:
                del self.pending[stage]
            return output

    def receive_ffn(
        self, connector: CAMAsyncAFDConnector, ubatch_idx: int, **kwargs: Any
    ) -> AFDA2FTransferPayload:
        import torch

        from afd_plugin.connectors.metadata import (
            AFDA2FTransferPayload,
            AFDTransferContext,
            AFDTransferMetadata,
        )
        from afd_plugin.connectors.npu.async_cam_runtime.compact_payload import (
            AFDAsyncTransferState,
        )
        from afd_plugin.connectors.npu.async_cam_runtime.io_log import log_cam_op_values

        batch_size = int(
            kwargs.get("batch_size", connector.max_num_batched_tokens) or 1
        )
        layer_idx = int(kwargs.get("layer_idx", 0) or 0)
        metadata = AFDTransferMetadata.create_ffn_metadata(
            layer_idx=layer_idx,
            stage_idx=ubatch_idx,
            seq_lens=[batch_size],
        )
        states = AFDAsyncTransferState(
            batch_size=batch_size,
            hidden_size=connector.hidden_size,
            topk=connector.topk,
            layer_idx=layer_idx,
        )
        context = AFDTransferContext(
            metadata=metadata,
            states=states,
        )
        placeholder = kwargs.get("placeholder", self.placeholder)
        args = _compact_args(connector, states) | dict(
            x=placeholder,
            max_seq_len=connector.max_num_batched_tokens,
            moe_rank_id=connector.world_rank,
            tp_size=connector.tp_size,
            dynamic_quant=connector.dynamic_quant,
        )
        log_cam_op_values("afd_async_dispatch_recv", "inputs", **args)
        if self.recovery and connector.graph_startup.graph_recovery:
            args["empty_layer_id"] = connector.graph_startup.warmup_layer_id
        with self.submission() as admitted:
            if not admitted:
                raise CAMReceiverStoppedError(self)
            outputs = torch.ops.afd_ascend.afd_async_dispatch_recv(**args)
            if not kwargs.get("capturing", False):
                self.check_receiver()
            hidden_states, dynamic_scales, batch_info, expert_token_nums = outputs
        log_cam_op_values(
            "afd_async_dispatch_recv",
            "outputs",
            hidden_states=hidden_states,
            dynamic_scales=dynamic_scales,
            batch_info=batch_info,
            expert_token_nums=expert_token_nums,
        )
        states.token_nums_rankid_layeridx = batch_info
        states.group_list = expert_token_nums
        states.dynamic_scales = dynamic_scales
        return AFDA2FTransferPayload(
            hidden_states=hidden_states,
            context=context,
        )

    def return_ffn(
        self,
        connector: CAMAsyncAFDConnector,
        ffn_output: Tensor,
        context: AFDTransferContext,
        **kwargs: Any,
    ) -> None:
        import torch

        from afd_plugin.connectors.npu.async_cam_runtime.compact_payload import (
            _require_async_transfer_state,
        )
        from afd_plugin.connectors.npu.async_cam_runtime.io_log import log_cam_op_values

        states = _require_async_transfer_state(context)
        token_nums_rankid_layeridx = states.token_nums_rankid_layeridx
        if token_nums_rankid_layeridx is None:
            token_nums_rankid_layeridx = kwargs.get("token_nums_rankid_layeridx")
        if token_nums_rankid_layeridx is None:
            raise RuntimeError(
                "AFD async CAM combine send requires "
                "TokenNums_Rankid_Layeridx from async_dispatch_recv",
            )
        args = _compact_args(connector, states) | dict(
            expand_x=ffn_output,
            batch_info=token_nums_rankid_layeridx,
            max_seq_len=connector.max_num_batched_tokens,
            moe_rank_id=connector.world_rank,
            tp_size=connector.tp_size,
        )
        log_cam_op_values("afd_async_combine_send", "inputs", **args)
        with self.submission() as admitted:
            if not admitted:
                raise CAMReceiverStoppedError(self)
            states.send_completion = torch.ops.afd_ascend.afd_async_combine_send(**args)

    def attention_step(self) -> AbstractContextManager[None]:
        return nullcontext()

    def discard_cancelled_attention(self) -> None:
        """Worker has joined execution, isolated outputs and synchronized the device."""
        with self._condition:
            self._require_cancelled_idle()
            self.pending.clear()

    def confirm_shutdown(self) -> None:
        """Only the Eager FFN owner calls this after join and device sync."""
        with self._condition:
            if not self._copy_issued or self._active:
                raise RuntimeError("Push shutdown has not drained")
            self._shutdown_drained = True

    def prepare_close(self, initialized: bool) -> None:
        if self.recovery:
            with self._condition:
                if self._active or (self._stopped and not self._shutdown_drained):
                    raise RuntimeError("Retain fenced or active Push session")
                self._stopped = True

    def release(self) -> None:
        super().release()
        self.placeholder = None
        self.pending.clear()


class PullCAMSession(CompactCAMSession):
    """One in-flight Attention window; FFN runs the native fused transaction."""

    requires_drain = True
    comm_id = PULL_COMM_ID
    allow_row_slicing = True

    def __init__(
        self,
        startup: AsyncCAMGraphStartup,
        topology: AFDAsyncTopology,
        *,
        hidden_size: int,
        topk: int,
        max_num_batched_tokens: int,
        tp_size: int,
        receive_capacity: int,
    ) -> None:
        super().__init__(recovery=startup.recovery)
        self.startup = startup
        self.max_num_batched_tokens = max_num_batched_tokens
        self.topk = topk
        self.tp_size = tp_size
        self.receive_capacity = receive_capacity
        # Recovery peers must agree on inbox support before creating a group.
        self.signature_prefix = "pull_v1:inbox:" if self.recovery else "pull_v1:"
        # Cam::Pull::InboxStride, checked independently by the native adapter.
        count_bytes = topology.ffn_size * topology.expert_per_rank * 8
        lines = (count_bytes + PULL_ALIGNMENT - 1) // PULL_ALIGNMENT
        self.inbox_stride = (
            PULL_HEADER_LINES + topology.ffn_size + lines
        ) * PULL_ALIGNMENT + max_num_batched_tokens // tp_size * topk * (
            hidden_size + PULL_ROW_PADDING
        )
        self._init_config = [
            max_num_batched_tokens // tp_size,
            hidden_size,
            topk,
            topology.ffn_size,
            topology.attn_size,
            topology.expert_per_rank,
            topology.world_rank,
            tp_size,
        ]
        self._pending: tuple[AFDTransferContext, Tensor, Tensor] | None = None
        self._ordered_tp = self.recovery and tp_size > 1
        self._fenced_payload: tuple[AFDTransferContext, Tensor, Tensor] | None = None
        self._defer_status = False
        self.receiver_finished = False
        self._idle_enabled = False
        self._drained = False

    @property
    def has_pending_attention(self) -> bool:
        return self._pending is not None

    def initialize(self, device: str, group_name: str) -> None:
        import torch

        config = self._init_config
        if self.startup.online_capable:
            config = [*config, self.inbox_stride]
        self.comm_args = torch.ops.afd_ascend.afd_mega_pull_init(
            torch.empty(1, dtype=torch.bfloat16, device=device),
            config,
            list(self.startup.plan.layer_ids),
            self.startup.session_epoch,
            group_name,
        )
        torch.npu.synchronize()
        self.check_pull_status()
        if self.startup.online_capable:
            stride = self.comm_args.view(torch.int64)[PULL_INBOX_STRIDE_INDEX]
            if int(stride.item()) != self.inbox_stride:
                raise RuntimeError("MegaPull recovery inbox was not initialized")
        if self.recovery:
            stop = self.comm_args.view(torch.int64)[
                PULL_STOP_INDEX : PULL_STOP_INDEX + 1
            ]
            self._arm_cancel(device, stop, torch.int64)
        self.startup.phase("pull-initialized")

    def pending_for(
        self, stage: int
    ) -> tuple[AFDTransferContext, Tensor, Tensor] | None:
        if self._pending is not None and self._pending[0].metadata.stage_idx == stage:
            return self._pending
        return None

    def dispatch(
        self,
        payload: tuple[AFDTransferContext, Tensor, Tensor],
        **args: Tensor | int | str | None,
    ) -> None:
        import torch

        if self._pending is not None:
            raise RuntimeError("Pull window is pending; finish Combine before Dispatch")
        # A launch can enqueue work before raising; retain ownership on failure.
        with self.submission() as admitted:
            if not admitted and not self._ordered_tp:
                raise CAMReceiverStoppedError(self)
            self._pending = payload
            if admitted:
                torch.ops.afd_ascend.afd_mega_dispatch_send(**args)

    def combine(self, stage: int, **args: Tensor | int | str | None) -> Tensor:
        import torch

        with self.submission() as admitted:
            if not admitted:
                if not self._ordered_tp:
                    raise CAMReceiverStoppedError(self)
                # Only the first refused Combine can own a published shard.
                # Keep its references through the device fence and retirement.
                # Later pairs are host-only, but still feed the real TP gather.
                if self._fenced_payload is None:
                    self._fenced_payload = self._pending
                self._pending = None
                return cast("Tensor", args["expand_x"]).new_zeros(
                    (cast(int, args["batch_size"]), cast(int, args["hidden_size"]))
                )
            output = torch.ops.afd_ascend.afd_mega_combine_recv(
                **args, max_seq_len=self.max_num_batched_tokens, tp_size=self.tp_size
            )
            if not self._defer_status:
                self.check_pull_status()
            self._pending = None
            return output

    @contextmanager
    def attention_step(self) -> Iterator[None]:
        previous = self._defer_status
        self._defer_status = True
        try:
            yield
            if not previous:
                self.check_pull_status()
        finally:
            self._defer_status = previous

    def receive_ffn(
        self, connector: CAMAsyncAFDConnector, ubatch_idx: int, **kwargs: Any
    ) -> AFDA2FTransferPayload:
        raise RuntimeError("Pull FFN receive/compute/send belongs to the Mega executor")

    def return_ffn(
        self,
        connector: CAMAsyncAFDConnector,
        ffn_output: Tensor,
        context: AFDTransferContext,
        **kwargs: Any,
    ) -> None:
        raise RuntimeError("Pull FFN receive/compute/send belongs to the Mega executor")

    def check_pull_status(self) -> None:
        import torch

        assert self.comm_args is not None
        # The model runner batches this fence outside the DBO receive hook.
        status = int(self.comm_args.view(torch.int64)[PULL_FAILURE_INDEX].item())
        if status == PULL_CANCELLED and self._stopped:
            if self._ordered_tp and self.startup.world_rank < self.startup.attn_size:
                # Native STOP produced a zero shard. Finish execute/sample
                # on every TP rank; the Worker isolates this step's output.
                return
            raise CAMReceiverStoppedError(self)
        if status:
            raise RuntimeError(f"AFD pull transaction failed with status {status}")

    def enable_pull_idle_returns(self) -> None:
        import torch

        assert self.comm_args is not None
        self.comm_args.view(torch.int64)[PULL_IDLE_BUDGET_INDEX].fill_(PULL_IDLE_SCANS)

    def pull_has_active_source(self) -> bool:
        import torch

        assert self.comm_args is not None
        return int(self.comm_args.view(torch.int64)[PULL_SOURCE_INDEX].item()) >= 0

    def discard_cancelled_attention(self) -> None:
        """A cancelled Combine may never consume its matching publication."""
        with self._condition:
            self._require_cancelled_idle()
            self._pending = None

    def validate_retirement(self) -> None:
        """After device sync, never reissue a fused launch against an old peer."""
        attention = self.startup.world_rank < self.startup.attn_size
        try:
            self.check_pull_status()
        except CAMReceiverStoppedError:
            # Only Attention's fenced Combine reports STOP as -10.
            if not attention:
                raise
        if not attention and self.pull_has_active_source():
            raise RuntimeError("Pull source still active at CAM retirement")

    def prepare_close(self, initialized: bool) -> None:
        if self.has_pending_attention:
            raise RuntimeError(
                "Pull dispatch is pending; retain communication resources"
            )
        if initialized:
            if self.startup.world_rank < self.startup.attn_size:
                self.close_attention()
            else:
                self.validate_shutdown()

    def release(self) -> None:
        super().release()
        self._pending = None
        self._fenced_payload = None

    def keep_serving(self, shutdown_requested: bool) -> bool:
        # Rank zero may have died. Only normal shutdown still needs pull_quiet.
        if self.recovery and not shutdown_requested:
            return True
        startup = self.startup
        assert startup._store is not None
        startup.check_failure()
        return not startup._store.check(
            startup._keys("pull_quiet", range(startup.attn_size))
        )

    def before_first_step(self) -> None:
        if not self._idle_enabled:
            self.enable_pull_idle_returns()
            self._idle_enabled = True

    def after_step(self) -> None:
        self.check_pull_status()

    def drain(self, run_one: Callable[[], None]) -> None:
        rounds = (
            self.max_num_batched_tokens * self.topk + self.receive_capacity - 1
        ) // self.receive_capacity
        for _ in range(rounds):
            if not self.pull_has_active_source():
                self._drained = True
                return
            run_one()
        if self.pull_has_active_source():
            raise RuntimeError("Pull source did not drain; retain resources")
        self._drained = True

    def finish_receiver(self) -> None:
        if self.receiver_finished:
            return
        if not self._drained:
            raise RuntimeError("Pull receiver has not drained; retain resources")
        startup = self.startup
        startup._wait(startup._keys("pull_quiet", range(startup.attn_size)))
        startup._publish("pull_stopped")
        self.receiver_finished = True

    def close_attention(self) -> None:
        startup = self.startup
        startup._publish("pull_quiet")
        startup._wait(
            startup._keys("pull_stopped", range(startup.attn_size, startup.world_size))
        )

    def validate_shutdown(self) -> None:
        if not self.receiver_finished or self.pull_has_active_source():
            raise RuntimeError("Pull receiver has not drained; retain resources")
        self.check_pull_status()
