# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Optional single-thread MRV2 scheduler for the V4.1 DA decode pair.

Two stackful coroutines keep the original nn.Module calls, static tensors,
CAM receive closures and graph guards alive at the regular DBO yield site.
Only the submitter runs Python. Device-side stream waits remain in CAM.
"""

from __future__ import annotations

import logging
import os
import threading
from contextvars import copy_context
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from greenlet import GreenletExit, getcurrent, greenlet
from vllm.config import set_current_vllm_config
from vllm.forward_context import override_forward_context
from vllm.v1.worker import ubatching
from vllm.v1.worker.dp_utils import skip_dp_coordination
from vllm.v1.worker.gpu.ubatch_utils import merge_ubatch_outputs, slice_model_inputs
from vllm.v1.worker.workspace import use_workspace_lane
from vllm_ascend.ascend_forward_context import override_mrv2_in_profile_run

from afd_plugin.compat.patches.npu.mrv2_ubatching import (
    NPUUBatchContext,
    use_npu_ubatch_contexts,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.ubatch_utils import UBatchState

    from afd_plugin.model_executor.models.npu.v41_decode_graph import V41DecodeStage
    from afd_plugin.model_executor.models.npu.v41_pd_graph import V41PDDecodeStage
    from afd_plugin.v1.worker.npu.ubatch_runner import NPUUBatchRunner

_PAIR = 2


class _OrderedContext(NPUUBatchContext):
    def after_dispatch(self, stage: int, layer: int) -> None:
        """Keep CAM's receive closure on the owner stack during peer dispatch."""
        self._suspend((stage, layer))
        self.update_stream(self.current_stream)

    # Upstream UBatchContext._cpu_yield (62d4bc3c) hands off via OS events.
    # Preserve its context, stream and wake checks. Only the scheduler may
    # resume a child. Native yield_ restores its NPU stream and vLLM stream TLS.
    def _cpu_yield(self):
        # ### PATCH START: suspend at the existing DS/shared -> CR boundary.
        self._suspend(self)
        # ### PATCH END: suspend at the existing DS/shared -> CR boundary.

    def _suspend(self, marker: _OrderedContext | tuple[int, int]) -> None:
        self._check_cancelled()
        assert ubatching.forward_context._forward_context is self.forward_context
        assert ubatching.current_stream() == self.current_stream
        assert not self.cpu_wait_event.is_set()
        if self.current_stream != self.compute_stream or self.recv_hook is not None:
            raise RuntimeError("Ordered DA requires independent windows on compute")
        getcurrent().parent.switch(marker)
        self._check_cancelled()
        self._restore_context()


def _run_child(ctx: _OrderedContext, model: Any, inputs: dict[str, Any]) -> Any:
    # Both native contexts are already registered. The parent device is
    # selected and no OS thread needs to enter the native startup barrier.
    ctx._check_cancelled()
    ctx._restore_context()
    ctx.update_stream(ctx.compute_stream)
    output = model(**inputs)
    ctx.maybe_run_recv_hook()
    return output


def _submit_pair(
    contexts: list[_OrderedContext],
    model: Any,
    inputs: list[dict[str, Any]],
    layers: int,
    pair_dispatch: bool,
) -> list[Any]:
    """Optionally suspend both sends before replaying either shared graph."""
    registry = ubatching._THREAD_ID_TO_CONTEXT
    active = ubatching._CURRENT_CONTEXTS
    owner = threading.get_ident()
    tasks = []
    for ctx, kwargs in zip(contexts, inputs, strict=True):
        task = greenlet(partial(_run_child, ctx, model, kwargs))
        task.gr_context = copy_context()
        tasks.append(task)

    metadata = [
        ctx.forward_context.additional_kwargs["afd_metadata"] for ctx in contexts
    ]
    if pair_dispatch and any(m.after_cam_dispatch is not None for m in metadata):
        raise RuntimeError("Nested paired CAM dispatch is unsupported")
    active[:_PAIR] = contexts
    try:
        for ctx in contexts:
            ctx.forward_context.additional_kwargs["afd_ordered_da"] = True
        if pair_dispatch:
            for ctx, child in zip(contexts, metadata, strict=True):
                child.after_cam_dispatch = ctx.after_dispatch
        # A switch runs through DS/shared, or from CR through the next
        # DS/shared. In particular, DS(A,n+1) still precedes CR(B,n).
        for layer in range(layers):
            if pair_dispatch:
                for stage, task in enumerate(tasks):
                    registry[owner] = stage
                    marker = task.switch()
                    if task.dead or marker != (stage, layer):
                        raise RuntimeError(
                            f"Expected CAM dispatch for stage {stage} layer {layer}"
                        )
            for stage, task in enumerate(tasks):
                registry[owner] = stage
                yielded = task.switch()
                if task.dead or yielded is not contexts[stage]:
                    raise RuntimeError(
                        f"Ordered DA stage {stage} missing yield at layer {layer}"
                    )
        outputs = []
        for stage, task in enumerate(tasks):
            registry[owner] = stage
            output = task.switch()
            if not task.dead or isinstance(output, GreenletExit):
                raise RuntimeError(f"Ordered DA stage {stage} did not drain")
            outputs.append(output)
            active[stage] = None
        return outputs
    except BaseException:
        # CAM/KV may have side effects. Poison the same barrier as threaded
        # DBO and unwind suspended stacks *without* issuing a receive or retry.
        contexts[0].ready_barrier.abort()
        for ctx, task in zip(contexts, tasks, strict=True):
            if task:  # True only for started, suspended greenlets.
                registry[owner] = ctx.id
                ctx._restore_context()
                ctx.update_stream(ctx.current_stream)
                try:
                    task.throw(GreenletExit)
                except BaseException:
                    logging.getLogger(__name__).exception("DA peer unwind failed")
        raise
    finally:
        if pair_dispatch:
            for child in metadata:
                child.after_cam_dispatch = None
        for ctx in contexts:
            ctx.forward_context.additional_kwargs.pop("afd_ordered_da", None)
        registry.pop(owner, None)
        active[:_PAIR] = [None, None]
        contexts[0].update_stream(contexts[0].compute_stream)


class OrderedSubmit:
    """One submitter per runner. Never hold a model continuation across steps."""

    def __init__(self, config: VllmConfig, *, pair_dispatch: bool = False) -> None:
        self.layers = int(config.model_config.hf_text_config.num_hidden_layers)
        if self.layers <= 0 or config.parallel_config.num_ubatches != _PAIR:
            raise ValueError("Ordered DA requires two stages and a nonempty model")
        self.reported = False
        self.reported_single = False
        self.pair_dispatch = pair_dispatch

    def run_single(
        self,
        runner: NPUUBatchRunner,
        model: Any,
        model_inputs: dict[str, Any],
        state: UBatchState,
        views: tuple[dict[str, Any], ...],
    ) -> Any:
        """Execute the entire live DA batch on the parent stream and window zero."""
        (fc,) = state.forward_contexts
        (part,) = state.slices
        (view,) = views
        extra = fc.additional_kwargs
        meta = extra["afd_metadata"]
        if (
            fc.ubatch_idx != 0
            or meta.stage_idx != 0
            or meta.num_stages != 1
            or meta.after_cam_dispatch is not None
            or ubatching._THREAD_ID_TO_CONTEXT
            or any(ctx is not None for ctx in ubatching._CURRENT_CONTEXTS)
            or (
                runner.device.index is not None
                and torch.npu.current_device() != runner.device.index
            )
        ):
            raise RuntimeError("Single DA requires an isolated stage zero")
        if not self.reported_single:
            logging.getLogger(__name__).warning(
                "V4.1 single DA submit active layers=%d rows=%d worker=%d",
                self.layers,
                part.token_slice.stop,
                os.getpid(),
            )
            self.reported_single = True
        inputs = slice_model_inputs(model_inputs, part.token_slice) | view
        with (
            torch.inference_mode(),
            override_forward_context(fc),
            runner.sm_control,
            set_current_vllm_config(runner.vllm_config),
            override_mrv2_in_profile_run(False),
            skip_dp_coordination(),
            use_workspace_lane(0),
        ):
            # No peer thread and no continuation. A failed send or KV write
            # must propagate to the runner and must never be replayed eagerly.
            extra["afd_single_da"] = True
            try:
                return model(**inputs)
            finally:
                extra.pop("afd_single_da", None)

    @staticmethod
    def admits(
        state: UBatchState, stages: tuple[V41DecodeStage | V41PDDecodeStage, ...]
    ) -> bool:
        # A padding-only child can lack a live graph. Let native MRV2 handle
        # that pair before any child starts. Never replay a partially run step.
        if (
            len(stages) != _PAIR
            or len(state.slices) != _PAIR
            or len(state.forward_contexts) != _PAIR
        ):
            return False
        for i, (fc, stage) in enumerate(
            zip(state.forward_contexts, stages, strict=True)
        ):
            if fc.additional_kwargs.get("afd_v41_decode_stage") is not stage:
                return False
            metadata = fc.additional_kwargs["afd_metadata"]
            if stage.index != i or fc.ubatch_idx != i or metadata.stage_idx != i:
                raise RuntimeError("Ordered DA requires matching stage-local windows")
            if not metadata.connector.allows_overlapping_attention_windows:
                # A negotiated shared window is valid for threaded DBO only.
                return False
        return True

    def run(
        self,
        runner: NPUUBatchRunner,
        model: Any,
        model_inputs: dict[str, Any],
        state: UBatchState,
        views: tuple[dict[str, Any], ...],
    ) -> Any:
        # vLLM 62d4bc3c UBatchRunner.begin_capturable_run, eager case only.
        # Enter common OS-thread scopes once. Per-stage contextvars are copied
        # from this isolated scope and forward context is restored every turn.
        if ubatching._THREAD_ID_TO_CONTEXT or any(
            ctx is not None for ctx in ubatching._CURRENT_CONTEXTS
        ):
            raise RuntimeError("Nested ordered DBO submission is unsupported")
        if (
            runner.device.index is not None
            and torch.npu.current_device() != runner.device.index
        ):
            raise RuntimeError("Ordered DA submitter is on the wrong device")

        if not self.reported:
            logging.getLogger(__name__).warning(
                "AFD_V41_P27_ORDERED_SUBMIT active layers=%d thread=%d "
                "paired_ds=%s worker=%d",
                self.layers,
                threading.get_native_id(),
                self.pair_dispatch,
                os.getpid(),
            )
            self.reported = True
        with (
            torch.inference_mode(),
            override_forward_context(None),
            runner.sm_control,
            use_npu_ubatch_contexts(_OrderedContext),
            set_current_vllm_config(runner.vllm_config),
            override_mrv2_in_profile_run(False),
            skip_dp_coordination(),
            use_workspace_lane(0),
        ):
            contexts = ubatching.make_ubatch_contexts(
                num_micro_batches=_PAIR,
                comm_stream=runner.comm_stream,
                compute_stream=torch.npu.current_stream(),
                forward_contexts=state.forward_contexts,
                ready_barrier=runner.ready_barrier,
                token_offsets=[s.token_slice.start for s in state.slices],
            )
            inputs = [
                slice_model_inputs(model_inputs, s.token_slice) | view
                for s, view in zip(state.slices, views, strict=True)
            ]
            outputs = _submit_pair(
                contexts, model, inputs, self.layers, self.pair_dispatch
            )
        return merge_ubatch_outputs(outputs)
