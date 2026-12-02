# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Single-window CAM handoff through the native DBO receive hook."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from vllm.v1.worker.ubatching import (
    dbo_enabled,
    dbo_maybe_run_recv_hook,
    dbo_register_recv_hook,
)

from afd_plugin.connectors import AFDConnectorBase, AFDTransferContext

if TYPE_CHECKING:
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_layout import (
        CAMDispatchLayout,
    )


def send_async_cam_remote_call(
    connector: AFDConnectorBase,
    hidden_states: torch.Tensor,
    context: AFDTransferContext,
    *,
    dispatch_layout: "CAMDispatchLayout | None" = None,
    topk_ids: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
) -> Callable[[], torch.Tensor]:
    """Send once and let the peer submit raw receive before its next send.

    The returned closure belongs to this call. Layout restoration, TP
    collectives and shared/HC/scaling remain with the resumed owner.
    """
    overlapping = dbo_enabled()
    if overlapping:
        dbo_maybe_run_recv_hook()
    connector.send_attn_output(
        hidden_states,
        context,
        dispatch_layout=dispatch_layout,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
    )
    owner_stage = context.metadata.stage_idx
    receive_started = False
    output: torch.Tensor | None = None

    def receive() -> torch.Tensor:
        nonlocal receive_started, output
        if not receive_started:
            receive_started = True
            output = connector.recv_ffn_output(
                ref_tensor=hidden_states, ubatch_idx=owner_stage, context=context
            )
        if output is None:
            raise RuntimeError("Async CAM receive failed; restart the A/F worker group")
        return output

    if overlapping:
        dbo_register_recv_hook(receive)
    return receive
