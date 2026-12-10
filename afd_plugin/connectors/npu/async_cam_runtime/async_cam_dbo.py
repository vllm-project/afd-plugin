# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CAM handoff with receive hooks for shared windows and direct DA receives."""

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
    """Send once and keep the receive closure attached to its source stage.

    A shared window needs the peer receive hook before a second send. With
    separate DA windows, each stage can post and receive from its own window.
    """
    needs_peer_receive = dbo_enabled()
    if needs_peer_receive:
        from afd_plugin.connectors.npu.async_cam import CAMAsyncAFDConnector

        needs_peer_receive = not (
            isinstance(connector, CAMAsyncAFDConnector)
            and connector.allows_overlapping_attention_windows
        )
    if needs_peer_receive:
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

    if needs_peer_receive:
        dbo_register_recv_hook(receive)
    return receive
