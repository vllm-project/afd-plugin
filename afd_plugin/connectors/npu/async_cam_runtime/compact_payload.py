# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Compact CAM transfer metadata and routing tensor validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from afd_plugin.connectors.metadata import AFDTransferContext, AFDTransferState

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(slots=True)
class AFDAsyncTransferState(AFDTransferState):
    """Routed activations, counts and untouched compact combine metadata."""

    batch_size: int = 1
    hidden_size: int = 1
    topk: int = 1
    layer_idx: int = 0
    token_nums_rankid_layeridx: Tensor | None = None
    group_list: Tensor | None = None
    dynamic_scales: Tensor | None = None
    send_completion: Tensor | None = None


def _require_async_transfer_state(
    context: AFDTransferContext,
) -> AFDAsyncTransferState:
    states = context.states
    if not isinstance(states, AFDAsyncTransferState):
        raise RuntimeError(
            "CAMAsyncAFDConnector requires AFDAsyncTransferState in the "
            "transfer context",
        )
    return states


def _validate_topk_payload(
    topk_ids: Tensor,
    topk_weights: Tensor | None,
    *,
    batch_size: int,
    topk: int,
) -> None:
    if tuple(topk_ids.shape) != (batch_size, topk):
        raise ValueError(
            f"topk_ids shape must match ({batch_size}, {topk}), got {topk_ids.shape!r}",
        )
    if topk_weights is None:
        raise ValueError("topk_weights is required")
    if tuple(topk_weights.shape) != (batch_size, topk):
        raise ValueError(
            "topk_weights shape must match "
            f"({batch_size}, {topk}), "
            f"got {topk_weights.shape!r}",
        )
