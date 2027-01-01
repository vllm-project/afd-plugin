# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# Description: Consume a matching ticket and release the Attention slot after reduction.
# Create: 2026-12-22
# Note: Adapted from DeepGEMM-Ascend. See SOURCE_NOTES.md for the upstream MIT notice.
# History: 2026-12-30 document AsyncMega source attribution.

"""Compute the shared expert and combine a matching routed reply."""

import torch

from .async_mega import AsyncMegaBuffer, Ticket


def async_attn_recv(buffer: AsyncMegaBuffer, ticket: Ticket) -> torch.Tensor:
    state = buffer.attention_slot(ticket.slot)
    if state.pending is not ticket:
        raise RuntimeError("Stale, foreign or already consumed MegaMoE ticket")
    torch.npu.current_stream().wait_event(state.last)
    y = torch.empty(
        (ticket.rows, buffer.shape.hidden), dtype=torch.bfloat16, device="npu"
    )
    buffer.endpoint.recv(ticket.slot, ticket.tag, y)
    state.last = torch.npu.Event()
    state.last.record()
    state.rows = None
    state.pending = None
    state.producer = None
    return y
