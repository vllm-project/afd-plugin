# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Compute the shared expert and combine a matching routed reply."""

import torch

from .async_mega import HIDDEN, AsyncMegaBuffer, Ticket


def async_attn_recv(buffer: AsyncMegaBuffer, ticket: Ticket) -> torch.Tensor:
    state = buffer.attention_slot(ticket.slot)
    if state.pending is not ticket:
        raise RuntimeError("Stale, foreign or already consumed MegaMoE ticket")
    torch.npu.current_stream().wait_event(state.last)
    y = torch.empty((ticket.rows, HIDDEN), dtype=torch.bfloat16, device="npu")
    buffer.endpoint.recv(ticket.slot, ticket.tag, y)
    state.last = torch.npu.Event()
    state.last.record()
    state.rows = None
    state.pending = None
    state.producer = None
    return y
