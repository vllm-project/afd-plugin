# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# Description: Publish an Attention slot and track its outstanding ticket.
# Create: 2026-12-22
# Note: Adapted from DeepGEMM-Ascend. See SOURCE_NOTES.md for the upstream MIT notice.
# History: 2026-12-30 document AsyncMega source attribution.

"""Publish a filled DBO slot without waiting for an FFN peer."""

import torch

from .async_mega import AsyncMegaBuffer, Ticket


def async_attn_send(buffer: AsyncMegaBuffer, slot: int, layer: int) -> Ticket:
    state = buffer.attention_slot(slot)
    if state.pending is not None or state.rows is None:
        raise RuntimeError("Acquire the slot exactly once before sending")
    if not 0 <= layer < buffer.layers:
        raise ValueError("Layer outside the bound table")
    if torch.npu.current_stream().npu_stream != state.producer:
        raise RuntimeError("Send on the stream which acquired and filled this slot")
    ticket = Ticket(buffer.rank, slot, state.generation + 1, layer, state.rows)
    buffer.endpoint.send(slot, ticket.tag)
    state.generation = ticket.generation
    state.pending = ticket
    state.last = torch.npu.Event()
    state.last.record()
    return ticket
