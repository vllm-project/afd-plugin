# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Pack the current Attention microbatch into its own AsyncMega slot."""

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .ops import AsyncMegaBuffer, Ticket


def atten_send(
    activations: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    buffer: "AsyncMegaBuffer",
    slot: int,
    layer_index: int,
) -> "Ticket":
    import torch_npu

    from .ops import async_attn_send

    rows = activations.shape[0]
    inputs = buffer.acquire(slot, rows)
    # An empty CP member still publishes its lane to the same logical DP.
    if rows:
        quant, scale = torch_npu.npu_dynamic_mx_quant(
            activations.contiguous(), dst_type=torch.float8_e4m3fn
        )
        inputs.x.view(torch.uint8).copy_(quant.view(torch.uint8))
        inputs.x_sf.copy_(scale.contiguous().view(torch.int16).reshape_as(inputs.x_sf))
        inputs.topk_idx.copy_(topk_ids)
        inputs.topk_weights.copy_(topk_weights)
    return async_attn_send(buffer, slot, layer_index)
