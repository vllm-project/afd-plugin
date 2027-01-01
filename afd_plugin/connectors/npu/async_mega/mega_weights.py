# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Prepare routed and shared projections for the same ordered layer bank."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .mega_layers import LayerWeights

ACL_FORMAT_ND = 2


def _scale_pairs(scale: torch.Tensor) -> torch.Tensor:
    """Preserve both adjacent E8M0 exponents in each int16 lane."""
    if scale.shape[-1] != 2 or scale.element_size() != 1:
        raise ValueError("Expected pairs of group-32 E8M0 scales")
    return scale.contiguous().view(torch.int16).squeeze(-1)


def convert_shared_weights(shared: torch.nn.Module) -> LayerWeights:
    """Native MXFP8 linear layers store transposed weights and paired scales."""
    from .ops import transform_weights_for_mega_moe

    def projection(linear):
        w = linear.weight.detach().transpose(0, 1)
        sf = linear.weight_scale.detach().transpose(0, 1)
        if w.dtype != torch.float8_e4m3fn or w.ndim != 2:
            raise ValueError("AsyncMega requires one MXFP8 shared expert")
        return w.contiguous(), _scale_pairs(sf)

    return transform_weights_for_mega_moe(
        projection(shared.gate_up_proj), projection(shared.down_proj)
    )


def convert_expert_weights(
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    scale1: torch.Tensor,
    scale2: torch.Tensor,
    *,
    hidden: int,
    intermediate: int,
) -> LayerWeights:
    """Recover packed FP4 bytes from native NZ before the single DG transform."""
    import torch_npu

    from .ops import transform_weights_for_mega_moe

    local = weight1.shape[0]

    def projection(weight, scale, n, k):
        if weight.shape != (local, n, k // 2) or weight.dtype != torch.uint8:
            raise ValueError("Unexpected packed FP4 expert storage")
        if scale.shape != (local, n, k // 64, 2):
            raise ValueError("Expected output-major paired E8M0 scales")
        dense = torch_npu.npu_format_cast(
            weight, ACL_FORMAT_ND, input_dtype=torch_npu.float4_e2m1fn_x2
        )
        return dense.contiguous().view(torch.int8), _scale_pairs(scale)

    return transform_weights_for_mega_moe(
        projection(weight1, scale1, 2 * intermediate, hidden),
        projection(weight2, scale2, hidden, intermediate),
    )


def pack_layer_weights(weights: Mapping[int, LayerWeights]) -> list[LayerWeights]:
    """Order the layer bank without copying its backing tensors."""
    if not weights or min(weights) < 0:
        raise ValueError("Mega requires nonempty, nonnegative layer IDs")
    ordered = [weights[layer] for layer in sorted(weights)]
    if any(
        len(layer) != 2 or any(len(pair) != 2 for pair in layer) for layer in ordered
    ):
        raise ValueError("Mega requires two weight/scale pairs per layer")
    return ordered
