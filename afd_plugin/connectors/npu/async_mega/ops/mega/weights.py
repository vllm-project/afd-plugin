# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# Description: Pack routed and shared expert weights and scales for AsyncMega.
# Create: 2026-12-22
# Note: Adapted from DeepGEMM-Ascend. See SOURCE_NOTES.md for the upstream MIT notice.
# History: 2026-12-30 document AsyncMega source attribution.

import torch

from .. import _C

BLOCK_N = _C._mega_moe_block_n


def _transform_weight_nz(t: torch.Tensor) -> torch.Tensor:
    # FP4 uses 16 packed bytes per K32 group; FP8 uses 32
    shape = t.shape
    num_packed_cols = 16 if t.dtype == torch.int8 else 32
    blocks = t.view(torch.uint8).reshape(
        *shape[:-2], shape[-2], shape[-1] // num_packed_cols, num_packed_cols
    )
    return blocks.transpose(-3, -2).contiguous().view(shape).view(t.dtype)


def _interleave_weights(t: torch.Tensor) -> torch.Tensor:
    # Gate/up pairs occupy one BLOCK_N block in both weight data and scale factors
    assert t.dim() in (2, 3)
    dtype = t.dtype
    if dtype == torch.float8_e4m3fn:
        t = t.view(torch.uint8)
    *batch, n, k = t.shape
    half = n // 2
    gran = BLOCK_N // 2
    assert n % 2 == 0 and half % gran == 0
    num_n_blocks = half // gran
    gate = t[..., :half, :].reshape(*batch, num_n_blocks, gran, k)
    up = t[..., half:, :].reshape(*batch, num_n_blocks, gran, k)
    return (
        torch.stack((gate, up), dim=-3)
        .reshape(*batch, num_n_blocks, BLOCK_N, k)
        .view(dtype)
    )


def _reshape_weights(t: torch.Tensor) -> torch.Tensor:
    assert t.dim() in (2, 3)
    *batch, n, k = t.shape
    assert n % BLOCK_N == 0
    return t.reshape(*batch, n // BLOCK_N, BLOCK_N, k)


def _scale_fp4_weight_sf(sf: torch.Tensor) -> torch.Tensor:
    # Compensate once for internal FP4 dequantization dividing values by 64.
    exponent_bias = 6
    max_finite_exponent = 254
    exponent = sf.view(torch.uint8)
    valid = (exponent <= max_finite_exponent - exponent_bias) | (exponent == 255)
    if not valid.all().item():
        raise ValueError("FP4 weight scale exponent must be 0..248 or 255")
    # Exponent 0 represents 2^-127; only 255 is a special value
    exponent = torch.where(exponent == 255, exponent, exponent + exponent_bias)
    return exponent.contiguous().view(torch.int16)


def transform_weights_for_mega_moe(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    activation: str = "swiglu",
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Transform routed FP4 or shared FP8 (weight, scale) pairs"""
    assert activation == "swiglu", (
        f"Only `swiglu` activation is supported, got `{activation}`"
    )
    assert isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple), (
        "Ascend MegaMoE requires FP4/FP8 weight-scale pairs"
    )
    assert len(l1_weights) == len(l2_weights) == 2
    l1_w, l1_sf = l1_weights
    l2_w, l2_sf = l2_weights
    assert l1_w.shape[:-2] == l1_sf.shape[:-2] and l1_w.size(-2) == l1_sf.size(-2)
    assert l2_w.shape[:-2] == l2_sf.shape[:-2] and l2_w.size(-2) == l2_sf.size(-2)
    assert l1_w.dtype == l2_w.dtype
    assert l1_w.dtype in (torch.int8, torch.float8_e4m3fn)
    assert l1_sf.dtype == l2_sf.dtype == torch.int16
    assert l1_w.size(-1) * (2 if l1_w.dtype == torch.int8 else 1) == l1_sf.size(-1) * 64
    assert l2_w.size(-1) * (2 if l2_w.dtype == torch.int8 else 1) == l2_sf.size(-1) * 64
    l1_w = _interleave_weights(l1_w)
    l1_sf = _interleave_weights(l1_sf).transpose(-1, -2).contiguous()
    l2_w = _reshape_weights(l2_w)
    l2_sf = _reshape_weights(l2_sf).transpose(-1, -2).contiguous()
    l1_w, l2_w = _transform_weight_nz(l1_w), _transform_weight_nz(l2_w)
    if l1_w.dtype == torch.int8:
        l1_sf = _scale_fp4_weight_sf(l1_sf)
        l2_sf = _scale_fp4_weight_sf(l2_sf)
    return (l1_w, l1_sf), (l2_w, l2_sf)
