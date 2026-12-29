# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Generate reproducible Mega inputs and independent numerical references.
# Create: 2026-12-01
# Note: Reference arithmetic does not call Mega kernels or weight conversion helpers.
# History: 2026-12-01 create
"""Logical CPU weights and weighted expert output, independent of NZ storage."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def expert_weight(
    *,
    seed: int,
    layer: int,
    expert: int,
    projection: int,
    rows: int,
    columns: int,
    precision: str,
    decode: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    generator = torch.Generator().manual_seed(
        seed + 1000003 * layer + 1009 * expert + 17 * projection
    )
    # Different powers of two in every group exercise E8M0 indexing as well
    # as expert/layer selection. The logical matrix is output-major [N, K].
    scales = torch.randint(120, 124, (rows, columns // 32), generator=generator)
    packed_sf = scales.to(torch.uint8).reshape(rows, columns // 64, 2)
    if precision == "mxfp4":
        # Two independent E2M1 codes per byte, low nibble first.
        stored = torch.randint(
            256, (rows, columns // 2), dtype=torch.uint8, generator=generator
        )
    else:
        stored = torch.randn(rows, columns, generator=generator).to(torch.float8_e4m3fn)
    if not decode:
        return stored, packed_sf, torch.empty(0)
    if precision == "mxfp4":
        magnitude = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        lookup = torch.cat((magnitude, -magnitude))
        codes = torch.stack((stored & 15, stored >> 4), dim=-1)
        values = lookup[codes.long()].reshape(rows, columns)
    else:
        values = stored.float()
    values.view(rows, -1, 32).mul_(torch.pow(2.0, scales.float() - 127).unsqueeze(-1))
    return stored, packed_sf, values


def request(
    *,
    seed: int,
    rank: int,
    iteration: int,
    tokens: int,
    hidden: int,
    experts: int,
    top_k: int,
    routing: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    generator = torch.Generator().manual_seed(seed + 7919 * rank + 101 * iteration)
    x = (torch.randn(tokens, hidden, generator=generator) * 0.25).bfloat16()
    if routing == "hotspot":
        ids = torch.arange(top_k).repeat(tokens, 1)
    else:
        ids = torch.rand(tokens, experts, generator=generator).topk(top_k).indices
    weights = torch.rand(tokens, top_k, generator=generator)
    weights = weights / weights.sum(dim=1, keepdim=True) * 1.5
    return x, ids.int(), weights


def mxfp8(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepGEMM E4M3 blocks of 32 with power-of-two scales rounded up."""
    import torch

    blocks = values.float().reshape(-1, 32)
    maximum = blocks.abs().amax(dim=-1, keepdim=True)
    exponent = torch.ceil(torch.log2(maximum.clamp_min(1e-4) / 448))
    quantized = (blocks / torch.exp2(exponent)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return quantized.reshape_as(values), (exponent + 127).to(torch.uint8)


def mxfp8_roundtrip(values: torch.Tensor) -> torch.Tensor:
    import torch

    quantized, scales = mxfp8(values)
    blocks = quantized.float().reshape(-1, 32)
    return (blocks * torch.exp2(scales.float() - 127)).reshape_as(values)


def references(
    x: torch.Tensor,
    ids: torch.Tensor,
    scores: torch.Tensor,
    *,
    seed: int,
    layer: int,
    hidden: int,
    intermediate: int,
    precision: str,
    clamp: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the quantized-contract oracle and higher-precision FP32 oracle.

    Routed experts apply the weight before MXFP8 quantization of the
    SwiGLU output. The unweighted shared expert uses FP8 weights. Accumulate
    BF16 projection outputs in FP32 before the final BF16 cast.
    """
    import torch

    ideal = torch.zeros(x.shape[0], hidden)
    result = torch.zeros_like(ideal)
    quantized_x = mxfp8_roundtrip(x)
    # Use a synthetic ID only in the reference for the shared expert.
    ids = torch.cat((ids, ids.new_full((len(x), 1), -1)), dim=1)
    scores = torch.cat((scores, scores.new_ones((len(x), 1))), dim=1)
    for expert in ids.unique().tolist():
        rows, slots = torch.where(ids == expert)
        _, _, w1 = expert_weight(
            seed=seed,
            layer=layer,
            expert=expert,
            projection=1,
            rows=2 * intermediate,
            columns=hidden,
            precision="mxfp8" if expert == -1 else precision,
        )
        _, _, w2 = expert_weight(
            seed=seed,
            layer=layer,
            expert=expert,
            projection=2,
            rows=hidden,
            columns=intermediate,
            precision="mxfp8" if expert == -1 else precision,
        )
        gate, up = (x[rows].float() @ w1.T).chunk(2, dim=-1)
        gate = gate.clamp(max=clamp)
        activated = torch.nn.functional.silu(gate) * up.clamp(-clamp, clamp)
        contribution = (activated @ w2.T) * scores[rows, slots, None]
        ideal.index_add_(0, rows, contribution)

        gate, up = (quantized_x[rows] @ w1.T).bfloat16().float().chunk(2, dim=-1)
        activated = (
            torch.nn.functional.silu(gate.clamp(max=clamp)) * up.clamp(-clamp, clamp)
        ) * scores[rows, slots, None]
        expert_output = (mxfp8_roundtrip(activated) @ w2.T).bfloat16().float()
        result.index_add_(0, rows, expert_output)
    return result.bfloat16().float(), ideal


def error_metrics(
    actual: torch.Tensor,
    expected: torch.Tensor,
) -> dict[str, float | bool]:
    import torch

    if actual.shape != expected.shape:
        raise ValueError(f"output shape {actual.shape} differs from {expected.shape}")
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    if not finite:
        return {"finite": False}
    if not actual.numel():
        return {
            "finite": True,
            "max_abs": 0.0,
            "relative_l2": 0.0,
            "normalized_peak_error": 0.0,
            "error_l2": 0.0,
            "reference_l2": 0.0,
            "reference_peak": 0.0,
        }
    delta = actual.float() - expected.float()
    norm = float(expected.float().norm())
    error_norm = float(delta.norm())
    maximum = float(delta.abs().max())
    peak = float(expected.abs().max())
    return {
        "finite": True,
        "max_abs": maximum,
        "relative_l2": error_norm / max(norm, 1e-30),
        "normalized_peak_error": maximum / max(peak, 1e-30),
        "error_l2": error_norm,
        "reference_l2": norm,
        "reference_peak": peak,
    }


def compare(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    relative_l2: float,
    peak_error: float,
    atol: float,
) -> dict[str, float | bool]:
    metrics = error_metrics(actual, expected)
    if not metrics["finite"]:
        return {"passed": False, **metrics}
    l2_ok = (
        metrics["error_l2"]
        <= relative_l2 * metrics["reference_l2"] + atol * expected.numel() ** 0.5
    )
    peak_ok = metrics["max_abs"] <= peak_error * metrics["reference_peak"] + atol
    return {"passed": l2_ok and peak_ok, **metrics}
