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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    generator = torch.Generator().manual_seed(
        seed + 1000003 * layer + 1009 * expert + 17 * projection
    )
    # Different powers of two in every group exercise E8M0 indexing as well
    # as expert/layer selection. The logical matrix is output-major [N, K].
    scales = torch.randint(120, 124, (rows, columns // 32), generator=generator)
    if precision == "mxfp4":
        codes = torch.randint(0, 16, (rows, columns), generator=generator)
        magnitude = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        values = magnitude[codes % 8] * torch.where(codes < 8, 1.0, -1.0)
        stored = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    else:
        values = torch.randn(rows, columns, generator=generator)
        stored = values.to(torch.float8_e4m3fn)
        values = stored.float()
    expanded = torch.pow(2.0, scales.float() - 127).repeat_interleave(32, dim=1)
    return (
        stored,
        scales.to(torch.uint8).reshape(rows, columns // 64, 2),
        values * expanded,
    )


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


def mxfp8_roundtrip(values: torch.Tensor) -> torch.Tensor:
    """Group-32 E4M3 with E8M0 scale, saturation and round-to-nearest-even.

    ComputeMaxExp/ComputeScale use the maximum exponent, rather than ceil of
    max_abs / 448. For finite normal values the scale is 2**(floor(log2(max))-8).
    Values near the upper end of that exponent bin can saturate at 448.
    Arithmetic is expressed independently here; no device quantizer is called.
    """
    import torch

    blocks = values.float().reshape(-1, 32)
    maximum = blocks.abs().amax(dim=-1, keepdim=True)
    exponent = (torch.floor(torch.log2(maximum.clamp_min(2.0**-126))) - 8).clamp(
        min=-127
    )
    scale = torch.pow(2.0, exponent)
    quantized = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (quantized.float() * scale).reshape_as(values)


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

    Both use exactly decoded weights. The contract also includes dispatch MXFP8,
    BF16 GMM1 output, BF16 activation, activation MXFP8, BF16 GMM2 output and
    BF16 final combine. Routing weights are applied in FP32 after GMM2, matching
    the harness's non-prefetch, unquantized-combine configuration.
    """
    import torch

    ideal = torch.zeros(x.shape[0], hidden)
    result = torch.zeros_like(ideal)
    quantized_x = mxfp8_roundtrip(x)
    for expert in ids.unique().tolist():
        rows, slots = torch.where(ids == expert)
        _, _, w1 = expert_weight(
            seed=seed,
            layer=layer,
            expert=expert,
            projection=1,
            rows=2 * intermediate,
            columns=hidden,
            precision=precision,
        )
        _, _, w2 = expert_weight(
            seed=seed,
            layer=layer,
            expert=expert,
            projection=2,
            rows=hidden,
            columns=intermediate,
            precision=precision,
        )
        gate, up = (x[rows].float() @ w1.T).chunk(2, dim=-1)
        gate = gate.clamp(max=clamp)
        activated = torch.nn.functional.silu(gate) * up.clamp(-clamp, clamp)
        contribution = (activated @ w2.T) * scores[rows, slots, None]
        ideal.index_add_(0, rows, contribution)

        gate, up = (quantized_x[rows] @ w1.T).bfloat16().float().chunk(2, dim=-1)
        activated = (
            torch.nn.functional.silu(gate.clamp(max=clamp)) * up.clamp(-clamp, clamp)
        ).bfloat16()
        expert_output = (mxfp8_roundtrip(activated) @ w2.T).bfloat16().float()
        result.index_add_(0, rows, expert_output * scores[rows, slots, None])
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
