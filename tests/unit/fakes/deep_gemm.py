# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU stand-in for the DeepGEMM entry points the routed-experts FFN calls.

DeepGEMM runs on SM90+ only. ``CPUDeepGemm`` implements the contracts of the
grouped path (vLLM's ``m_grouped_fp8_gemm_nt_contiguous`` with the psum
layout, ``silu_mul_per_token_group_quant_fp8_colmajor``,
``silu_mul_quant_fp8_packed_triton`` and ``per_token_group_quant_fp8``) in
fp32, losslessly: "quantized" activations keep their fp32 values with unit
scales, so tests compare against an fp32 reference exactly. It checks what
the FFN composes around the kernels (group ends, alignment, routing-weight
placement, SM90 MN-major vs SM100 contiguous fp32 scales, fallback); the
kernels themselves are checked on a GPU in ``tests/gpu``.

Like DeepGEMM, the GEMM finds each group's first row from the process-wide M
alignment (``mk_alignment_scope``), not from an argument.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from tests.unit.fakes.weights import dequantize_fp8_block128, dequantize_fp8_rows

DEEP_GEMM_M_ALIGNMENT = 128
SM90_FAMILY = 90


def group_row_ranges(expert_ends: torch.Tensor, alignment: int) -> list[range]:
    """Live rows of each group in DeepGEMM's psum layout: group ``g`` starts
    at the previous group's end rounded up to ``alignment``."""
    ranges = []
    end = 0
    for next_end in expert_ends.tolist():
        start = -(-end // alignment) * alignment
        ranges.append(range(start, next_end))
        end = next_end
    return ranges


def _unit_scales(num_rows: int, num_groups: int) -> torch.Tensor:
    """``[rows, groups]`` ones, MN-major as DeepGEMM lays scales out."""
    return torch.ones(num_groups, num_rows).t()


class CPUDeepGemm:
    """The DeepGEMM entry points, in fp32 on CPU, recording what ran."""

    def __init__(
        self,
        *,
        ue8m0: bool = False,
        scale_format: Any = None,
        capability_family: int = SM90_FAMILY,
    ) -> None:
        self.ue8m0 = ue8m0
        self.scale_format = scale_format
        self.capability_family = capability_family
        # DeepGEMM's process-wide M alignment (BLOCK_M cap).
        self.alignment = DEEP_GEMM_M_ALIGNMENT
        self.calls: list[str] = []
        self.quantize_kwargs: list[dict[str, Any]] = []

    def m_grouped_fp8_gemm_nt_contiguous(
        self,
        a: tuple[torch.Tensor, torch.Tensor],
        b: tuple[torch.Tensor, torch.Tensor],
        out: torch.Tensor,
        expert_ends: torch.Tensor,
        use_psum_layout: bool = False,
    ) -> None:
        assert use_psum_layout, "the routed-experts FFN passes the psum layout"
        self.calls.append("grouped_gemm")
        if self.capability_family == 100:
            # DeepGEMM's SM100 psum UE8M0 packer requires the fp32 SFA to be a
            # contiguous [rows, K/128] matrix (smxx_layout.hpp
            # ``num_sf_batches == 1 and batched_sf.is_contiguous()``).
            assert a[1].is_contiguous(), "SM100 SFA must be contiguous"
            assert a[1].ndim == 2
        x = dequantize_fp8_rows(*a)
        weights = dequantize_fp8_block128(*b)
        for expert, rows in enumerate(group_row_ranges(expert_ends, self.alignment)):
            out[rows.start : rows.stop] = (
                x[rows.start : rows.stop] @ weights[expert].T
            ).to(out.dtype)

    def silu_mul_per_token_group_quant_fp8_colmajor(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        use_ue8m0: bool,
        group_size: int,
        expert_ends: torch.Tensor,
        expert_alignment: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.calls.append("silu_mul")
        gate, up = input.float().chunk(2, dim=-1)
        activated = torch.nn.functional.silu(gate) * up
        return activated, _unit_scales(
            activated.shape[0], output.shape[1] // group_size
        )

    def silu_mul_quant_fp8_packed_triton(
        self,
        input: torch.Tensor,
        output_q: torch.Tensor,
        group_size: int,
        expert_ends: torch.Tensor,
        expert_alignment: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.calls.append("silu_mul_packed")
        gate, up = input.float().chunk(2, dim=-1)
        activated = torch.nn.functional.silu(gate) * up
        return activated, _unit_scales(
            activated.shape[0], output_q.shape[1] // group_size
        )

    def per_token_group_quant_fp8(
        self, x: torch.Tensor, group_size: int, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.quantize_kwargs.append(kwargs)
        return x.float(), _unit_scales(x.shape[0], x.shape[1] // group_size)

    @contextmanager
    def mk_alignment_scope(self, value: int) -> Iterator[None]:
        previous, self.alignment = self.alignment, value
        try:
            yield
        finally:
            self.alignment = previous

    def install(self, monkeypatch: pytest.MonkeyPatch, module: ModuleType) -> None:
        """Stand in for DeepGEMM, its scale recipe and the configured device
        in ``module``, which imported them by name."""
        for name in (
            "m_grouped_fp8_gemm_nt_contiguous",
            "silu_mul_per_token_group_quant_fp8_colmajor",
            "silu_mul_quant_fp8_packed_triton",
            "per_token_group_quant_fp8",
            "mk_alignment_scope",
        ):
            monkeypatch.setattr(module, name, getattr(self, name))
        monkeypatch.setattr(
            module,
            "get_mk_alignment_for_contiguous_layout",
            lambda: [self.alignment, self.alignment],
        )
        monkeypatch.setattr(module, "is_deep_gemm_e8m0_used", lambda: self.ue8m0)
        monkeypatch.setattr(
            module,
            "current_platform",
            SimpleNamespace(
                is_device_capability_family=lambda family: (
                    family == self.capability_family
                )
            ),
        )
        scale_format = self.scale_format or module.DeepGemmQuantScaleFMT.FLOAT32
        monkeypatch.setattr(
            module.DeepGemmQuantScaleFMT,
            "from_oracle",
            staticmethod(lambda: scale_format),
        )
