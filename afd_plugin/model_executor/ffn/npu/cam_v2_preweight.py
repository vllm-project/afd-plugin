# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Apply CAM route weights over the physical groups materialized by DispatchRecv."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton
import triton.language as tl

if TYPE_CHECKING:
    import torch


@triton.jit
def _preweight(
    result,
    weights,
    groups,
    output,
    capacity,
    experts: tl.constexpr,
    hidden: tl.constexpr,
    column_block: tl.constexpr,
    expert_block: tl.constexpr,
    row_block: tl.constexpr,
):
    expert = tl.arange(0, expert_block)
    counts = tl.load(groups + expert, mask=expert < experts, other=0)
    used = tl.minimum(tl.sum(counts, axis=0), capacity).to(tl.int32)
    columns = tl.arange(0, column_block)
    part = tl.program_id(0)
    parts = tl.num_programs(0)
    for start in range(part * row_block, used, parts * row_block):
        row = start + tl.arange(0, row_block)
        offset = row[:, None] * hidden + columns[None, :]
        live = row < used
        valid = live[:, None] & (columns[None, :] < hidden)
        activation = tl.load(result + offset, mask=valid, other=0).to(tl.float32)
        scale = tl.load(weights + row, mask=live, other=0)
        tl.store(output + offset, activation * scale[:, None], mask=valid)


def apply_route_weights(
    result: torch.Tensor,
    weights: torch.Tensor,
    groups: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Multiply in FP32 and write BF16 with the same rounding as the eager path."""
    rows, hidden = result.shape
    rows_per_block = 2
    parts = min(64, triton.cdiv(rows, rows_per_block))
    _preweight[(parts,)](
        result,
        weights,
        groups,
        output,
        rows,
        groups.numel(),
        hidden,
        triton.next_power_of_2(hidden),
        triton.next_power_of_2(groups.numel()),
        rows_per_block,
    )
