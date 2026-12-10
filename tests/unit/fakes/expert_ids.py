# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU stand-in for the FFN's ``globalize_topk_ids`` Triton kernel.

The same rule in torch ops (vLLM's ``_globalize_recv_topk_idx`` with an
inactive id): CPU tests of the routed-experts FFN run on it, and
``tests/gpu`` checks the kernel against it.
"""

from __future__ import annotations

import torch


def globalize_topk_ids(
    local_ids: torch.Tensor,
    out: torch.Tensor,
    *,
    rank_expert_offset: int,
    num_local_experts: int,
    inactive_id: int = -1,
    psum_recv_per_rank: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out = local + offset`` for live routes, ``inactive_id`` elsewhere."""
    local = local_ids.long()
    valid = (local >= 0) & (local < num_local_experts)
    if psum_recv_per_rank is not None:
        rows = torch.arange(local.shape[0], device=local.device)
        valid &= (rows < psum_recv_per_rank[-1].long()).unsqueeze(1)
    out.copy_(torch.where(valid, local + rank_expert_offset, inactive_id))
    return out
