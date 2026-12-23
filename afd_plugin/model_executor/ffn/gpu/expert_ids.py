# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Global expert ids for the routed-experts FFN, as vLLM's DeepEP V2 receive.

``globalize_topk_ids`` is vLLM's ``_globalize_recv_topk_idx`` (vLLM fc695559,
``fused_moe/prepare_finalize/deepep_v2.py``) with an ``inactive_id`` and a
separate ``out`` buffer. Copied because that module imports ``deep_ep``,
which the FFN does not install.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

_BLOCK = 1024


@triton.jit
def _globalize_topk_ids_kernel(
    src_ptr,  # [N * topk] local expert slots, -1 = held elsewhere
    dst_ptr,  # [N * topk] global ids out (may alias src)
    psum_ptr,  # [psum_len] prefix sum of received rows; its last is live rows
    psum_len,
    rank_expert_offset,
    num_local_experts,
    inactive_id,
    n_elements,
    topk: tl.constexpr,
    has_psum: tl.constexpr,
    block: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * block + tl.arange(0, block)
    mask = offs < n_elements
    local = tl.load(src_ptr + offs, mask=mask, other=-1).to(tl.int64)
    valid = (local >= 0) & (local < num_local_experts)
    if has_psum:
        # The live row count is read on the device: CUDA-graph safe.
        num_valid = tl.load(psum_ptr + psum_len - 1)
        valid = valid & (offs // topk < num_valid)
    out = tl.where(valid, local + rank_expert_offset, inactive_id)
    tl.store(dst_ptr + offs, out.to(dst_ptr.dtype.element_ty), mask=mask)


def globalize_topk_ids(
    local_ids: torch.Tensor,
    out: torch.Tensor,
    *,
    rank_expert_offset: int,
    num_local_experts: int,
    inactive_id: int = -1,
    psum_recv_per_rank: torch.Tensor | None = None,
) -> torch.Tensor:
    """Write ``out[r, k] = local_ids[r, k] + rank_expert_offset`` for live
    routes, ``inactive_id`` for the rest.

    A route is live if its slot is in ``[0, num_local_experts)`` and its row
    is below ``psum_recv_per_rank[-1]`` (every row when ``None``). One launch,
    no host read, so CUDA-graph capturable.

    Args:
        local_ids: ``[N, K]`` int32 or int64 local slots, contiguous.
        out: ``[N, K]`` int32 or int64, contiguous; may be ``local_ids``.
        rank_expert_offset: Global id of this rank's first local expert.
        num_local_experts: Experts held by this rank.
        inactive_id: Id written for inactive routes and rows that are not
            live.
        psum_recv_per_rank: Device int32 prefix sum whose last element is
            the number of live rows.

    Returns:
        ``out``.
    """
    if local_ids.shape != out.shape:
        raise ValueError(
            f"ids {tuple(local_ids.shape)} and out {tuple(out.shape)} differ"
        )
    if not (local_ids.is_contiguous() and out.is_contiguous()):
        raise ValueError("globalize_topk_ids needs contiguous ids")
    if not local_ids.is_cuda:
        raise ValueError("globalize_topk_ids runs on CUDA tensors")
    if local_ids.numel() == 0:
        return out
    topk = local_ids.shape[1]
    n_elements = local_ids.numel()
    psum = local_ids if psum_recv_per_rank is None else psum_recv_per_rank
    _globalize_topk_ids_kernel[(triton.cdiv(n_elements, _BLOCK),)](
        local_ids,
        out,
        psum,
        psum.shape[0],
        rank_expert_offset,
        num_local_experts,
        inactive_id,
        n_elements,
        topk=topk,
        has_psum=psum_recv_per_rank is not None,
        block=_BLOCK,
    )
    return out


__all__ = ["globalize_topk_ids"]
