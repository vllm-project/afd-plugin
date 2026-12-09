# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Global expert ids for the routed-experts FFN, as vLLM's DeepEP V2 receive.

The transport returns local expert slots (``0 .. E_local - 1``, ``-1`` for an
expert on another rank) and leaves rows past the live count unspecified.
vLLM's ``DeepEPV2PrepareAndFinalize`` hands its experts global ids instead:
``_globalize_recv_topk_idx`` (vLLM v0.34.0,
``model_executor/layers/fused_moe/prepare_finalize/deepep_v2.py``) adds the
rank's expert offset to every live local id and writes ``-1`` elsewhere,
including every row at or past ``psum_recv_per_rank[-1]``.

``globalize_topk_ids`` applies the same rule. It writes into a separate
buffer (the transport's ids stay intact) and takes the id that marks an
inactive route: ``-1`` for kernels that accept padded rows, or a sentinel
expert that the caller's expert map sends to ``-1`` for kernels that need
every id to be a valid expert. vLLM's function cannot be imported: its module
imports ``deep_ep`` at load time, which the FFN does not install.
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
    if local_ids.numel() == 0:
        return out
    if not local_ids.is_cuda:
        return _globalize_topk_ids_torch(
            local_ids,
            out,
            rank_expert_offset=rank_expert_offset,
            num_local_experts=num_local_experts,
            inactive_id=inactive_id,
            psum_recv_per_rank=psum_recv_per_rank,
        )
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


def _globalize_topk_ids_torch(
    local_ids: torch.Tensor,
    out: torch.Tensor,
    *,
    rank_expert_offset: int,
    num_local_experts: int,
    inactive_id: int,
    psum_recv_per_rank: torch.Tensor | None,
) -> torch.Tensor:
    """The same rule in torch ops, for CPU tensors."""
    local = local_ids.long()
    valid = (local >= 0) & (local < num_local_experts)
    if psum_recv_per_rank is not None:
        rows = torch.arange(local.shape[0], device=local.device)
        valid &= (rows < psum_recv_per_rank[-1].long()).unsqueeze(1)
    out.copy_(torch.where(valid, local + rank_expert_offset, inactive_id))
    return out


__all__ = ["globalize_topk_ids"]
