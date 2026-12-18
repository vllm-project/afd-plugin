# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# ruff: noqa: N803
# Triton specialization keywords must match the pinned upstream signature.
"""Keep the two possible predecessor sources separate in the V4.1 PCP kernel."""

from vllm.triton_utils import tl, triton
from vllm_ascend.ops.triton.compressor import compressor_triton
from vllm_ascend.ops.triton.compressor.compressor_triton import (
    _pooled_blocked as _upstream_pool,
)


# Upstream: vllm-ascend 7dcdb690, ops/triton/compressor/compressor_triton.py.
# The A5 compiler cannot lower a pointer selected between two allocations.
# The native C2 residual consists of exactly one predecessor and one local
# projection. Select the loaded FP32 values and retain the per-channel
# softmax. All other cases delegate to the upstream three-pass implementation.
# Signature unchanged. Remove when upstream lowers both addresses separately.
@triton.jit
def _pool_with_pcp_history(
    group_idx,
    start_pos,
    seg_row_base,
    cache_row,
    kv_ptr,
    score_ptr,
    cache_ptr,
    prev_rows_ptr,
    prev_row_idx,
    offs_h,
    CACHE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    RATIO: tl.constexpr,
    RATIO_PAD: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    HAS_RES,
    HAS_PREV_ROWS: tl.constexpr,
):
    # ### PATCH START: C2 PCP residual with separate GM sources.
    if HAS_PREV_ROWS and RATIO == 2:
        # The parent only passes HAS_PREV_ROWS=True for residual > 0.
        # At ratio two, the segment therefore begins on the second row.
        if prev_row_idx >= 0:
            prev = prev_rows_ptr + prev_row_idx * 2 * HEAD_DIM
            key0 = tl.load(prev + offs_h)
            score0 = tl.load(prev + HEAD_DIM + offs_h)
        else:
            slot = group_idx * 2 % CACHE_SIZE
            ring = cache_ptr + (cache_row * CACHE_SIZE + slot) * 2 * HEAD_DIM
            key0 = tl.load(ring + offs_h)
            score0 = tl.load(ring + HEAD_DIM + offs_h)
        key1 = tl.load(kv_ptr + seg_row_base * HEAD_DIM + offs_h)
        score1 = tl.load(score_ptr + seg_row_base * HEAD_DIM + offs_h)
        maximum = tl.maximum(score0, score1)
        e0 = tl.exp(score0 - maximum)
        e1 = tl.exp(score1 - maximum)
        denominator = e0 + e1
        return (e0 / denominator) * key0 + (e1 / denominator) * key1
    else:
        return _upstream_pool(
            group_idx,
            start_pos,
            seg_row_base,
            cache_row,
            kv_ptr,
            score_ptr,
            cache_ptr,
            prev_rows_ptr,
            prev_row_idx,
            offs_h,
            CACHE_SIZE,
            HEAD_DIM,
            RATIO,
            RATIO_PAD,
            CHUNK_ROWS,
            HAS_RES,
            HAS_PREV_ROWS,
        )
    # ### PATCH END


def install_pa_compressor() -> None:
    """Install before the PA worker first specializes the native pool kernel."""
    compressor_triton._pooled_blocked = _pool_with_pcp_history
