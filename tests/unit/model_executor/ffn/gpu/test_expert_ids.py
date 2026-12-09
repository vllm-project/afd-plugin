# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU tests for the routed-experts FFN's local -> global expert ids.

The Triton kernel runs on GPU tensors only; ``tests/gpu`` checks it against
the torch rule tested here.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from afd_plugin.model_executor.ffn.gpu.expert_ids import (  # noqa: E402
    globalize_topk_ids,
)

# Slot 3 is beyond the 3 local experts: inactive like -1.
SLOTS = [[0, 2], [-1, 1], [1, 3], [2, 0]]


@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    ("live_rows", "inactive_id", "expected"),
    [
        (None, -1, [[3, 5], [-1, 4], [4, -1], [5, 3]]),
        (3, -1, [[3, 5], [-1, 4], [4, -1], [-1, -1]]),
        (3, 6, [[3, 5], [6, 4], [4, 6], [6, 6]]),
        (0, -1, [[-1, -1]] * 4),
    ],
    ids=["all-live", "padding-row", "sentinel", "none-live"],
)
def test_live_slots_get_the_rank_offset_and_the_rest_the_inactive_id(
    dtype, in_place, live_rows, inactive_id, expected
):
    """Live routes become ``slot + offset``; routes elsewhere, slots beyond
    the local experts and every route of a row at or past ``psum[-1]`` become
    the inactive id (``-1``, or the Standard wire's sentinel expert).

    Why: vLLM's DeepEP V2 rule; padding rows keep stale slots that would
    otherwise run as real tokens, and an out-of-range slot must never become
    another rank's expert.
    """
    local = torch.tensor(SLOTS, dtype=dtype)
    out = local if in_place else torch.empty(local.shape, dtype=torch.int32)
    psum = (
        None if live_rows is None else torch.tensor([1, live_rows], dtype=torch.int32)
    )

    result = globalize_topk_ids(
        local,
        out,
        rank_expert_offset=3,
        num_local_experts=3,
        inactive_id=inactive_id,
        psum_recv_per_rank=psum,
    )

    assert result is out
    assert out.tolist() == expected
    if not in_place:
        assert local.tolist() == SLOTS


def test_mismatched_shapes_are_rejected():
    with pytest.raises(ValueError, match="differ"):
        globalize_topk_ids(
            torch.zeros(2, 2, dtype=torch.int32),
            torch.zeros(2, 1, dtype=torch.int32),
            rank_expert_offset=0,
            num_local_experts=1,
        )
