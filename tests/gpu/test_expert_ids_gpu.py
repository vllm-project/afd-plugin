# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GPU test for the routed-experts FFN's local -> global expert ids.

The Triton kernel of ``globalize_topk_ids`` must follow vLLM's DeepEP V2 rule,
give the CPU unit tests' torch rule (``tests/unit/fakes/expert_ids.py``) for
every live-row count and id dtype, and run inside a CUDA graph with the live
count read on the device.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from afd_plugin.model_executor.ffn.gpu.expert_ids import (  # noqa: E402
    globalize_topk_ids,
)
from tests.unit.fakes.expert_ids import (  # noqa: E402
    globalize_topk_ids as globalize_topk_ids_reference,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]

NUM_LOCAL = 16
OFFSET = 32
ROWS, TOP_K = 3000, 8
# Slot 3 is beyond the 3 local experts: inactive like -1.
SLOTS = [[0, 2], [-1, 1], [1, 3], [2, 0]]


@pytest.mark.parametrize("in_place", [False, True])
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
    in_place, live_rows, inactive_id, expected
):
    """Live routes become ``slot + offset``; routes elsewhere, slots beyond
    the local experts and every route of a row at or past ``psum[-1]`` become
    the inactive id (``-1``, or the Standard wire's sentinel expert).

    Why: vLLM's DeepEP V2 rule; padding rows keep stale slots that would
    otherwise run as real tokens, and an out-of-range slot must never become
    another rank's expert.
    """
    local = torch.tensor(SLOTS, dtype=torch.int32, device="cuda")
    out = local if in_place else torch.empty_like(local)
    psum = (
        None
        if live_rows is None
        else torch.tensor([1, live_rows], dtype=torch.int32, device="cuda")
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


def _local_ids(dtype):
    generator = torch.Generator(device="cuda").manual_seed(0)
    # Slots in [-1, NUM_LOCAL + 2): inactive, live and out-of-range ids.
    return torch.randint(
        -1, NUM_LOCAL + 2, (ROWS, TOP_K), generator=generator, device="cuda"
    ).to(dtype)


@pytest.mark.parametrize(
    ("dtype", "live_rows", "inactive_id"),
    [
        (torch.int32, None, -1),
        (torch.int32, 0, -1),
        (torch.int32, 1777, -1),
        (torch.int64, None, -1),
        (torch.int64, 0, -1),
        (torch.int64, 1777, -1),
        (torch.int64, 1777, 64),
    ],
)
def test_triton_kernel_matches_the_torch_rule(dtype, live_rows, inactive_id):
    local = _local_ids(dtype)
    psum = (
        None
        if live_rows is None
        else torch.tensor([7, live_rows], dtype=torch.int32, device="cuda")
    )
    out = torch.empty((ROWS, TOP_K), dtype=torch.int32, device="cuda")
    expected = torch.empty_like(out)

    globalize_topk_ids(
        local,
        out,
        rank_expert_offset=OFFSET,
        num_local_experts=NUM_LOCAL,
        inactive_id=inactive_id,
        psum_recv_per_rank=psum,
    )
    globalize_topk_ids_reference(
        local,
        expected,
        rank_expert_offset=OFFSET,
        num_local_experts=NUM_LOCAL,
        inactive_id=inactive_id,
        psum_recv_per_rank=psum,
    )

    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_graph_replay_reads_the_live_count_on_the_device():
    """Why: decode steps replay CUDA graphs; the live count changes per step
    without a host read."""
    local = _local_ids(torch.int64)
    psum = torch.tensor([ROWS], dtype=torch.int32, device="cuda")
    out = torch.empty((ROWS, TOP_K), dtype=torch.int32, device="cuda")
    kwargs = {
        "rank_expert_offset": OFFSET,
        "num_local_experts": NUM_LOCAL,
        "psum_recv_per_rank": psum,
    }
    globalize_topk_ids(local, out, **kwargs)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        globalize_topk_ids(local, out, **kwargs)

    for live_rows in (ROWS, 10, 0):
        psum.fill_(live_rows)
        graph.replay()
        expected = torch.empty_like(out)
        globalize_topk_ids_reference(local, expected, **kwargs)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
