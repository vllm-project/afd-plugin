# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GPU test for the routed-experts FFN's local -> global expert ids.

The Triton kernel of ``globalize_topk_ids`` must give the torch rule's ids
(tested on the CPU in ``tests/unit``) for every live-row count, inactive id
and id dtype, and must run inside a CUDA graph with the live count read on
the device.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from afd_plugin.model_executor.ffn.gpu.expert_ids import (  # noqa: E402
    _globalize_topk_ids_torch,
    globalize_topk_ids,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA GPU"
)

NUM_LOCAL = 16
OFFSET = 32
ROWS, TOP_K = 3000, 8


def _local_ids(dtype):
    generator = torch.Generator(device="cuda").manual_seed(0)
    # Slots in [-1, NUM_LOCAL + 2): inactive, live and out-of-range ids.
    return torch.randint(
        -1, NUM_LOCAL + 2, (ROWS, TOP_K), generator=generator, device="cuda"
    ).to(dtype)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("live_rows", [None, 0, 1, 1777, ROWS])
@pytest.mark.parametrize("inactive_id", [-1, 64])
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
    _globalize_topk_ids_torch(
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
        _globalize_topk_ids_torch(local, expected, inactive_id=-1, **kwargs)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
