# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Async Mega dispatch payload building contracts."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from afd_plugin.connectors.npu.async_mega import dispatch  # noqa: E402


@pytest.mark.parametrize(
    "sp,tp_size,rank,expected_slice,padded",
    [
        (False, 2, 1, slice(3, 6), 6),
        (False, 1, 0, slice(0, 5), 5),
        (True, 2, 1, slice(0, 5), 5),
    ],
)
def test_layout_shards_only_replicated_tokens(
    sp, tp_size, rank, expected_slice, padded
):
    layout = dispatch.mega_dispatch_layout(
        5, use_sequence_parallel=sp, tp_rank=rank, tp_size=tp_size
    )
    assert layout.padded_tokens == padded
    assert layout.local_token_slice == expected_slice
    assert layout.requires_tp_all_gather == (not sp and tp_size > 1)


@pytest.mark.parametrize("inputs_are_local", [False, True])
def test_plain_payload_pads_padding_rows_with_distinct_route_ids(inputs_are_local):
    # 5 real tokens over TP2 pad to 6; rank1's slice (rows 3..5) holds the pad row.
    layout = dispatch.plain_tp_layout(parent_tokens=5, tp_rank=1, tp_size=2)
    hidden = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    weights = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    ids = torch.zeros((5, 2), dtype=torch.int32)

    rows = slice(3, None) if inputs_are_local else slice(None)
    payload = dispatch.build_mega_dispatch_payload(
        hidden[rows],
        weights[rows],
        ids[rows],
        layout,
        inputs_are_local=inputs_are_local,
    )

    assert payload.topk_ids.shape == (3, 2)
    # The pad row must carry arange(top_k) so each route maps to a distinct slot.
    assert torch.equal(payload.topk_ids[2], torch.arange(2, dtype=torch.int32))
    # Real rows keep their (zeroed) route ids.
    assert torch.equal(payload.topk_ids[:2], torch.zeros((2, 2), dtype=torch.int32))
    torch.testing.assert_close(payload.hidden_states[:2], hidden[3:])
    torch.testing.assert_close(payload.topk_weights[:2], weights[3:])
    assert payload.topk_weights[-1].count_nonzero() == 0


def test_plain_payload_sequence_parallel_passes_through():
    hidden = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    weights = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    ids = torch.ones((3, 2), dtype=torch.int32)

    layout = dispatch.mega_dispatch_layout(
        3,
        use_sequence_parallel=True,
        tp_rank=0,
        tp_size=1,
    )
    payload = dispatch.build_mega_dispatch_payload(hidden, weights, ids, layout)

    assert payload.layout.padded_tokens == 3
    assert payload.topk_ids is ids
