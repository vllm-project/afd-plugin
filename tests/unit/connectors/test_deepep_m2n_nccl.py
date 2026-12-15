# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Unit tests for the DeepEP M2N connector's NCCL transport (``nccl.py``).

Every rank's lane runs in one process on CPU tensors, joined by the loopback
communicator of ``tests.unit.fakes.nccl``: the tests check what each side
sends and receives (block sizes, ids, padding, the combine sum), not device
behavior, which ``tests/gpu/test_deepep_m2n_nccl_gpu.py`` covers.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from afd_plugin.connectors.gpu.deepep_m2n.layout import (  # noqa: E402
    ATTENTION_ROLE,
    FFN_ROLE,
)
from afd_plugin.connectors.gpu.deepep_m2n.nccl import (  # noqa: E402
    NcclLane,
    NcclTransport,
)
from afd_plugin.connectors.gpu.deepep_m2n.transport import (  # noqa: E402
    TokenCountsLane,
    load_transport,
)
from afd_plugin.connectors.metadata import FP8_BLOCK_SIZE, FP8_DTYPE  # noqa: E402
from tests.unit.fakes.nccl import LoopbackNetwork  # noqa: E402

HIDDEN = 256
TOP_K = 4
NUM_EXPERTS = 8
CPU = torch.device("cpu")


def _lanes(
    ffn_size: int, attn_size: int, *, fp8: bool = False
) -> tuple[list[NcclLane], list[NcclLane], LoopbackNetwork]:
    """FFN and Attention lanes of one communicator over ``[F0.., A0..]``."""
    network = LoopbackNetwork()
    ffn_peers = list(range(ffn_size))
    attention_peers = list(range(ffn_size, ffn_size + attn_size))

    def lane(role: str, role_rank: int, rank: int) -> NcclLane:
        return NcclLane(
            exchange=network.exchange(rank),
            role=role,
            role_rank=role_rank,
            ffn_peers=ffn_peers,
            attention_peers=attention_peers,
            num_experts=NUM_EXPERTS,
            hidden_size=HIDDEN,
            top_k=TOP_K,
            use_fp8_payload=fp8,
            device=CPU,
        )

    ffn = [lane(FFN_ROLE, f, f) for f in range(ffn_size)]
    attention = [lane(ATTENTION_ROLE, a, ffn_size + a) for a in range(attn_size)]
    return ffn, attention, network


def _inputs(tokens: int, seed: int, fp8: bool = False):
    """``source_dispatch`` arguments: rows, int32 global ids (distinct per
    token), fp32 weights, and FP8 scales for an FP8 payload."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, HIDDEN, generator=generator).to(torch.bfloat16)
    ids = torch.zeros((tokens, TOP_K), dtype=torch.int32)
    for token in range(tokens):
        ids[token] = torch.randperm(NUM_EXPERTS, generator=generator)[:TOP_K]
    weights = torch.rand(tokens, TOP_K, generator=generator)
    if not fp8:
        return x, ids, weights, None
    scale = torch.rand(tokens, HIDDEN // FP8_BLOCK_SIZE, generator=generator) + 0.5
    return x.float().to(FP8_DTYPE), ids, weights, scale


@pytest.mark.parametrize(
    "counts",
    [None, (3, 0), (5, 2)],
    ids=["bucket", "eager-one-empty", "eager-uneven"],
)
def test_round_trip_sums_every_ffn_rank_s_weighted_rows(counts):
    """2F2A: each FFN rank receives every Attention rank's tokens with its own
    experts as local slots; replies that weight each row by its local routes
    (and leave garbage in rows with none) combine on Attention to ``x`` times
    the token's total weight. With token counts (an eager stage) the blocks
    hold exactly the tokens; without, every block holds the bucket.

    Why: the combine adds every FFN rank's reply, so a row a rank must not
    answer has to arrive as zero; and both ends must size every transfer
    alike from host values alone.
    """
    bucket = 6
    tokens = counts or (4, 6)
    ffn, attention, network = _lanes(2, 2)
    inputs = [_inputs(n, seed) for seed, n in enumerate(tokens)]
    for lane in ffn + attention:
        if counts is not None:
            lane.use_token_counts(counts)

    for lane, (x, ids, weights, _) in zip(attention, inputs, strict=True):
        lane.source_dispatch(x, ids, weights, bucket=bucket)
    for lane in ffn:
        received = lane.worker_receive(bucket=bucket)
        rows = sum(counts) if counts is not None else 2 * bucket
        assert received.handle.recv_shape == (rows, HIDDEN)
        assert int(received.recv_token_count) == rows
        local = received.recv_topk_idx
        weight = (received.recv_topk_weights * (local >= 0)).sum(dim=1, keepdim=True)
        reply = (received.recv_x.float() * weight).to(torch.bfloat16)
        reply[weight.squeeze(1) == 0] = 7.0
        lane.worker_reply(reply, received.handle)
    combined = [lane.source_collect() for lane in attention]

    assert network.pending() == 0
    for out, (x, _, weights, _) in zip(combined, inputs, strict=True):
        expected = x.float() * weights.sum(dim=1, keepdim=True)
        torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_ffn_receives_rows_bit_exact_with_local_ids_and_padding(fp8):
    """1F2A with a bucket of 4: Attention rank 0 sends 3 tokens, rank 1 sends
    2. The FFN gets both blocks back to back at bucket size: the tokens bit
    for bit (FP8 bytes and scales), their ids as local slots, and padding rows
    with zero rows and only ``-1`` ids.

    Why: the experts read the rows in place and skip only ``-1`` routes, so
    padding must route nowhere and real rows must arrive unchanged.
    """
    ffn, attention, _ = _lanes(1, 2, fp8=fp8)
    inputs = [_inputs(3, 1, fp8), _inputs(2, 2, fp8)]
    for lane, (x, ids, weights, scale) in zip(attention, inputs, strict=True):
        lane.source_dispatch(x, ids, weights, scale, bucket=4)

    received = ffn[0].worker_receive(bucket=4)

    for block, (x, ids, weights, scale) in enumerate(inputs):
        rows = slice(4 * block, 4 * block + x.shape[0])
        pad = slice(4 * block + x.shape[0], 4 * (block + 1))
        assert received.recv_x.dtype == x.dtype
        assert torch.equal(received.recv_x[rows].view(torch.uint8), x.view(torch.uint8))
        assert torch.equal(received.recv_topk_idx[rows], ids)
        assert torch.equal(received.recv_topk_weights[rows], weights)
        assert bool((received.recv_topk_idx[pad] == -1).all())
        assert not bool(received.recv_x[pad].view(torch.uint8).any())
        if fp8:
            assert torch.equal(received.recv_scale[rows], scale)
    assert received.recv_scale is None or received.recv_scale.shape == (8, 2)


def test_second_ffn_rank_sees_only_its_experts_as_local_slots():
    """With 2 FFN ranks of 4 experts, FFN rank 1 maps global ids 4..7 to slots
    0..3 and every other id to ``-1``.

    Why: the FFN wires add the rank's first expert back to the local slots; an
    id of another rank that stayed non-negative would run the wrong expert.
    """
    ffn, attention, _ = _lanes(2, 1)
    ids = torch.tensor([[0, 4, 7, 3]], dtype=torch.int32)
    attention[0].source_dispatch(
        torch.ones(1, HIDDEN, dtype=torch.bfloat16),
        ids,
        torch.ones(1, TOP_K),
        bucket=1,
    )

    received = [lane.worker_receive(bucket=1) for lane in ffn]

    assert received[0].recv_topk_idx.tolist() == [[0, -1, -1, 3]]
    assert received[1].recv_topk_idx.tolist() == [[-1, 0, 3, -1]]


def test_token_counts_size_only_the_next_exchange():
    """Counts handed to a lane size one dispatch and its combine; the next
    dispatch uses the bucket again.

    Why: the connector hands counts only for eager stages; a CUDA-graph stage
    after them must keep the bucket its capture fixed.
    """
    ffn, attention, network = _lanes(1, 1)
    for lane in ffn + attention:
        lane.use_token_counts((2,))
    for bucket in (8, 8):
        attention[0].source_dispatch(*_inputs(2, 0)[:3], bucket=bucket)
        received = ffn[0].worker_receive(bucket=bucket)
        ffn[0].worker_reply(
            torch.zeros(received.handle.recv_shape, dtype=torch.bfloat16),
            received.handle,
        )
        attention[0].source_collect()

    rows = [rows for src, _, rows in network.sent if src == 1]
    assert rows[::3] == [2, 8]


def test_eager_stage_with_no_tokens_moves_nothing():
    """Counts of zero for every Attention rank: no transfer is issued, the
    FFN receives zero rows and Attention collects ``[0, hidden]``.

    Why: NCCL rejects nothing here, but every rank must skip the same empty
    transfers or the next exchange would match the wrong message.
    """
    ffn, attention, network = _lanes(2, 2)
    for lane in ffn + attention:
        lane.use_token_counts((0, 0))
    for lane in attention:
        lane.source_dispatch(*_inputs(0, 0)[:3], bucket=8)
    received = [lane.worker_receive(bucket=8) for lane in ffn]
    for lane, result in zip(ffn, received, strict=True):
        lane.worker_reply(
            torch.zeros(result.handle.recv_shape, dtype=torch.bfloat16),
            result.handle,
        )

    assert [lane.source_collect().shape for lane in attention] == [(0, HIDDEN)] * 2
    assert network.sent == []


@pytest.mark.parametrize(
    ("call", "message"),
    [
        ("too_many_tokens", "exceed the 2 rows"),
        ("dispatch_twice", "was not collected"),
        ("collect_first", "without a dispatch"),
        ("wrong_count_length", "token counts for 1 Attention ranks"),
        ("ffn_dispatch", "cannot run the attention side"),
    ],
)
def test_lane_misuse_raises(call, message):
    """Misuse fails loudly on the rank that makes it.

    Why: a rank that sent more rows than its peers expect, or skipped a
    combine, would hang or corrupt every later exchange.
    """
    ffn, attention, _ = _lanes(1, 1)
    lane = attention[0]
    x, ids, weights, _ = _inputs(3, 0)

    with pytest.raises((RuntimeError, ValueError), match=message):
        if call == "too_many_tokens":
            lane.source_dispatch(x, ids, weights, bucket=2)
        elif call == "dispatch_twice":
            lane.source_dispatch(x, ids, weights, bucket=4)
            lane.source_dispatch(x, ids, weights, bucket=4)
        elif call == "collect_first":
            lane.source_collect()
        elif call == "wrong_count_length":
            lane.use_token_counts((1, 2))
        else:
            ffn[0].source_dispatch(x, ids, weights, bucket=4)


def test_transport_is_registered_with_its_traits():
    """``transport: nccl`` loads the NCCL transport, which runs on SM80, takes
    any placement and receives token rows only, and its lanes take eager
    token counts.

    Why: the handshake reads these traits to accept an L4/A100 deployment and
    skip NVLink placement; the connector hands counts only to lanes that take
    them.
    """
    transport = load_transport("nccl")

    assert isinstance(transport, NcclTransport)
    assert transport.traits.min_compute_capability == (8, 0)
    assert not transport.traits.nvlink_placement
    assert not transport.traits.expert_major_receive
    assert isinstance(_lanes(1, 1)[0][0], TokenCountsLane)
