# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Unit tests for the DeepEP M2N NCCL transport (``nccl.py``).

Purpose: the lanes send and receive the right blocks (sizes, ids, padding,
combine sum). Every rank's lane runs in one process on CPU tensors over the
loopback in ``tests.unit.fakes.nccl``.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.device_allocator.alloc_conf import ALLOC_CONF_ENV_VARS  # noqa: E402

from afd_plugin.connectors.gpu.deepep_m2n import nccl  # noqa: E402
from afd_plugin.connectors.gpu.deepep_m2n.layout import (  # noqa: E402
    ATTENTION_ROLE,
    FFN_ROLE,
    role_world_layout,
)
from afd_plugin.connectors.gpu.deepep_m2n.nccl import (  # noqa: E402
    NcclLane,
    NcclTransport,
    pynccl_unavailable_reason,
)
from afd_plugin.connectors.gpu.deepep_m2n.network import (  # noqa: E402
    NetworkConfig,
    flat_network_plan,
)
from afd_plugin.connectors.gpu.deepep_m2n.transport import (  # noqa: E402
    LaneBuildContext,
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
    """``source_dispatch`` arguments: rows, distinct global ids, weights and,
    for FP8, scales."""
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
    """Purpose: 2A2F: combine should return ``x`` times each token's total
    weight. For bucket-sized or exact eager blocks, rows that an FFN rank does
    not own should be zeroed regardless of the input."""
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
    """Purpose: 2A1F: the FFN should receive rows and FP8 scales bit for bit,
    with ids as local slots. Padding rows should be zero with only ``-1``
    ids."""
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
    """Purpose: 1A2F: FFN rank 1 should map global ids 4..7 to slots 0..3,
    and every other id to ``-1``."""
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
    """Purpose: token counts should size only the next dispatch and its
    combine; the exchange after that should use the bucket."""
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


def test_token_counts_are_refused_during_a_cuda_graph_capture(monkeypatch):
    """Purpose: handing eager token counts while a CUDA graph is capturing
    should raise and leave the lane unchanged, so the captured exchange keeps
    the bucket its peers replay with instead of capture-time counts."""
    ffn, attention, network = _lanes(1, 1)
    monkeypatch.setattr(nccl.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(nccl.torch.cuda, "is_current_stream_capturing", lambda: True)

    for lane in ffn + attention:
        with pytest.raises(RuntimeError, match="during a CUDA-graph capture"):
            lane.use_token_counts((2,))

    monkeypatch.setattr(nccl.torch.cuda, "is_current_stream_capturing", lambda: False)
    attention[0].source_dispatch(*_inputs(2, 0)[:3], bucket=8)
    ffn[0].worker_receive(bucket=8)
    assert [rows for src, _, rows in network.sent if src == 1][0] == 8


def test_eager_stage_with_no_tokens_moves_nothing():
    """Purpose: an eager stage with no tokens on any rank should issue no
    transfer, and Attention should collect ``[0, hidden]``."""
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
    """Purpose: lane misuse (too many tokens, out-of-order calls, wrong
    counts, wrong role) should raise on the rank that makes it."""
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
    """Purpose: ``transport: nccl`` should load ``NcclTransport`` with SM80,
    any-placement and token-major traits, and its lanes should take token
    counts."""
    transport = load_transport("nccl")

    assert isinstance(transport, NcclTransport)
    assert transport.traits.min_compute_capability == (8, 0)
    assert not transport.traits.nvlink_placement
    assert not transport.traits.expert_major_receive
    assert isinstance(_lanes(1, 1)[0][0], TokenCountsLane)


class _Group:
    """The ``rank()``/``size()`` of one rank's CPU group."""

    def __init__(self, rank: int, size: int) -> None:
        self._rank, self._size = rank, size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def _build_context(rank: int, ffn_size: int, attn_size: int) -> LaneBuildContext:
    world = ffn_size + attn_size
    return LaneBuildContext(
        group=_Group(rank, world),  # type: ignore[arg-type]
        num_lanes=2,
        transport_layout=role_world_layout(ffn_size, attn_size),
        network_plan=flat_network_plan(world, NetworkConfig()),
        ffn_ranks=ffn_size,
        attention_ranks=attn_size,
        num_experts=NUM_EXPERTS,
        hidden_size=HIDDEN,
        top_k=TOP_K,
        capacity_tokens_per_rank=8,
        expert_alignment=1,
        token_major=True,
        use_fp8_payload=False,
        num_sms=0,
        num_qps=0,
        cpu_timeout_s=0,
        gpu_timeout_s=0,
    )


DISABLED = "VLLM_DISABLE_PYNCCL is set"
ENABLED = "expandable_segments:True"


@pytest.mark.parametrize(
    ("reasons", "named"),
    [
        ((None, None, DISABLED, DISABLED), ["attention rank 0", "attention rank 1"]),
        ((DISABLED, DISABLED, None, None), ["ffn rank 0", "ffn rank 1"]),
        ((DISABLED,) * 4, ["ffn rank 0", "attention rank 1"]),
        (
            (None, None, None, "the NCCL library does not load (x)"),
            ["attention rank 1"],
        ),
    ],
    ids=["attention-off", "ffn-off", "both-off", "one-rank-no-library"],
)
def test_every_rank_fails_before_any_communicator_without_pynccl(
    reasons, named, monkeypatch
):
    """Purpose: when any rank cannot run PyNCCL, every rank of a 2A2F world
    should fail ``build_lanes`` naming the ranks without it, and none should
    create a communicator (where its peers would wait forever)."""
    records = [
        nccl.StartupReasons(pynccl=reason, expandable_segments=False)
        for reason in reasons
    ]
    created = []
    monkeypatch.setattr(nccl, "gather_startup_reasons", lambda group: records)
    monkeypatch.setattr(
        nccl, "new_communicator", lambda group, device: created.append(group)
    )

    for rank in range(4):
        with pytest.raises(RuntimeError, match="needs PyNCCL on every rank") as error:
            NcclTransport().build_lanes(_build_context(rank, 2, 2))
        for name in named:
            assert name in str(error.value)

    assert created == []


@pytest.mark.parametrize(
    ("expandable_rank", "named"),
    [(1, "ffn rank 1"), (2, "attention rank 0")],
    ids=["ffn", "attention"],
)
def test_one_rank_with_expandable_segments_fails_every_rank(
    expandable_rank, named, monkeypatch
):
    """Purpose: with PyNCCL working and ``expandable_segments:True`` on one
    rank of a 2A2F world, FFN or Attention, every rank should fail
    ``build_lanes`` naming that rank only, and none should create a
    communicator: its first exchange could otherwise hang with no error."""
    monkeypatch.setattr(nccl, "pynccl_unavailable_reason", lambda: None)

    def gather(group):
        """Each rank's record, read from that rank's live allocator."""
        records = []
        for rank in range(group.size()):
            monkeypatch.setattr(
                nccl,
                "expandable_segments_enabled",
                lambda enabled=rank == expandable_rank: enabled,
            )
            records.append(nccl.local_startup_reasons())
        return records

    created = []
    monkeypatch.setattr(nccl, "gather_startup_reasons", gather)
    monkeypatch.setattr(
        nccl, "new_communicator", lambda group, device: created.append(group)
    )

    for rank in range(4):
        with pytest.raises(
            RuntimeError, match="cannot run with expandable_segments:True"
        ) as error:
            NcclTransport().build_lanes(_build_context(rank, 2, 2))
        message = str(error.value)
        assert message.endswith(f"on: {named}")

    assert created == []


@pytest.mark.parametrize(
    ("live", "env", "expected"),
    [
        (True, {}, True),
        (False, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, False),
        (None, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, True),
        (
            None,
            {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512," + ENABLED},
            True,
        ),
        (
            None,
            {
                "PYTORCH_ALLOC_CONF": "expandable_segments:False",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
            False,
        ),
        (None, {}, False),
    ],
    ids=[
        "live-on",
        "live-off-wins-over-env",
        "env-cuda-var",
        "env-among-others",
        "env-generic-var-takes-precedence",
        "unset",
    ],
)
def test_expandable_segments_reads_the_live_allocator_then_the_environment(
    live, env, expected, monkeypatch
):
    """Purpose: a rank should report the allocator's live
    ``expandable_segments`` setting, including a runtime write, and only when
    that cannot be read the environment in torch's precedence
    (``PYTORCH_ALLOC_CONF`` before ``PYTORCH_CUDA_ALLOC_CONF``)."""
    for name in ALLOC_CONF_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(nccl, "expandable_segments_enabled", lambda: live)

    assert nccl.uses_expandable_segments() is expected


def test_pynccl_reason_reports_the_disable_switch_and_a_missing_library(
    monkeypatch,
):
    """Purpose: a rank should report ``VLLM_DISABLE_PYNCCL`` and an NCCL
    library that does not load as reasons, and nothing when PyNCCL works."""

    class _Library:
        def __init__(self) -> None:
            raise OSError("libnccl.so.2: cannot open")

    monkeypatch.setenv("VLLM_DISABLE_PYNCCL", "1")
    assert pynccl_unavailable_reason() == DISABLED

    monkeypatch.setenv("VLLM_DISABLE_PYNCCL", "0")
    monkeypatch.setattr(nccl, "NCCLLibrary", lambda: None)
    assert pynccl_unavailable_reason() is None

    monkeypatch.setattr(nccl, "NCCLLibrary", _Library)
    assert "libnccl.so.2: cannot open" in str(pynccl_unavailable_reason())
