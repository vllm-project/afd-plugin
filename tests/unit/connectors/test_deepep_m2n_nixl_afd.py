# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The NIXL AFD transport builds an AFD-mode ``ElasticBuffer`` per lane from the
context and runs one exchange at a time on each lane."""

from __future__ import annotations

import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from afd_plugin.connectors.gpu.deepep_m2n.layout import (  # noqa: E402
    ATTENTION_ROLE,
    FFN_ROLE,
    RankPlacement,
    TransportLayout,
    plan_transport_layout,
)
from afd_plugin.connectors.gpu.deepep_m2n.transport import (  # noqa: E402
    NIXL_AFD_TRANSPORT_TRAITS,
    LaneBuildContext,
    load_transport,
)

NIXL_AFD_MODULE = "afd_plugin.connectors.gpu.deepep_m2n.nixl_afd"
STORE = object()
HIDDEN = 256  # NIXL's AFD mode needs a multiple of 256
TOPK_IDX_T = torch.int64  # NIXL's default build (`compiled.cuh:38`)
# Role world F0 F1 A0 A1 A2 A3; host letters are NVLink domains.
ROLE_WORLD = [(FFN_ROLE, 0), (FFN_ROLE, 1)] + [(ATTENTION_ROLE, r) for r in range(4)]
# NIXL's BF16 replies per token sent (`elastic.py:1356`).
COMBINED, SEND_HANDLE = torch.zeros(3, HIDDEN, dtype=torch.bfloat16), object()
# The tokens an FFN rank receives: their local expert ids (-1 off the rank,
# `dispatch_copy_epilogue.cuh:137`), so rows [3, 1, 0, 0] per local expert.
LIVE_IDS = torch.tensor([[0, 1], [0, -1], [0, -1]], dtype=TOPK_IDX_T)
LIVE_EXPERT_ROWS = [3, 1, 0, 0]
# The global expert ids Attention sends for those tokens (FFN0 owns 0-3).
SOURCE_IDS = torch.tensor([[0, 1], [0, 4], [0, 4]], dtype=TOPK_IDX_T)


def _host_assert(*conditions: bool) -> None:
    # NIXL's C++ checks (`EP_HOST_ASSERT`, `exception.cuh:32`) reach Python as
    # a RuntimeError.
    if not all(conditions):
        raise RuntimeError("Assertion exception")


class FakeElasticBuffer:
    """NIXL's AFD buffer at NIXL `e6ba3d6`: its signatures (the parameters the
    transport uses, in NIXL's positions), its Python and C++ checks of the
    arguments the transport passes (device placement and cross-rank checks
    aside), and outputs in NIXL's formats. Records each call's arguments, and
    the setup, drain and destroy calls of all buffers in order."""

    def __init__(
        self,
        calls: list[tuple[Any, ...]],
        world_rank: int,
        max_num_scaleout_ranks: int,
        max_num_scaleup_ranks: int,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_experts_per_rank: int,
        num_topk: int,
        use_fp8_dispatch: bool = False,
        *,
        store: Any,
        num_cpu_timeout_secs: int = 300,
        num_gpu_timeout_secs: int = 100,
        explicitly_destroy: bool = False,
        role: Any = None,
        max_attention_ranks: int | None = None,
        max_ffn_ranks: int | None = None,
    ) -> None:
        # NIXL's constructor checks, in its order (`elastic.py:371`, `:373`,
        # `:385`, `:393`, `:395`, `:406`).
        if store is None:
            raise ValueError("ElasticBuffer requires a Store at construction")
        dims = (world_rank, max_num_scaleout_ranks, max_num_scaleup_ranks)
        if (
            any(type(value) is not int for value in dims)
            or max_num_scaleout_ranks <= 0
            or max_num_scaleup_ranks <= 0
            or not 0 <= world_rank < max_num_scaleout_ranks * max_num_scaleup_ranks
        ):
            raise ValueError(
                "world_rank must lie in the declared maximum world, whose "
                "dimensions must be positive integers"
            )
        if type(num_experts_per_rank) is not int or num_experts_per_rank <= 0:
            raise ValueError("num_experts_per_rank must be a positive integer")
        if type(num_topk) is not int or not 1 <= num_topk <= 32:
            raise ValueError("num_topk must be an integer between 1 and 32")
        self.max_num_ranks = max_num_scaleout_ranks * max_num_scaleup_ranks
        if role is not None:
            limit = self.max_num_ranks - 1
            for bound in (max_attention_ranks, max_ffn_ranks):
                if not 1 <= (limit if bound is None else bound) <= limit:
                    raise ValueError("AFD role bounds must leave space for each role")
            if hidden <= 0 or hidden % 256:
                raise ValueError("AFD requires hidden divisible by 256")
        # NIXL's default AFD formats (`elastic.py:409`).
        self.dispatch_format = (
            (torch.float8_e4m3fn, torch.float32, hidden // 128)
            if use_fp8_dispatch
            else (torch.bfloat16, None, 0)
        )
        # NIXL's C++ constructor checks, after its Python ones (`elastic.py:473`;
        # `buffer.cpp:62`, `:71`, `:597`).
        _host_assert(
            max_num_scaleout_ranks <= 32 and max_num_scaleup_ranks <= 128,
            self.max_num_ranks * num_experts_per_rank <= 2048,
            num_max_tokens_per_rank > 0,
        )
        self.calls = calls
        self.role = role
        self.explicitly_destroy = explicitly_destroy
        self.kwargs = dict(world_rank=world_rank, store=store, role=role)
        self.max_num_scaleout_ranks = max_num_scaleout_ranks
        self.max_num_scaleup_ranks = max_num_scaleup_ranks
        self.role_bounds = (max_attention_ranks, max_ffn_ranks)
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.hidden = hidden
        self.num_experts_per_rank = num_experts_per_rank
        self.num_topk = num_topk
        self.use_fp8_dispatch = use_fp8_dispatch
        self.roster: list[int] = []
        self.active = False
        self.seen: dict[str, dict[str, Any]] = {}

    def connect_ranks(
        self,
        world_ranks: list[int],
        store: Any = None,
        key_prefix: str = "NIXL_EP",
        timeout_secs: float = 120.0,
    ) -> None:
        # NIXL's peer checks (`elastic.py:662`).
        world_rank = self.kwargs["world_rank"]
        if len(set(world_ranks)) != len(world_ranks):
            raise ValueError("Connect each new peer once")
        for peer in world_ranks:
            if not 0 <= peer < self.max_num_ranks or peer == world_rank:
                raise ValueError(
                    "Connected ranks must be other ranks within the declared "
                    "maximum world"
                )
        self.roster = sorted([world_rank, *world_ranks])
        self.calls.append(("connect", self, world_ranks, key_prefix, timeout_secs))

    def set_active_ranks(self, active_ranks: list[int]) -> None:
        if sorted(active_ranks) != self.roster:  # as NIXL (`elastic.py:818`)
            raise ValueError("AFD membership is fixed to the connected role roster")
        self.active = True
        self.calls.append(("activate", self, active_ranks))

    def _require_role(self, role: str) -> None:
        if self.role != role or not self.active:  # as NIXL (`elastic.py:1053`)
            raise ValueError(f"Operation requires an initialized AFD {role} role")

    def _check_dispatch(
        self, bucket: int | None, alignment: int, num_tokens: int = 0
    ) -> None:
        # NIXL's AFD dispatch checks (`elastic.py:1077`).
        bucket = self.num_max_tokens_per_rank if bucket is None else bucket
        if alignment <= 0:
            raise ValueError("expert_alignment must be positive")
        if not 0 < bucket <= self.num_max_tokens_per_rank or num_tokens > bucket:
            raise ValueError("AFD token bucket outside configured capacity")

    def dispatch_send(
        self,
        x: Any,
        topk_idx: Any,
        topk_weights: Any = None,
        *,
        num_max_tokens_per_rank: int | None = None,
        expert_alignment: int = 1,
        do_expand: bool = False,
    ) -> tuple[object, None]:
        self._require_role(ATTENTION_ROLE)
        # NIXL's payload checks (`elastic.py:1151`; the transport sends no
        # NVFP4).
        rows, scale = x if isinstance(x, tuple) else (x, None)
        dtype, scale_dtype, scale_cols = self.dispatch_format
        if rows.dtype != dtype or rows.ndim != 2 or rows.shape[1] != self.hidden:
            raise ValueError(
                "AFD activations must match the configured dispatch format"
            )
        if scale_dtype is not None and scale is None:
            raise ValueError(
                "This AFD dispatch format requires a pair of activations and scales"
            )
        if scale is not None and (
            scale.dtype != scale_dtype
            or scale.shape != (len(rows), scale_cols)
            or scale.device != rows.device
            or not scale.is_contiguous()
        ):
            raise ValueError(
                "AFD scales must match the configured dispatch format and device"
            )
        self._check_dispatch(num_max_tokens_per_rank, expert_alignment, len(rows))
        # NIXL's C++ checks (`buffer.cpp:680`, `:710`, `:717`, `:720`, `:724`).
        _host_assert(
            rows.is_contiguous(),
            topk_idx.ndim == 2 and len(topk_idx) == len(rows),
            topk_idx.dtype == TOPK_IDX_T and topk_idx.is_contiguous(),
            topk_weights is None
            or (
                topk_weights.shape == topk_idx.shape
                and topk_weights.is_contiguous()
                and topk_weights.dtype == torch.float32
            ),
            topk_idx.shape[1] == self.num_topk,
        )
        # NIXL's receive kernel asserts that a token names each expert once
        # (`dispatch_copy_epilogue.cuh:138`).
        valid = (row[row >= 0].tolist() for row in topk_idx)
        _host_assert(*(len(set(ids)) == len(ids) for ids in valid))
        self.seen["dispatch_send"] = dict(
            x=x,
            ids=topk_idx,
            weights=topk_weights,
            bucket=num_max_tokens_per_rank,
            alignment=expert_alignment,
            do_expand=do_expand,
        )
        return SEND_HANDLE, None

    def combine_recv(self, handle: Any) -> tuple[Any, None, Any]:
        self._require_role(ATTENTION_ROLE)
        self.seen["combine_recv"] = dict(handle=handle)
        return COMBINED, None, None

    def dispatch_recv(
        self,
        *,
        with_weights: bool = False,
        do_cpu_sync: bool = True,
        do_expand: bool = False,
        num_max_tokens_per_rank: int | None = None,
        expert_alignment: int = 1,
    ) -> tuple[Any, None, Any, Any, None]:
        self._require_role(FFN_ROLE)
        self._check_dispatch(num_max_tokens_per_rank, expert_alignment)
        self.seen["dispatch_recv"] = dict(
            do_cpu_sync=do_cpu_sync,
            bucket=num_max_tokens_per_rank,
            alignment=expert_alignment,
            do_expand=do_expand,
        )
        bucket = num_max_tokens_per_rank or self.num_max_tokens_per_rank

        def align(value: int) -> int:
            return -(-value // expert_alignment) * expert_alignment

        # NIXL's expert counts, each aligned (`dispatch.cuh:513`, `:526`).
        counts = [align(rows) for rows in LIVE_EXPERT_ROWS]
        if do_cpu_sync:  # the received tokens and counts (`buffer.cpp:904`)
            tokens, expanded = len(LIVE_IDS), sum(counts)
        else:  # each Attention rank's full bucket (`buffer.cpp:952`)
            ffn_ranks = self.role_bounds[1]
            assert ffn_ranks is not None  # the tests pass both role bounds
            tokens = bucket * (len(self.roster) - ffn_ranks)
            experts = self.num_experts_per_rank
            expanded = align(
                tokens * min(self.num_topk, experts) + (expert_alignment - 1) * experts
            )
        rows = expanded if do_expand else tokens  # `buffer.cpp:969`
        # Group ends: inclusive sums compact; expanded, each group's aligned
        # start advanced by its rows (`buffer.cpp:1009`; `dispatch.cuh:702`;
        # `dispatch_copy_epilogue.cuh:149`).
        starts = [sum(counts[:expert]) for expert in range(len(counts))]
        sizes = LIVE_EXPERT_ROWS if do_expand else counts
        ends = [start + size for start, size in zip(starts, sizes, strict=True)]
        recv_x = torch.ones(rows, HIDDEN, dtype=self.dispatch_format[0])
        scale = torch.ones(rows, self.dispatch_format[2])
        payload = (recv_x, scale) if self.use_fp8_dispatch else recv_x
        # NIXL's weights: one per row expanded, ``[rows, top_k]`` compact.
        shape = (rows,) if do_expand else (rows, self.num_topk)
        weights = torch.ones(shape) if with_weights else None
        # Compact (not expanded) receive also returns local expert ids; rows
        # past the received count hold whatever was there.
        ids = None if do_expand else torch.zeros(rows, self.num_topk, dtype=TOPK_IDX_T)
        if ids is not None:
            ids[: len(LIVE_IDS)] = LIVE_IDS
        # NIXL's handle (`elastic.py:66`); no host counts without the sync.
        handle = SimpleNamespace(
            do_expand=do_expand,
            psum_num_recv_tokens_per_expert=torch.tensor(ends, dtype=torch.int32),
            num_recv_tokens_per_expert_list=counts if do_cpu_sync else [],
            num_recv_tokens=tokens,
            num_recv_tokens_device=torch.tensor(len(LIVE_IDS), dtype=torch.int32),
        )
        self.seen["dispatch_recv"]["outputs"] = (payload, weights)
        return payload, ids, weights, handle, None

    def combine_send(self, x: Any, handle: Any) -> None:
        self._require_role(FFN_ROLE)
        # NIXL's C++ checks (`buffer.cpp:1099`, `:1118`, `:1124`).
        _host_assert(
            x.ndim == 2 and x.is_contiguous() and x.dtype == torch.bfloat16,
            handle.do_expand or len(x) == handle.num_recv_tokens,
            x.shape[1] == self.hidden,
        )
        self.seen["combine_send"] = dict(handle=handle, shape=tuple(x.shape))

    def barrier(
        self, use_comm_stream: bool = True, with_cpu_sync: bool = False
    ) -> None:
        self.calls.append(("drain", self, with_cpu_sync))

    def destroy(self) -> None:
        assert self.explicitly_destroy  # as NIXL's destroy
        self.seen["destroy"] = {}
        self.calls.append(("destroy", self))


@pytest.fixture
def calls() -> list[tuple[Any, ...]]:
    return []


@pytest.fixture
def transport(monkeypatch, calls):
    ep = SimpleNamespace(
        ElasticBuffer=lambda *args, **kwargs: FakeElasticBuffer(calls, *args, **kwargs),
        AFDRole=str,
        topk_idx_t=TOPK_IDX_T,
    )
    monkeypatch.setitem(sys.modules, "nixl.runtime", SimpleNamespace(ep=ep))
    monkeypatch.setattr(
        torch.distributed, "barrier", lambda group: calls.append(("barrier", group))
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append(("sync",)))
    # Import the transport against the stand-in, and unload it afterwards.
    monkeypatch.setitem(sys.modules, NIXL_AFD_MODULE, None)
    monkeypatch.delitem(sys.modules, NIXL_AFD_MODULE)
    return load_transport("nixl_afd")


def _context(layout: TransportLayout, rank: int) -> LaneBuildContext:
    """Rank ``rank`` of ``layout`` with two lanes and 8 experts on 2 FFN ranks."""
    return LaneBuildContext(
        group=SimpleNamespace(
            rank=lambda: rank,
            size=lambda: len(ROLE_WORLD),
            get_group_store=lambda: STORE,
        ),
        num_lanes=2,
        transport_layout=layout,
        network_plan=SimpleNamespace(),  # NIXL sets up its own network
        ffn_ranks=2,
        attention_ranks=4,
        num_experts=8,
        hidden_size=HIDDEN,
        top_k=2,
        capacity_tokens_per_rank=64,
        expert_alignment=128,
        token_major=False,
        use_fp8_payload=False,
        num_sms=0,
        num_qps=0,
        cpu_timeout_s=10,
        gpu_timeout_s=10,
    )


def _layout(hosts: str) -> TransportLayout:
    return plan_transport_layout(
        [
            RankPlacement(*placement, host)
            for placement, host in zip(ROLE_WORLD, hosts, strict=True)
        ],
        ffn_size=2,
    )


def test_transport_is_registered_with_its_traits(transport):
    """Purpose: ``transport: nixl_afd`` should load a transport with its own
    traits: SM90, NVLink placement, both receive layouts, and ``num_sms``,
    ``num_qps`` and ``network`` ignored."""
    assert transport.traits is NIXL_AFD_TRANSPORT_TRAITS
    assert transport.traits.min_compute_capability == (9, 0)
    assert transport.traits.nvlink_placement
    assert transport.traits.expert_major_receive
    assert transport.traits.ignored_options == {"num_sms", "num_qps", "network"}


@pytest.mark.parametrize(
    ("role", "role_rank", "hosts"),
    [
        (ATTENTION_ROLE, 2, "aaaaaa"),
        # Transport order F0 A0 A2 | F1 A1 A3 (2 domains of 2A1F): F1 is rank 3.
        (FFN_ROLE, 1, "ababab"),
    ],
)
def test_each_lane_gets_a_buffer_on_the_group_store(
    transport, calls, role, role_rank, hosts
):
    """A buffer per lane on the group's store, all connected before any is
    activated; FFN ranks numbered as NIXL does."""
    layout = _layout(hosts)
    rank = layout.transport_rank(role, role_rank)

    context = _context(layout, rank)
    lanes = transport.build_lanes(context)

    first, second = (lane.buffer for lane in lanes)
    assert len(lanes) == 2 and first is not second
    assert (lanes[0].role, lanes[0].role_rank) == (role, role_rank)
    assert lanes[0].logical_domain == (layout.num_domains, layout.domain_size)
    assert first.kwargs == dict(world_rank=rank, store=STORE, role=role)
    assert first.num_experts_per_rank == 4
    assert first.role_bounds == (4, 2)  # attention, FFN ranks
    peers = [peer for peer in range(len(ROLE_WORLD)) if peer != rank]
    world = list(range(len(ROLE_WORLD)))
    assert calls == [
        ("connect", first, peers, "nixl_afd/lane0", 10),
        ("connect", second, peers, "nixl_afd/lane1", 10),
        ("barrier", context.group),
        ("activate", first, world),
        ("activate", second, world),
    ]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("hidden_size", 16, "hidden divisible by 256"),
        ("hidden_size", 0, "hidden divisible by 256"),
        ("top_k", 0, "num_topk"),
        ("top_k", 33, "num_topk"),
    ],
)
def test_nixl_rejects_a_hidden_size_or_top_k_out_of_range(
    transport, calls, field, value, message
):
    """The transport hands the model's hidden size and top-k to NIXL as they
    are; NIXL rejects values outside its limits before any buffer exists."""
    context = replace(_context(_layout("aaaaaa"), 0), **{field: value})
    with pytest.raises(ValueError, match=message):
        transport.build_lanes(context)
    assert calls == []


def test_a_failed_build_destroys_the_buffers_it_made(transport, calls, monkeypatch):
    """The connector gets no lanes from a failed build, so the transport
    destroys the buffers it already made."""

    def barrier(group):
        raise RuntimeError("peer gone")

    monkeypatch.setattr(torch.distributed, "barrier", barrier)
    with pytest.raises(RuntimeError, match="peer gone"):
        transport.build_lanes(_context(_layout("aaaaaa"), 0))
    buffers = [call[1] for call in calls if call[0] == "connect"]
    assert len(buffers) == 2
    assert calls[-2:] == [("destroy", buffers[0]), ("destroy", buffers[1])]


@pytest.mark.parametrize("read_host_counts", [False, True], ids=["graph", "eager"])
@pytest.mark.parametrize("token_major", [False, True])
@pytest.mark.parametrize("fp8", [False, True])
def test_a_lane_runs_one_exchange_on_its_buffer(
    transport, calls, fp8, token_major, read_host_counts
):  # long-test: the four calls in one exchange, per payload and layout
    """Dispatch and collect on an Attention lane, receive and reply on an FFN
    lane, with the lane's layout and NIXL's handles; closing the lanes drains
    every buffer, waits for every peer, then destroys every buffer."""
    layout = _layout("aaaaaa")

    def context(role: str) -> LaneBuildContext:
        return replace(
            _context(layout, layout.transport_rank(role, 0)),
            use_fp8_payload=fp8,
            token_major=token_major,
            # vLLM's token-major experts take unaligned rows.
            expert_alignment=1 if token_major else 128,
        )

    attention_context = context(ATTENTION_ROLE)
    lanes = transport.build_lanes(attention_context)
    lane, buffer = lanes[1], lanes[1].buffer
    worker = transport.build_lanes(context(FFN_ROLE))[1]
    dtype, _, scale_cols = buffer.dispatch_format
    x = torch.ones(3, HIDDEN, dtype=dtype)
    scale = torch.ones(3, scale_cols) if fp8 else None
    ids, weights = SOURCE_IDS, torch.ones(3, 2)
    bucket = 32  # not the capacity, which NIXL uses when no bucket is passed

    lane.source_dispatch(x, ids, weights, scale, bucket=bucket)
    combined = lane.source_collect()
    # Graph steps skip the host sync; only then can NIXL leave padding rows.
    received = worker.worker_receive(bucket=bucket, read_host_counts=read_host_counts)
    # NIXL's combine_send takes BF16 rows, one per received row.
    rows = torch.zeros(received.handle.recv_shape, dtype=torch.bfloat16)
    worker.worker_reply(rows, received.handle)
    lanes.close()

    seen = buffer.seen
    assert list(seen) == ["dispatch_send", "combine_recv", "destroy"]
    assert list(worker.buffer.seen) == ["dispatch_recv", "combine_send"]
    assert calls[-6:] == [
        ("sync",),
        ("drain", lanes[0].buffer, True),
        ("drain", buffer, True),
        ("barrier", attention_context.group),
        ("destroy", lanes[0].buffer),
        ("destroy", buffer),
    ]
    send, recv = seen["dispatch_send"], worker.buffer.seen["dispatch_recv"]
    if fp8:
        assert send["x"][0] is x and send["x"][1] is scale
    else:
        assert send["x"] is x
    assert send["ids"] is ids and send["weights"] is weights
    expand = not token_major
    exchange = (bucket, attention_context.expert_alignment, expand)
    assert (send["bucket"], send["alignment"], send["do_expand"]) == exchange
    assert seen["combine_recv"]["handle"] is SEND_HANDLE and combined is COMBINED
    assert recv["do_cpu_sync"] == read_host_counts
    assert (recv["bucket"], recv["alignment"], recv["do_expand"]) == exchange
    # Rows NIXL allocates for the 3 tokens: with the host sync, the tokens
    # (compact) or their expert groups aligned to 128 (expanded); without, 4
    # Attention ranks' buckets of 32 tokens (compact), each token in 2 of the
    # 4 local experts plus alignment slack (expanded).
    num_rows = {
        (False, True): 3,
        (False, False): 128,
        (True, True): 256,
        (True, False): 768,
    }[expand, read_host_counts]
    payload, weights = recv["outputs"]
    assert received.handle.recv_shape == (num_rows, HIDDEN)
    assert worker.buffer.seen["combine_send"]["shape"] == (num_rows, HIDDEN)
    if expand:
        assert received.recv_topk_idx is None
    else:  # padding rows (graph steps only) carry -1, as the experts expect
        padding = [[-1, -1]] * (num_rows - 3)
        assert received.recv_topk_idx.tolist() == LIVE_IDS.tolist() + padding
    if fp8:
        assert received.recv_x is payload[0] and received.recv_scale is payload[1]
    else:
        assert received.recv_x is payload and received.recv_scale is None
    assert (received.recv_x.dtype, len(received.recv_x)) == (dtype, num_rows)
    assert received.recv_topk_weights is weights
    assert len(weights) == num_rows and weights.ndim == (1 if expand else 2)
    # Rows [3, 1, 0, 0] per local expert; expanded groups start aligned.
    ends = [3, 129, 256, 256] if expand else [3, 4, 4, 4]
    assert received.recv_count_psum.tolist() == ends
    host_counts = [128, 128, 0, 0] if expand else [3, 1, 0, 0]
    assert received.recv_counts_host == (host_counts if read_host_counts else [])
    count = received.recv_token_count
    assert (count.dtype, count.tolist()) == (torch.int32, [3])
    assert worker.buffer.seen["combine_send"]["handle"] is received.handle.ep_handle


def test_a_lane_runs_one_exchange_at_a_time(transport):
    """The lane refuses a second exchange, or a collect with none, before
    calling NIXL."""
    layout = _layout("aaaaaa")
    first = transport.build_lanes(
        _context(layout, layout.transport_rank(ATTENTION_ROLE, 0))
    )[0]
    second = transport.build_lanes(
        _context(layout, layout.transport_rank(FFN_ROLE, 0))
    )[0]
    x = torch.ones(3, HIDDEN, dtype=torch.bfloat16)
    ids, weights = SOURCE_IDS, torch.ones(3, 2)

    with pytest.raises(RuntimeError, match="no exchange in flight"):
        first.source_collect()
    first.source_dispatch(x, ids, weights, bucket=64)
    second.worker_receive(bucket=64)
    first.buffer.seen.clear()
    second.buffer.seen.clear()
    with pytest.raises(RuntimeError, match="already has an exchange"):
        first.source_dispatch(x, ids, weights, bucket=64)
    with pytest.raises(RuntimeError, match="already has an exchange"):
        second.worker_receive(bucket=64)

    assert first.buffer.seen == second.buffer.seen == {}
