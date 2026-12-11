# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The NIXL EP transport builds an AFD-mode ``ElasticBuffer`` per lane from the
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
    LaneBuildContext,
    load_transport,
)

NIXL_EP_MODULE = "afd_plugin.connectors.gpu.deepep_m2n.nixl_ep"
STORE = object()
# Role world F0 F1 A0 A1 A2 A3; host letters are NVLink domains.
ROLE_WORLD = [(FFN_ROLE, 0), (FFN_ROLE, 1)] + [(ATTENTION_ROLE, r) for r in range(4)]
COMBINED, SEND_HANDLE = torch.zeros(3, 16), object()
RECV_X, RECV_SCALE = torch.ones(4, 16), torch.ones(4, 1)
# NIXL's weights: one per row expanded, ``[rows, top_k]`` compact.
RECV_WEIGHTS = {True: torch.ones(4), False: torch.ones(4, 2)}
EP_HANDLE = SimpleNamespace(
    psum_num_recv_tokens_per_expert=torch.tensor([3, 4]),
    num_recv_tokens_per_expert_list=[3, 1],
    num_recv_tokens_device=torch.tensor(3),
)
EP_HANDLE_NO_COUNTS = SimpleNamespace(
    **{**vars(EP_HANDLE), "num_recv_tokens_per_expert_list": []}
)


class FakeElasticBuffer:
    """NIXL's AFD buffer with its signatures at NIXL PR #2897 (the
    constructor's AFD subset); records each call's arguments, and the setup
    and destroy calls of all buffers in order."""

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
        self.calls = calls
        self.explicitly_destroy = explicitly_destroy
        self.kwargs = dict(world_rank=world_rank, store=store, role=role)
        self.max_num_scaleout_ranks = max_num_scaleout_ranks
        self.max_num_scaleup_ranks = max_num_scaleup_ranks
        self.role_bounds = (max_attention_ranks, max_ffn_ranks)
        self.num_experts_per_rank = num_experts_per_rank
        self.use_fp8_dispatch = use_fp8_dispatch
        self.seen: dict[str, dict[str, Any]] = {}

    def connect_ranks(
        self,
        world_ranks: list[int],
        store: Any = None,
        key_prefix: str = "NIXL_EP",
        timeout_secs: float = 120.0,
    ) -> None:
        self.calls.append(("connect", self, world_ranks, key_prefix, timeout_secs))

    def set_active_ranks(self, active_ranks: list[int]) -> None:
        self.calls.append(("activate", self, active_ranks))

    def dispatch_send(
        self,
        x: Any,
        topk_idx: Any,
        topk_weights: Any = None,
        *,
        num_max_tokens_per_rank: int | None = None,
        expert_alignment: int | None = None,
        do_expand: bool = False,
    ) -> tuple[object, None]:
        assert do_expand or expert_alignment == 1  # as NIXL's AFD dispatch
        self.seen["dispatch_send"] = dict(
            x=x, ids=topk_idx, weights=topk_weights, do_expand=do_expand
        )
        return SEND_HANDLE, None

    def combine_recv(self, handle: Any, *, bias: Any = None) -> tuple[Any, None, Any]:
        self.seen["combine_recv"] = dict(handle=handle)
        return COMBINED, None, None

    def dispatch_recv(
        self,
        *,
        with_weights: bool = False,
        do_cpu_sync: bool = True,
        do_expand: bool = False,
        num_max_tokens_per_rank: int | None = None,
        expert_alignment: int | None = None,
    ) -> tuple[Any, None, Any, Any, None]:
        assert do_expand or expert_alignment == 1  # as NIXL's AFD dispatch
        self.seen["dispatch_recv"] = dict(do_cpu_sync=do_cpu_sync, do_expand=do_expand)
        payload = (RECV_X, RECV_SCALE) if self.use_fp8_dispatch else RECV_X
        weights = RECV_WEIGHTS[do_expand] if with_weights else None
        # Compact (not expanded) receive also returns local expert ids; rows
        # past the received count (3) hold whatever was there. With the host
        # sync NIXL returns only the received rows (modelled for the ids only).
        ids = None if do_expand else torch.tensor([[0, 1], [1, -1], [0, 0], [7, 9]])
        if ids is not None and do_cpu_sync:
            ids = ids[:3]
        # Without the host sync NIXL returns no host counts.
        handle = EP_HANDLE if do_cpu_sync else EP_HANDLE_NO_COUNTS
        return payload, ids, weights, handle, None

    def combine_send(self, x: Any, handle: Any, topk_weights: Any = None) -> None:
        self.seen["combine_send"] = dict(handle=handle)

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
        topk_idx_t=torch.int64,
    )
    monkeypatch.setitem(sys.modules, "nixl.runtime", SimpleNamespace(ep=ep))
    monkeypatch.setattr(
        torch.distributed, "barrier", lambda group: calls.append(("barrier", group))
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append(("sync",)))
    # Import the transport against the stand-in, and unload it afterwards.
    monkeypatch.setitem(sys.modules, NIXL_EP_MODULE, None)
    monkeypatch.delitem(sys.modules, NIXL_EP_MODULE)
    return load_transport("nixl_ep")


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
        hidden_size=16,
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
        ("connect", first, peers, "nixl_ep/lane0", 10),
        ("connect", second, peers, "nixl_ep/lane1", 10),
        ("barrier", context.group),
        ("activate", first, world),
        ("activate", second, world),
    ]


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
):
    """Dispatch, collect, receive and reply use the lane's buffer, layout and
    NIXL's handles; closing the lanes waits for every peer, then destroys every
    buffer."""
    context = replace(
        _context(_layout("aaaaaa"), 0),
        use_fp8_payload=fp8,
        token_major=token_major,
        # vLLM's token-major experts take unaligned rows, as NIXL requires.
        expert_alignment=1 if token_major else 128,
    )
    lanes = transport.build_lanes(context)
    lane, buffer = lanes[1], lanes[1].buffer
    x, scale = torch.ones(3, 16), torch.ones(3, 1) if fp8 else None
    ids, weights = torch.zeros(3, 2), torch.ones(3, 2)

    lane.source_dispatch(x, ids, weights, scale, bucket=64)
    combined = lane.source_collect()
    # Graph steps skip the host sync; only then can NIXL leave padding rows.
    received = lane.worker_receive(bucket=64, read_host_counts=read_host_counts)
    lane.worker_reply(received.recv_x, received.handle)
    lanes.close()

    seen = buffer.seen
    assert list(seen) == [
        "dispatch_send",
        "combine_recv",
        "dispatch_recv",
        "combine_send",
        "destroy",
    ]
    assert calls[-4:] == [
        ("sync",),
        ("barrier", context.group),
        ("destroy", lanes[0].buffer),
        ("destroy", buffer),
    ]
    send, recv = seen["dispatch_send"], seen["dispatch_recv"]
    if fp8:
        assert send["x"][0] is x and send["x"][1] is scale
    else:
        assert send["x"] is x
    assert send["ids"] is ids and send["weights"] is weights
    expand = not token_major
    assert send["do_expand"] == expand
    assert seen["combine_recv"]["handle"] is SEND_HANDLE and combined is COMBINED
    assert (recv["do_cpu_sync"], recv["do_expand"]) == (read_host_counts, expand)
    if expand:
        assert received.recv_topk_idx is None
    else:  # padding rows (graph steps only) carry -1, as the experts expect
        padding = [] if read_host_counts else [[-1, -1]]
        assert received.recv_topk_idx.tolist() == [[0, 1], [1, -1], [0, 0], *padding]
    assert received.recv_x is RECV_X
    assert received.recv_topk_weights is RECV_WEIGHTS[expand]
    assert received.recv_scale is (RECV_SCALE if fp8 else None)
    assert received.recv_count_psum is EP_HANDLE.psum_num_recv_tokens_per_expert
    assert received.recv_counts_host == ([3, 1] if read_host_counts else [])
    assert seen["combine_send"]["handle"] is received.handle.ep_handle


def test_a_lane_runs_one_exchange_at_a_time(transport):
    """The lane refuses a second exchange, or a collect with none, before
    calling NIXL."""
    first, second = transport.build_lanes(_context(_layout("aaaaaa"), 0))
    x, ids, weights = torch.ones(3, 16), torch.zeros(3, 2), torch.ones(3, 2)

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
