# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Registered transport geometry, slot ownership and transfer headers."""

import logging
import sys
from contextlib import nullcontext
from itertools import product
from struct import unpack
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.unit.fakes.async_ffn import cpu_registered_attention, load_host_module


@pytest.fixture
def registered_runtime(monkeypatch):
    torch = pytest.importorskip("torch")
    from tests.unit.fakes.dp_metadata import DPMetadata

    monkeypatch.setitem(
        sys.modules, "vllm.forward_context", SimpleNamespace(DPMetadata=DPMetadata)
    )
    load_host_module(monkeypatch, "afd_plugin.connectors.metadata")
    monkeypatch.setitem(
        sys.modules, "vllm.logger", SimpleNamespace(init_logger=logging.getLogger)
    )
    load_host_module(monkeypatch, "afd_plugin.connectors.npu.async_cam_runtime.io_log")
    runtime = load_host_module(
        monkeypatch,
        "afd_plugin.connectors.npu.async_cam_runtime.registered_buffer_session",
    )
    return torch, runtime


@pytest.mark.parametrize("in_forward", [True, False])
def test_attention_reuses_slot_without_reading_status(
    monkeypatch, registered_runtime, in_forward
):
    torch, runtime = registered_runtime
    session, tasks, returns = cpu_registered_attention(
        monkeypatch, runtime, torch, megaffn=False, capacity=65, backend_rows=32
    )
    context = SimpleNamespace(metadata=SimpleNamespace(stage_idx=0, layer_idx=0))
    x = torch.ones((65, 4), dtype=torch.bfloat16)
    ids, weights = torch.tensor([[0, 1]]).expand(65, -1), torch.ones((65, 2))
    for lengths in ((65, 1), (0, 65)):
        with session.attention_step() if in_forward else nullcontext():
            for rows in lengths:
                session.dispatch(context, x[:rows], ids, weights, rows)
                assert session.combine(0, context).shape == (rows, 4)

    assert [unpack("<16I", task)[6] for task in tasks] == [3, 1, 1, 3]
    assert returns == tasks


@pytest.mark.parametrize("layout", [None, SimpleNamespace(local_tokens=1, tp_size=2)])
def test_registered_dispatch_rejects_missing_or_wrong_layout(
    layout, registered_runtime
):
    torch, runtime = registered_runtime
    session = runtime.RegisteredBufferSession(
        None, SimpleNamespace(attn_size=2), 4, 1, 32, 2, 64
    )
    hidden = torch.zeros((2, 4), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="dispatch_layout"):
        session.send_attention(
            None, None, hidden, torch.zeros(2, 1), torch.ones(2, 1), layout
        )


@pytest.mark.parametrize("valid", [0, 4])
def test_draft_padding_uses_distinct_live_experts(
    monkeypatch, registered_runtime, valid
):
    torch, runtime = registered_runtime
    session, _, _ = cpu_registered_attention(
        monkeypatch,
        runtime,
        torch,
        megaffn=True,
        topk=6,
        backend_rows=16384,
        experts=384,
    )
    send = session.ops.afd_async_dispatch_send_arch35 = Mock()
    context = SimpleNamespace(metadata=SimpleNamespace(stage_idx=0, layer_idx=0))
    ids = torch.tensor([[0, 1, 2], [3, 4, 5], [127, 1, 4], [22, 23, 24], [1, 2, 3]])
    weights = torch.tensor([[0.25, 0.5, 0.75]]).repeat(5, 1)
    session.dispatch(
        context, torch.zeros((5, 4), dtype=torch.bfloat16), ids, weights, valid
    )
    wire_ids, wire_weights, mask = send.call_args.args[2:5]
    assert mask.tolist() == [i < valid for i in range(5)]
    assert torch.equal(wire_ids[:valid, :3], ids[:valid])
    assert torch.equal(wire_weights[:valid, :3], weights[:valid])
    assert all(len(set(row)) == 6 for row in wire_ids[:valid].tolist())
    assert ((wire_ids[:valid] >= 0) & (wire_ids[:valid] < 128)).all()
    assert (wire_ids[valid:] == -1).all()
    assert not wire_weights[:, 3:].count_nonzero()
    assert not wire_weights[valid:].count_nonzero()


@pytest.mark.parametrize("layer", [2, 3, 5])
@pytest.mark.parametrize(
    "ranks,expected",
    [(2, [[0, 63, 192], [228, 255, 1]]), (4, [[0, 127, 192], [292, 319, 1]])],
)
def test_dispatch_and_combine_share_wire_ids(
    monkeypatch, registered_runtime, layer, ranks, expected
):
    torch, runtime = registered_runtime
    session, _, _ = cpu_registered_attention(
        monkeypatch,
        runtime,
        torch,
        megaffn=True,
        topk=6,
        backend_rows=16384,
        experts=384,
        ranks=ranks,
        draft_layout=(3, 128 // ranks, 3),
    )
    session.layout = SimpleNamespace(layers=tuple(range(6)))
    send = session.ops.afd_async_dispatch_send_arch35 = Mock()
    recv = session.ops.afd_async_combine_recv_arch35 = Mock()
    context = SimpleNamespace(metadata=SimpleNamespace(stage_idx=0, layer_idx=layer))
    original = [[0, 63, 64], [100, 127, 1]]
    if layer == 2:
        original = expected = [row + [191, 192, 383] for row in original]
    ids = torch.tensor(original + [original[0]])
    weights = torch.ones_like(ids, dtype=torch.float32)
    session.dispatch(
        context, torch.zeros((3, 4), dtype=torch.bfloat16), ids, weights, 2
    )
    session.combine(0, context)
    wire, scales = send.call_args.args[2:4]
    assert wire[:2, : ids.size(1)].tolist() == expected
    # Dispatch takes the input extent, Combine the full registered capacity.
    combined_ids, combined_weights = recv.call_args.args[8:10]
    assert torch.equal(combined_ids[: len(ids)], wire)
    assert torch.equal(combined_weights[: len(ids)], scales)
    assert (combined_ids[len(ids) :] == -1).all()
    assert not combined_weights[len(ids) :].count_nonzero()
    assert ids[:2].tolist() == original
    assert (wire[2:] == -1).all()
    assert all(len(set(row)) == 6 for row in wire[:2].tolist())
    if layer >= 3:
        assert (wire[:2] % (384 // ranks) < 128 // ranks).all()
        assert not scales[:, 3:].count_nonzero()


def test_registered_dispatch_uses_only_valid_tail_rows(monkeypatch, registered_runtime):
    torch, runtime = registered_runtime
    session = runtime.RegisteredBufferSession(
        None, SimpleNamespace(attn_size=2), 4, 1, 32, 2, 64
    )
    observed = []
    monkeypatch.setattr(
        session,
        "dispatch",
        lambda ctx, x, idx, weights, valid_rows: observed.append(valid_rows),
    )
    layout = SimpleNamespace(local_tokens=3, tp_size=2, valid_local_tokens=2)
    session.send_attention(
        None, None, torch.zeros((3, 4)), torch.zeros((3, 1)), torch.ones((3, 1)), layout
    )
    assert observed == [2]


@pytest.mark.parametrize(
    "attn,ffn,tp",
    [
        (1, 1, 1),
        (2, 2, 1),
        (4, 4, 1),
        (2, 4, 1),
        (1, 2, 1),
        (2, 1, 1),
        (4, 2, 2),
    ],
)
@pytest.mark.parametrize("megaffn", [False, True])
def test_backend_defers_topology_constraints_to_resource_owner(
    registered_runtime, attn, ffn, tp, megaffn
):
    _, runtime = registered_runtime
    # This constructs the session only. AFDBuffer/HCCL and MegaKernel still
    # validate their rank domain, lane geometry and resource capacity at startup.
    session = runtime.RegisteredBufferSession(
        None,
        SimpleNamespace(attn_size=attn, ffn_size=ffn, expert_per_rank=2),
        64,
        2,
        32,
        tp,
        1024,
        megaffn=megaffn,
    )
    assert session.tp == tp
    assert session.megaffn is megaffn


def test_binding_retains_allocation_and_blocks_close(monkeypatch, registered_runtime):
    torch, runtime = registered_runtime
    monkeypatch.setitem(
        sys.modules,
        "afd_plugin.connectors.npu.async_cam",
        SimpleNamespace(MegaFFNServiceBinding=lambda *values: values),
    )
    session = runtime.RegisteredBufferSession(
        None,
        SimpleNamespace(
            attn_size=1, ffn_size=1, world_rank=1, expert_per_rank=2, role_rank=0
        ),
        64,
        2,
        32,
        1,
        128,
        megaffn=True,
    )
    session.device, session.group = torch.device("cpu"), "group"
    session.layout = SimpleNamespace(layers=(0, 2))
    storage = torch.empty((128, 64), dtype=torch.bfloat16)
    owner = SimpleNamespace(
        **{
            name: storage
            for name in (
                "payload",
                "control_buffer",
                "active",
                "execution_state",
                "context",
                "recv_x",
                "recv_src_metadata",
                "combine_x",
                "completion",
                "recv_workspace",
                "combine_send_workspace",
                "scheduler_workspace",
                "jetty_ptrs",
            )
        }
    )
    owner.camConfig = lambda: {
        "recv_q": 64,
        "recv_q_alloc": 128,
        "num_vec_cores": 8,
        "num_hidden_bytes": 128,
    }
    owner.destroy = Mock()
    session.owner = owner
    binding = session.prepare_megaffn_service((0, 2), 2, session.device)
    assert binding[1:] == ("group", 2, 0, session.device, None)
    assert binding[0].allocation is owner
    assert binding[0].recv_x is owner.recv_x
    assert binding[0].combine_x is owner.combine_x
    with pytest.raises(RuntimeError, match="already leased"):
        session.prepare_megaffn_service((0, 2), 2, session.device)
    with pytest.raises(RuntimeError, match="stop Persistent first"):
        session.prepare_close(True)
    owner.destroy.assert_not_called()
    session.release_megaffn_service()
    owner.camConfig = lambda: {"num_hidden_bytes": 2}
    with pytest.raises(ValueError, match="hidden width"):
        session.prepare_megaffn_service((0, 2), 2, session.device)
    assert not session.service_leased
    session.prepare_close(True)
    owner.destroy.assert_called_once_with()
    assert session.owner is None


@pytest.mark.parametrize(
    "capacity,topk,experts,physical,want",
    [
        (512, 6, 32, 8192, 512),
        (32, 2, 32, 64, 1),
        (32, 2, 32, 1024, 32),
        (64, 2, 2, 128, 64),
        (33, 2, 2, 128, 33),
        (33, 2, 2, 127, 32),
    ],
)
def test_whole_source_window_accounts_for_expert_padding(
    registered_runtime, capacity, topk, experts, physical, want
):
    _, runtime = registered_runtime
    assert runtime.megaffn_source_window(capacity, topk, experts, physical) == want


def test_whole_source_rejects_storage_smaller_than_one_routed_token(registered_runtime):
    _, runtime = registered_runtime
    with pytest.raises(ValueError, match="one source token"):
        runtime.megaffn_source_window(32, 6, 32, 191)


@pytest.mark.parametrize("attn", [1, 2, 8])
def test_registered_geometry_can_admit_a_whole_skewed_source(registered_runtime, attn):
    _, runtime = registered_runtime
    session = runtime.RegisteredBufferSession(
        None,
        SimpleNamespace(attn_size=attn, ffn_size=1, expert_per_rank=32),
        64,
        2,
        32,
        1,
        64,
        megaffn=True,
    )
    # The published window is part of the cross-rank allocation signature.
    # Two distinct experts each need a 32-row tile, so only one token fits
    # under worst-case routing across the 32 local experts.
    assert session.allocation_signature("256")[2] == 1


def test_window_bound_matches_exhaustive_small_expert_routes(registered_runtime):
    _, runtime = registered_runtime
    # Independent count-vector oracle: distinct experts imply each expert has
    # at most W rows and the sum has at most W*K. Any such vector is realizable
    # by distributing its counts over W tokens with at most K distinct experts.
    for experts, topk in product(range(1, 5), range(1, 5)):
        worst = {}
        for window in range(1, 9):
            worst[window] = max(
                sum(((count + 31) // 32) * 32 for count in counts)
                for counts in product(range(window + 1), repeat=experts)
                if sum(counts) <= window * min(topk, experts)
            )
        for physical in (31, 32, 63, 64, 95, 96, 127, 128):
            feasible = [window for window, rows in worst.items() if rows <= physical]
            if feasible:
                assert runtime.megaffn_source_window(8, topk, experts, physical) == max(
                    feasible
                )
            else:
                with pytest.raises(ValueError, match="one source token"):
                    runtime.megaffn_source_window(8, topk, experts, physical)


@pytest.mark.parametrize("megaffn,next_id", [(True, 0), (False, 65536)])
def test_source_id_wrap_requires_matching_combine(
    monkeypatch, registered_runtime, megaffn, next_id
):
    torch, runtime = registered_runtime
    session, tasks, _ = cpu_registered_attention(
        monkeypatch, runtime, torch, megaffn=megaffn
    )
    session.sequence = 65535
    context = SimpleNamespace(metadata=SimpleNamespace(stage_idx=0, layer_idx=0))
    x = torch.zeros((1, 4), dtype=torch.bfloat16)
    idx, weights = torch.tensor([[0, 1]]), torch.ones((1, 2))
    session.dispatch(context, x, idx, weights, 1)
    assert unpack("<16I", tasks[-1])[3] == 65535
    with pytest.raises(RuntimeError, match="pending return"):
        session.dispatch(context, x, idx, weights, 1)
    with pytest.raises(RuntimeError, match="does not match"):
        session.combine(1, context)
    with pytest.raises(RuntimeError, match="Outstanding"):
        session.prepare_close(True)
    with pytest.raises(RuntimeError, match="pending return"):
        session.dispatch(context, x, idx, weights, 1)
    session.combine(0, context)
    session.dispatch(context, x, idx, weights, 1)
    assert [unpack("<16I", task)[3] for task in tasks] == [65535, next_id]


@pytest.mark.parametrize("capacity", [32, 33, 64, 65])
def test_window_bound_across_alignment_blocks(registered_runtime, capacity):
    _, runtime = registered_runtime
    # Independent DP enumerates expert row counts, retaining the maximum
    # physical padding for each exact route count. It does not use the bound.
    for experts, topk in product((2, 3, 6), (1, 2, 6)):
        worst = {}
        for window in range(1, capacity + 1):
            budget = window * min(topk, experts)
            dp = {0: 0}
            for _ in range(experts):
                nxt: dict[int, int] = {}
                for used, padded in dp.items():
                    for count in range(min(window, budget - used) + 1):
                        total = used + count
                        value = padded + ((count + 31) // 32) * 32
                        nxt[total] = max(nxt.get(total, 0), value)
                dp = nxt
            worst[window] = max(dp.values())
        for physical in (64, 96, 128, 192, 224, 256, 384, 576):
            feasible = [w for w, rows in worst.items() if rows <= physical]
            if feasible:
                assert runtime.megaffn_source_window(
                    capacity, topk, experts, physical
                ) == max(feasible)
            else:
                with pytest.raises(ValueError, match="one source token"):
                    runtime.megaffn_source_window(capacity, topk, experts, physical)


@pytest.mark.parametrize(
    ("attn_size", "ffn_size", "draft_layout"),
    [(1, 1, None), (2, 1, None), (1, 2, None), (2, 2, None), (2, 2, (3, 1, 1))],
)
def test_registered_core_width_and_signature(
    registered_runtime, monkeypatch, attn_size, ffn_size, draft_layout
):
    _, runtime = registered_runtime
    topology = SimpleNamespace(
        attn_size=attn_size,
        ffn_size=ffn_size,
        expert_per_rank=2,
        world_rank=0,
        role="attention",
    )

    def session(config=None, mega=True):
        return runtime.RegisteredBufferSession(
            None,
            topology,
            64,
            2,
            32,
            1,
            128,
            megaffn=mega,
            core_config=config,
            draft_layout=draft_layout,
        )

    cfg = runtime.MegaFFNCoreConfig
    default = session()
    assert default.communication_aivs == 8
    assert session(mega=False).communication_aivs == 32
    signature = default.allocation_signature("256")
    assert session(cfg("manual", 8, 9)).allocation_signature("256") == signature
    assert session(cfg("auto", 16)).allocation_signature("256") != signature
    caps = runtime.DeviceCores(12, 24, 2)
    monkeypatch.setattr(runtime.DeviceCores, "query", lambda device: caps)
    default.resolve_cores(0)
    assert default.aic_num is None
    with pytest.raises(ValueError, match="CombineRecv"):
        session(cfg("auto", 16)).resolve_cores(0)


def test_megaffn_device_limit_intersection(registered_runtime, monkeypatch):
    torch, runtime = registered_runtime
    import ctypes

    # Provide different caps at each scope and a 64-bit stream handle.
    stream = 1 << 36
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_stream=lambda _: SimpleNamespace(npu_stream=stream)),
        raising=False,
    )

    def respond(values):
        def query(*args):
            if isinstance(args[0], ctypes.c_void_p):
                assert args[0].value == stream
            args[-1]._obj.value = values[args[-2]]
            return 0

        return query

    lib = SimpleNamespace(
        aclrtGetDeviceInfo=respond({1: 3, 102: 24, 201: 48}),
        aclrtGetDeviceResLimit=respond([20, 44]),
        aclrtGetResInCurrentThread=respond([18, 40]),
        aclrtGetStreamResLimit=respond([19, 34]),
    )
    monkeypatch.setattr(ctypes, "CDLL", lambda _: lib)
    assert runtime.DeviceCores.query(0) == runtime.DeviceCores(18, 34, 3)
    lib.aclrtGetResInCurrentThread = lambda *_: 1
    with pytest.raises(RuntimeError, match="aclrtGetResInCurrentThread"):
        runtime.DeviceCores.query(0)
