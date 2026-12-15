# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Registered transport geometry, slot ownership and transfer errors."""

import logging
import sys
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


@pytest.mark.parametrize(
    ("sync_error", "message"),
    [(None, "state=3, error=4, round=0"), (RuntimeError("507035"), "507035")],
)
def test_failed_single_round_reports_source_before_waiting_for_return(
    sync_error, message, registered_runtime
):
    torch, runtime = registered_runtime
    topology = SimpleNamespace(world_rank=3, attn_size=4)
    session = runtime.RegisteredBufferSession(None, topology, 4096, 6, 4096, 2, 16384)
    context = SimpleNamespace(metadata=SimpleNamespace(stage_idx=0, layer_idx=7))
    session.pending = SimpleNamespace(
        rounds=1,
        status=None,
        context=context,
        sent=SimpleNamespace(synchronize=Mock(side_effect=sync_error)),
    )
    session.owner = SimpleNamespace(
        send_status=torch.tensor([3, 4, 0], dtype=torch.int32)
    )
    session.cfg = {}
    with pytest.raises(
        RuntimeError, match=rf"DispatchSend.*rank 3, layer 7.*{message}"
    ):
        session.combine(0, context)


@pytest.mark.parametrize(
    ("sent", "received", "receive_rounds", "message"),
    [
        # The send's BAD_ROUTE must take precedence over the receive's BAD_TASK.
        (
            [3, 4],
            [3, 2],
            [1, 0, 1],
            "DispatchSend failed on rank 0, layer 7: state=3, error=4",
        ),
        ([2, 0], [3, 4], [1, 1, 1], r"CombineRecv failed on rank 0, layer 7: \[3, 4\]"),
    ],
)
def test_attention_step_rejects_only_the_receive_for_a_failed_send(
    monkeypatch, registered_runtime, sent, received, receive_rounds, message
):
    torch, runtime = registered_runtime
    session, tasks, returns = cpu_registered_attention(
        monkeypatch, runtime, torch, megaffn=False
    )
    session.layout = SimpleNamespace(layers=(0, 7, 8))
    x = torch.ones((1, 4), dtype=torch.bfloat16)
    ids, weights = torch.tensor([[0, 1]]), torch.ones((1, 2))

    with pytest.raises(RuntimeError, match=message), session.attention_step():
        for layer in session.layout.layers:
            context = SimpleNamespace(
                metadata=SimpleNamespace(stage_idx=0, layer_idx=layer)
            )
            session.owner.send_status[:2] = torch.tensor(sent if layer == 7 else [2, 0])
            session.owner.recv_status[:2] = torch.tensor(
                received if layer == 7 else [2, 0]
            )
            with session.attention_step():
                session.dispatch(context, x, ids, weights, 1)
                session.combine(0, context)

    # Only the matching receive can be rejected at admission. Later dispatches
    # in this step keep their round counts until the batched check reports failure.
    assert [unpack("<16I", task)[6] for task in tasks] == [1, 1, 1]
    assert [unpack("<16I", task)[6] for task in returns] == receive_rounds
    with pytest.raises(RuntimeError, match="pending return"), session.attention_step():
        pytest.fail("The failed session admitted another step")
    with pytest.raises(RuntimeError, match="pending return"):
        session.dispatch(context, x, ids, weights, 1)
    with pytest.raises(RuntimeError, match="Outstanding"):
        session.prepare_close(True)


def test_aborted_attention_step_cannot_resume_an_unmatched_dispatch(
    monkeypatch, registered_runtime
):
    torch, runtime = registered_runtime
    session, _, _ = cpu_registered_attention(monkeypatch, runtime, torch, megaffn=False)
    context = SimpleNamespace(metadata=SimpleNamespace(stage_idx=0, layer_idx=0))
    x = torch.ones((1, 4), dtype=torch.bfloat16)
    with (
        pytest.raises(RuntimeError, match="before CombineRecv"),
        session.attention_step(),
    ):
        session.dispatch(context, x, torch.tensor([[0, 1]]), torch.ones((1, 2)), 1)
    with pytest.raises(RuntimeError, match="aborted"):
        session.combine(0, context)


def test_attention_step_reuses_slot_for_single_and_multiple_rounds(
    monkeypatch, registered_runtime
):
    torch, runtime = registered_runtime
    session, tasks, returns = cpu_registered_attention(
        monkeypatch, runtime, torch, megaffn=False, capacity=65, backend_rows=32
    )
    context = SimpleNamespace(metadata=SimpleNamespace(stage_idx=0, layer_idx=0))
    x = torch.ones((65, 4), dtype=torch.bfloat16)
    ids, weights = torch.tensor([[0, 1]]).expand(65, -1), torch.ones((65, 2))
    for lengths in ((65, 1), (0, 65)):
        with session.attention_step():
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
    assert len(binding) == 5  # owner, group, topk, rank, device; no internal config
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
        SimpleNamespace(attn_size=attn, expert_per_rank=32),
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
def test_source_id_wrap_waits_for_successful_return(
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
    session.owner.recv_status[0] = 3
    with pytest.raises(RuntimeError, match="CombineRecv failed"):
        session.combine(0, context)
    with pytest.raises(RuntimeError, match="pending return"):
        session.dispatch(context, x, idx, weights, 1)
    session.owner.recv_status[0] = 2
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
