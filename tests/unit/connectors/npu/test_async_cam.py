# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Native CAM message contracts and ownership through the public connector."""

import sys
import tempfile
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from uuid import uuid4

import pytest

from afd_plugin.connectors.npu.async_cam_runtime import async_cam_startup
from tests.unit.fakes.async_cam import (
    RecoveryTestWorld,
    _FakeTensor,
    _topk_payload,
    recording_cam_connector,
)
from tests.unit.fakes.async_cam_startup import MemoryStore, startup_world
from tests.unit.fakes.async_ffn import load_async_modules


@pytest.fixture
def cam(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    _, connector, _ = load_async_modules(monkeypatch)
    return SimpleNamespace(
        create=lambda **kwargs: recording_cam_connector(
            monkeypatch, connector, **kwargs
        ),
        connector_module=connector,
        metadata=sys.modules["afd_plugin.connectors.metadata"],
    )


@pytest.mark.parametrize(
    "layer,dspark,expected", [(2, True, 6), (3, True, 3), (5, True, 3), (3, False, 6)]
)
def test_v41_draft_uses_logical_k_before_registered_buffer_padding(
    cam, layer, dspark, expected
):
    connector = cam.create().connector
    registered = cam.connector_module.RegisteredBufferSession

    session = registered.__new__(registered)
    session.send_attention = lambda *args: None
    connector._session = session
    connector.topk = 6
    connector.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type="deepseek_v41", num_hidden_layers=3
            )
        ),
        speculative_config=SimpleNamespace(
            method="dspark",
            draft_model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(num_experts_per_tok=3)
            ),
        ),
    )
    if not dspark:
        connector.vllm_config.speculative_config = None
    metadata = cam.metadata.AFDTransferMetadata.create_attention_metadata(
        layer_idx=layer, stage_idx=0, seq_len=3
    )
    context = cam.metadata.AFDTransferContext(metadata=metadata)
    hidden = _FakeTensor((3, 16))
    with pytest.raises(ValueError, match="topk_ids shape"):
        connector.send_attn_output(hidden, context, **_topk_payload(3, 9 - expected))
    connector.send_attn_output(hidden, context, **_topk_payload(3, expected))
    assert context.states.topk == 6


def test_async_connector_calls_cam_shaped_ops(cam):
    h = cam.create(pcp_size=3)
    connector, fake_torch = h.connector, h.torch
    hidden_states = _FakeTensor((3, 16))
    metadata = cam.metadata.AFDTransferMetadata.create_attention_metadata(
        layer_idx=2,
        stage_idx=0,
        seq_len=3,
    )
    context = cam.metadata.AFDTransferContext(metadata=metadata)

    output = connector.send_attn_output(
        hidden_states,
        context,
        **_topk_payload(3),
    )
    combined = connector.recv_ffn_output(
        ref_tensor=hidden_states,
        ubatch_idx=0,
    )

    assert output is None
    assert combined.shape == (3, 16)
    assert fake_torch.ops.afd_ascend.calls[0][0] == "dispatch_send"
    assert fake_torch.ops.afd_ascend.calls[1][0] == "combine_recv"
    assert fake_torch.ops.afd_ascend.calls[0][1][3] == cam.connector_module.CAM_COMM_ID
    assert fake_torch.ops.afd_ascend.calls[1][1][4] == cam.connector_module.CAM_COMM_ID
    assert fake_torch.ops.afd_ascend.calls[0][1][5:11] == (3, 16, 2, 2, 4, 4)
    assert fake_torch.ops.afd_ascend.calls[1][1][5:11] == (3, 16, 2, 2, 4, 4)
    assert fake_torch.ops.afd_ascend.calls[0][1][14] == 4
    assert isinstance(context.states, cam.connector_module.AFDAsyncTransferState)
    assert isinstance(context.states, cam.metadata.AFDTransferState)


def test_async_explicit_receive_consumes_matching_pending_dispatch(cam):
    h = cam.create()
    connector, fake_torch = h.connector, h.torch
    hidden_states = _FakeTensor((3, 16))
    contexts = []
    payloads = []
    for layer_idx in (2, 3):
        context = cam.metadata.AFDTransferContext(
            metadata=cam.metadata.AFDTransferMetadata.create_attention_metadata(
                layer_idx=layer_idx, stage_idx=0, seq_len=3
            )
        )
        payload = _topk_payload(3)
        connector.send_attn_output(hidden_states, context, **payload)
        contexts.append(context)
        payloads.append(payload)

    with pytest.raises(RuntimeError, match="does not match the next pending"):
        connector.recv_ffn_output(hidden_states, ubatch_idx=0, context=contexts[1])
    assert len(fake_torch.ops.afd_ascend.calls) == 2

    connector.recv_ffn_output(
        hidden_states,
        ubatch_idx=0,
        context=contexts[0],
        **payloads[1],
    )
    assert fake_torch.ops.afd_ascend.calls[-1][1][1] is payloads[0]["topk_ids"]

    connector.recv_ffn_output(hidden_states, ubatch_idx=0)
    assert fake_torch.ops.afd_ascend.calls[-1][1][1] is payloads[1]["topk_ids"]


@pytest.mark.parametrize("mega", [False, True])
def test_protocol_owns_stage_queue_or_exclusive_window(cam, mega):
    h = cam.create(mega=mega)
    hidden = _FakeTensor((3, 16))
    contexts = [
        cam.metadata.AFDTransferContext(
            cam.metadata.AFDTransferMetadata.create_attention_metadata(
                layer_idx=2, stage_idx=stage, seq_len=3
            )
        )
        for stage in (0, 1)
    ]
    h.connector.send_attn_output(hidden, contexts[0], **_topk_payload(3))
    if mega:
        with pytest.raises(RuntimeError, match="Pull window is pending"):
            h.connector.send_attn_output(hidden, contexts[1], **_topk_payload(3))
        assert len(h.torch.ops.afd_ascend.calls) == 1
        h.connector.recv_ffn_output(hidden, ubatch_idx=0, context=contexts[0])
        h.connector.send_attn_output(hidden, contexts[1], **_topk_payload(3))
    else:
        h.connector.send_attn_output(hidden, contexts[1], **_topk_payload(3))
    h.connector.recv_ffn_output(hidden, ubatch_idx=1, context=contexts[1])
    if mega:
        assert h.torch.ops.afd_ascend.calls[-1][0] == "mega_combine_recv"
        assert h.torch.ops.afd_ascend.calls[-1][1][4] == 0x41464401
        assert h.torch.ops.afd_ascend.calls[-1][1][-2:] == (16, 4)
    else:
        assert h.connector.has_pending_attention
        h.connector.recv_ffn_output(hidden, ubatch_idx=0, context=contexts[0])
    assert not h.connector.has_pending_attention


@pytest.mark.parametrize("mega", [False, True])
def test_failed_combine_retains_original_routing_for_retry(cam, monkeypatch, mega):
    h = cam.create(mega=mega)
    hidden = _FakeTensor((3, 16))
    context = cam.metadata.AFDTransferContext(
        cam.metadata.AFDTransferMetadata.create_attention_metadata(
            layer_idx=2, stage_idx=0, seq_len=3
        )
    )
    payload = _topk_payload(3)
    h.connector.send_attn_output(hidden, context, **payload)
    operation = "afd_mega_combine_recv" if mega else "afd_async_combine_recv"
    with monkeypatch.context() as patch:

        def fail(**kwargs):
            raise RuntimeError("combine launch failed")

        patch.setattr(h.torch.ops.afd_ascend, operation, fail)
        with pytest.raises(RuntimeError, match="combine launch failed"):
            h.connector.recv_ffn_output(hidden, context=context)
    assert h.connector.has_pending_attention
    h.connector.recv_ffn_output(hidden, context=context)
    assert h.torch.ops.afd_ascend.calls[-1][1][1] is payload["topk_ids"]
    assert not h.connector.has_pending_attention


def test_pull_ffn_rejects_separate_receive_and_send(cam):
    h = cam.create(mega=True, role="ffn")
    with pytest.raises(RuntimeError, match="Mega executor"):
        h.connector.recv_attn_output()
    with pytest.raises(RuntimeError, match="Mega executor"):
        h.connector.send_ffn_output(_FakeTensor((3, 16)), None)
    assert not h.torch.ops.afd_ascend.calls


def test_async_ffn_side_dispatch_recv_and_combine_send(cam):
    h = cam.create(role="ffn", tp_size=2, pcp_size=2)
    connector, fake_torch = h.connector, h.torch
    recv_output = connector.recv_attn_output(batch_size=4, layer_idx=1)
    connector.send_ffn_output(recv_output.hidden_states, recv_output.context)

    states = recv_output.context.states
    assert recv_output.hidden_states.shape == (connector.max_num_batched_tokens, 16)
    assert states.dynamic_scales.shape == (connector.max_num_batched_tokens,)
    assert states.group_list.shape == (connector.topology.expert_per_rank,)
    assert fake_torch.ops.afd_ascend.calls[0][0] == "dispatch_recv"
    assert fake_torch.ops.afd_ascend.calls[1][0] == "combine_send"
    assert fake_torch.ops.afd_ascend.calls[0][1][11] == 2
    assert fake_torch.ops.afd_ascend.calls[1][1][12] == 2
    assert fake_torch.ops.afd_ascend.calls[1][1][2] is states.token_nums_rankid_layeridx


def test_async_combine_send_requires_dispatch_recv_token_metadata(cam):
    h = cam.create(role="ffn")
    connector = h.connector
    metadata = cam.metadata.AFDTransferMetadata.create_ffn_metadata(
        layer_idx=1,
        stage_idx=0,
        seq_lens=[4],
    )
    # token_nums_rankid_layeridx is left unset (None) so combine send must fail.
    states = cam.connector_module.AFDAsyncTransferState(
        batch_size=4,
        hidden_size=16,
        topk=2,
        layer_idx=1,
        group_list=_FakeTensor((4,), dtype="int64"),
    )
    context = cam.metadata.AFDTransferContext(metadata=metadata, states=states)

    with pytest.raises(RuntimeError, match="TokenNums_Rankid_Layeridx"):
        connector.send_ffn_output(_FakeTensor((4, 16)), context)


@pytest.mark.parametrize("mega", [False, True])
def test_dispatch_failure_preserves_protocol_window_ownership(cam, monkeypatch, mega):
    h = cam.create(mega=mega)
    connector, fake_torch = h.connector, h.torch
    context = cam.metadata.AFDTransferContext(
        metadata=cam.metadata.AFDTransferMetadata.create_attention_metadata(
            layer_idx=2,
            stage_idx=0,
            seq_len=3,
        )
    )

    def fail_dispatch(*_args, **_kwargs):
        raise RuntimeError("dispatch failed")

    monkeypatch.setattr(
        fake_torch.ops.afd_ascend,
        "afd_mega_dispatch_send" if mega else "afd_async_dispatch_send",
        fail_dispatch,
    )
    with pytest.raises(RuntimeError, match="dispatch failed"):
        connector.send_attn_output(_FakeTensor((3, 16)), context, **_topk_payload(3))
    if mega:
        with pytest.raises(RuntimeError, match="pending"):
            connector.close()
    else:
        connector.close()
        assert not connector.is_initialized


def test_close_releases_every_stage_routing(cam):
    h = cam.create()
    connector, fake_torch = h.connector, h.torch
    references: list[weakref.ReferenceType] = []
    for stage in (0, 1):
        context = cam.metadata.AFDTransferContext(
            metadata=cam.metadata.AFDTransferMetadata.create_attention_metadata(
                layer_idx=2, stage_idx=stage, seq_len=3
            )
        )
        payload = _topk_payload(3)
        references.extend(weakref.ref(tensor) for tensor in payload.values())
        connector.send_attn_output(_FakeTensor((3, 16)), context, **payload)
    del payload, context
    fake_torch.ops.afd_ascend.calls.clear()
    assert all(reference() is not None for reference in references)
    connector.close()
    assert all(reference() is None for reference in references)


@pytest.mark.parametrize(
    "operation",
    ["send_attn_output", "recv_ffn_output", "recv_attn_output", "send_ffn_output"],
)
def test_closed_connector_rejects_transfers_before_native_launch(cam, operation):
    h = cam.create()
    h.connector.close()
    hidden = _FakeTensor((1, 16))
    context = cam.metadata.AFDTransferContext(
        metadata=cam.metadata.AFDTransferMetadata.create_attention_metadata(
            layer_idx=2, stage_idx=0, seq_len=1
        )
    )
    arguments = {
        "send_attn_output": (hidden, context),
        "recv_ffn_output": (hidden,),
        "recv_attn_output": (),
        "send_ffn_output": (hidden, context),
    }
    with pytest.raises(RuntimeError, match="not initialized"):
        getattr(h.connector, operation)(*arguments[operation])
    assert h.torch.ops.afd_ascend.calls == []


def test_reinitialization_updates_legacy_window_reader(cam):
    h = cam.create()
    first_window = h.connector.comm_args
    h.connector.close()
    assert h.connector.comm_args is None
    h.connector.ffn_session().initialize("npu:1", "replacement")
    replacement = h.connector.comm_args
    assert replacement is not None and replacement is not first_window
    assert replacement.device == "npu:1"
    with pytest.raises(AttributeError):
        h.connector.comm_args = first_window


@pytest.mark.parametrize("mega", [False, True])
def test_window_allocation_failure_reaches_peer_before_ready(cam, monkeypatch, mega):
    h = cam.create(mega=mega)
    connector = h.connector
    connector._initialized = False
    connector.ffn_session().release()
    backend = SimpleNamespace(get_hccl_comm_name=lambda rank: "window-failure")
    group = SimpleNamespace(_get_backend=lambda device: backend)
    monkeypatch.setattr(
        cam.connector_module, "init_afd_process_group", lambda **kwargs: group
    )
    store = MemoryStore()
    peer = startup_world(attn=4, ffn=2, store=store)[1]
    connector.graph_startup._store = store
    connector.graph_startup._prefix = peer._prefix

    def fail_allocation(*args, **kwargs):
        raise RuntimeError("window allocation failed")

    monkeypatch.setattr(h.torch, "empty", fail_allocation)
    with pytest.raises(RuntimeError, match="window allocation failed"):
        connector.init_afd_connector()
    with pytest.raises(RuntimeError, match="window allocation failed"):
        peer.check_failure()
    assert not connector.is_initialized and connector.cam_pg is group
    assert connector.comm_args is None


@pytest.fixture
def push_world(monkeypatch, cam):
    return RecoveryTestWorld(monkeypatch, cam.connector_module)


def test_recovery_receivers_use_push_id_with_cancel_word(push_world):
    attention, _, ffn, _ = push_world.members
    hidden = _FakeTensor((3, 16))
    module = push_world.module
    context = module.AFDTransferContext(module.AFDTransferMetadata(2, 0, [3]))
    attention.send_attn_output(hidden, context, **_topk_payload(3))
    attention.recv_ffn_output(hidden, context=context)
    ffn.recv_attn_output()
    _, (_, combine), (_, dispatch) = push_world.torch.ops.afd_ascend.calls
    for args, comm_id in (combine[3:5], dispatch[1:3]):
        assert comm_id == 0
        assert args.shape == (2,) and args.dtype == push_world.torch.float16


@pytest.mark.parametrize("fence_after_send", [False, True])
def test_fenced_attention_keeps_one_matching_zero_result(push_world, fence_after_send):
    connector = push_world.members[0]
    module = push_world.module
    session = connector.ffn_session()
    hidden = _FakeTensor((3, 16))
    context = module.AFDTransferContext(module.AFDTransferMetadata(2, 0, [3]))
    if not fence_after_send:
        session.stop_submitting()
    connector.send_attn_output(hidden, context, **_topk_payload(3))
    if fence_after_send:
        session.stop_submitting()
    assert connector.has_pending_attention
    result = connector.recv_ffn_output(hidden, context=context)
    assert (result.shape, result.dtype) == (hidden.shape, hidden.dtype)
    assert not connector.has_pending_attention
    assert [name for name, _ in push_world.torch.ops.afd_ascend.calls] == (
        ["dispatch_send"] if fence_after_send else []
    )
    with pytest.raises(RuntimeError, match="Retain"):
        connector.close()
    assert push_world.torch.destroyed == []


def test_cancel_copy_precedes_ffn_exit_and_discards_unusable_output(
    push_world, monkeypatch
):
    connector = push_world.members[2]
    session = connector.ffn_session()
    torch = push_world.torch
    entered, released = Event(), Event()

    def wait_for_input():
        entered.set()
        assert released.wait(3)

    monkeypatch.setattr(torch.npu, "synchronize", wait_for_input)
    # Unpacking this result would fail before the expected stop marker.
    monkeypatch.setattr(
        torch.ops.afd_ascend, "afd_async_dispatch_recv", lambda **k: None
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(connector.recv_attn_output)
        try:
            assert entered.wait(3)
            session.stop_submitting()
            stream = session.issue_cancel_copy()
            assert not session.wait_submissions_stopped(0)
            (copy,) = torch.copies
            dest, word_type, source, nonblocking, issued_on = copy
            assert dest is connector.comm_args and word_type == torch.int32
            assert source.device == "cpu" and source.pinned
            assert source.dtype == torch.int32 and nonblocking
            assert issued_on is stream
            with pytest.raises(RuntimeError):
                session.issue_cancel_copy()
        finally:
            released.set()
        with pytest.raises(push_world.module.CAMReceiverStoppedError) as exc:
            pending.result(timeout=3)
    assert exc.value.session is session
    assert session.wait_submissions_stopped(monotonic() + 1)
    with pytest.raises(RuntimeError, match="Retain"):
        connector.close()
    with pytest.raises(push_world.module.CAMReceiverStoppedError):
        connector.recv_attn_output()


REPLACEMENTS = ((0,), (3,), (1, 3), (0, 3), (1, 2), (0, 2), (0, 1), (2, 3))


def test_online_candidate_waits_for_old_writers_before_activation(push_world):
    world = push_world
    change = str(uuid4())
    deadline = monotonic() + 5
    old_groups = [member.cam_pg for member in world.members]
    epochs = world.run(
        lambda member: member.prepare_online_session(change, "fresh", 1234, deadline)
    )
    assert len(set(epochs)) == 1
    store = world.stores[f"afd_async_cam_{change}"]
    prefix = "ffn_graph/" + store.get("ffn_graph/nonce").decode()
    for rank, member in enumerate(world.members):
        assert store.check([f"{prefix}/candidate/{rank}"])
        assert not store.check([f"{prefix}/quiescent/{rank}"])
        assert member.cam_pg is old_groups[rank]
        session = member.ffn_session()
        session.stop_submitting()
        session.issue_cancel_copy()
    assert not world.torch.destroyed
    with pytest.raises(RuntimeError, match="matching CAM candidate"):
        world.members[0].activate_online_session(str(uuid4()))
    assert all(world.run(lambda member: member.activate_online_session(change)))
    assert sorted(map(id, world.torch.destroyed)) == sorted(map(id, old_groups))
    assert all(world.run(lambda member: member.verify_session(change, deadline)))


@pytest.mark.parametrize(
    ("tp", "victim", "pause", "graph_role", "released", "mega", "dspark"),
    [
        (1, 1, False, None, [], False, False),
        (1, 3, True, None, [], False, True),
        (2, 3, True, None, [], False, False),
        (1, 1, False, "attention", [0], False, True),
        (1, 1, False, "ffn", [2, 3], False, False),
        (2, 3, True, "both", [0, 1, 2], False, True),
        (1, 1, False, None, [], True, True),
        (1, 3, True, None, [], True, False),
    ],
)
def test_replacement_joins_via_startup(  # long-test: concurrent cutover handshake
    monkeypatch, cam, tp, victim, pause, graph_role, released, mega, dspark
):
    draft = "draft_graph" if graph_role in ("attention", "both") else "draft"
    world = RecoveryTestWorld(
        monkeypatch,
        cam.connector_module,
        tp=tp,
        graph_role=graph_role,
        mega=mega,
        features=(draft,) if dspark else (),
    )
    assert all(member.graph_startup.online_capable for member in world.members)
    change = str(uuid4())
    deadline = monotonic() + 5
    replacement = world.connector(victim, change)
    world.members[victim] = replacement
    initial = replacement.ffn_session()

    def switch(member):
        def release():
            store = world.stores[f"afd_async_cam_{change}"]
            prefix = "ffn_graph/" + store.get("ffn_graph/nonce").decode()
            assert store.check([f"{prefix}/candidate/{i}" for i in range(4)])
            assert not store.check([f"{prefix}/quiescent/{member.world_rank}"])
            assert not world.torch.destroyed
            world.retired_graphs.append(member.world_rank)

        if member is replacement:
            world.start(member)
        else:
            old = member.ffn_session()
            if pause:
                old.stop_submitting()
                old.issue_cancel_copy()
            member.prepare_online_session(change, "fresh", 1234, deadline, pause=pause)
            assert member.ffn_session() is old
            if not pause:
                old.stop_submitting()
                old.issue_cancel_copy()
            member.activate_online_session(change, release_graph=release)
            world.serve(member)
        return member.verify_session(change, deadline)

    assert all(world.run(switch))
    assert sorted(world.retired_graphs) == released
    if graph_role:
        for member in world.members:
            member.commit_graph_startup()
    store = world.stores[f"afd_async_cam_{change}"]
    nonce = store.get("ffn_graph/nonce").decode()
    assert store.get(f"ffn_graph/{nonce}/quiescent/{victim}") == b"replacement"
    assert replacement.ffn_session() is initial
    assert len({m.graph_startup.session_epoch for m in world.members}) == 1
    if mega and dspark:
        assert all(m.comm_args.words[10] > 0 for m in world.members)
    assert len(world.torch.destroyed) == 3


@pytest.mark.parametrize(
    ("tp", "graphs", "features", "precision", "eligible"),
    [
        (4, "both", (), "W4A8", True),
        (4, "attention", (), "W4A8", True),
        (4, None, ("async",), "W8A8", True),
        (2, "both", (), "W8A8", True),
        (1, "both", (), "W8A8", True),
        (1, "ffn", ("dbo",), "W4A8", True),
        (2, "both", ("sp",), "W4A8", True),
        (1, None, ("async",), "W4A8", True),
        (2, "ffn", ("dbo", "async"), "W4A8", True),
        (2, "both", ("sp", "async"), "W4A8", False),
        (1, "ffn", ("draft",), "W4A8", True),
        (1, "attention", ("draft_graph",), "W4A8", True),
        (2, None, ("draft",), "W4A8", True),
        (2, "both", ("draft_graph",), "W4A8", True),
        (2, "both", ("async", "draft_graph"), "W4A8", False),
    ],
)
def test_online_profile_agreement_across_local_tp_and_ffn_workers(
    monkeypatch, cam, tp, graphs, features, precision, eligible
):
    world = RecoveryTestWorld(
        monkeypatch,
        cam.connector_module,
        tp=tp,
        graph_role=graphs,
        features=features,
        precision=precision,
    )
    assert all(m.graph_startup.online_capable is eligible for m in world.members)
    if not eligible:
        # Even groups that cannot overlap windows retain immediate recovery.
        change = str(uuid4())
        assert all(world.rebuild(change))
        deadline = monotonic() + 5
        assert all(world.run(lambda m: m.verify_session(change, deadline)))
        for member in world.members:
            member.commit_graph_startup()


def test_ffn_replacement_switching_to_mp_keeps_next_round_online(push_world):
    world = push_world
    world.mp_ranks = (2,)
    assert all(world.replace_eager(str(uuid4()), 2, pause=True))
    assert all(m.graph_startup.online_capable for m in world.members)

    ffn = world.members[2]
    old = ffn.ffn_session()
    assert all(world.replace_eager(str(uuid4()), 1, pause=False))
    assert ffn.ffn_session() is not old and old.comm_args is None
    assert len({m.graph_startup.session_epoch for m in world.members}) == 1


def test_ineligible_attention_replacement_cannot_retire_online_group(push_world):
    # Unlike an FFN executor change, TP1 Attention MP cannot join the candidate.
    push_world.mp_ranks = (1,)
    with pytest.raises((ValueError, RuntimeError), match="Inconsistent online CAM"):
        push_world.replace_eager(str(uuid4()), 1, pause=True)
    assert not push_world.torch.destroyed


@pytest.mark.parametrize("mega", [False, True])
def test_dspark_candidate_rejects_mismatched_aux_layers_before_group(
    monkeypatch, cam, mega
):
    world = RecoveryTestWorld(
        monkeypatch, cam.connector_module, mega=mega, features=("draft",)
    )
    spec = world.members[-1].vllm_config.speculative_config
    spec.draft_model_config.hf_text_config.dspark_target_layer_ids = [2]
    change = str(uuid4())
    deadline = monotonic() + 5

    def attempt(member):
        with pytest.raises((ValueError, RuntimeError), match="Inconsistent online CAM"):
            member.prepare_online_session(change, "fresh", 1234, deadline)

    world.run(attempt)
    assert not world.torch.destroyed


def test_graph_release_failure_prevents_peer_retirement(monkeypatch, cam):
    world = RecoveryTestWorld(
        monkeypatch, cam.connector_module, graph_role="both", tp=2
    )
    change = str(uuid4())
    deadline = monotonic() + 5
    world.run(
        lambda member: member.prepare_online_session(change, "fresh", 1234, deadline)
    )
    store = world.stores[f"afd_async_cam_{change}"]
    prefix = "ffn_graph/" + store.get("ffn_graph/nonce").decode()

    def activate(member):
        def release():
            if member.world_rank == 1:
                raise RuntimeError("graph reset failed")

        session = member.ffn_session()
        session.stop_submitting()
        session.issue_cancel_copy()
        with pytest.raises(RuntimeError, match="graph reset failed"):
            member.activate_online_session(change, release_graph=release)

    world.run(activate)
    assert not store.check([f"{prefix}/quiescent/1"])
    assert not world.torch.destroyed


@pytest.mark.parametrize(
    "graph_role,mega", [(None, False), ("both", False), (None, True)]
)
def test_collective_plan_rejection_preserves_active_group_for_fresh_attempt(
    monkeypatch, cam, graph_role, mega
):
    world = RecoveryTestWorld(
        monkeypatch, cam.connector_module, graph_role=graph_role, mega=mega
    )
    change = str(uuid4())
    deadline = monotonic() + 5
    previous = [member.cam_pg for member in world.members]
    ffn = world.members[-1]
    valid = ffn.graph_startup.plan
    ffn.graph_startup.plan = replace(
        valid, executor_error="unsupported weights", quantization=None
    )

    def reject(member):
        with pytest.raises(async_cam_startup.CandidatePlanRejectedError):
            member.prepare_online_session(change, "fresh", 1234, deadline)

    world.run(reject)
    assert not world.torch.destroyed
    assert [member.cam_pg for member in world.members] == previous
    ffn.graph_startup.plan = valid
    retry = str(uuid4())
    assert (
        len(
            set(
                world.run(
                    lambda member: member.prepare_online_session(
                        retry, "fresh", 1235, deadline
                    )
                )
            )
        )
        == 1
    )


def test_mixed_pause_policies_cannot_authorize_cutover(push_world):
    change = str(uuid4())

    def attempt(member):
        with pytest.raises((ValueError, RuntimeError), match="Inconsistent online"):
            member.prepare_online_session(
                change, "fresh", 1234, monotonic() + 5, pause=member.world_rank == 0
            )

    push_world.run(attempt)
    assert not push_world.torch.destroyed


def test_cancelled_pending_records_require_a_local_fence(push_world):
    member = push_world.members[0]
    session = member.ffn_session()
    with pytest.raises(RuntimeError, match="live"):
        session.discard_cancelled_attention()
    session.stop_submitting()
    session.issue_cancel_copy()
    # A refused DS still reserves its matching CR in the admitted step.
    context = SimpleNamespace(metadata=SimpleNamespace(stage_idx=0))
    session.dispatch((context, None, None))
    assert member.has_pending_attention
    session.discard_cancelled_attention()
    assert not member.has_pending_attention


def test_online_activation_rejects_live_session_without_retirement(push_world):
    change = str(uuid4())
    push_world.run(
        lambda member: member.prepare_online_session(
            change, "fresh", 1234, monotonic() + 5
        )
    )
    member = push_world.members[0]
    old = member.cam_pg
    with pytest.raises(RuntimeError, match="not drained"):
        member.activate_online_session(change)
    assert not push_world.torch.destroyed
    assert member.cam_pg is old


@pytest.mark.parametrize("graph_role", ["attention", "ffn"])
@pytest.mark.parametrize("victim", [1, 3])
def test_mixed_roles_share_probe_but_only_graph_survivors_retire_graphs(
    monkeypatch, cam, graph_role, victim
):
    world = RecoveryTestWorld(monkeypatch, cam.connector_module, graph_role=graph_role)
    change = str(uuid4())
    assert all(world.rebuild(change, victim))
    graph_ranks = {0, 1} if graph_role == "attention" else {2, 3}
    assert sorted(world.retired_graphs) == sorted(graph_ranks - {victim})
    deadline = monotonic() + 5
    assert all(world.run(lambda member: member.verify_session(change, deadline)))
    for member in world.members:
        member.commit_graph_startup()
    store = world.stores[f"afd_async_cam_{change}"]
    prefix = "ffn_graph/" + store.get("ffn_graph/nonce").decode()
    for rank in range(4):
        assert store.check([f"{prefix}/probe/{rank}"])
        assert store.check([f"{prefix}/captured/{rank}"]) == (graph_role == "ffn")


@pytest.mark.parametrize("replacements", REPLACEMENTS)
def test_survivors_retire_once_and_verify_replacements(push_world, replacements):
    world = push_world
    change_id = str(uuid4())
    old = [member.cam_pg for member in world.members]
    sessions = [member.ffn_session() for member in world.members]
    assert all(world.rebuild(change_id, *replacements))
    assert sorted(map(id, world.torch.destroyed)) == sorted(
        id(group) for rank, group in enumerate(old) if rank not in replacements
    )
    assert set(world.requests[4:]) == {
        (f"afd_async_cam_{change_id}", "tcp://fresh:1234", rank) for rank in range(4)
    }
    for rank, member in enumerate(world.members):
        assert member.ffn_session() is not sessions[rank]
        assert member.group_name == f"comm-afd_async_cam_{change_id}-{rank}"
        if rank not in replacements:
            assert sessions[rank].comm_args is None
    assert not world.torch.ops.afd_ascend.calls
    deadline = monotonic() + 5
    assert all(world.run(lambda member: member.verify_session(change_id, deadline)))
    store = world.stores[f"afd_async_cam_{change_id}"]
    nonce = store.get("ffn_graph/nonce").decode()
    for rank in range(4):
        marker = store.get(f"ffn_graph/{nonce}/quiescent/{rank}")
        assert (marker == b"replacement") == (rank in replacements)
        assert store.get(f"ffn_graph/{nonce}/candidate/{rank}") == b"ready"
        assert store.get(f"ffn_graph/{nonce}/probe/{rank}") == b"ready"
    assert world.torch.routes == [[0, 4]] * 4
    assert sorted(name for name, _ in world.torch.ops.afd_ascend.calls) == [
        "combine_recv",
        "combine_recv",
        "dispatch_send",
        "dispatch_send",
    ]
    for member in world.members:
        member.close()
        member.close()
    assert (
        len(world.torch.destroyed)
        == len({id(pg) for pg in world.torch.destroyed})
        == len(old) + len(world.members) - len(replacements)
    )


@pytest.mark.parametrize("replacements", [(0,), (3,), (1, 2), (0, 1), (2, 3)])
def test_replacements_rebind_pull_windows_and_probe_all_ranks(
    monkeypatch, cam, replacements
):
    world = RecoveryTestWorld(monkeypatch, cam.connector_module, mega=True)
    old = [
        member.comm_args
        for rank, member in enumerate(world.members)
        if rank not in replacements
    ]
    epoch = world.members[0].graph_startup.session_epoch
    # A failed Store owner must not stop F before local cancellation.
    world.members[0].graph_startup.fail(RuntimeError("old world gone"))
    for rank in (2, 3):
        if rank not in replacements:
            assert world.members[rank].ffn_session().keep_serving(False)
    change_id = str(uuid4())
    assert all(world.rebuild(change_id, *replacements))
    # 10 control/count lines + 32 assignments of 16 + 512 bytes per source.
    active = {10: 17536, 32: -1}
    assert [state.words for state in old] == [active | {104: 1}] * len(old)
    assert len(world.torch.destroyed) == len(old)
    assert all(member.comm_args.words == active for member in world.members)
    next_epoch = world.members[0].graph_startup.session_epoch
    assert next_epoch != epoch
    ops = world.torch.ops.afd_ascend
    assert {args[4]: args[3] for name, args in ops.calls if name == "pull_init"} == {
        member.group_name: next_epoch for member in world.members
    }
    deadline = monotonic() + 5
    assert all(world.run(lambda member: member.verify_session(change_id, deadline)))
    assert {args[3] for name, args in ops.calls if name == "mega_combine_recv"} == {
        member.comm_args for member in world.members[:2]
    }


@pytest.mark.parametrize("buffer_mib,online", [("256", True), ("1", False)])
@pytest.mark.parametrize(
    "rank,word,value,error",
    [
        (2, 32, 0, "source still active"),
        (2, 24, -7, "status -7"),
        (2, 24, -10, "cancelled"),
        (0, 24, -7, "status -7"),
    ],
)
def test_unresolved_pull_receiver_blocks_retirement_on_all_ranks(
    monkeypatch, cam, buffer_mib, online, rank, word, value, error
):
    monkeypatch.setenv("HCCL_BUFFSIZE", buffer_mib)
    world = RecoveryTestWorld(
        monkeypatch, cam.connector_module, mega=True, max_tokens=512
    )
    assert all(m.graph_startup.online_capable is online for m in world.members)
    change = str(uuid4())
    deadline = monotonic() + 5
    if online:
        world.run(lambda m: m.prepare_online_session(change, "fresh", 1234, deadline))
    world.members[rank].comm_args.words[word] = value

    def switch(member):
        session = member.ffn_session()
        session.stop_submitting()
        session.issue_cancel_copy()
        with pytest.raises(RuntimeError, match=error):
            if online:
                member.activate_online_session(change)
            else:
                member.rebuild_session(change, "fresh", 1234, deadline)
        assert member.ffn_session() is session and session.comm_args is not None

    world.run(switch)
    assert not world.torch.destroyed
    store = world.stores[f"afd_async_cam_{change}"]
    prefix = "ffn_graph/" + store.get("ffn_graph/nonce").decode()
    assert not store.check([f"{prefix}/quiescent/{rank}"])
    assert error in store.get(f"{prefix}/error").decode()


@pytest.mark.parametrize("buffer_mib,online", [("256", True), ("1", False)])
def test_pull_shutdown_after_recovery_deadline_uses_fresh_budget(
    monkeypatch, cam, buffer_mib, online
):
    monkeypatch.setenv("HCCL_BUFFSIZE", buffer_mib)
    world = RecoveryTestWorld(
        monkeypatch, cam.connector_module, mega=True, max_tokens=16 if online else 512
    )
    assert all(m.graph_startup.online_capable is online for m in world.members)
    change = str(uuid4())
    deadline = monotonic() + 5
    if online:
        old = [member.comm_args for member in world.members]
        epochs = world.run(
            lambda m: m.prepare_online_session(change, "fresh", 1234, deadline)
        )
        assert len(set(epochs)) == 1
        assert all(state.words == {10: 17536, 32: -1} for state in old)
        for member in world.members:
            session = member.ffn_session()
            session.stop_submitting()
            session.issue_cancel_copy()
        old[0].words[24] = -10
        assert all(world.run(lambda m: m.activate_online_session(change)))
        assert all(state.words[104] == 1 for state in old)
        assert all(m.comm_args.words == {10: 17536, 32: -1} for m in world.members)
    else:
        assert all(world.rebuild(change, 1))
        assert all(m.comm_args.words == {32: -1} for m in world.members)
    assert all(world.run(lambda member: member.verify_session(change, deadline)))

    # Advance only the startup clock beyond both survivor and replacement
    # budgets. Real quiet/stopped messages still have to cross the Store.
    monkeypatch.setattr(
        async_cam_startup,
        "time",
        SimpleNamespace(monotonic=lambda: monotonic() + 100, sleep=sleep),
    )

    def shutdown(member):
        if member.world_rank >= member.attn_size:
            session = member.ffn_session()
            session.drain(lambda: pytest.fail("idle Pull has no active source"))
            session.finish_receiver()
        member.close()

    world.run(shutdown)
    assert all(not member.is_initialized for member in world.members)


def test_pull_immediate_recovery_when_only_one_source_fits(monkeypatch, cam):
    monkeypatch.setenv("HCCL_BUFFSIZE", "1")
    # Each source fits individually, but the two publication slots exceed 1 MiB.
    world = RecoveryTestWorld(
        monkeypatch, cam.connector_module, mega=True, max_tokens=512
    )
    assert not any(m.graph_startup.online_capable for m in world.members)
    # A fenced Attention Combine may report cancellation in the old window.
    world.members[0].comm_args.words[24] = -10
    change = str(uuid4())
    assert all(world.rebuild(change, 1))
    assert all(m.comm_args.words == {32: -1} for m in world.members)
    deadline = monotonic() + 5
    assert all(world.run(lambda member: member.verify_session(change, deadline)))


@pytest.mark.parametrize("tp", [1, 2])
def test_pull_stop_is_cancellation_only_for_fenced_session(monkeypatch, cam, tp):
    world = RecoveryTestWorld(monkeypatch, cam.connector_module, mega=True, tp=tp)
    member = world.members[0]
    session = member.ffn_session()
    member.comm_args.words[24] = -10
    with pytest.raises(RuntimeError, match="status -10"):
        session.after_step()
    session.stop_submitting()
    session.issue_cancel_copy()
    if tp == 1:
        with pytest.raises(world.module.CAMReceiverStoppedError):
            session.after_step()
    else:
        session.after_step()
    member.comm_args.words[24] = -7
    with pytest.raises(RuntimeError, match="status -7"):
        session.after_step()


@pytest.mark.parametrize("fence_after_send", [False, True])
def test_pull_tp2_cancellation_preserves_paired_shards_for_gather(
    monkeypatch, cam, fence_after_send
):
    world = RecoveryTestWorld(monkeypatch, cam.connector_module, tp=2, mega=True)
    member = world.members[0]
    session = member.ffn_session()
    hidden = _FakeTensor((3, 16))
    module = world.module
    if not fence_after_send:
        session.stop_submitting()
    with member.attention_step():
        for layer in (2, 3):
            ctx = module.AFDTransferContext(module.AFDTransferMetadata(layer, 0, [3]))
            member.send_attn_output(hidden, ctx, **_topk_payload(3))
            if layer == 2 and fence_after_send:
                session.stop_submitting()
            result = member.recv_ffn_output(hidden, context=ctx)
            assert (result.shape, result.dtype) == (hidden.shape, hidden.dtype)
            assert not member.has_pending_attention
    assert [name for name, _ in world.torch.ops.afd_ascend.calls] == (
        ["mega_dispatch_send"] if fence_after_send else []
    )


def test_pull_tp2_never_falls_back_to_attention_owned_inputs(monkeypatch, cam):
    monkeypatch.setenv("HCCL_BUFFSIZE", "1")
    with pytest.raises((ValueError, RuntimeError), match="inbox capacity"):
        RecoveryTestWorld(
            monkeypatch,
            cam.connector_module,
            tp=2,
            mega=True,
            mp_ranks=(2,),
            max_tokens=1024,
        )


@pytest.mark.parametrize(
    "pause,precision,mp_ranks",
    [
        (False, "W4A8", ()),
        (True, "W4A8", ()),
        (False, "W8A8", (2,)),
    ],
)
def test_pull_tp2_rebinds_each_physical_slot_after_ordered_drain(
    monkeypatch, cam, pause, precision, mp_ranks
):
    world = RecoveryTestWorld(
        monkeypatch,
        cam.connector_module,
        tp=2,
        mega=True,
        precision=precision,
        mp_ranks=mp_ranks,
    )
    change = str(uuid4())
    deadline = monotonic() + 5
    old = [member.comm_args for member in world.members]

    def switch(member):
        session = member.ffn_session()
        if pause:
            session.stop_submitting()
            session.issue_cancel_copy()
        member.prepare_online_session(change, "fresh", 1234, deadline, pause=pause)
        assert member.comm_args is old[member.world_rank]
        if not pause:
            session.stop_submitting()
            session.issue_cancel_copy()
        member.activate_online_session(change)
        return member.verify_session(change, deadline)

    assert all(world.run(switch))
    assert all(state.words[104] == 1 for state in old)
    assert all(m.comm_args.words == {10: 9088, 32: -1} for m in world.members)
    assert len({m.graph_startup.session_epoch for m in world.members}) == 1


def test_nonfinite_recovery_probe_fails_the_round(push_world, monkeypatch):
    change_id = str(uuid4())
    assert all(push_world.rebuild(change_id, 3))
    invalid = SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: False))
    monkeypatch.setattr(push_world.torch, "isfinite", lambda output: invalid)

    def verify(member):
        with pytest.raises(RuntimeError, match="non-finite"):
            member.verify_session(change_id, monotonic() + 5)

    push_world.run(verify)


@pytest.mark.parametrize("op", ["afd_async_dispatch_send", "afd_async_combine_recv"])
def test_probe_transfer_error_fails_all_ranks(push_world, monkeypatch, op):
    change_id = str(uuid4())
    assert all(push_world.rebuild(change_id))
    ops = push_world.torch.ops.afd_ascend
    transfer = getattr(ops, op)

    def fail_one_attention(**kwargs):
        if kwargs["attn_rank_id"] == 0:
            raise RuntimeError("CAM transfer failed")
        return transfer(**kwargs)

    monkeypatch.setattr(ops, op, fail_one_attention)

    def verify(member):
        with pytest.raises(RuntimeError, match="CAM transfer failed"):
            member.verify_session(change_id, monotonic() + 5)
        with pytest.raises(RuntimeError, match="unexpected CAM verification"):
            member.verify_session(change_id, monotonic() + 5)
        with pytest.raises(RuntimeError, match="Retain"):
            member.close()

    push_world.run(verify)
    assert len(push_world.torch.destroyed) == 4


def test_disagreeing_old_sessions_keep_all_windows(push_world):
    members = push_world.members
    sessions = [member.ffn_session() for member in members]
    members[0].graph_startup.session_epoch += 1
    with pytest.raises(RuntimeError, match="retired session"):
        push_world.rebuild(str(uuid4()))
    assert not push_world.torch.destroyed
    for member, session in zip(members, sessions, strict=True):
        assert member.ffn_session() is session
        assert session.comm_args is not None
        with pytest.raises(RuntimeError, match="Retain"):
            member.close()


@pytest.mark.parametrize("mega", [False, True], ids=["push", "pull"])
@pytest.mark.parametrize("replacements", [(3,), (1, 3)])
def test_failed_replacement_window_preserves_every_survivor(
    monkeypatch, cam, mega, replacements
):
    world = RecoveryTestWorld(monkeypatch, cam.connector_module, mega=mega)
    survivors = [m for m in world.members if m.world_rank not in replacements]
    old = [member.ffn_session() for member in survivors]

    def window(name, rank):
        if rank == 3:
            raise RuntimeError("replacement window unavailable")
        return world.window(name, rank)

    monkeypatch.setattr(world.module, "query_hccl_window", window)
    with pytest.raises(RuntimeError, match="replacement window unavailable"):
        world.rebuild(str(uuid4()), *replacements)
    assert not world.torch.destroyed
    for member, session in zip(survivors, old, strict=True):
        assert member.ffn_session() is session
        assert session.comm_args is not None
        with pytest.raises(RuntimeError, match="Retain"):
            member.close()


@pytest.mark.parametrize("failure", ["group", "overlap", "destroy", "late"])
def test_rebuild_failure_never_retries_retirement(push_world, failure, monkeypatch):
    world, connector = push_world, push_world.members[0]
    session, group = connector.ffn_session(), connector.cam_pg
    now = SimpleNamespace(monotonic=monotonic, sleep=sleep)
    monkeypatch.setattr(sys.modules[connector.graph_startup.__module__], "time", now)

    def create(**kwargs):
        candidate = world.join(**kwargs)
        if kwargs["rank"] != 0:
            return candidate
        if failure == "group":
            raise RuntimeError("group unavailable")
        if failure == "overlap":
            world.windows[f"comm-{kwargs['group_name']}-0"] = world.windows[
                connector.group_name
            ]
        return candidate

    def destroy(pg):
        world.torch.destroyed.append(pg)
        if pg is not group:
            return
        if failure == "destroy":
            raise RuntimeError("destroy failed")
        now.monotonic = lambda: float("inf")

    monkeypatch.setattr(world.module, "init_afd_process_group", create)
    monkeypatch.setattr(world.torch.distributed, "destroy_process_group", destroy)
    args = (str(uuid4()), "fresh", 1234, monotonic() + 5)
    with pytest.raises(
        (TimeoutError, RuntimeError), match="group|overlap|destroy|expired"
    ):
        world.rebuild(args[0])
    with pytest.raises((TimeoutError, RuntimeError)):
        connector.rebuild_session(*args)
    with pytest.raises(RuntimeError, match="Retain"):
        connector.close()
    assert connector.cam_pg is (None if failure == "late" else group)
    assert session.comm_args is not None
    if failure in {"destroy", "late"}:
        assert sum(pg is group for pg in world.torch.destroyed) == 1
    else:
        assert not world.torch.destroyed
