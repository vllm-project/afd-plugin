# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Native CAM message contracts and ownership through the public connector."""

import sys
import weakref
from types import SimpleNamespace

import pytest

from tests.unit.fakes.async_cam import (
    _FakeTensor,
    _topk_payload,
    cam_vllm_config,
    recording_cam_connector,
)
from tests.unit.fakes.async_cam_startup import MemoryStore, startup_world
from tests.unit.fakes.async_ffn import load_async_modules


@pytest.fixture
def cam(monkeypatch):
    _, connector, _ = load_async_modules(monkeypatch)
    return SimpleNamespace(
        create=lambda **kwargs: recording_cam_connector(
            monkeypatch, connector, **kwargs
        ),
        connector_module=connector,
        metadata=sys.modules["afd_plugin.connectors.metadata"],
    )


def test_bf16_push_waits_for_all_producers_and_receivers(cam):
    first, last, receiver, peer = startup_world()
    session = cam.connector_module.BF16PushCAMSession("bf16", receiver)
    assert session.requires_drain
    assert session.keep_serving(False)
    first._publish("push_quiet")
    assert session.keep_serving(True)
    with pytest.raises(RuntimeError, match="producers are live"):
        session.finish_receiver()
    last._publish("push_quiet")
    assert not session.keep_serving(True)
    assert not session.keep_serving(False)
    with pytest.raises(RuntimeError, match="receiver is live"):
        session.prepare_close(True)
    for rank in (first, last, peer):
        rank._publish("push_stopped")
    session.finish_receiver()
    session.prepare_close(True)
    assert first._store.check(first._keys("push_stopped", range(4)))


def test_bf16_push_close_publishes_quiet_after_device_fence(cam):
    producer, receiver = startup_world(1, 1)
    session = cam.connector_module.BF16PushCAMSession("bf16", producer)
    quiet = producer._keys("push_quiet", range(1))
    session.prepare_close(False)
    assert not producer._store.check(quiet)

    def fence():
        assert not producer._store.check(quiet)
        receiver._publish("push_stopped")

    sys.modules["torch"].npu.synchronize.side_effect = fence
    session.prepare_close(True)
    assert producer._store.check(quiet)


@pytest.mark.parametrize("failure", ["pending", "device", "quiet"])
def test_bf16_push_failed_close_notifies_waiting_peer(cam, monkeypatch, failure):
    h = cam.create(tp_size=1)
    producer, receiver = startup_world(1, 1)
    session_type = cam.connector_module.BF16PushCAMSession
    session = session_type("bf16", producer)
    peer = session_type("bf16", receiver)
    h.connector._session = session
    session.comm_args = window = object()
    quiet = producer._keys("push_quiet", range(1))

    if failure == "pending":
        session.pending[0] = [object()]
        message = "combine is pending"
    elif failure == "device":
        message = "device fence failed"

        def fail_fence():
            raise RuntimeError(message)

        monkeypatch.setattr(h.torch.npu, "synchronize", fail_fence)
    else:
        message = "quiet publication failed"
        publish = producer._store.set

        def fail_quiet(key, value):
            if key in quiet:
                raise RuntimeError(message)
            publish(key, value)

        monkeypatch.setattr(producer._store, "set", fail_quiet)

    with pytest.raises(RuntimeError, match=message):
        h.connector.close()
    assert h.connector.is_initialized and h.connector.comm_args is window
    assert not producer._store.check(quiet)
    with pytest.raises(RuntimeError, match=message):
        peer.keep_serving(True)
    with pytest.raises(RuntimeError, match="retain resources"):
        peer.validate_shutdown()


def test_bf16_push_close_preserves_original_error_if_store_is_lost(cam):
    producer, _ = startup_world(1, 1)
    session = cam.connector_module.BF16PushCAMSession("bf16", producer)
    producer._store.closed = True
    original = RuntimeError("device fence failed")
    sys.modules["torch"].npu.synchronize.side_effect = original
    with pytest.raises(RuntimeError) as raised:
        session.prepare_close(True)
    assert raised.value is original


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


def _bf16_connector(cam, role, override, attn_size=2):
    extra = {"attn_ranks_per_dp": 1, "dynamicQuant": 0}
    if override is not None:
        extra["hccl_buffer_size"] = override
    config = cam_vllm_config(extra_config=extra)
    config.scheduler_config.max_num_batched_tokens = 4096
    config.model_config.hf_config = SimpleNamespace(
        hidden_size=2048, num_experts_per_tok=6, n_routed_experts=64
    )
    module = cam.connector_module
    afd = module.AFDConfig(
        connector="CAMAsyncAFDConnector",
        role=role,
        num_attention_ranks=attn_size,
        num_ffn_ranks=2,
    )
    return module.CAMAsyncAFDConnector(0, 0, config, afd, 0)


@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize(
    ("env", "override", "attn_size", "message"),
    [
        ("64", 64, 2, "Attention requires 100676032 bytes and FFN requires 33653408"),
        ("96", None, 2, "Attention requires 100676032"),
        ("100", 100, 7, "FFN requires 117786848"),
        ("128", 256, 2, "must match HCCL_BUFFSIZE"),
        ("128MiB", None, 2, "requires HCCL_BUFFSIZE"),
        ("0", None, 2, "requires HCCL_BUFFSIZE"),
        ("32769", None, 2, "requires HCCL_BUFFSIZE"),
    ],
)
def test_bf16_rejects_window_before_hccl(
    cam, monkeypatch, role, env, override, attn_size, message
):
    monkeypatch.setenv("HCCL_BUFFSIZE", env)
    monkeypatch.setenv("BATCH_SIZE_FACTOR", "0.015625")
    monkeypatch.setattr(
        cam.connector_module,
        "init_afd_process_group",
        lambda **kw: pytest.fail("entered HCCL"),
    )
    connector = _bf16_connector(cam, role, override, attn_size)
    with pytest.raises(ValueError, match=message):
        connector.init_afd_connector()


@pytest.mark.parametrize(
    ("env", "override", "expected"),
    [(None, None, 408), ("97", None, 97), ("128", 128, 128)],
)
def test_bf16_window_is_agreed_before_group_creation(
    cam, monkeypatch, env, override, expected
):
    if env is None:
        monkeypatch.delenv("HCCL_BUFFSIZE", raising=False)
    else:
        monkeypatch.setenv("HCCL_BUFFSIZE", env)
    connector = _bf16_connector(cam, "ffn", override)
    signatures = []
    monkeypatch.setattr(
        connector.graph_startup,
        "initialize",
        lambda store, layout: signatures.append(layout),
    )
    monkeypatch.setattr(
        cam.connector_module, "create_hccl_process_group_options", lambda size: size
    )

    def rendezvous(*, pg_options, store_callback, **kwargs):
        assert pg_options == expected
        store_callback(MemoryStore())
        raise RuntimeError("stop before HCCL")

    monkeypatch.setattr(cam.connector_module, "init_afd_process_group", rendezvous)
    with pytest.raises(RuntimeError, match="stop before HCCL"):
        connector.init_afd_connector()
    assert signatures[0].startswith(f"bf16_v1:{expected}:")
