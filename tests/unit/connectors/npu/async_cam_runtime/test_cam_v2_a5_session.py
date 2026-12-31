# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CAM V2 attention submission and error boundaries on Ascend 950."""

import logging
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from tests.unit.fakes.async_ffn import load_host_module


@pytest.fixture
def cam_v2_attention(monkeypatch, request):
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
    load_host_module(
        monkeypatch,
        "afd_plugin.connectors.npu.async_cam_runtime.registered_buffer_session",
    )
    load_host_module(
        monkeypatch, "afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_session"
    )
    runtime = load_host_module(
        monkeypatch, "afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_pd_session"
    )
    role, windows, quantum, capacity = getattr(request, "param", ("pa", 1, 32768, 512))
    topology = SimpleNamespace(
        world_rank=int(role == "da"),
        world_size=4,
        attn_size=2,
        ffn_size=2,
        expert_per_rank=128,
    )
    session = runtime.CamV2A5PDSession(
        None,
        topology,
        4096,
        6,
        capacity,
        1,
        pd_role=role,
        da_window_count=windows,
        pa_comm_round_tokens=quantum,
        dispatch_dtype="bf16",
    )
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            current_stream=lambda device: stream, stream=lambda stream: nullcontext()
        ),
        raising=False,
    )
    context = SimpleNamespace(metadata=SimpleNamespace(stage_idx=0, layer_idx=1))
    x = torch.ones((1, 4096), dtype=torch.bfloat16)
    routes = torch.zeros((1, 6), dtype=torch.int64)
    weights = torch.ones((1, 6))
    session.stream = stream
    session.device = x.device
    session.layer_slot = {1: 0}
    session.sf = torch.empty((1, 1), dtype=torch.int16)
    session.arena = {
        key: torch.empty(1)
        for key in (
            "buffer",
            "workspace",
            "device_context",
            "control",
            "return_control",
            "slot_credit",
        )
    }
    session.comm_ops = SimpleNamespace(
        afd_async_dispatch_send_arch35_v2=lambda *args: (
            torch.empty(1),
            torch.empty(1),
        ),
        afd_async_combine_recv_arch35_v2=lambda *args: (x, None),
    )
    session.owner = SimpleNamespace(last_error=lambda: 7)
    session._owners[role] = session.owner
    if role == "da":
        session._da_arenas = tuple(
            {name: torch.empty_like(value) for name, value in session.arena.items()}
            for _ in range(windows)
        )
    return session, context, x, routes, weights


@pytest.mark.parametrize("force", [True, False])
@pytest.mark.parametrize("valid", [0, 2, 3])
def test_source_keeps_send_and_return_ids_paired(
    cam_v2_attention, monkeypatch, force, valid
):
    torch = pytest.importorskip("torch")
    session, context, x, _, _ = cam_v2_attention
    session.topology.world_rank = 1
    session.transport_rank = 1
    config = SimpleNamespace(enable_force_eplb=force)
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ascend_config",
        SimpleNamespace(get_ascend_config=lambda: config),
    )

    def table(**kwargs):
        cursor = torch.arange(kwargs["num_tokens"] * kwargs["top_k"])
        return cursor % 2 * 128 + cursor // 2 % 128

    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.fused_moe.force_eplb",
        SimpleNamespace(_build_round_robin_topk=table),
    )
    session.prepare_force_eplb()
    sent = []
    returned = []

    def receive(ids, *args):
        returned.append(ids.clone())
        return x.expand(3, -1), None

    session.comm_ops = SimpleNamespace(
        afd_async_dispatch_send_arch35_v2=lambda x, sf, ids, weights, *args: (
            sent.append((ids.clone(), weights.clone()))
        ),
        afd_async_combine_recv_arch35_v2=receive,
    )
    original = torch.full((3, 6), 33, dtype=torch.int64)
    weights = torch.arange(18, dtype=torch.float32).view(3, 6)
    with session.attention_step():
        session.dispatch(context, x.expand(3, -1), original, weights, valid)
        session.combine(0, context)
    expected = original.clone()
    if force:
        start = valid * 3
        expected = torch.tensor(
            [
                [128 + i, i + 1, 129 + i, i + 2, 130 + i, i + 3]
                for i in range(start, start + 9, 3)
            ]
        )
    expected[valid:] = -1
    assert torch.equal(sent[0][0], expected) and torch.equal(returned[0], expected)
    assert torch.equal(sent[0][1], weights)
    assert torch.all(original == 33)


@pytest.mark.parametrize("in_forward", [True, False])
def test_cam_v2_return_defers_device_error_until_drain(cam_v2_attention, in_forward):
    session, context, x, routes, weights = cam_v2_attention
    with session.attention_step() if in_forward else nullcontext():
        for _ in range(2):
            session.dispatch(context, x, routes, weights, 1)
            assert session.combine(0, context).equal(x)
            assert not session.has_pending_attention
    with pytest.raises(RuntimeError, match="device status 7"):
        session.prepare_close(initialized=True)


def test_cam_v2_incomplete_attention_forward_is_rejected(cam_v2_attention):
    session, context, x, routes, weights = cam_v2_attention
    with (
        pytest.raises(RuntimeError, match="before CombineRecv"),
        session.attention_step(),
    ):
        session.dispatch(context, x, routes, weights, 1)
    assert session.has_pending_attention


@pytest.fixture
def stream_trace(cam_v2_attention, monkeypatch):
    """Observe stream dependencies at the torch boundary, without a device."""
    torch = pytest.importorskip("torch")
    events = []

    def make_stream(name):
        return SimpleNamespace(
            name=name,
            wait_stream=lambda src: events.append(("wait", name, src.name)),
        )

    consumer = make_stream("consumer")
    peer = make_stream("peer")
    cam_v2_attention[0].stream = make_stream("cam")
    active = consumer

    @contextmanager
    def use_stream(stream):
        nonlocal active
        previous, active = active, stream
        try:
            yield
        finally:
            active = previous

    def record(tensor, stream):
        events.append(("record", tensor.data_ptr(), stream.name))

    monkeypatch.setattr(torch.Tensor, "record_stream", record)
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: active)
    monkeypatch.setattr(torch.npu, "stream", use_stream)
    return events, peer


@pytest.mark.parametrize(
    "cam_v2_attention", [("pa", 1, 32768, 512), ("da", 1, 32768, 512)], indirect=True
)
def test_peer_return_fences_the_original_consumer(cam_v2_attention, stream_trace):
    torch = pytest.importorskip("torch")
    session, context, x, routes, weights = cam_v2_attention
    events, peer = stream_trace
    result = x.clone()

    def send(*args):
        events.append(("DS", torch.npu.current_stream(x.device).name))

    def receive(*args):
        events.append(("CR", torch.npu.current_stream(x.device).name))
        return result, None

    session.comm_ops = SimpleNamespace(
        afd_async_dispatch_send_arch35_v2=send,
        afd_async_combine_recv_arch35_v2=receive,
    )
    with session.attention_step():
        session.dispatch(context, x, routes, weights, 1)
        with torch.npu.stream(peer):
            output = session.combine(0, context)
    assert events[0] == ("wait", "cam", "consumer")
    assert set(events[1:4]) == {
        ("record", tensor.data_ptr(), "cam") for tensor in (x, routes, weights)
    }
    assert events[4:] == [
        ("DS", "cam"),
        ("CR", "cam"),
        ("wait", "consumer", "cam"),
        ("record", output.data_ptr(), "consumer"),
    ]


@pytest.mark.parametrize(
    "cam_v2_attention", [("pa", 1, 32768, 512), ("da", 2, 32768, 512)], indirect=True
)
def test_failed_return_blocks_window_reuse_and_owner_release(cam_v2_attention):
    session, context, x, routes, weights = cam_v2_attention

    def fail_receive(*args):
        raise RuntimeError("CR submission failed")

    session.comm_ops.afd_async_combine_recv_arch35_v2 = fail_receive
    session.owner.close = lambda store: pytest.fail("released outstanding CAM owner")
    with (
        pytest.raises(RuntimeError, match="CR submission failed"),
        session.attention_step(),
    ):
        session.dispatch(context, x, routes, weights, 1)
        session.combine(0, context)
    assert session.has_pending_attention
    with pytest.raises(RuntimeError, match="close the session"):
        session.dispatch(context, x, routes, weights, 1)
    with pytest.raises(RuntimeError, match="Outstanding CAM V2 PD transaction"):
        session.prepare_close(initialized=True)
    assert session.has_pending_attention


def test_cam_v2_failed_forward_cannot_reuse_submitted_window(cam_v2_attention):
    session, context, x, routes, weights = cam_v2_attention
    original = ValueError("failed after return submission")
    with pytest.raises(ValueError) as error, session.attention_step():
        session.dispatch(context, x, routes, weights, 1)
        session.combine(0, context)
        raise original
    assert error.value is original
    with (
        pytest.raises(RuntimeError, match="close the session"),
        session.attention_step(),
    ):
        pytest.fail("a failed forward admitted a new step")
    with pytest.raises(RuntimeError, match="close the session"):
        session.dispatch(context, x, routes, weights, 1)
    with pytest.raises(RuntimeError, match="device status 7"):
        session.prepare_close(initialized=True)


@pytest.mark.parametrize("cam_v2_attention", [("pa", 1, 4096, 10000)], indirect=True)
def test_round_dispatch_reserves_full_generation_span(cam_v2_attention):
    session, context, x, routes, weights = cam_v2_attention
    publications = []
    returns = []

    def send(*args):
        publications.append((args[11], args[12], args[14]))

    def receive(*args):
        returns.append((args[7], args[9], args[10]))
        return x.expand(args[7], -1), None

    session.comm_ops = SimpleNamespace(
        afd_async_dispatch_send_arch35_v2=send,
        afd_async_combine_recv_arch35_v2=receive,
    )
    with session.attention_step():
        for rows in (10000, 0):
            session.dispatch(
                context,
                x.expand(rows, -1),
                routes.expand(rows, -1),
                weights.expand(rows, -1),
                rows,
            )
            assert session.combine(0, context).shape == (rows, 4096)
    # The device can consume three rounds, but the next publication reserves
    # the full eight-generation interval even for an empty batch.
    assert publications == returns == [(10000, 1, 4096), (0, 9, 4096)]


@pytest.mark.parametrize("cam_v2_attention", [("da", 2, 32768, 512)], indirect=True)
def test_window_returns_match_original_generation_and_context(cam_v2_attention):
    session, first, x, routes, weights = cam_v2_attention
    second = SimpleNamespace(metadata=SimpleNamespace(stage_idx=1, layer_idx=1))
    stale = SimpleNamespace(metadata=first.metadata)
    publications = []
    returns = []

    def send(*args):
        publications.append((args[4].data_ptr(), args[12]))

    def receive(*args):
        returns.append((args[1].data_ptr(), args[9]))
        return x, None

    session.comm_ops = SimpleNamespace(
        afd_async_dispatch_send_arch35_v2=send,
        afd_async_combine_recv_arch35_v2=receive,
    )
    with session.attention_step():
        session.dispatch(first, x, routes, weights, 1)
        session.dispatch(second, x, routes, weights, 1)
        with pytest.raises(RuntimeError, match="unavailable"):
            session.dispatch(stale, x, routes, weights, 1)
        with pytest.raises(RuntimeError, match="matching source batch"):
            session.combine(0, stale)
        assert session.combine(0, first).equal(x)
        assert session.combine(1, second).equal(x)
        session.dispatch(stale, x, routes, weights, 1)
        with pytest.raises(RuntimeError, match="matching source batch"):
            session.combine(0, first)
        assert session.combine(0, stale).equal(x)
    assert returns == publications
    assert [generation for _, generation in publications] == [1, 2, 3]
    assert publications[0][0] == publications[2][0] != publications[1][0]


@pytest.mark.parametrize("cam_v2_attention", [("da", 1, 32768, 512)], indirect=True)
def test_two_stages_can_reuse_one_retired_window(cam_v2_attention):
    session, first, x, routes, weights = cam_v2_attention
    second = SimpleNamespace(metadata=SimpleNamespace(stage_idx=1, layer_idx=1))
    sends, returns = [], []

    def send(*args):
        sends.append((args[4].data_ptr(), args[12]))

    def receive(*args):
        returns.append((args[1].data_ptr(), args[9]))
        return x, None

    session.comm_ops = SimpleNamespace(
        afd_async_dispatch_send_arch35_v2=send,
        afd_async_combine_recv_arch35_v2=receive,
    )
    with session.attention_step():
        session.dispatch(first, x, routes, weights, 1)
        with pytest.raises(RuntimeError, match="unavailable"):
            session.dispatch(second, x, routes, weights, 1)
        session.combine(0, first)
        session.dispatch(second, x, routes, weights, 1)
        session.combine(1, second)
    assert sends == returns == [(sends[0][0], 1), (sends[0][0], 2)]
    assert not session.has_pending_attention


@pytest.mark.parametrize("cam_v2_attention", [("da", 2, 32768, 512)], indirect=True)
@pytest.mark.parametrize("rows,valid", [(8, 8), (8, 3), (8, 0), (0, 0)])
def test_da_contiguous_batch_and_padding(cam_v2_attention, rows, valid):
    torch = pytest.importorskip("torch")
    session, ctx, x, ids, weights = cam_v2_attention
    x, ids, weights = (tensor.repeat(rows, 1) for tensor in (x, ids, weights))
    received = x.new_ones((max(1, valid), x.size(1)))

    def send(payload, sf, routes, scores, *args):
        if valid and valid == rows:
            assert payload is x and routes is ids and scores is weights
        assert payload.size(0) == routes.size(0) == scores.size(0) == max(1, valid)
        return payload, scores

    session.comm_ops.afd_async_dispatch_send_arch35_v2 = send
    session.comm_ops.afd_async_combine_recv_arch35_v2 = lambda *args: (received, None)
    with session.attention_step():
        session.dispatch(ctx, x, ids, weights, valid)
        result = session.combine(0, ctx)
    if valid and valid == rows:
        assert result is received
    assert result.shape == x.shape
    assert torch.equal(result[:valid], x[:valid])
    assert not torch.count_nonzero(result[valid:])


@pytest.fixture
def single_da_context(monkeypatch, request):
    enabled, single = request.param
    monkeypatch.setenv("AFD_V41_SINGLE_EARLY_CR", str(int(enabled)))
    return {"afd_single_da": single, "afd_v41_decode_stage": object()}


def _install_single_da_context(monkeypatch, extra):
    fc = sys.modules["vllm.forward_context"]
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: True, raising=False)
    monkeypatch.setattr(
        fc,
        "get_forward_context",
        lambda: SimpleNamespace(additional_kwargs=extra),
        raising=False,
    )


@pytest.mark.parametrize("cam_v2_attention", [("da", 2, 32768, 512)], indirect=True)
@pytest.mark.parametrize(
    "single_da_context,stage,valid,early",
    [
        ((True, True), 0, 1, True),
        ((False, True), 0, 1, False),
        ((True, False), 0, 1, False),
        ((True, True), 1, 1, False),
        ((True, True), 0, 0, False),
    ],
    indirect=["single_da_context"],
)
def test_single_da_return_order(
    single_da_context, cam_v2_attention, stream_trace, monkeypatch, stage, valid, early
):
    torch = pytest.importorskip("torch")
    session, context, x, routes, weights = cam_v2_attention
    context.metadata.stage_idx = stage
    events, _ = stream_trace
    _install_single_da_context(monkeypatch, single_da_context)

    def receive(*args):
        events.append(("CR", torch.npu.current_stream(x.device).name))
        return x.clone(), None

    session.comm_ops.afd_async_combine_recv_arch35_v2 = receive
    with session.attention_step():
        session.dispatch(context, x, routes, weights, valid)
        assert session.has_pending_attention
        assert (("CR", "cam") in events) is early
        assert ("wait", "consumer", "cam") not in events
        events.append(("shared",))
        output = session.combine(stage, context)
    assert not session.has_pending_attention
    assert events.count(("CR", "cam")) == 1
    assert events[-2:] == [
        ("wait", "consumer", "cam"),
        ("record", output.data_ptr(), "consumer"),
    ]
    assert torch.equal(output, x if valid else torch.zeros_like(x))


@pytest.mark.parametrize("cam_v2_attention", [("da", 2, 32768, 512)], indirect=True)
@pytest.mark.parametrize("single_da_context", [(True, True)], indirect=True)
def test_early_receive_failure_is_terminal(
    single_da_context, cam_v2_attention, stream_trace, monkeypatch
):
    session, context, x, routes, weights = cam_v2_attention
    _install_single_da_context(monkeypatch, single_da_context)

    def fail(*args):
        raise RuntimeError("receive failed")

    session.comm_ops.afd_async_combine_recv_arch35_v2 = fail
    with pytest.raises(RuntimeError, match="receive failed"), session.attention_step():
        session.dispatch(context, x, routes, weights, 1)
    assert session.has_pending_attention
    with pytest.raises(RuntimeError, match="forward failed"), session.attention_step():
        pass
