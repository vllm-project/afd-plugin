# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CAM V2 attention submission and error boundaries on Ascend 950."""

import logging
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tests.unit.fakes.async_ffn import load_host_module


@pytest.fixture
def cam_v2_attention(monkeypatch):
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
    topology = SimpleNamespace(
        world_rank=0,
        world_size=4,
        attn_size=2,
        ffn_size=2,
        expert_per_rank=128,
    )
    session = runtime.CamV2A5PDSession(
        None, topology, 4096, 6, 512, 1, pd_role="pa", dispatch_dtype="bf16"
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
    session._owners["pa"] = session.owner
    return session, context, x, routes, weights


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
