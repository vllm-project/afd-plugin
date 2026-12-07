# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A rejected single-round send must surface before a blocking receive."""

import logging
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.unit.fakes.async_ffn import load_host_module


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


@pytest.mark.parametrize("attn,ffn,tp", [
    (1, 1, 1), (2, 2, 1), (4, 4, 1), (2, 4, 1),
    (1, 2, 1), (2, 1, 1), (4, 2, 2),
])
@pytest.mark.parametrize("megaffn", [False, True])
def test_backend_defers_topology_constraints_to_resource_owner(
    registered_runtime, attn, ffn, tp, megaffn
):
    _, runtime = registered_runtime
    # This constructs the session only. AFDBuffer/HCCL and MegaKernel still
    # validate their rank domain, lane geometry and resource capacity at startup.
    session = runtime.RegisteredBufferSession(
        None, SimpleNamespace(attn_size=attn, ffn_size=ffn),
        64, 2, 32, tp, 1024, megaffn=megaffn,
    )
    assert session.tp == tp
    assert session.megaffn is megaffn


def test_binding_retains_allocation_and_blocks_close(monkeypatch, registered_runtime):
    torch, runtime = registered_runtime
    monkeypatch.setitem(sys.modules, "afd_plugin.connectors.npu.async_cam",
                        SimpleNamespace(MegaFFNServiceBinding=lambda *values: values))
    session = runtime.RegisteredBufferSession(
        None, SimpleNamespace(attn_size=1, ffn_size=1, world_rank=1,
                              expert_per_rank=2, role_rank=0),
        64, 2, 32, 1, 128, megaffn=True,
    )
    session.device, session.group = torch.device("cpu"), "group"
    session.layout = SimpleNamespace(layers=(0, 2))
    storage = torch.empty((128, 64), dtype=torch.bfloat16)
    owner = SimpleNamespace(**{name: storage for name in (
        "payload", "control_buffer", "active", "execution_state", "context",
        "recv_x", "recv_src_metadata", "combine_x", "completion",
        "recv_workspace", "combine_send_workspace", "scheduler_workspace", "jetty_ptrs",
    )})
    owner.camConfig = lambda: {"recv_q": 64, "recv_q_alloc": 128, "num_vec_cores": 8,
                               "num_hidden_bytes": 128}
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
