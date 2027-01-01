# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Async Mega connector step/close contracts on the host."""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")


from vllm.v1.worker.ubatch_utils import check_ubatch_thresholds  # noqa: E402

from afd_plugin.config import AFDConfig  # noqa: E402
from afd_plugin.connectors.npu import async_mega  # noqa: E402
from afd_plugin.connectors.npu.async_mega import (  # noqa: E402
    connector as connector_module,
)
from afd_plugin.connectors.npu.async_mega.mega_layout import SplitLayout  # noqa: E402
from tests.unit.fakes.vllm_config import npu_vllm_config  # noqa: E402


def _host_connector():
    # The Worker may close the connector while its FFN loop is still running;
    # build the connector without process groups or device buffers.
    connector = object.__new__(connector_module.CAMAsyncMegaAFDConnector)
    connector.lane = connector_module.MegaLane(group=object(), buffer=SimpleNamespace())
    connector.lane.buffer.signal_attention_close = lambda: None
    connector.ubatch_tickets = []
    connector.layer_ids = [0]
    connector.layer_slots = {0: 0}
    connector.layered_weights = [object()]
    connector._step_lock = threading.Lock()
    connector._closed = False
    connector.world_rank = 0
    connector.attn_size, connector.ffn_size = 1, 0
    connector._shutdown_store = torch.distributed.HashStore()
    return connector


SLOT_CAPACITY = 32768


class _HcclBoundaryError(Exception):
    """Stop the host-only startup after admission, before HCCL creation."""


@pytest.fixture
def startup_connector(monkeypatch):
    def rendezvous(*, store_callback, **kwargs):
        store_callback(torch.distributed.HashStore())
        raise _HcclBoundaryError

    ops = SimpleNamespace(get_npu_arch=lambda: 3510, precompile_async=lambda **kw: None)
    monkeypatch.setattr(async_mega, "ops", ops, raising=False)
    monkeypatch.setitem(
        sys.modules,
        f"{async_mega.__name__}.ops.mega.async_mega",
        SimpleNamespace(CAPACITY=SLOT_CAPACITY),
    )
    monkeypatch.setattr(connector_module, "init_afd_process_group", rendezvous)
    connector = _host_connector()
    connector.lane = None
    connector.role_rank = 0
    connector.afd_config = AFDConfig(role="attention")
    connector.extra_info = connector_module.MegaExtraInfo()
    return connector


@pytest.mark.parametrize(
    "prefill,decode,max_seqs,required",
    [
        (8, 2, 4, 32768),
        (32769, 2, 4, 32768),
        (32770, 2, 4, 32769),
        (49152, 2, 4, 49151),
        (8, 65536, 4, 32768),
        (8, 65536, 32769, 32769),
    ],
)
def test_dbo_slot_admission_covers_unsplit_dispatch(
    startup_connector, prefill, decode, max_seqs, required
):
    config = npu_vllm_config(
        enable_dbo=True,
        use_ubatching=True,
        num_ubatches=2,
        dbo_prefill_token_threshold=prefill,
        dbo_decode_token_threshold=decode,
    )
    config.scheduler_config.max_num_batched_tokens = 65536
    config.scheduler_config.max_num_seqs = max_seqs
    # The first row count that would overflow must split for every reachable mode.
    assert all(
        check_ubatch_thresholds(
            config.parallel_config, SLOT_CAPACITY + 1, uniform_decode
        )
        for uniform_decode in (False, True)
        if not uniform_decode or max_seqs > SLOT_CAPACITY
    ) == (required <= SLOT_CAPACITY)

    startup_connector.vllm_config = config
    if required > SLOT_CAPACITY:
        with pytest.raises(RuntimeError, match=f"slot needs {required} rows"):
            startup_connector.init_afd_connector()
    else:
        with pytest.raises(_HcclBoundaryError):
            startup_connector.init_afd_connector()


@pytest.mark.parametrize(
    "failed_rank,cp,phase,message",
    [
        (0, 1, "compile", "RuntimeError: compiler failed on 3510 CP1"),
        (6, 2, "compile", "RuntimeError: compiler failed on 3510 CP2"),
        (1, 1, "extension", "ImportError: extension unavailable"),
        (6, 1, "capacity", "ImportError: capacity unavailable"),
        (4, 1, "weights", "ValueError: weight conversion failed"),
    ],
    ids=["compile-a", "compile-f", "extension", "capacity", "weights"],
)
def test_preparation_failure_reaches_both_roles_before_hccl(
    monkeypatch, failed_rank, cp, phase, message
):  # long-test: eight ranks share a real store with rank-local import failures
    store = torch.distributed.HashStore()
    store.set_timeout(timedelta(seconds=5))
    local = threading.local()

    def precompile(*, arch, attn_ranks_per_dp):
        if local.rank == failed_rank and phase == "compile":
            raise RuntimeError(f"compiler failed on {arch} CP{attn_ranks_per_dp}")

    def load_ops(name):
        if name != "ops":
            raise AttributeError(name)
        if local.rank == failed_rank and phase in ("extension", "weights"):
            raise ImportError("extension unavailable")
        return SimpleNamespace(get_npu_arch=lambda: 3510, precompile_async=precompile)

    class Layout:
        def __getattr__(self, name):
            if name != "CAPACITY":
                raise AttributeError(name)
            if local.rank == failed_rank and phase == "capacity":
                raise ImportError("capacity unavailable")
            return 4096

    def rendezvous(*, store_callback, **kwargs):
        store_callback(store)
        pytest.fail("A rank entered HCCL after a peer failed preparation")

    monkeypatch.delattr(async_mega, "ops", raising=False)
    monkeypatch.setattr(async_mega, "__getattr__", load_ops)
    monkeypatch.setitem(
        sys.modules,
        f"{async_mega.__name__}.ops.mega.async_mega",
        Layout(),
    )
    monkeypatch.setattr(connector_module, "init_afd_process_group", rendezvous)
    monkeypatch.setattr(connector_module, "STARTUP_TIMEOUT", timedelta(seconds=5))

    def start(rank):
        local.rank = rank
        connector = _host_connector()
        connector.lane = None
        connector.attn_size = connector.ffn_size = 4
        connector.world_rank, connector.role_rank = rank, rank % 4
        connector.afd_config = AFDConfig(role="attention" if rank < 4 else "ffn")
        connector.extra_info = connector_module.MegaExtraInfo()
        connector.vllm_config = npu_vllm_config(
            prefill_context_parallel_size=cp if rank < 4 else 1
        )
        error = None
        if rank == failed_rank and phase == "weights":
            error = ValueError("weight conversion failed")
        with pytest.raises(RuntimeError, match=f"rank {failed_rank}: {message}"):
            connector.init_afd_connector(preparation_error=error)
        assert not connector.is_initialized

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(start, range(8)))


class _CompletedEvent:
    def record(self, *_args, **_kwargs):
        pass

    def query(self):
        return True


@pytest.fixture
def host_close(monkeypatch):
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(synchronize=lambda: None, Event=_CompletedEvent),
        raising=False,
    )
    monkeypatch.setattr(
        connector_module.dist, "destroy_process_group", lambda *args, **kwargs: None
    )


@pytest.mark.parametrize("attention_ranks", [1, 2, 127, 767])
def test_stop_word_follows_attention_slots_inside_ffn_control_region(attention_ranks):
    layout = SplitLayout(attention_ranks, 1, 8, 128, 1024, 1, is_attention=False)
    # MTE reserves 60 KiB for dumps, followed by 48 KiB of 64-byte peer slots.
    assert layout.ffn_stop_offset == 60 * 1024 + 64 * attention_ranks
    assert layout.ffn_stop_offset + 4 <= (60 + 48) * 1024


@pytest.mark.parametrize("ready", [False, True])
def test_mega_stop_requires_every_attention_rank_to_drain(monkeypatch, ready):
    connector = _host_connector()
    connector.world_rank = connector.attn_size = 2
    connector.ffn_size = 1
    store = connector._shutdown_store
    monkeypatch.setattr(connector_module, "ATTENTION_DRAIN_TIMEOUT_SECONDS", 0.01)
    store.set("drained/0", "1")
    if ready:
        store.set("drained/1", "1")
        connector.stop_after_attention()
    else:
        with pytest.raises(RuntimeError, match="Attention did not drain"):
            connector.stop_after_attention()
        # A late peer cannot reopen the failed drain on a duplicate stop RPC.
        store.set("drained/1", "1")
        with pytest.raises(RuntimeError, match="Attention did not drain"):
            connector.stop_after_attention()


def test_pending_receive_prevents_publication_of_drain(host_close):
    connector = _host_connector()
    connector.num_ubatches = 2
    connector.ubatch_tickets = [None, object()]
    store = connector._shutdown_store
    connector.lane.buffer.signal_attention_close = lambda: pytest.fail("early close")

    with pytest.raises(RuntimeError, match="receive is pending"):
        connector.close()

    assert not store.check(["drained/0"])
    assert connector.is_initialized
    context = SimpleNamespace(metadata=SimpleNamespace(stage_idx=0, layer_idx=0))
    with pytest.raises(RuntimeError, match="closed"):
        connector.send_attn_output(None, context)


def test_no_step_submits_after_close(host_close):
    connector = _host_connector()
    connector.lane.buffer.finish = lambda: None
    submitted = []
    connector.ops = SimpleNamespace(async_mega_ffn=lambda *args: submitted.append("op"))

    connector.execute_next_experts()
    connector.close()
    connector.execute_next_experts()

    assert submitted == ["op"]


def test_close_waits_for_the_in_flight_step(host_close):
    connector = _host_connector()
    op_started = threading.Event()
    op_release = threading.Event()
    events = []
    connector.lane.buffer.finish = lambda: events.append("destroy")

    def mega_ffn(*_args):
        op_started.set()
        assert op_release.wait(5)
        events.append("op")

    connector.ops = SimpleNamespace(async_mega_ffn=mega_ffn)
    step = threading.Thread(target=connector.execute_next_experts)
    step.start()
    assert op_started.wait(5)

    closer = threading.Thread(target=connector.close)
    closer.start()
    op_release.set()
    step.join(5)
    closer.join(5)

    # The window may only be destroyed after the operator using it returned.
    assert not step.is_alive()
    assert not closer.is_alive()
    assert events == ["op", "destroy"]


def test_close_reports_a_step_that_does_not_return(host_close, monkeypatch):
    connector = _host_connector()
    monkeypatch.setattr(connector_module, "CLOSE_LOCK_TIMEOUT_SECONDS", 0.05)
    step_started = threading.Event()
    step_release = threading.Event()
    destroyed = []
    connector.lane.buffer.finish = lambda: destroyed.append("destroy")

    def mega_ffn(*_args):
        step_started.set()
        assert step_release.wait(5)

    connector.ops = SimpleNamespace(async_mega_ffn=mega_ffn)
    step = threading.Thread(target=connector.execute_next_experts)
    step.start()
    assert step_started.wait(5)

    with pytest.raises(RuntimeError, match="retain resources"):
        connector.close()

    step_release.set()
    step.join(5)
    assert destroyed == []
    assert connector.is_initialized


def test_close_reports_device_work_that_never_completes(host_close, monkeypatch):
    connector = _host_connector()
    monkeypatch.setattr(connector_module, "CLOSE_DEVICE_TIMEOUT_SECONDS", 0.05)
    destroyed = []
    connector.lane.buffer.finish = lambda: destroyed.append("destroy")

    class _PendingEvent:
        def query(self):
            return False

    connector.lane.stream = SimpleNamespace(record_event=_PendingEvent)

    with pytest.raises(RuntimeError, match="retain resources"):
        connector.close()

    assert destroyed == []
    assert connector.is_initialized


def test_owning_ubatch_receives_after_both_sends(monkeypatch):
    connector = _host_connector()
    connector.num_ubatches = 2
    connector.ubatch_tickets = [None, None]
    connector._recv_locks = [threading.Lock(), threading.Lock()]
    events = []

    def send(hidden, ids, weights, buffer, slot, layer):
        events.append(("send", slot))
        return slot, layer

    def receive(buffer, ticket):
        events.append(("recv", ticket[0]))
        return ticket

    monkeypatch.setattr(connector_module, "atten_send", send)
    connector.ops = SimpleNamespace(async_attn_recv=receive)
    for stage in (0, 1):
        context = SimpleNamespace(
            metadata=SimpleNamespace(stage_idx=stage, layer_idx=0)
        )
        connector.send_attn_output(
            torch.zeros(2, 4),
            context,
            topk_ids=torch.zeros(2, 1),
            topk_weights=torch.ones(2, 1),
        )
    for stage in (0, 1):
        assert connector.recv_ffn_output(ubatch_idx=stage) == (stage, 0)
    assert events == [("send", 0), ("send", 1), ("recv", 0), ("recv", 1)]


def test_factory_accepts_standard_mega_constructor_replacement(monkeypatch):
    from afd_plugin.connectors.base import AFDConnectorBase
    from afd_plugin.connectors.factory import AFDConnectorFactory
    from tests.unit.fakes.vllm_config import camp2p_config as vllm_config

    class Replacement(connector_module.CAMAsyncMegaAFDConnector):
        # Use the common five-argument constructor without Mega-only kwargs.
        __init__ = AFDConnectorBase.__init__

    class Factory(AFDConnectorFactory):
        _registry = {}

    monkeypatch.setattr(connector_module, "Replacement", Replacement, raising=False)
    Factory.register_connector(
        "CAMAsyncMegaAFDConnector", connector_module.__name__, "Replacement"
    )
    config = AFDConfig(
        connector="CAMAsyncMegaAFDConnector",
        role="attention",
        num_attention_ranks=1,
        num_ffn_ranks=1,
        async_dp=True,
        compute_gate_on_attention=True,
    )
    instance = Factory.create_connector(0, 0, vllm_config(), config)
    assert isinstance(instance, Replacement)
    assert instance.role_rank == 0
