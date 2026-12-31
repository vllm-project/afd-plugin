# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Run the pinned EngineCore utility dispatch with a CPU-only Worker."""

from __future__ import annotations

import time
from concurrent.futures import Future
from queue import Empty, Queue
from threading import Event
from types import SimpleNamespace

import pytest

from tests.unit.fakes.fault_tolerance import CHANGE, service_config

core = pytest.importorskip("vllm.v1.engine.core")
from vllm import envs  # noqa: E402
from vllm.v1.engine import (  # noqa: E402
    FT_STATUS_CALL_ID,
    EngineCoreRequestType,
    FinishReason,
)
from vllm.v1.executor.uniproc_executor import UniProcExecutor  # noqa: E402
from vllm.v1.outputs import KVConnectorOutput  # noqa: E402

from afd_plugin.compat.patches.engine_core import _with_ffn_engine_init  # noqa: E402
from afd_plugin.v1.fault_tolerance import worker_control_channel  # noqa: E402
from afd_plugin.v1.fault_tolerance.engine_core_sentinel import (  # noqa: E402
    AFDEngineCoreSentinel,
)
from afd_plugin.v1.fault_tolerance.worker_control_channel import (  # noqa: E402
    AFDWorkerControlChannel,
)

WAIT = 10


class Worker:
    afd_generation = 0

    def __init__(self) -> None:
        self.release = Event()
        self.candidate: Future[tuple[int, int]] = Future()
        self.rebuilds: list[tuple] = []

    def bind_afd_recovery(self, rank):
        self.rank = rank

    def supports_afd_candidate(self):
        return True

    def prepare_afd_candidate(self, command, host, port, pause):
        return self.candidate

    def expire_afd_candidate(self, command):
        pass

    def prepare_afd_recovery(self, command, accepted):
        assert command.rank == self.rank
        accepted()
        if not self.release.wait(WAIT):
            raise TimeoutError

    def rebuild_afd_group(self, *args):
        self.rebuilds.append(args)
        self.afd_generation += 1
        return 1, False

    def verify_afd_replacement(self, *args):
        return 1


class LocalExecutor(UniProcExecutor):
    def __init__(self, config):
        self.driver_worker = Worker()


def _init_without_model(engine, config, executor_class, *_args):
    engine.vllm_config = config
    engine.model_executor = executor_class(config)
    engine.batch_queue = []
    engine.engines_running = False

    def step():
        # vLLM still has work until it consumes the pending output queue.
        if engine.batch_queue:
            engine.batch_queue.pop()
            return {}, False
        return {}, engine.scheduler.has_requests()

    engine.step_fn = step
    engine.scheduler = SimpleNamespace(
        has_requests=lambda: False,
        set_pause_state=lambda state: None,
        finish_requests=lambda *args: [],
        update_from_output=lambda _, output: engine.kv_replies.append(
            output.kv_connector_output
        ),
    )


@pytest.fixture
def engine(request, monkeypatch):
    monkeypatch.setattr(envs, "VLLM_PLUGINS", ["afd_recovery"])
    config = service_config(replacement=getattr(request, "param", False))
    config.parallel_config.world_size = 1
    config.parallel_config.enable_fault_tolerance = False
    proc = core.EngineCoreProc.__new__(core.EngineCoreProc)
    proc.engine_index = 1
    proc.input_queue = Queue()
    proc.output_queue = Queue()
    proc.kv_replies = []
    proc.shutdown_state = core.EngineShutdownState.RUNNING
    _with_ffn_engine_init(_init_without_model)(proc, config, LocalExecutor, False)
    try:
        yield proc
    finally:
        proc.model_executor.driver_worker.release.set()
        proc.ft_sentinel.shutdown()


def test_offset_alone_leaves_the_native_engine_queues_in_place(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_PLUGINS", ["afd"])
    config = service_config()
    proc = core.EngineCoreProc.__new__(core.EngineCoreProc)
    proc.engine_index = 0
    incoming = proc.input_queue = Queue()
    outgoing = proc.output_queue = Queue()
    _with_ffn_engine_init(_init_without_model)(proc, config, LocalExecutor, False)
    assert proc.input_queue is incoming
    assert proc.output_queue is outgoing


def _recover(engine, deadline, instruction="recover_afd"):
    engine.ft_sentinel.handle_command(
        0,
        123,
        {
            "instruction": instruction,
            "request_id": str(CHANGE),
            "params": {"generation": 0, "deadline": deadline},
        },
    )


def _reply(engine):
    return engine.output_queue.get(timeout=WAIT)[1].utility_output


@pytest.mark.parametrize("epoch", [0, 17])
def test_online_candidate_allows_live_steps_and_only_rejection_survives_expiry(
    engine, monkeypatch, epoch
):
    clock = SimpleNamespace(monotonic=lambda: 0.0)
    monkeypatch.setattr(worker_control_channel, "time", clock)
    assert engine.afd_recovery_rank() == (1, True)
    args = (str(CHANGE), 0, WAIT, "store", 12502, False)
    engine._handle_client_request(
        EngineCoreRequestType.UTILITY, (0, 234, "afd_prepare_candidate", args)
    )
    with pytest.raises(Empty):
        engine.output_queue.get_nowait()
    assert engine.output_queue.track("live", 0)
    engine.model_executor.driver_worker.candidate.set_result((1, epoch))
    reply = _reply(engine)
    assert (reply.call_id, reply.result.result) == (234, (1, epoch))
    live = [SimpleNamespace(request_id="live", client_index=0)]
    engine.scheduler.has_requests = lambda: bool(live or engine.batch_queue)

    def abort(*_):
        engine.batch_queue.append(live.pop())
        return list(engine.batch_queue)

    engine.scheduler.finish_requests = abort
    assert engine.step_fn() == ({}, True)
    with pytest.raises(Empty):
        engine.output_queue.get_nowait()

    clock.monotonic = lambda: WAIT
    assert engine.step_fn() == ({}, not epoch)
    if epoch:
        assert not engine.has_work()
        client, batch = engine.output_queue.get_nowait()
        assert client == 0
        assert [(o.request_id, o.finish_reason) for o in batch.outputs] == [
            ("live", FinishReason.ABORT)
        ]
    else:
        assert engine.has_work()
    with pytest.raises(Empty):
        engine.output_queue.get_nowait()


def test_progress_is_independent_and_rebuild_waits_for_the_main_loop(engine):
    deadline = time.monotonic() + WAIT
    args = (str(CHANGE), 0, deadline)
    worker = engine.model_executor.driver_worker
    kv = KVConnectorOutput(finished_sending={"sent"})
    future: Future[SimpleNamespace] = Future()
    future.set_result(SimpleNamespace(kv_connector_output=kv))
    engine.batch_queue.append((future, None, None))

    _recover(engine, deadline)
    progress = _reply(engine)
    assert progress.call_id == FT_STATUS_CALL_ID
    assert progress.result.result["status"] == "ACCEPTED"
    with pytest.raises(Empty):
        engine.output_queue.get_nowait()

    worker.release.set()
    prepared = _reply(engine)
    assert (prepared.call_id, prepared.result.result) == (123, 1)
    with pytest.raises(RuntimeError, match="pause"):
        engine.afd_barrier(*args)
    engine._handle_client_request(*engine.input_queue.get_nowait())
    assert _reply(engine).call_id == FT_STATUS_CALL_ID
    assert engine.kv_replies == [kv]
    assert engine.afd_barrier(*args) == 1

    assert engine.afd_rebuild(*args, "store", 12502) == (1, False)
    with pytest.raises(RuntimeError, match="not prepared"):
        engine.afd_rebuild(*args, "store", 12502)
    assert worker.rebuilds == [(str(CHANGE), 0, "store", 12502, deadline)]
    assert engine.afd_resume(*args) == 1
    resumed = _reply(engine)
    assert resumed.call_id == FT_STATUS_CALL_ID
    assert resumed.result.result["status"] == "healthy"


def test_failed_queued_execute_blocks_rebuild_even_if_sampling_returns_none(engine):
    execute: Future[None] = Future()
    sample: Future[None] = Future()
    execute.set_exception(ValueError("old forward failed"))
    sample.set_result(None)
    engine.batch_queue.append((sample, None, execute))
    deadline = time.monotonic() + WAIT
    _recover(engine, deadline)
    engine.model_executor.driver_worker.release.set()
    with pytest.raises(ValueError, match="old forward failed"):
        engine.ft_sentinel.pause()
    with pytest.raises(RuntimeError, match="pause"):
        engine.afd_barrier(str(CHANGE), 0, deadline)


@pytest.mark.parametrize(
    ("replies", "online"),
    [([0, 1], True), ([0, 1], False), ([0], True), ([1, 1], True), ([False, 1], True)],
)
def test_tp_fence_orders_both_executor_rpcs_and_requires_every_rank(
    engine, monkeypatch, replies, online
):
    wire = []

    def recover(command, accepted):
        accepted()
        future: Future[int] = Future()
        future.set_result(command.rank)
        return future

    def broadcast(method, args, timeout):
        wire.append((method, args))
        if method == "rebuild_afd_group":
            return [(0, True), (1, online)]
        return replies

    monkeypatch.setattr(
        AFDWorkerControlChannel,
        "bind",
        lambda *_: SimpleNamespace(recover=recover, close=lambda: None),
    )
    monkeypatch.setattr(engine.model_executor, "collective_rpc", broadcast)
    engine.step_fn = lambda: ({}, True)
    sentinel = AFDEngineCoreSentinel(engine, (101, 102), engine.output_queue, None)
    engine.ft_sentinel.shutdown()
    engine.ft_sentinel = sentinel
    args = str(CHANGE), 0, time.monotonic() + WAIT
    _recover(engine, args[-1])
    assert engine.step_fn() == ({}, False)
    sentinel.pause()
    assert engine.step_fn() == ({}, False)
    with pytest.raises(RuntimeError, match="not prepared"):
        sentinel.rebuild(*args, "store", 12502)
    if replies != [0, 1] or replies[0] is False:
        with pytest.raises(RuntimeError, match="invalid AFD worker reply"):
            sentinel.barrier(*args)
        with pytest.raises(RuntimeError, match="not prepared"):
            sentinel.rebuild(*args, "store", 12502)
        return
    assert sentinel.barrier(*args) == 1
    if not online:
        with pytest.raises(RuntimeError, match="inconsistent AFD worker"):
            sentinel.rebuild(*args, "store", 12502)
        with pytest.raises(RuntimeError, match="not ready"):
            sentinel.resume(*args)
        return
    assert sentinel.rebuild(*args, "store", 12502) == (1, True)
    assert wire == [
        ("finish_afd_execution", args),
        ("rebuild_afd_group", (*args[:2], "store", 12502, args[-1])),
    ]
    assert sentinel.resume(*args) == 1
    assert engine.step_fn() == ({}, True)


def test_only_live_adds_receive_an_abort_before_worker_acknowledgement(engine):
    for rid in ("active", "aborted"):
        req = SimpleNamespace(request_id=rid, client_index=0)
        engine.input_queue.put_nowait((EngineCoreRequestType.ADD, (req, 0)))
    engine.input_queue.put_nowait((EngineCoreRequestType.ABORT, ["aborted"]))
    _recover(engine, time.monotonic() + WAIT)
    marker = engine.output_queue.get(timeout=WAIT)[1]
    assert marker.finished_requests == {"active"}
    assert _reply(engine).result.result["status"] == "ACCEPTED"


def test_unknown_ft_instruction_is_rejected_without_stopping_inference(engine):
    _recover(engine, time.monotonic() + WAIT, "other")
    reply = _reply(engine)
    assert reply.call_id == 123
    assert "unknown" in reply.failure_message
    req = SimpleNamespace(request_id="new", client_index=0)
    add = EngineCoreRequestType.ADD, (req, 0)
    engine.input_queue.put_nowait(add)
    assert engine.input_queue.get_nowait() == add


@pytest.mark.parametrize("engine", [True], indirect=True)
def test_ffn_replacement_verifies_its_worker_without_cancellation(engine):
    deadline = time.monotonic() + WAIT
    assert engine.afd_verify_replacement(str(CHANGE), 0, deadline) == 1
    with pytest.raises(Empty):
        engine.output_queue.get_nowait()
