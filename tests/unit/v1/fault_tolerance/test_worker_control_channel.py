# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Exercise the real control channel while the normal Worker RPC is stuck."""

from __future__ import annotations

import multiprocessing
import os
import pickle
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from afd_plugin.v1.fault_tolerance.worker_control_channel import (
    AFDWorkerControlChannel,
    CandidateCommand,
    CandidateReply,
    RecoverCommand,
    WorkerReply,
)
from tests.unit.fakes.fault_tolerance import CHANGE, NEXT

WAIT = 10


class Worker:
    afd_generation = 0

    def __init__(self, preparing, release, rank=0):
        self.rank = rank
        self.preparing = preparing
        self.release = release

    def execute_model(self, blocked, unblock):
        blocked.set()
        assert unblock.wait(WAIT)

    def bind_afd_recovery(self, rank):
        self.engine = rank

    def prepare_afd_candidate(self, command, host, port, pause):
        assert (host, port) == ("store", 12502)
        future: Future[tuple[int, int]] = Future()
        if pause:
            future.set_result(
                (self.engine, 0 if command.change_id == str(CHANGE) else 17)
            )
        else:
            self.candidate = future
        return future

    def prepare_afd_recovery(self, command, accepted):
        assert command.rank == self.engine
        accepted()
        self.preparing.set()
        if hasattr(self, "candidate"):
            self.candidate.set_result((self.engine, 17))
        if not self.release.wait(WAIT):
            raise TimeoutError


def _worker_main(connection, worker, blocked, unblock):
    with connection:
        method, args = pickle.loads(connection.recv_bytes())
        connection.send([method(worker, *args)])
        worker.execute_model(blocked, unblock)


class Executor:
    def __init__(self, worker, connections):
        self.worker = worker
        self.connections = connections

    def collective_rpc(self, method, args):
        if not self.connections:
            return [method(self.worker, *args)]
        message = pickle.dumps((method, args))
        for connection in self.connections:
            connection.send_bytes(message)
        results = []
        for connection in self.connections:
            assert connection.poll(WAIT)
            results.extend(connection.recv())
        return results


@pytest.fixture(params=[0, 1, 2, 4], ids=["uni", "mp", "tp2", "tp4"])
def blocked_executor(request):
    ctx = multiprocessing.get_context("spawn")
    unblock, release = ctx.Event(), ctx.Event()
    blocked, preparing, parents, processes = [], [], [], []
    for rank in range(request.param or 1):
        blocked.append(ctx.Event())
        preparing.append(ctx.Event())
        worker = Worker(preparing[-1], release, rank)
        if request.param:
            parent, child = ctx.Pipe()
            process = ctx.Process(
                target=_worker_main, args=(child, worker, blocked[-1], unblock)
            )
            process.start()
            child.close()
            parents.append(parent)
            processes.append(process)
    executor = Executor(worker, parents)
    pids = tuple(process.pid for process in processes) or (os.getpid(),)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            control = AFDWorkerControlChannel.bind(
                executor, 1, pids, ordered_finish=len(pids) > 1
            )
            if not processes:
                pool.submit(
                    executor.collective_rpc, Worker.execute_model, (blocked[0], unblock)
                )
            try:
                assert all(event.wait(WAIT) for event in blocked)
                yield control, preparing, release
            finally:
                control.close()
        finally:
            release.set()
            unblock.set()
            for parent, process in zip(parents, processes, strict=True):
                parent.close()
                process.join(WAIT)
                assert process.exitcode == 0


def test_worker_binding_failure_stops_startup():
    def unsupported(rank):
        raise RuntimeError("unsupported connector")

    worker = SimpleNamespace(bind_afd_recovery=unsupported)
    with pytest.raises(RuntimeError, match="unsupported connector"):
        AFDWorkerControlChannel.bind(
            Executor(worker, None), 0, (os.getpid(),), ordered_finish=False
        )


def test_blocked_rpc_cannot_delay_recover_or_either_acknowledgement(blocked_executor):
    control, preparing, release = blocked_executor
    accepted = Event()
    command = RecoverCommand(str(CHANGE), 0, 1, time.monotonic() + WAIT)
    result = control.recover(command, accepted.set)
    assert all(event.wait(WAIT) for event in preparing)
    assert accepted.wait(WAIT)
    assert not result.done()
    release.set()
    assert result.result(WAIT) == 1


def test_pending_candidate_does_not_block_cancel_or_consume_its_ack(blocked_executor):
    control, preparing, release = blocked_executor
    command = RecoverCommand(str(CHANGE), 0, 1, time.monotonic() + WAIT)
    candidate = control.prepare_candidate(command, "store", 12502, False)
    accepted = Event()
    cancellation = control.recover(command, accepted.set)
    assert accepted.wait(WAIT)
    assert all(event.wait(WAIT) for event in preparing)
    assert candidate.result(WAIT) == (1, 17)
    assert not cancellation.done()
    release.set()
    assert cancellation.result(WAIT) == 1


def test_pending_online_candidate_expires_without_a_recover_rpc(monkeypatch):
    expired: Future[RecoverCommand] = Future()
    command = RecoverCommand(str(CHANGE), 0, 1, 10.0)
    clock = SimpleNamespace(monotonic=lambda: 0.0)
    monkeypatch.setattr(
        "afd_plugin.v1.fault_tolerance.worker_control_channel.time", clock
    )

    class StalledWorker(Worker):
        def prepare_afd_candidate(self, command, host, port, pause):
            clock.monotonic = lambda: command.deadline
            return Future()

        def expire_afd_candidate(self, command):
            expired.set_result(command)

    worker = StalledWorker(Event(), Event())
    control = AFDWorkerControlChannel.bind(
        Executor(worker, None), 1, (os.getpid(),), ordered_finish=False
    )
    try:
        control.prepare_candidate(command, "store", 12502, False)
        assert expired.result(WAIT) == command
    finally:
        control.close()


def test_fenced_generation_accepts_fresh_candidate_after_rejection(blocked_executor):
    control, _, release = blocked_executor
    command = RecoverCommand(str(CHANGE), 0, 1, time.monotonic() + WAIT)
    release.set()
    assert control.recover(command, Event().set).result(WAIT) == 1
    assert control.prepare_candidate(command, "store", 12502, True).result(WAIT) == (
        1,
        0,
    )
    retry = replace(command, change_id=str(NEXT))
    assert control.prepare_candidate(retry, "store", 12502, True).result(WAIT) == (
        1,
        17,
    )


@pytest.mark.parametrize("second", [0, 18, None])
def test_candidate_requires_consistent_epoch_from_every_worker(second):
    left, a = multiprocessing.Pipe()
    right, b = multiprocessing.Pipe()
    with left, right, a, b:
        control = AFDWorkerControlChannel({left: 11, right: 12}, ordered_finish=True)
        command = RecoverCommand(str(CHANGE), 0, 1, time.monotonic() + WAIT)
        result = control.prepare_candidate(command, "store", 12502, False)
        for peer in (a, b):
            assert peer.poll(WAIT)
            assert peer.recv() == CandidateCommand(command, "store", 12502, False)
        stale = replace(command, change_id=str(NEXT))
        a.send(CandidateReply(stale, 11, 17))
        a.send(CandidateReply(command, 11, 17))
        a.send(CandidateReply(command, 11, 17))
        b.send(CandidateReply(command, 11, 17))
        b.send(CandidateReply(command, 12, second))
        with pytest.raises(RuntimeError, match="candidate"):
            result.result(WAIT)


def test_failed_candidate_leaves_cancellation_reachable_despite_late_peer():
    left, a = multiprocessing.Pipe()
    right, b = multiprocessing.Pipe()
    with left, right, a, b:
        control = AFDWorkerControlChannel({left: 11, right: 12}, ordered_finish=True)
        command = RecoverCommand(str(CHANGE), 0, 1, time.monotonic() + WAIT)
        candidate = control.prepare_candidate(command, "store", 12502, False)
        a.send(CandidateReply(command, 11, None))
        with pytest.raises(RuntimeError, match="candidate"):
            candidate.result(WAIT)
        cancellation = control.recover(command, Event().set)
        b.send(CandidateReply(command, 12, 17))
        for peer, pid in ((a, 11), (b, 12)):
            assert peer.poll(WAIT) and isinstance(peer.recv(), CandidateCommand)
            assert peer.poll(WAIT) and peer.recv() == command
            peer.send(WorkerReply(command, pid, "ACCEPTED"))
            peer.send(WorkerReply(command, pid, "CANCEL_ISSUED"))
        assert cancellation.result(WAIT) == 1


@pytest.mark.parametrize("local_close", [False, True])
def test_disconnected_candidate_never_authorizes_cutover(local_close):
    channel, peer = multiprocessing.Pipe()
    with channel, peer:
        control = AFDWorkerControlChannel({channel: 11}, ordered_finish=False)
        command = RecoverCommand(str(CHANGE), 0, 1, time.monotonic() + WAIT)
        candidate = control.prepare_candidate(command, "store", 12502, False)
        assert peer.poll(WAIT) and isinstance(peer.recv(), CandidateCommand)
        if local_close:
            control.close()
        else:
            peer.close()
        with pytest.raises((EOFError, OSError, RuntimeError)):
            candidate.result(WAIT)


def test_wrong_generation_cannot_cancel_the_current_session(blocked_executor):
    control, preparing, _ = blocked_executor
    command = RecoverCommand(str(CHANGE), 1, 1, time.monotonic() + WAIT)
    with pytest.raises(RuntimeError, match="rank 1"):
        control.recover(command, Event().set).result(WAIT)
    assert not any(event.is_set() for event in preparing)


def test_stale_replies_cannot_mask_the_active_workers_failure():
    channel, peer = multiprocessing.Pipe()
    with channel, peer:
        pid = os.getpid()
        command = RecoverCommand(str(CHANGE), 2, 1, time.monotonic() + WAIT)
        control = AFDWorkerControlChannel({channel: pid}, ordered_finish=False)
        result = control.recover(command, Event().set)
        assert peer.poll(WAIT) and peer.recv() == command
        peer.send(WorkerReply(command, pid, "ACCEPTED"))
        peer.send(WorkerReply(command, pid - 1, "PREPARED"))
        for stale in (
            replace(command, rank=0),
            replace(command, change_id=str(NEXT)),
            replace(command, generation=1),
        ):
            peer.send(WorkerReply(stale, pid, "PREPARED"))
        peer.send(WorkerReply(command, pid, "FAILED"))
        with pytest.raises(RuntimeError, match="rank 1"):
            result.result(WAIT)


def test_accepted_cannot_extend_the_deadline(monkeypatch):
    pid = os.getpid()
    command = RecoverCommand(str(CHANGE), 0, 1, 10.0)
    now = 0.0

    def accepted():
        nonlocal now
        now = command.deadline

    monkeypatch.setattr(
        "afd_plugin.v1.fault_tolerance.worker_control_channel.time",
        SimpleNamespace(monotonic=lambda: now),
    )
    channel, peer = multiprocessing.Pipe()
    with channel, peer:
        result = AFDWorkerControlChannel({channel: pid}, ordered_finish=False).recover(
            command, accepted
        )
        assert peer.poll(WAIT) and peer.recv() == command
        peer.send(WorkerReply(command, pid, "ACCEPTED"))
        peer.send(WorkerReply(command, pid, "PREPARED"))
        with pytest.raises(TimeoutError):
            result.result(WAIT)
