# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Out-of-band CAM candidate and cancellation messages for local workers."""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pipe
from multiprocessing.connection import wait
from multiprocessing.reduction import ForkingPickler
from threading import Lock, Thread
from typing import TYPE_CHECKING, Literal, Protocol, cast

from afd_plugin.v1.fault_tolerance import REJECTED_EPOCH

if sys.platform == "win32":
    from multiprocessing.connection import PipeConnection as Connection
else:
    from multiprocessing.connection import Connection

if TYPE_CHECKING:
    from vllm.v1.executor import Executor


@dataclass(frozen=True)
class RecoverCommand:
    change_id: str
    generation: int
    rank: int
    deadline: float

    def expired(self) -> bool:
        return time.monotonic() >= self.deadline

    def remaining(self) -> float:
        timeout = self.deadline - time.monotonic()
        if not math.isfinite(timeout) or timeout <= 0:
            raise TimeoutError("AFD recovery expired")
        return timeout


@dataclass(frozen=True)
class WorkerReply:
    command: RecoverCommand
    pid: int
    phase: Literal["ACCEPTED", "CANCEL_ISSUED", "PREPARED", "FAILED"]


@dataclass(frozen=True)
class CandidateCommand:
    command: RecoverCommand
    host: str
    port: int
    pause: bool


@dataclass(frozen=True)
class CandidateReply:
    command: RecoverCommand
    pid: int
    epoch: int | None  # None: failed; REJECTED_EPOCH: pre-PG rejection.


class RecoveryWorker(Protocol):
    rank: int

    def bind_afd_recovery(self, rank: int) -> None: ...

    @property
    def afd_generation(self) -> int: ...

    def prepare_afd_candidate(
        self, command: RecoverCommand, host: str, port: int, pause: bool
    ) -> Future[tuple[int, int]]: ...

    def expire_afd_candidate(self, command: RecoverCommand) -> None: ...

    def prepare_afd_recovery(
        self, command: RecoverCommand, accepted: Callable[[], None]
    ) -> None:
        """Acknowledge the CAM fence. TP workers drain later on the executor."""
        ...


def _run_worker_control(
    worker: RecoveryWorker, rank: int, channel: Connection, cooperative: bool
) -> None:
    pid = os.getpid()
    # Only RECOVER consumes a generation. Candidate preparation can precede
    # or follow it, including a fresh UUID after a unanimous plan rejection.
    last_generation = -1
    online: RecoverCommand | None = None
    send_lock = Lock()

    def send(reply: WorkerReply | CandidateReply) -> None:
        # A candidate callback can run concurrently with cancellation.
        with send_lock:
            channel.send(reply)

    def candidate_done(
        command: RecoverCommand, future: Future[tuple[int, int]]
    ) -> None:
        try:
            engine, epoch = future.result()
            command.remaining()
            if engine != rank:
                raise ValueError("unexpected candidate engine rank")
        except Exception:
            logging.getLogger(__name__).exception(
                "AFD candidate failed change_id=%s rank=%d pid=%d",
                command.change_id,
                rank,
                pid,
            )
            epoch = None
        try:
            send(CandidateReply(command, pid, epoch))
        except (EOFError, OSError):
            # Shutdown can precede completion of a blocked device call.
            return

    with channel:
        try:
            while True:
                # The frontend may expire without ever sending RECOVER. Even a
                # successful local candidate can still be waiting on another
                # engine. Keep the existing listener interruptible until then.
                if online is not None:
                    remaining = online.deadline - time.monotonic()
                    if remaining <= 0:
                        try:
                            worker.expire_afd_candidate(online)
                        except Exception:
                            logging.getLogger(__name__).exception(
                                "AFD expiry failed change_id=%s rank=%d pid=%d",
                                online.change_id,
                                rank,
                                pid,
                            )
                        online = None
                        continue
                    if not channel.poll(remaining):
                        continue
                request: RecoverCommand | CandidateCommand = channel.recv()
                if isinstance(request, CandidateCommand):
                    command = request.command
                else:
                    command = request
                    if command.generation <= last_generation:
                        continue
                try:
                    command.remaining()
                    if (
                        command.rank != rank
                        or command.generation != worker.afd_generation
                    ):
                        raise ValueError("stale worker recovery command")
                    if isinstance(request, CandidateCommand):
                        future = worker.prepare_afd_candidate(
                            command, request.host, request.port, request.pause
                        )
                        if not request.pause:
                            online = command
                        future.add_done_callback(partial(candidate_done, command))
                        continue
                    last_generation = command.generation
                    worker.prepare_afd_recovery(
                        command,
                        partial(send, WorkerReply(command, pid, "ACCEPTED")),
                    )
                    online = None
                    command.remaining()
                except Exception:
                    logging.getLogger(__name__).exception(
                        "AFD preparation failed change_id=%s rank=%d pid=%d",
                        command.change_id,
                        rank,
                        pid,
                    )
                    if isinstance(request, CandidateCommand):
                        send(CandidateReply(command, pid, None))
                    else:
                        send(WorkerReply(command, pid, "FAILED"))
                else:
                    send(
                        WorkerReply(
                            command, pid, "CANCEL_ISSUED" if cooperative else "PREPARED"
                        )
                    )
        except (EOFError, OSError):
            # The sentinel closed its end of the pipe.
            return


def _start_worker_control(
    worker: RecoveryWorker,
    rank: int,
    endpoints: tuple[bytes, ...] | Connection,
    cooperative: bool,
) -> int:
    # The MP broadcast must not unpickle another rank's one-use descriptor.
    if isinstance(endpoints, tuple):
        index = worker.rank if len(endpoints) > 1 else 0
        if not 0 <= index < len(endpoints):
            raise ValueError("invalid executor rank for AFD control")
        channel = ForkingPickler.loads(endpoints[index])
    else:
        channel = endpoints
    # A successful startup probe must imply that the worker can receive
    # RECOVER. Bind its runner before the control thread or FFN loop starts.
    try:
        worker.bind_afd_recovery(rank)
        Thread(
            target=_run_worker_control,
            args=(worker, rank, channel, cooperative),
            name=f"AFDWorkerControl-{rank}",
            daemon=True,
        ).start()
    except Exception:
        channel.close()
        raise
    return os.getpid()


@dataclass
class _Replies:
    """One round may receive an emergency RECOVER during preparation."""

    command: RecoverCommand
    candidate: Future[tuple[int, int]] | None = None
    recovery: Future[int] | None = None
    accepted: Callable[[], None] | None = None

    def pending(self) -> bool:
        return any(
            f is not None and not f.done() for f in (self.candidate, self.recovery)
        )

    def fail(self, error: Exception) -> None:
        for result in (self.candidate, self.recovery):
            if result is not None and not result.done():
                result.set_exception(error)


class AFDWorkerControlChannel:
    """Keep cancellation and acknowledgements off both ordinary RPC queues."""

    def __init__(self, channels: dict[Connection, int], ordered_finish: bool) -> None:
        self._ordered_finish = ordered_finish
        self._channels = channels
        self._lock = Lock()
        self._replies: _Replies | None = None

    @classmethod
    def bind(
        cls,
        executor: Executor,
        rank: int,
        worker_pids: tuple[int, ...],
        ordered_finish: bool,
    ) -> AFDWorkerControlChannel:
        """Transfer one pipe per executor rank with one broadcast setup RPC."""
        if not worker_pids or len(set(worker_pids)) != len(worker_pids):
            raise ValueError("invalid AFD worker identities")
        local = worker_pids == (os.getpid(),)
        channels: dict[Connection, int] = {}
        children: list[Connection] = []
        try:
            for pid in worker_pids:
                parent, child = Pipe()
                channels[parent] = pid
                children.append(child)
            endpoints = (
                children[0]
                if local
                else tuple(bytes(ForkingPickler.dumps(child)) for child in children)
            )
            pids = executor.collective_rpc(
                _start_worker_control,
                args=(rank, endpoints, ordered_finish),
            )
            if pids != list(worker_pids):
                raise RuntimeError("unexpected AFD worker identity")
            return cls(channels, ordered_finish)
        except BaseException:
            for parent in channels:
                parent.close()
            raise
        finally:
            if not local or any(parent.closed for parent in channels):
                for child in children:
                    child.close()

    def prepare_candidate(
        self, command: RecoverCommand, host: str, port: int, pause: bool
    ) -> Future[tuple[int, int]]:
        result: Future[tuple[int, int]] = Future()
        with self._lock:
            replies = self._round(command)
            if replies.candidate is not None or replies.recovery is not None:
                raise RuntimeError("overlapping AFD candidate")
            replies.candidate = result
            self._broadcast(replies, CandidateCommand(command, host, port, pause))
        return result

    def recover(
        self, command: RecoverCommand, accepted: Callable[[], None]
    ) -> Future[int]:
        result: Future[int] = Future()
        with self._lock:
            replies = self._round(command)
            if replies.recovery is not None:
                raise RuntimeError("overlapping AFD cancellation")
            replies.accepted = accepted
            replies.recovery = result
            self._broadcast(replies, command)
        return result

    def _round(self, command: RecoverCommand) -> _Replies:
        command.remaining()
        current = self._replies
        if current is None or not current.pending():
            return _Replies(command)
        if current.command != command:
            raise RuntimeError("overlapping AFD recovery")
        return current

    def _broadcast(
        self, replies: _Replies, request: RecoverCommand | CandidateCommand
    ) -> None:
        # At most two small requests per pipe. Never wait for a worker ACK here.
        failure = None
        for channel in self._channels:
            try:
                channel.send(request)
            except OSError as exc:
                failure = exc
        if failure is not None:
            # The reader may still be completing an earlier candidate.
            result = (
                replies.candidate
                if isinstance(request, CandidateCommand)
                else replies.recovery
            )
            assert result is not None
            result.set_exception(failure)
        elif self._replies is not replies:
            self._replies = replies
            Thread(
                target=self._collect,
                args=(replies,),
                name="AFDRecoveryReplies",
                daemon=True,
            ).start()

    def _collect(self, replies: _Replies) -> None:
        command = replies.command
        candidates: set[Connection] = set()
        epoch = None
        fenced: set[Connection] = set()
        finished: set[Connection] = set()
        terminal = "CANCEL_ISSUED" if self._ordered_finish else "PREPARED"
        wait_pipes = cast(Callable[[list[Connection], float], list[Connection]], wait)
        try:
            while True:
                with self._lock:
                    if self._replies is not replies:
                        return
                    if not replies.pending():
                        self._replies = None
                        return
                readable = wait_pipes(list(self._channels), command.remaining())
                if not readable:
                    raise TimeoutError(f"rank {command.rank} missing AFD replies")
                # Consume one message before checking ownership again: completion
                # callbacks may immediately submit the next phase or a fresh UUID.
                channel = readable[0]
                reply: WorkerReply | CandidateReply = channel.recv()
                with self._lock:
                    if self._replies is not replies:
                        return
                command.remaining()
                if reply.pid != self._channels[channel] or reply.command != command:
                    continue
                if isinstance(reply, CandidateReply):
                    candidate = replies.candidate
                    if candidate is None or candidate.done() or channel in candidates:
                        continue
                    if (
                        type(reply.epoch) is not int
                        or reply.epoch < REJECTED_EPOCH
                        or (epoch is not None and epoch != reply.epoch)
                    ):
                        candidate.set_exception(
                            RuntimeError(
                                f"rank {command.rank} worker {reply.pid} "
                                "failed candidate consensus"
                            )
                        )
                        continue
                    epoch = reply.epoch
                    candidates.add(channel)
                    if len(candidates) == len(self._channels):
                        candidate.set_result((command.rank, epoch))
                    continue
                recovery = replies.recovery
                if recovery is None or recovery.done() or channel in finished:
                    continue
                if reply.phase == "ACCEPTED":
                    if channel not in fenced:
                        fenced.add(channel)
                        if len(fenced) == len(self._channels):
                            assert replies.accepted is not None
                            replies.accepted()
                elif reply.phase == terminal and channel in fenced:
                    finished.add(channel)
                    if len(finished) == len(self._channels):
                        recovery.set_result(command.rank)
                else:
                    recovery.set_exception(
                        RuntimeError(
                            f"rank {command.rank} worker {reply.pid} failed to prepare"
                        )
                    )
        except Exception as exc:
            with self._lock:
                if self._replies is not replies:
                    return
                self._replies = None
            replies.fail(exc)

    def close(self) -> None:
        with self._lock:
            replies, self._replies = self._replies, None
            for channel in self._channels:
                channel.close()
        if replies is not None:
            replies.fail(RuntimeError("AFD control channel closed"))
