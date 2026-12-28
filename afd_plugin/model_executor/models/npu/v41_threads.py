# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Worker lifetime for the two eager V4.1 microbatches."""

import logging
import os
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import Context
from typing import Never

logger = logging.getLogger("vllm.afd.cam")
_STAGES = 2
_FIRST_REUSE = 2
_FAILURE_DRAIN_GRACE_S = 1.0
_STALLED_STAGE_EXIT_CODE = 70  # EX_SOFTWARE, including platforms without os.EX_SOFTWARE
_PEER_FAILURE = "NPU DBO peer failed; restart the A/F worker group"


def _peer_error(exc: BaseException) -> bool:
    return isinstance(exc, threading.BrokenBarrierError) or (
        isinstance(exc, RuntimeError) and str(exc) == _PEER_FAILURE
    )


class V41StageThreads:
    """Own one executor per stage, allocating threads only on a split step."""

    def __init__(self, timeout_s: float):
        self.lifecycle = threading.RLock()
        self.cancelled = False
        self._timeout_s = timeout_s
        self._lanes: tuple[ThreadPoolExecutor, ...] = ()
        self._ids: list[int | None] = [None] * _STAGES
        self._steps = 0
        self._closed = False

    def check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Closed or failed DBO runner cannot be reused")

    def stop(self, abort: Callable[[], None]) -> None:
        with self.lifecycle:
            self.cancelled = True
            try:
                abort()
            finally:
                self.close()

    def abort(self, abort_fn: Callable[[], None]) -> None:
        with self.lifecycle:
            self.cancelled = True
            try:
                abort_fn()
            except BaseException:
                self.close()
                raise
            else:
                self.cancelled = False

    def close(self) -> None:
        if self._closed:
            return
        for lane in self._lanes:
            lane.shutdown(wait=True, cancel_futures=True)
        self._closed = True
        if self._steps:
            self._log("closed")

    def _log(self, state: str) -> None:
        logger.info(
            "V4.1 DBO threads %s pid=%d steps=%d tids=%s",
            state,
            os.getpid(),
            self._steps,
            self._ids,
        )

    def _run(self, ctx, forward, values):
        try:
            tid = threading.get_native_id()
            if self._ids[ctx.id] is None:
                self._ids[ctx.id] = tid
            if self._ids[ctx.id] != tid:
                raise RuntimeError("DBO stage thread changed")
            return forward(ctx, values)
        except BaseException:
            # Device selection can fail before the native context is entered.
            ctx.ready_barrier.abort()
            ctx.cpu_wait_event.set()
            ctx.cpu_signal_event.set()
            raise

    def _fail(self, contexts, tasks: list[Future], error: BaseException) -> Never:
        self.cancelled = True
        contexts[0].ready_barrier.abort()
        for ctx in contexts:
            ctx.cpu_wait_event.set()
        # The caller holds lifecycle. Only on failure, bound the *whole* join
        # of both lanes, including a peer still inside a device call. close()
        # marks the runner closed only after both executors have drained.
        try:
            closer = threading.Thread(
                target=self.close, name="pa-dbo-drain", daemon=True
            )
            closer.start()
            closer.join(timeout=min(self._timeout_s, _FAILURE_DRAIN_GRACE_S))
        finally:
            if not self._closed:
                # Unwinding would release contexts and CAM storage still in use.
                # Signal the executor via process death. Even logging here could
                # block on a lock held by the stalled thread.
                os._exit(_STALLED_STAGE_EXIT_CODE)
        # The other stage can wake and report a broken handoff first.
        if _peer_error(error):
            for stage, task in enumerate(tasks):
                if task.cancelled():
                    continue
                cause = task.exception()
                if cause is not None and not _peer_error(cause):
                    cause.add_note(f"DBO stage {stage} failed")
                    raise cause from None
        raise error

    def park(self, contexts, forward, inputs) -> Callable:
        """Start the native contexts and park both before releasing stage zero."""
        self.check_open()
        if len(contexts) != _STAGES or len(inputs) != _STAGES:
            raise ValueError("V4.1 DBO requires two microbatches")
        if not self._lanes:
            self._lanes = tuple(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"ubatch-{i}")
                for i in range(_STAGES)
            )
        tasks: list[Future] = []
        try:
            for ctx, values in zip(contexts, inputs, strict=True):
                # Reuse only the host thread. Do not carry ContextVars across steps.
                lane = self._lanes[ctx.id]
                task = lane.submit(Context().run, self._run, ctx, forward, values)
                tasks.append(task)
            contexts[0].ready_barrier.wait()
        except BaseException as exc:
            self._fail(contexts, tasks, exc)

        def release():
            try:
                contexts[0].cpu_wait_event.set()
                outputs = [task.result(timeout=self._timeout_s) for task in tasks]
            except BaseException as exc:
                self._fail(contexts, tasks, exc)
            if not self.cancelled:
                self._steps += 1
                if self._steps == 1:
                    self._log("started")
                elif self._steps == _FIRST_REUSE:
                    self._log("reused")
            return outputs

        return release
