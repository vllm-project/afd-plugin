# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD counterpart of vLLM's input-thread EngineCoreSentinel."""

from __future__ import annotations

from concurrent.futures import Future
from functools import partial
from queue import Queue
from typing import TYPE_CHECKING, Any
from uuid import UUID

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine import (
    FT_STATUS_CALL_ID,
    EngineCoreOutputs,
    EngineCoreRequestType,
    UtilityOutput,
)
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.serial_utils import UtilityResult

from afd_plugin.v1.fault_tolerance import RECOVER, REJECTED_EPOCH
from afd_plugin.v1.fault_tolerance.attention_output_queue import AFDAttentionOutputQueue
from afd_plugin.v1.fault_tolerance.worker_control_channel import (
    AFDWorkerControlChannel,
    RecoverCommand,
)
from afd_plugin.validation import ordered_attention_finish

if TYPE_CHECKING:
    from vllm.v1.engine.core import EngineCoreProc


class AFDAttentionInputQueue(Queue[tuple[EngineCoreRequestType, Any]]):
    """Track requests at the input thread's final enqueue point."""

    def __init__(self, output_queue: AFDAttentionOutputQueue) -> None:
        super().__init__()
        self.output_queue = output_queue

    def put_nowait(self, item: tuple[EngineCoreRequestType, Any]) -> None:
        kind, request = item
        if kind == EngineCoreRequestType.ADD:
            req, _ = request
            if not self.output_queue.track(req.request_id, req.client_index):
                return
        elif kind == EngineCoreRequestType.ABORT:
            self.output_queue.discard(request)
        super().put_nowait(item)


class AFDEngineCoreSentinel:
    """Dispatch RECOVER immediately. Keep all scheduler work on the main loop."""

    def __init__(
        self,
        engine: EngineCoreProc,
        worker_pids: tuple[int, ...],
        attention_output_queue: AFDAttentionOutputQueue | None,
        replacement_id: str | None,
    ) -> None:
        self.engine = engine
        self._ordered_finish = len(worker_pids) > 1 or (
            attention_output_queue is not None
            and ordered_attention_finish(engine.vllm_config)
        )
        self.control = AFDWorkerControlChannel.bind(
            engine.model_executor,
            engine.engine_index,
            worker_pids,
            self._ordered_finish,
        )
        self._worker_count = len(worker_pids)
        self.attention_output_queue = attention_output_queue
        self._replacement_id = replacement_id
        self._generation = 0
        self._current: RecoverCommand | None = None
        self._online: tuple[RecoverCommand, Future[tuple[int, int]]] | None = None
        self._prepare_reply: Future[int] | None = None
        self._paused = False
        self._rebuilt = False
        self._finished = False
        if attention_output_queue is not None:
            # Linearize admission at entry to the complete native step, never
            # between execute_model and sample_tokens. Do not refill a drained
            # async queue with cleanup-only work before the ordered fence.
            step = engine.step_fn

            def gated_step() -> tuple[dict[int, EngineCoreOutputs], bool]:
                if self._current is not None:
                    if self._ordered_finish:
                        return {}, False
                elif self._online is not None and self._online[0].expired():
                    self._expire_online(self._online[1])
                return step()

            engine.step_fn = gated_step

    def _expire_online(self, candidate: Future[tuple[int, int]]) -> None:
        """Stop scheduling at the next step boundary, even without RECOVER."""
        self._online = None
        if (
            candidate.done()
            and not candidate.cancelled()
            and candidate.exception() is None
            and candidate.result()[1] == REJECTED_EPOCH
        ):
            return
        # The frontend already owns terminal isolation. Use native aborts for
        # the scheduler's requests, not the input thread's RECOVER fence.
        # Keep stepping: finished IDs and queued batches still count as work
        # during vLLM shutdown, even with no schedulable tokens.
        self.engine.reject_new_requests = True
        scheduler = self.engine.scheduler
        scheduler.set_pause_state(PauseState.PAUSED_ALL)
        aborted = scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)
        self.engine._send_abort_outputs(aborted)

    def shutdown(self) -> None:
        """Release the worker control channel before executor teardown."""
        self.control.close()

    def rank(self) -> tuple[int, bool]:
        # Query after the FFN loop starts: binding precedes its CAM negotiation.
        capabilities = self.engine.model_executor.collective_rpc(
            "supports_afd_candidate"
        )
        return self.engine.engine_index, self._online_capability(capabilities)

    def _online_capability(self, capabilities: list[bool]) -> bool:
        if len(capabilities) != self._worker_count or any(
            type(value) is not bool or value != capabilities[0]
            for value in capabilities
        ):
            raise RuntimeError("inconsistent AFD worker capabilities")
        return capabilities[0]

    def prepare_candidate(
        self,
        change_id: str,
        generation: int,
        deadline: float,
        host: str,
        port: int,
        pause: bool,
    ) -> Future[tuple[int, int]]:
        command = RecoverCommand(
            change_id, generation, self.engine.engine_index, deadline
        )
        if generation != self._generation:
            raise RuntimeError("stale AFD candidate generation")
        if pause:
            if not self._finished or not self._paused or self._current is None:
                raise RuntimeError("Missing AFD execution fence")
            # A fresh attempt after a rejected plan reuses the completed fence.
            self._current = command
        elif self._current is not None:
            raise RuntimeError("Old execution already fenced")
        candidate = self.control.prepare_candidate(command, host, port, pause)
        if not pause and self.attention_output_queue is not None:
            self._online = command, candidate
        return candidate

    def _enqueue(self, client_idx: int, output: UtilityOutput) -> None:
        batch = EngineCoreOutputs(
            engine_index=self.engine.engine_index, utility_output=output
        )
        self.engine.output_queue.put_nowait((client_idx, batch))

    def _push_status(self, command: RecoverCommand, phase: str) -> None:
        # The recovery contract allows one API frontend, at index zero.
        payload = self._status(command, phase)
        self._enqueue(
            0, UtilityOutput(FT_STATUS_CALL_ID, result=UtilityResult(payload))
        )

    def handle_command(self, client_idx: int, call_id: int, ft_args: dict) -> None:
        # _invoke_utility_method handles futures, exceptions and exactly one
        # terminal reply. ACCEPTED must never consume that utility call_id.
        def start() -> Future[int]:
            request = FaultToleranceRequest(**ft_args)
            if request.instruction != RECOVER:
                raise ValueError("unknown AFD recovery instruction")
            generation = request.params["generation"]
            deadline = request.params["deadline"]
            if self._current is not None or generation != self._generation:
                raise RuntimeError("stale or overlapping AFD recovery")
            command = RecoverCommand(
                str(UUID(request.request_id)),
                generation,
                self.engine.engine_index,
                deadline,
            )
            command.remaining()
            self._current = command
            if self.attention_output_queue is not None:
                self.attention_output_queue.close()

            self._prepare_reply = self.control.recover(
                command, partial(self._push_status, command, "ACCEPTED")
            )
            # The pin has no FT_PAUSE request type. This local utility is
            # deferred by _wait_for_output until after the active step.
            self.engine.input_queue.put_nowait(
                (
                    EngineCoreRequestType.UTILITY,
                    (client_idx, FT_STATUS_CALL_ID, "afd_pause", ()),
                )
            )
            return self._prepare_reply

        self.engine._invoke_utility_method(
            RECOVER, start, UtilityOutput(call_id), partial(self._enqueue, client_idx)
        )

    @staticmethod
    def _status(command: RecoverCommand, phase: str) -> dict:
        return {
            "id": command.rank,
            "status": phase,
            "change_id": command.change_id,
            "generation": command.generation,
        }

    @staticmethod
    def _drain_result(
        future: Future, command: RecoverCommand
    ) -> ModelRunnerOutput | None:
        # The pinned executor futures reject result(timeout=...). MP must
        # consume earlier replies in FIFO order. UniProc resolves lazily:
        # after Prepare the fenced output never waits for its D2H event.
        from vllm.v1.executor.multiproc_executor import FutureWrapper
        from vllm.v1.executor.uniproc_executor import AsyncOutputFuture

        command.remaining()
        if isinstance(future, FutureWrapper):
            while not future.poll():
                command.remaining()
                future.wait_briefly((), command.deadline)
        if isinstance(future, (FutureWrapper, AsyncOutputFuture)):
            output = future.result()
        else:
            output = future.result(timeout=command.remaining())
        command.remaining()
        return output

    def pause(self) -> dict:
        command = self._current
        if command is None or self._paused:
            raise RuntimeError("no AFD recovery to pause")
        # Only the main loop mutates the online guard, never the input thread.
        self._online = None
        if self.attention_output_queue is not None:
            scheduler = self.engine.scheduler
            scheduler.set_pause_state(PauseState.PAUSED_ALL)
            scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)
            if self.engine.batch_queue:
                assert self._prepare_reply is not None
                self._prepare_reply.result(timeout=command.remaining())
            while self.engine.batch_queue:
                future, _, execute = self.engine.batch_queue[-1]
                # Preserve KV completion metadata as in vLLM's
                # _drain_batch_queue. Unexpected inference errors fail recovery.
                output = self._drain_result(future, command)
                if output is None:
                    self._drain_result(execute, command)
                    raise RuntimeError("Missing AFD sample result")
                self.engine.batch_queue.pop()
                kv = output.kv_connector_output
                if kv is not None and not kv.is_empty():
                    scheduler.update_from_output(
                        SchedulerOutput.make_empty(),
                        ModelRunnerOutput.with_kv_conn_output_only(kv),
                    )
        command.remaining()
        self._paused = True
        return self._status(command, "PAUSED")

    def _match(
        self, change_id: str, generation: int, deadline: float
    ) -> RecoverCommand:
        command = RecoverCommand(
            change_id, generation, self.engine.engine_index, deadline
        )
        if self._current != command or not self._paused:
            raise RuntimeError("AFD recovery is stale or the loop did not pause")
        command.remaining()
        return command

    def barrier(self, change_id: str, generation: int, deadline: float) -> int:
        command = self._match(change_id, generation, deadline)
        if self._prepare_reply is None or not self._prepare_reply.done():
            raise RuntimeError("AFD worker is not prepared")
        self._prepare_reply.result()
        self._prepare_reply = None
        # This utility runs on the engine loop after the last complete step.
        # The FIFO broadcast follows all its execute and sample RPCs, even on
        # ranks that did not return inference output.
        if self._ordered_finish:
            self._worker_rpc("finish_afd_execution", command)
        self._finished = True
        return command.rank

    def _worker_rpc(
        self, method: str, command: RecoverCommand, *args: str | int
    ) -> list:
        replies = self.engine.model_executor.collective_rpc(
            method,
            args=(command.change_id, command.generation, *args, command.deadline),
            timeout=command.remaining(),
        )
        command.remaining()
        ranks = (
            [reply[0] for reply in replies]
            if method == "rebuild_afd_group"
            else replies
        )
        expected = (
            [command.rank]
            if self._worker_count == 1
            else list(range(self._worker_count))
        )
        if ranks != expected or any(type(rank) is not int for rank in ranks):
            raise RuntimeError(f"invalid AFD worker reply for {method}")
        return replies

    def rebuild(
        self, change_id: str, generation: int, deadline: float, host: str, port: int
    ) -> tuple[int, bool]:
        command = self._match(change_id, generation, deadline)
        if not self._finished:
            raise RuntimeError("AFD worker is not prepared")
        self._finished = False
        replies = self._worker_rpc("rebuild_afd_group", command, host, port)
        online = self._online_capability([value for _, value in replies])
        self._rebuilt = True
        return command.rank, online

    def resume(self, change_id: str, generation: int, deadline: float) -> int:
        command = self._match(change_id, generation, deadline)
        if not self._rebuilt:
            raise RuntimeError("AFD group is not ready")
        if self.attention_output_queue is not None:
            self.engine.scheduler.set_pause_state(PauseState.UNPAUSED)
            self.attention_output_queue.resume()
        self._generation += 1
        self._paused = self._rebuilt = False
        self._current = None
        self._push_status(command, "healthy")
        return command.rank

    def verify_replacement(
        self, change_id: str, generation: int, deadline: float
    ) -> int:
        if (
            change_id != self._replacement_id
            or generation != self._generation
            or self._current
        ):
            raise RuntimeError("unexpected AFD replacement")
        command = RecoverCommand(
            change_id, generation, self.engine.engine_index, deadline
        )
        self._worker_rpc("verify_afd_replacement", command)
        return command.rank
