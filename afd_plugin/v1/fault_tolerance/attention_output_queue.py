# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Keep Attention results and recovery aborts in EngineCore output order."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from queue import Queue
from threading import Lock, Thread, current_thread
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreOutputs


class AFDAttentionOutputQueue(Queue["tuple[int, EngineCoreOutputs] | bytes"]):
    """EngineCore's unbounded output queue for a recoverable Attention engine.

    The input thread tracks ADDs before the scheduler can see them. The main
    thread retires them only when it publishes their final results. Closing
    under the same lock makes native ABORT batches the ordered cutover marker.
    The output thread consumes the queue normally, outside the admission lock.
    """

    def __init__(self) -> None:
        super().__init__()
        self._lock = Lock()
        self._closed_by: Thread | None = None
        # Live ADDs while open; IDs already given a terminal while fenced.
        self._clients: dict[str, int] = {}

    def track(self, request_id: str, client_idx: int) -> bool:
        """Reject an ADD racing with the frontend's admission stop."""
        with self._lock:
            if self._closed_by is not None:
                if request_id not in self._clients:
                    self._abort(client_idx, [request_id])
                    self._clients[request_id] = client_idx
                return False
            self._clients[request_id] = client_idx
            return True

    def discard(self, request_ids: Iterable[str]) -> None:
        """Forget client aborts, which may produce no scheduler output."""
        with self._lock:
            if self._closed_by is not None:
                return
            for request_id in request_ids:
                self._clients.pop(request_id, None)

    def _is_preprocessing_error(self, batch: EngineCoreOutputs) -> bool:
        # vLLM 0.34's single input socket thread handles RECOVER and rejects
        # invalid requests before ADD is enqueued. The engine loop can emit
        # an identical ERROR for old work, so the wire shape alone is not enough.
        if current_thread() is not self._closed_by or len(batch.outputs) != 1:
            return False
        from vllm.v1.engine import FinishReason

        output = batch.outputs[0]
        return (
            output.finish_reason == FinishReason.ERROR
            and not output.new_token_ids
            and batch.finished_requests is not None
            and len(batch.finished_requests) == 1
            and output.request_id in batch.finished_requests
            and output.request_id not in self._clients
        )

    def put(
        self,
        item: tuple[int, EngineCoreOutputs] | bytes,
        block: bool = True,
        timeout: float | None = None,
    ) -> None:
        # Keep death notifications, utility replies and coordinator traffic
        # flowing even while no inference output may be published.
        if isinstance(item, bytes) or not (
            item[1].outputs or item[1].finished_requests
        ):
            super().put(item, block, timeout)
            return
        client_idx, batch = item
        with self._lock:
            if self._closed_by is not None:
                if self._is_preprocessing_error(batch):
                    self._clients[batch.outputs[0].request_id] = client_idx
                    super().put(item, block, timeout)
                return
            for request_id in batch.finished_requests or ():
                self._clients.pop(request_id, None)
            for output in batch.outputs:
                if output.finish_reason is not None:
                    self._clients.pop(output.request_id, None)
            super().put(item, block, timeout)

    def _abort(self, client_idx: int, request_ids: list[str]) -> None:
        # Only the EngineCore process needs the vLLM wire types.
        from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason

        batch = EngineCoreOutputs(
            outputs=[
                EngineCoreOutput(
                    request_id=rid, new_token_ids=[], finish_reason=FinishReason.ABORT
                )
                for rid in request_ids
            ],
            finished_requests=set(request_ids),
        )
        super().put((client_idx, batch))

    def close(self) -> None:
        """Publish one abort per unfinished request before device cancellation."""
        with self._lock:
            if self._closed_by is not None:
                return
            self._closed_by = current_thread()
            by_client: dict[int, list[str]] = defaultdict(list)
            for request_id, client_idx in self._clients.items():
                by_client[client_idx].append(request_id)
            for client_idx, request_ids in by_client.items():
                self._abort(client_idx, request_ids)

    def resume(self) -> None:
        """Reopen only after the main loop has drained all old work."""
        with self._lock:
            if self._closed_by is not None:
                self._clients.clear()
                self._closed_by = None
