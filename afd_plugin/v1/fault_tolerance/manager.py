# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Apply Motor topologies to the local EngineCores on one API event loop."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from afd_plugin.config import AFDConfig, validate_recovery_config
from afd_plugin.v1.fault_tolerance import RECOVER, REJECTED_EPOCH
from afd_plugin.v1.fault_tolerance.replacement import ReplacementBudget
from afd_plugin.v1.fault_tolerance.topology import (
    AttentionTarget,
    FFNTarget,
    TargetTopology,
)

if TYPE_CHECKING:
    from vllm.v1.engine.core_client import AsyncMPClient
    from vllm.v1.fault_tolerance.utils import FaultToleranceRequest


logger = logging.getLogger(f"vllm.{__name__}")


class TopologyConflictError(ValueError):
    """A well-formed topology conflicts with this service or an earlier round."""


@dataclass(frozen=True)
class Change:
    change_id: UUID
    status: Literal["pending", "ready", "failed"]
    phase: Literal["prepare", "candidate", "rejected", "rebuild", "startup"]
    error: str | None = None
    pause: bool = True


class AFDTopologyManager:
    """Own admission, topology changes and the local EngineCore protocol."""

    def __init__(
        self,
        config: AFDConfig,
        client: AsyncMPClient,
        clock: Callable[[], float],
        isolate_requests: Callable[[], None] | None,
    ) -> None:
        self._client = client
        self._isolate_requests = isolate_requests
        self._generation = 0
        self._local_ranks = list(client.engine_ranks_managed)
        self._config = config
        self._stores = {(config.host, config.port)}
        self._clock = clock
        self._timeout = config.control_timeout_s
        self._targets: dict[UUID, AttentionTarget | FFNTarget] = {}
        self._changes: dict[UUID, Change] = {}
        self._current = UUID(config.change_id) if config.change_id else None
        self._accepting = self._current is None
        self._online = False
        self._task: asyncio.Task[None] | None = None
        self._deadline = 0.0

    @classmethod
    async def connect(
        cls,
        config: AFDConfig,
        local_size: int,
        client: AsyncMPClient,
        *,
        clock: Callable[[], float] = time.monotonic,
        isolate_requests: Callable[[], None] | None = None,
    ) -> AFDTopologyManager:
        """Probe all local ranks before exposing the manager to HTTP requests."""
        validate_recovery_config(config)
        manager = cls(config, client, clock, isolate_requests)
        if not manager._local_ranks or manager._local_ranks != list(range(local_size)):
            raise ValueError(
                "AFD recovery requires all local EngineCore ranks in order"
            )
        # vLLM dereferences the sentinel unconditionally for FT_UTILITY_METHOD.
        # Confirm each engine has the AFD binding using an ordinary utility first.
        budget = float(config.control_timeout_s)
        if manager._current is not None:
            manager._deadline = ReplacementBudget(config, local_size).earliest(
                consume=True
            )
            logger.info(
                "AFD replacement change=%s stage=probe deadline=%.6f",
                manager._current,
                manager._deadline,
            )
            budget = manager._deadline - clock()
            if budget <= 0:
                raise TimeoutError("AFD replacement expired before the startup probe")
        async with asyncio.timeout(budget):
            replies = await client.call_utility_all_async("afd_recovery_rank")
        manager._online = manager._consensus("afd_recovery_rank", replies, bool) is True
        if manager._current is not None:
            manager._targets[manager._current] = manager._local_target(
                config.host, config.port
            )
            manager._start(Change(manager._current, "pending", "startup"))
        return manager

    @property
    def accepting_requests(self) -> bool:
        if self._current is not None:
            self.get_change(self._current)
        return self._accepting

    def get_change(self, change_id: UUID) -> Change | None:
        if change_id == self._current and self._clock() >= self._deadline:
            self._expire(change_id)
        return self._changes.get(change_id)

    def _local_target(self, host: str, port: int) -> AttentionTarget | FFNTarget:
        config = self._config
        if config.is_attention_server:
            assert config.dp_rank_offset is not None
            return AttentionTarget(
                host=host,
                port=port,
                num_attention_ranks=config.num_attention_ranks,
                num_ffn_ranks=config.num_ffn_ranks,
                dp_rank_offset=config.dp_rank_offset,
            )
        assert config.ep_rank_offset is not None
        return FFNTarget(
            host=host,
            port=port,
            num_attention_ranks=config.num_attention_ranks,
            num_ffn_ranks=config.num_ffn_ranks,
            ep_rank_offset=config.ep_rank_offset,
        )

    def on_topology(self, request: TargetTopology) -> Change:
        # No await between deduplication, closing admission and scheduling work.
        change_id, target = request.change_id, request.target
        previous = self.get_change(change_id)
        if previous is not None:
            if self._targets[change_id] != target or previous.pause != request.pause:
                raise TopologyConflictError("change_id already used for another target")
            return previous
        current = self._changes.get(self._current) if self._current else None
        if current and current.status != "ready" and current.phase != "rejected":
            raise TopologyConflictError("current change is not ready")
        if not request.pause and (not self._online or not self._accepting):
            raise TopologyConflictError("online preparation unavailable")
        if target is None:
            raise TopologyConflictError("service removal is not supported")
        endpoint = (target.host, target.port)
        if target != self._local_target(*endpoint):
            raise TopologyConflictError(
                "recovery requires unchanged role counts and offset"
            )
        if endpoint in self._stores:
            raise TopologyConflictError("a new Store endpoint is required")
        self._stores.add(endpoint)
        self._targets[change_id] = target
        self._current = change_id
        # Only a clean plan rejection can leave a reusable, completed fence.
        fenced = current and current.phase == "rejected" and current.pause
        self._accepting = not request.pause
        return self._start(
            Change(
                change_id,
                "pending",
                "candidate" if fenced or not request.pause else "prepare",
                pause=request.pause,
            )
        )

    def _start(self, change: Change) -> Change:
        self._changes[change.change_id] = change
        now = self._clock()
        if change.phase != "startup":
            self._deadline = now + self._timeout
        if now >= self._deadline:
            self._expire(change.change_id)
            return self._changes[change.change_id]
        loop = asyncio.get_running_loop()
        timer = loop.call_later(self._deadline - now, self._expire, change.change_id)
        self._task = loop.create_task(self._run(change))
        self._task.add_done_callback(lambda _: timer.cancel())
        return change

    def _expire(self, change_id: UUID) -> None:
        change = self._changes.get(change_id)
        if change is None or change.status != "pending":
            return
        # Publish failure *before* cancelling the task. An engine RPC
        # may be unable to return, or deliver stale success after cancellation.
        try:
            self._fail(change, "deadline")
        finally:
            if self._task is not None:
                self._task.cancel()

    def _fail(self, change: Change, reason: str) -> None:
        """Fail closed even when candidate preparation never reached RECOVER."""
        self._accepting = False
        error = "recovery deadline expired" if reason == "deadline" else reason
        self._changes[change.change_id] = replace(change, status="failed", error=error)
        logger.error("AFD change=%s stage=failed reason=%s", change.change_id, reason)
        # The event loop cannot wait for a remote abort here. This local fence
        # neither proves device quiescence nor authorizes CAM retirement.
        if self._isolate_requests is not None:
            self._isolate_requests()

    def _check_ranks(self, method: str, ranks: list[int]) -> None:
        # call_utility_all_async returns results in managed engine order.
        if any(type(rank) is not int for rank in ranks) or ranks != self._local_ranks:
            raise RuntimeError(f"incomplete or mismatched AFD replies for {method}")

    def _consensus(self, method: str, replies: list, kind: type) -> int:
        if not replies or any(
            not isinstance(r, (tuple, list))
            or len(r) != 2
            or type(r[1]) is not kind
            or r[1] != replies[0][1]
            for r in replies
        ):
            raise RuntimeError(f"incomplete or mismatched AFD replies for {method}")
        self._check_ranks(method, [r[0] for r in replies])
        return replies[0][1]

    async def _request_all(
        self, method: str, *args: str | float | FaultToleranceRequest
    ) -> list:
        replies = await self._client.call_utility_all_async(method, *args)
        # A late acknowledgement must not advance an expired round to resume.
        if self._clock() >= self._deadline or (
            self._current is not None
            and self._changes[self._current].status != "pending"
        ):
            raise TimeoutError
        return replies

    async def _call_all(
        self, method: str, *args: str | float | FaultToleranceRequest
    ) -> None:
        self._check_ranks(method, await self._request_all(method, *args))

    async def _stop_execution(self, change_id: UUID) -> None:
        # Load vLLM only inside the engine frontend.
        from vllm.v1.fault_tolerance.engine_core_sentinel import FT_UTILITY_METHOD
        from vllm.v1.fault_tolerance.utils import FaultToleranceRequest

        self._accepting = False
        logger.info("AFD change=%s stage=admission_closed", change_id)
        request = FaultToleranceRequest(
            instruction=RECOVER,
            request_id=str(change_id),
            params={"generation": self._generation, "deadline": self._deadline},
        )
        await self._call_all(FT_UTILITY_METHOD, request)
        # RECOVER bypasses the busy loop. An ordinary utility confirms that
        # every loop is available again and has drained its old outputs.
        await self._call_all(
            "afd_barrier", str(change_id), self._generation, self._deadline
        )

    async def _run(self, change: Change) -> None:
        change_id = change.change_id
        args = (str(change_id), self._generation, self._deadline)
        failure: str | None = None
        try:
            if self._clock() >= self._deadline:
                raise TimeoutError
            if change.phase == "startup":
                await self._call_all("afd_verify_replacement", *args)
            else:
                if change.phase == "prepare":
                    await self._stop_execution(change_id)
                store = self._targets[change_id]
                if self._online:
                    change = replace(change, phase="candidate")
                    self._changes[change_id] = change
                    try:
                        replies = await self._request_all(
                            "afd_prepare_candidate",
                            *args,
                            store.host,
                            store.port,
                            change.pause,
                        )
                        epoch = self._consensus("afd_prepare_candidate", replies, int)
                        if epoch < REJECTED_EPOCH:
                            raise RuntimeError("Invalid candidate epoch")
                    except Exception:
                        # Some peers may already be cancelling. Do not leave an
                        # admitted A waiting on a receiver that will never reply.
                        if self._accepting and self._clock() < self._deadline:
                            await self._stop_execution(change_id)
                        raise
                    if epoch == REJECTED_EPOCH:
                        self._changes[change_id] = replace(
                            change,
                            status="failed",
                            phase="rejected",
                            error="candidate plan rejected",
                        )
                        return
                    logger.info(
                        "AFD change=%s stage=candidate epoch=%d", change_id, epoch
                    )
                    if not change.pause:
                        await self._stop_execution(change_id)
                change = replace(change, phase="rebuild")
                self._changes[change_id] = change
                # A replacement can change the negotiated capability. Check it
                # before resuming any engine, then use it for the next round.
                replies = await self._request_all(
                    "afd_rebuild", *args, store.host, store.port
                )
                online = self._consensus("afd_rebuild", replies, bool)
                await self._call_all("afd_resume", *args)
                self._online = online is True
                self._generation += 1
        except (asyncio.CancelledError, Exception) as exc:
            # Engine exceptions can contain model inputs or credentials.
            expired = isinstance(exc, TimeoutError) or self._clock() >= self._deadline
            failure = "deadline" if expired else type(exc).__name__
        if self._changes[change_id].status != "pending":
            return
        if failure is not None:
            self._fail(change, failure)
            return
        self._accepting = True
        self._changes[change_id] = replace(change, status="ready")
        logger.info("AFD change=%s stage=ready", change_id)
