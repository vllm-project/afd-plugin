# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Explicitly enabled recovery routes on the existing vLLM API server."""

from __future__ import annotations

from argparse import Namespace
from functools import partial
from typing import TYPE_CHECKING, Literal, cast
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from pydantic import BaseModel
from starlette._utils import get_route_path
from starlette.datastructures import State
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from afd_plugin.compat.patches.async_llm import isolate_attention
from afd_plugin.compat.vllm import is_target_vllm_compatible
from afd_plugin.config import parse_optional_afd_config
from afd_plugin.v1.fault_tolerance.manager import (
    AFDTopologyManager,
    TopologyConflictError,
)
from afd_plugin.v1.fault_tolerance.topology import TargetTopology
from afd_plugin.validation import validate_recovery_runtime

if TYPE_CHECKING:
    from vllm.engine.protocol import EngineClient
    from vllm.tasks import SupportedTask
    from vllm.v1.engine.async_llm import AsyncLLM


class ChangeResult(BaseModel):
    change_id: UUID
    status: Literal["pending", "ready", "failed"]


class _Admission:
    """Reject new work without buffering streams or dropping in-flight output."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            manager = scope["app"].state.afd_topology_manager
            if manager is not None and not manager.accepting_requests:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1013})
                    return
                path = get_route_path(scope)
                control = (scope["method"] == "POST" and path == "/afd/topology") or (
                    scope["method"] == "GET"
                    and (
                        path in ("/health", "/metrics")
                        or path.startswith("/afd/changes/")
                    )
                )
                if not control:
                    await JSONResponse(
                        {"detail": "AFD service paused"},
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    )(scope, receive, send)
                    return
        await self.app(scope, receive, send)


class AFDTopologyEndpoints:
    """Expose Motor control routes on explicitly enabled services."""

    name = "afd_recovery"
    required_tasks: tuple[SupportedTask, ...] | None = None

    async def _manager(self, request: Request) -> AFDTopologyManager:
        manager = request.app.state.afd_topology_manager
        if manager is None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "Recovery disabled"
            )
        return manager

    def attach_router(self, app: FastAPI) -> None:
        app.state.afd_topology_manager = None
        app.add_middleware(_Admission)
        manager_dep = Depends(self._manager)

        # vLLM owns request validation. Document its 400 instead of FastAPI's
        # automatic 422 without changing exception handling on other routes.
        errors: dict[int | str, dict[str, str]] = {
            "400": {"description": "Invalid request"},
            "4XX": {"description": "Client error"},
            "503": {"description": "Recovery unavailable"},
        }

        @app.post(
            "/afd/topology",
            status_code=status.HTTP_202_ACCEPTED,
            responses={
                **errors,
                "200": {"model": ChangeResult, "description": "Terminal replay"},
                "409": {"description": "Conflicting or unsupported topology"},
            },
        )
        async def submit(
            target: TargetTopology,
            response: Response,
            manager: AFDTopologyManager = manager_dep,
        ) -> ChangeResult:
            try:
                change = manager.on_topology(target)
            except TopologyConflictError as exc:
                raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
            if change.status != "pending":
                response.status_code = status.HTTP_200_OK
            return ChangeResult(change_id=change.change_id, status=change.status)

        @app.get(
            "/afd/changes/{change_id}",
            responses={**errors, "404": {"description": "Unknown change"}},
        )
        async def query(
            change_id: UUID, manager: AFDTopologyManager = manager_dep
        ) -> ChangeResult:
            change = manager.get_change(change_id)
            if change is None:
                raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown AFD change")
            return ChangeResult(change_id=change.change_id, status=change.status)

    async def init_state(
        self, engine_client: EngineClient | None, state: State, args: Namespace
    ) -> None:
        if engine_client is None:
            return
        config = engine_client.vllm_config
        afd = parse_optional_afd_config(config)
        if afd is None or afd.role_rank_offset is None:
            return
        validate_recovery_runtime(config, afd)
        # vLLM serve supplies AsyncLLM. Reuse its managed engine sockets.
        frontend = cast("AsyncLLM", engine_client)
        if not is_target_vllm_compatible():
            raise RuntimeError("AFD recovery requires the pinned vLLM frontend")
        state.afd_topology_manager = await AFDTopologyManager.connect(
            afd,
            config.parallel_config.data_parallel_size,
            frontend.engine_core,
            isolate_requests=(
                partial(isolate_attention, frontend)
                if afd.is_attention_server
                else None
            ),
        )
