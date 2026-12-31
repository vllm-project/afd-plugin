# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
import asyncio
import sys
from argparse import Namespace
from functools import partial
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient

from afd_plugin.entrypoints.serve.fault_tolerance.api_router import AFDTopologyEndpoints
from afd_plugin.v1.fault_tolerance.manager import AFDTopologyManager
from tests.unit.fakes.fault_tolerance import (
    CHANGE,
    FrontendOutputs,
    PausedClient,
    UtilityClient,
    ft_wire,  # noqa: F401
    make_replacement_service,  # noqa: F401
    service_config,
    target,
)
from tests.unit.fakes.fault_tolerance import anyio_backend as anyio_backend
from tests.unit.fakes.vllm_config import npu_async_cam_target_graph_config

pytestmark = pytest.mark.anyio


@pytest.fixture
def tp_service():
    config = npu_async_cam_target_graph_config(
        tensor_parallel_size=2,
        data_parallel_size=2,
        data_parallel_size_local=2,
        _api_process_count=1,
        nnodes_within_dp=1,
        distributed_executor_backend="mp",
        num_ffn_ranks=4,
    )
    config.model_config.enforce_eager = True
    config.additional_config["afd"].update(dp_rank_offset=0, host="a0", port=12501)
    return config


@pytest.mark.parametrize("role", ["attention", "ffn"])
async def test_tp_width_does_not_change_frontend_engine_count(tp_service, role):
    if role == "ffn":
        afd = tp_service.additional_config["afd"]
        del afd["dp_rank_offset"]
        afd.update(role=role, ep_rank_offset=0)
        tp_service.parallel_config.tensor_parallel_size = 1
    async with await client_for(tp_service) as client:
        assert (await client.get(f"/afd/changes/{CHANGE}")).status_code == 404


@pytest.mark.parametrize(
    "key,value",
    [("distributed_executor_backend", "uni"), ("nnodes_within_dp", 2)],
)
async def test_tp_rejects_uncoordinated_execution(tp_service, key, value):
    setattr(tp_service.parallel_config, key, value)
    with pytest.raises(ValueError, match="multi-TP recovery"):
        await client_for(tp_service)


async def client_for(config, *, core=None, frontend=None):
    app = FastAPI()

    # Model only vLLM's HTTP mapping. FastAPI still validates the actual AFD
    # request schema; the A3 driver checks the native server's response.
    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse({"error": {"message": str(exc)}}, status_code=400)

    @app.post("/v1/completions")
    async def infer():
        return {"result": "generated"}

    endpoints = AFDTopologyEndpoints()
    endpoints.attach_router(app)
    if frontend is None and config:
        frontend = SimpleNamespace(
            vllm_config=config, engine_core=core or UtilityClient()
        )
    await endpoints.init_state(frontend, app.state, Namespace())
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://a0")


async def test_survivor_gates_inference_while_control_routes_remain_available():
    core = PausedClient()
    path = f"/afd/changes/{CHANGE}"
    body = target().model_dump(mode="json")
    async with await client_for(service_config(), core=core) as client:
        assert (await client.get(path)).status_code == 404
        assert (
            await client.post("/afd/topology", json=body | {"old": 1})
        ).status_code == 400
        response = await client.post("/afd/topology", json=body)
        assert response.status_code == 202
        del body["pause"]
        assert (await client.post("/afd/topology", json=body)).status_code == 202
        assert response.json() == {"change_id": str(CHANGE), "status": "pending"}
        await asyncio.wait_for(core.started.wait(), 5)
        assert (await client.post("/v1/completions")).status_code == 503
        assert (await client.get(path)).json() == response.json()
        conflict = await client.post(
            "/afd/topology", json=target(port=12503).model_dump(mode="json")
        )
        assert conflict.status_code == 409
        core.release.set()
        await asyncio.wait_for(core.finished.wait(), 5)
        ready = (await client.get(path)).json()
        assert ready == {"change_id": str(CHANGE), "status": "ready"}
        replay = await client.post("/afd/topology", json=body)
        assert replay.status_code == 200 and replay.json() == ready
        assert (await client.post("/v1/completions")).status_code == 200


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, 400),
        ({"target": {}}, 400),
        ({"target": None}, 409),
        ({"ep_rank_offset": None}, 400),
        ({"ep_rank_offset": 0}, 400),
        ({"dp_rank_offset": False}, 400),
        ({"port": 65536}, 400),
        ({"num_ffn_ranks": 0}, 400),
        ({"num_attention_ranks": 4}, 409),
        ({"dp_rank_offset": 1}, 409),
    ],
)
async def test_rejected_topology_does_not_pause_or_record_a_change(fields, expected):
    body = {"change_id": str(CHANGE)}
    if fields and "target" not in fields:
        body["target"] = target().model_dump(mode="json")["target"] | fields
    else:
        body.update(fields)
    async with await client_for(service_config()) as client:
        assert (await client.post("/afd/topology", json=body)).status_code == expected
        assert (await client.get(f"/afd/changes/{CHANGE}")).status_code == 404
        assert (await client.post("/v1/completions")).status_code == 200


async def test_control_schema_distinguishes_invalid_requests_from_conflicts():
    async with await client_for(service_config()) as client:
        paths = (await client.get("/openapi.json")).json()["paths"]
        post = paths["/afd/topology"]["post"]["responses"]
        get = paths["/afd/changes/{change_id}"]["get"]["responses"]
        assert {"200", "202", "400", "409", "503"} <= post.keys()
        assert {"200", "400", "404", "503"} <= get.keys()
        assert "422" not in post and "422" not in get
        assert (await client.get("/afd/changes/not-a-uuid")).status_code == 400


async def test_pending_online_round_accepts_inference_until_candidate():
    core = PausedClient(pause_at="afd_prepare_candidate")
    core.online = True
    body = target().model_dump(mode="json")
    body["pause"] = False
    async with await client_for(service_config(), core=core) as client:
        assert (await client.post("/afd/topology", json=body)).status_code == 202
        await core.started.wait()
        assert (await client.post("/v1/completions")).status_code == 200
        assert (await client.post("/afd/topology", json=body)).status_code == 202
        del body["pause"]
        assert (await client.post("/afd/topology", json=body)).status_code == 409
        core.release.set()
        await core.finished.wait()
        assert (await client.get(f"/afd/changes/{CHANGE}")).json()["status"] == "ready"


@pytest.fixture
def online_frontend(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm.exceptions", SimpleNamespace(EngineFaultedError=RuntimeError)
    )
    core = PausedClient(
        pause_at="afd_prepare_candidate",
        fail_at="afd_prepare_candidate",
        failure=[(0, 123), (1, 123)],
    )
    core.online = True
    outputs = FrontendOutputs()
    config = service_config()
    config.additional_config["afd"]["control_timeout_s"] = 60
    return SimpleNamespace(
        vllm_config=config,
        engine_core=core,
        output_processor=outputs,
        check_admission=lambda **kwargs: None,
    )


@pytest.mark.parametrize("expire_first", [True, False], ids=["expiry", "late-rpc"])
async def test_online_timeout_finishes_live_outputs_before_a_late_reply(
    monkeypatch, online_frontend, expire_first
):
    now = 10.0
    monkeypatch.setattr(
        AFDTopologyManager,
        "connect",
        partial(AFDTopologyManager.connect, clock=lambda: now),
    )
    frontend = online_frontend
    core = frontend.engine_core
    outputs = frontend.output_processor
    stream = outputs.register("live")
    child = outputs.register("sample")
    outputs.parent_requests["parent"] = ["sample"]
    body = target().model_dump(mode="json") | {"pause": False}
    path = f"/afd/changes/{CHANGE}"
    async with await client_for(frontend.vllm_config, frontend=frontend) as client:
        assert (await client.post("/afd/topology", json=body)).status_code == 202
        await asyncio.wait_for(core.started.wait(), 5)
        outputs.publish("live", "token")
        assert stream == ["token"]
        now += frontend.vllm_config.additional_config["afd"]["control_timeout_s"]
        try:
            if expire_first:
                assert (await client.get(path)).json()["status"] == "failed"
                await asyncio.wait_for(core.cancelled.wait(), 5)
                assert stream == ["token", "abort"]
        finally:
            core.release.set()
        await asyncio.wait_for(core.finished.wait(), 5)
        outputs.publish("live", "late")
        assert stream == ["token", "abort"]
        assert child == ["abort"] and not outputs.parent_requests
        with pytest.raises(RuntimeError):
            frontend.check_admission(request_id="still-tokenizing")
        failed = {"change_id": str(CHANGE), "status": "failed"}
        assert (await client.get(path)).json() == failed
        assert (await client.post("/afd/topology", json=body)).json() == failed
        assert (await client.post("/v1/completions")).status_code == 503


async def test_online_plan_rejection_keeps_registered_streams_open(online_frontend):
    core = online_frontend.engine_core
    core.failure = [(0, 0), (1, 0)]
    outputs = online_frontend.output_processor
    stream = outputs.register("live")
    body = target().model_dump(mode="json") | {"pause": False}
    async with await client_for(
        online_frontend.vllm_config, frontend=online_frontend
    ) as client:
        assert (await client.post("/afd/topology", json=body)).status_code == 202
        core.release.set()
        await asyncio.wait_for(core.finished.wait(), 5)
        result = await client.get(f"/afd/changes/{CHANGE}")
        assert result.json()["status"] == "failed"
        outputs.publish("live", "token")
        assert stream == ["token"]
        online_frontend.check_admission(request_id="next")
        assert (await client.post("/v1/completions")).status_code == 200


@pytest.mark.parametrize(
    ("pause", "expected"), [(False, 409), (1, 400), ("false", 400), (None, 400)]
)
async def test_invalid_or_unsupported_pause_does_not_close_admission(pause, expected):
    body = target().model_dump(mode="json") | {"pause": pause}
    async with await client_for(service_config()) as client:
        assert (await client.post("/afd/topology", json=body)).status_code == expected
        assert (await client.post("/v1/completions")).status_code == 200


@pytest.mark.parametrize("failure", [None, "afd_verify_replacement"])
async def test_replacement_needs_worker_verification_before_inference(
    failure, replacement_service
):
    core = PausedClient(fail_at=failure)
    async with await client_for(replacement_service(), core=core) as client:
        await asyncio.wait_for(core.started.wait(), 5)
        assert (await client.post("/v1/completions")).status_code == 503
        core.release.set()
        await asyncio.wait_for(core.finished.wait(), 5)
        change = (await client.get(f"/afd/changes/{CHANGE}")).json()
        assert set(change) == {"change_id", "status"}
        assert change["status"] == ("failed" if failure else "ready")
        assert (await client.post("/v1/completions")).status_code == (
            503 if failure else 200
        )
    assert [msg[0] for msg in core.messages] == [
        "afd_recovery_rank",
        "afd_verify_replacement",
    ]


@pytest.mark.parametrize("replacement", [True, False])
async def test_failed_control_probe_rejects_startup(replacement, replacement_service):
    core = UtilityClient(fail_at="afd_recovery_rank")
    with pytest.raises(RuntimeError, match="mismatched"):
        await client_for(
            replacement_service() if replacement else service_config(), core=core
        )
    assert core.messages == [("afd_recovery_rank",)]


async def test_frontend_must_own_all_configured_engine_ranks():
    core = UtilityClient()
    core.engine_ranks_managed = [0]
    with pytest.raises(ValueError, match="all local"):
        await client_for(service_config(), core=core)


@pytest.mark.parametrize("config", [None, SimpleNamespace(additional_config={})])
async def test_unrelated_servers_do_not_activate_recovery(config):
    async with await client_for(config) as client:
        assert (await client.get(f"/afd/changes/{CHANGE}")).status_code == 503
        assert (await client.post("/v1/completions")).status_code == 200


@pytest.mark.parametrize(
    ("key", "value"),
    [("_api_process_count", 2), ("tensor_parallel_size", 2), ("enable_dbo", True)],
)
async def test_unsupported_frontend_or_parallelism_rejected(key, value):
    config = service_config()
    setattr(config.parallel_config, key, value)
    with pytest.raises(ValueError, match="single frontend"):
        await client_for(config)
