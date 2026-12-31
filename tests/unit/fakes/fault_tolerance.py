# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""A controlled engine boundary for frontend tests."""

import asyncio
import sys
import tempfile
import time
from types import SimpleNamespace
from uuid import UUID

import pytest

from afd_plugin.config import parse_afd_config
from afd_plugin.v1.fault_tolerance.replacement import ReplacementBudget
from afd_plugin.v1.fault_tolerance.topology import TargetTopology
from tests.unit.fakes.vllm_config import npu_vllm_config

CHANGE = UUID("4ff3de0f-c22f-495e-9470-432cf18bf696")
NEXT = UUID("bcfd1ced-2d6d-431a-9284-a49214cd9740")


@pytest.fixture
def anyio_backend():
    return "asyncio"


def service_config(*, replacement=False):
    config = npu_vllm_config(
        role="ffn" if replacement else "attention",
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        data_parallel_size=2,
        data_parallel_size_local=2,
        _api_process_count=1,
        num_attention_ranks=3,
        num_ffn_ranks=3,
    )
    config.model_config.hf_text_config.model_type = "deepseek_v4"
    afd = config.additional_config["afd"]
    afd.update(host="a0", port=12501, dp_rank_offset=0)
    if replacement:
        del afd["dp_rank_offset"]
        afd.update(port=12502, ep_rank_offset=1, change_id=str(CHANGE))
    return config


@pytest.fixture(name="replacement_service")
def make_replacement_service(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    def make(*deadlines):
        config = service_config(replacement=True)
        budget = ReplacementBudget(parse_afd_config(config), 2)
        for rank, deadline in enumerate(
            deadlines or [time.monotonic() + 30] * 2, start=1
        ):
            budget.publish(rank, deadline)
        return config

    return make


def target(*, change_id=CHANGE, **fields):
    return TargetTopology.model_validate(
        {
            "change_id": change_id,
            "target": {
                "host": "a0",
                "port": 12502,
                "num_attention_ranks": 3,
                "num_ffn_ranks": 3,
                "dp_rank_offset": 0,
            }
            | fields,
        }
    )


@pytest.fixture(autouse=True)
def ft_wire(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.fault_tolerance.engine_core_sentinel",
        SimpleNamespace(FT_UTILITY_METHOD="handle_fault_tolerance"),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.fault_tolerance.utils",
        SimpleNamespace(FaultToleranceRequest=SimpleNamespace),
    )


class UtilityClient:
    engine_ranks_managed = [0, 1]

    def __init__(self, fail_at=None, *, failure=None, online=False):
        self.online = online
        self.epoch = 123
        self.fail_at = fail_at
        self.failure = [0, 0] if failure is None else failure
        self.messages = []

    async def call_utility_all_async(self, method, *args):
        if method == "handle_fault_tolerance":
            (request,) = args
            args = (request.instruction, request.request_id, request.params)
        self.messages.append((method, *args))
        if self.fail_at == method:
            if isinstance(self.failure, BaseException):
                raise self.failure
            return self.failure
        if method in ("afd_recovery_rank", "afd_rebuild"):
            return [(rank, self.online) for rank in self.engine_ranks_managed]
        if method == "afd_prepare_candidate":
            return [(rank, self.epoch) for rank in self.engine_ranks_managed]
        return [0, 1]


class FrontendOutputs:
    """Model the pinned OutputProcessor's local delivery and abort contract."""

    def __init__(self):
        self.request_states = {}
        self.parent_requests = {}

    def register(self, request_id):
        stream: list[str] = []
        self.request_states[request_id] = stream
        return stream

    def publish(self, request_id, token):
        if request_id in self.request_states:
            self.request_states[request_id].append(token)

    def abort_requests(self, request_ids, internal):
        aborted = []
        for request_id in request_ids:
            if request_id in self.parent_requests:
                children = self.parent_requests.pop(request_id)
                aborted.extend(self.abort_requests(children, internal))
            elif internal and request_id in self.request_states:
                self.request_states.pop(request_id).append("abort")
                aborted.append(request_id)
        return aborted


class PausedClient(UtilityClient):
    """Hold a local engine reply until the frontend test releases it."""

    def __init__(
        self, fail_at=None, *, failure=None, pause_at="handle_fault_tolerance"
    ):
        super().__init__(fail_at, failure=failure)
        self.pause_at = pause_at
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()

    async def call_utility_all_async(self, method, *args):
        try:
            result = await super().call_utility_all_async(method, *args)
            if method in (self.pause_at, "afd_verify_replacement"):
                self.started.set()
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    # Model an RPC that delivers a late reply despite cancellation.
                    self.cancelled.set()
                    await self.release.wait()
            return result
        finally:
            if (
                method in ("afd_resume", "afd_verify_replacement", self.fail_at)
                or self.cancelled.is_set()
            ):
                self.finished.set()
