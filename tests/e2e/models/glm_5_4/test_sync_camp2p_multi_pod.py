# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GLM-5.4 synchronous CAMP2P two-node E2E acceptance.

Each pod runs this test once with its own 8-NPU allocation.  The retained
multi-pod runner launches the role owned by that pod, waits for the peer
through the rendezvous store, runs the small GSM8K request check on the
Attention leader, and tears down both roles on exit.

The deployment is fixed at 8A0F,0A8F: eight Attention NPUs on the Attention
node and eight FFN NPUs on the FFN node, DP8/TP1 on each role.
"""

from __future__ import annotations

import os
import sys

import pytest

from tests.conftest import run_runner
from tests.e2e.environment import required_env
from tests.e2e.models.glm_5_4.config import (
    GLM54_SYNC_EAGER_SCENARIO,
    GLM54_SYNC_GRAPH_SCENARIO,
)

POD_LAYOUT = "8A0F,0A8F"
SCENARIOS = (
    GLM54_SYNC_EAGER_SCENARIO,
    GLM54_SYNC_GRAPH_SCENARIO,
)


def build_runner_command(scenario: str) -> list[str]:
    """Build this pod's retained-multi-pod runner argv."""
    if required_env("AFD_E2E_BACKEND") != "npu":
        raise RuntimeError("GLM-5.4 sync CAMP2P E2E requires AFD_E2E_BACKEND=npu")
    command = [
        sys.executable,
        "-m",
        "tests.e2e.multi_pod.runner",
        "--scenario",
        scenario,
        "--pod-layout",
        POD_LAYOUT,
        "--run-id",
        required_env("AFD_E2E_RUN_ID"),
        "--model",
        required_env("AFD_NPU_E2E_MODEL"),
        "--vllm-bin",
        os.environ.get("AFD_NPU_E2E_VLLM_BIN", "vllm"),
        "--device-backend",
        "npu",
        "--served-model-name-prefix",
        "glm54",
        "--api-port-base",
        os.environ.get("AFD_NPU_GLM54_E2E_API_PORT", "19380"),
        "--afd-port",
        os.environ.get("AFD_NPU_GLM54_E2E_AFD_PORT", "6456"),
        "--serving-timeout",
        os.environ.get("AFD_NPU_E2E_STARTUP_TIMEOUT", "1800"),
        "--gsm8k-output-path",
        required_env("AFD_E2E_GSM8K_OUTPUT"),
        "--store-host",
        required_env("AFD_E2E_STORE_HOST"),
    ]
    store_port = os.environ.get("AFD_E2E_STORE_PORT")
    if store_port:
        command.extend(["--store-port", store_port])
    for value in os.environ.get("AFD_E2E_POD_ENV", "").split(";"):
        if value.strip():
            command.extend(["--pod-env", value.strip()])
    return command


@pytest.mark.npu
@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_glm_5_4_sync_camp2p_multi_pod(scenario: str) -> None:
    run_runner(build_runner_command(scenario), env=os.environ.copy())
