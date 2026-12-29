# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NPU watch case for the DeepSeek-V4.1 synchronous CAMP2P deployment."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.conftest import run_case_entry
from tests.e2e.environment import devices_from_env, model_case_command, required_env
from tests.e2e.models.deepseek_v41_flash.config import DSV41_WATCH_SCENARIO

# Leave room for the FFN MoE communicator after loading the expert weights.
WATCH_HCCL_BUFFER_MIB = 512


def build_runner_command(scenario: str, output_path: Path) -> list[str]:
    if required_env("AFD_E2E_BACKEND") != "npu":
        raise RuntimeError("DeepSeek-V4.1 watch requires AFD_E2E_BACKEND=npu")
    devices_from_env("AFD_E2E_DEVICES", 8)
    command = model_case_command(
        "tests.e2e.models.deepseek_v41_flash.cases",
        scenario,
        output_path,
        backend="npu",
    )
    command.extend(
        [
            "--afd-host",
            os.environ.get("HCCL_IF_IP", "127.0.0.1"),
            "--api-port-base",
            os.environ.get("AFD_NPU_DSV41_WATCH_API_PORT", "19380"),
            "--afd-port",
            os.environ.get("AFD_NPU_DSV41_WATCH_AFD_PORT", "6456"),
            "--startup-timeout",
            os.environ.get("AFD_NPU_E2E_STARTUP_TIMEOUT", "1800"),
        ]
    )
    return command


def build_environment() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "VLLM_USE_V1": "1",
            "HCCL_BUFFSIZE": str(WATCH_HCCL_BUFFER_MIB),
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "HCCL_CONNECT_TIMEOUT": "1200",
            "HCCL_EXEC_TIMEOUT": "2040",
            "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
            "OMP_PROC_BIND": "false",
            "OMP_NUM_THREADS": "10",
        }
    )
    return env


@pytest.mark.npu
@pytest.mark.e2e
@pytest.mark.slow
def test_deepseek_v41_flash_sync_camp2p_watch(tmp_path: Path) -> None:
    output_path = tmp_path / "watch"
    run_case_entry(
        build_runner_command(DSV41_WATCH_SCENARIO, output_path),
        output_path,
        env=build_environment(),
    )
