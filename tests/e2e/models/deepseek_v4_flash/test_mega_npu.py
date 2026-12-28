# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Opt-in A5 async Mega qualification, independent of Async CAM test selection."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.conftest import run_case_entry
from tests.e2e.environment import devices_from_env, model_case_command, required_env
from tests.e2e.models.deepseek_v4_flash.mega_cases import MEGA_CASES


@pytest.mark.npu
@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.parametrize("scenario", tuple(MEGA_CASES))
def test_deepseek_v4_flash_mega(scenario: str, tmp_path: Path) -> None:
    if required_env("AFD_E2E_BACKEND") != "npu":
        raise RuntimeError("Mega qualification requires AFD_E2E_BACKEND=npu")
    required_env("AFD_MEGA_RESERVED_RUN")
    shape = MEGA_CASES[scenario]
    devices_from_env("AFD_E2E_DEVICES", shape.attention + shape.ffn)
    output = tmp_path / scenario
    command = model_case_command(
        "tests.e2e.models.deepseek_v4_flash.mega_cases", scenario, output, backend="npu"
    )
    command.extend(
        [
            "--afd-host",
            os.environ.get("HCCL_IF_IP", "127.0.0.1"),
            "--startup-timeout",
            os.environ.get("AFD_NPU_E2E_STARTUP_TIMEOUT", "1800"),
        ]
    )
    env = os.environ | {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "SOC_VERSION": "ascend950",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "AFD_FORCE_SPAWN_MULTIPROCESSING": "1",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": str(shape.hccl_buffer_size_mb),
        "LCCL_BUFFER_SIZE": "1024",
        "HCCL_CONNECT_TIMEOUT": "1800",
        "HCCL_EXEC_TIMEOUT": "1800",
        "VLLM_RPC_TIMEOUT": "3600000",
        "AFD_FORCE_BALANCED_TOPK_IDS": "0",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    }
    run_case_entry(command, output, env=env)
