# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Opt-in 4A4F AsyncMega service cases for DeepSeek-V4.1 Flash."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.conftest import run_case_entry
from tests.e2e.environment import devices_from_env, model_case_command, required_env
from tests.e2e.models.deepseek_v41_flash.mega_cases import MEGA_CASES
from tests.e2e.models.deepseek_v41_flash.mega_prefill import check_merge


@pytest.mark.npu
@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.parametrize("scenario", tuple(MEGA_CASES))
def test_deepseek_v41_flash_mega(scenario: str, tmp_path: Path) -> None:
    if required_env("AFD_E2E_BACKEND") != "npu":
        raise RuntimeError("AsyncMega requires AFD_E2E_BACKEND=npu")
    devices_from_env("AFD_E2E_DEVICES", 8)
    output = tmp_path / scenario
    command = model_case_command(
        "tests.e2e.models.deepseek_v41_flash.mega_cases",
        scenario,
        output,
        backend="npu",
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
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "AFD_FORCE_SPAWN_MULTIPROCESSING": "1",
        "HCCL_BUFFSIZE": "1600",
        "HCCL_CONNECT_TIMEOUT": "1800",
        "HCCL_EXEC_TIMEOUT": "1800",
        "VLLM_RPC_TIMEOUT": "3600000",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "AFD_FORCE_BALANCED_TOPK_IDS": "0",
    }
    run_case_entry(command, output, env=env)
    if scenario == "mega-4a4f-dbo-variable-merge":
        check_merge(output / "variable-merge" / "steps")
