# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CUDA DeepSeek-V4.1-Flash: native control and DeepEP M2N on the FFN service."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.conftest import download_dataset, run_case_entry
from tests.e2e.environment import devices_from_env, model_case_command, required_env
from tests.e2e.models.deepseek_v41_flash.gpu_config import (
    DSV41_GPU_AFD_SCENARIOS,
    DSV41_GPU_DEVICE_COUNT,
    DSV41_GPU_NATIVE_SCENARIO,
)


@pytest.fixture(scope="module", autouse=True)
def prepare_e2e_assets() -> None:
    if required_env("AFD_E2E_BACKEND") != "gpu":
        raise RuntimeError("CUDA DeepSeek-V4.1 E2E requires AFD_E2E_BACKEND=gpu")
    devices_from_env("AFD_E2E_DEVICES", DSV41_GPU_DEVICE_COUNT)
    # The checkpoint is about 475 GiB: provision it before reserving GPUs.
    required_env("AFD_GPU_E2E_MODEL")
    download_dataset("openai/gsm8k", "main")


def build_runner_command(scenario: str, output_dir: Path) -> list[str]:
    command = model_case_command(
        "tests.e2e.models.deepseek_v41_flash.cases", scenario, output_dir, backend="gpu"
    )
    command.extend(
        [
            "--startup-timeout",
            os.environ.get("AFD_GPU_E2E_STARTUP_TIMEOUT", "3600"),
            "--afd-port",
            os.environ.get("AFD_GPU_DSV41_E2E_AFD_PORT", "6467"),
            "--api-port-base",
            os.environ.get("AFD_GPU_DSV41_E2E_API_PORT", "19580"),
        ]
    )
    return command


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.parametrize(
    "scenario", (DSV41_GPU_NATIVE_SCENARIO, *DSV41_GPU_AFD_SCENARIOS)
)
def test_deepseek_v41_flash_gpu(scenario: str, tmp_path: Path) -> None:
    run_case_entry(build_runner_command(scenario, tmp_path), tmp_path)
