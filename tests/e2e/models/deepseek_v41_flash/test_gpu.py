# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CUDA DeepSeek-V4.1-Flash: native control and DeepEP M2N on the FFN service."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.conftest import download_dataset, run_case_entry
from tests.e2e.environment import devices_from_env, model_case_command, required_env
from tests.e2e.models.deepseek_v4_flash.completions import NATIVE_REFERENCE_ENV
from tests.e2e.models.deepseek_v41_flash.gpu_config import (
    DSV41_GPU_AFD_SCENARIOS,
    DSV41_GPU_DEVICE_COUNT,
    DSV41_GPU_DSPARK_SCENARIO,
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


@pytest.fixture(scope="module")
def native_reference(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One run of the native control, shared by the AFD eager and graph cases."""
    output_dir = tmp_path_factory.mktemp("native-reference")
    run_case_entry(
        build_runner_command(DSV41_GPU_NATIVE_SCENARIO, output_dir), output_dir
    )
    return output_dir


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.parametrize("scenario", DSV41_GPU_AFD_SCENARIOS)
def test_deepseek_v41_flash_gpu(
    scenario: str, tmp_path: Path, native_reference: Path
) -> None:
    """AFD 2A4F on the FFN service; token logprobs must match native vLLM's."""
    run_case_entry(
        build_runner_command(scenario, tmp_path),
        tmp_path,
        env={**os.environ, NATIVE_REFERENCE_ENV: str(native_reference)},
    )


@pytest.mark.e2e
@pytest.mark.slow
def test_deepseek_v41_flash_gpu_dspark(tmp_path: Path) -> None:
    """AFD 2A4F graphs with DSpark on Attention: every engine keeps drafts."""
    run_case_entry(build_runner_command(DSV41_GPU_DSPARK_SCENARIO, tmp_path), tmp_path)
