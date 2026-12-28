# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CUDA DeepSeek-V4-Flash correctness, DBO and DeepEP M2N qualification cases."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.conftest import download_dataset, run_case_entry
from tests.e2e.environment import devices_from_env, model_case_command, required_env
from tests.e2e.models.deepseek_v4_flash.cases import (
    GPU_BASIC_IDS as DSV4_GPU_BASIC_SCENARIOS,
)
from tests.e2e.models.deepseek_v4_flash.cases import (
    GPU_DBO_IDS as DSV4_GPU_DBO_SCENARIOS,
)
from tests.e2e.models.deepseek_v4_flash.cases import (
    GPU_DEEPEP_M2N_IDS as DSV4_GPU_DEEPEP_M2N_SCENARIOS,
)
from tests.e2e.models.deepseek_v4_flash.cases import (
    GPU_NATIVE_REFERENCE_ID as DSV4_GPU_NATIVE_REFERENCE_SCENARIO,
)
from tests.e2e.models.deepseek_v4_flash.completions import NATIVE_REFERENCE_ENV
from tests.e2e.models.deepseek_v4_flash.gpu_config import (
    DSV4_GPU_DEVICE_COUNT,
)

# vLLM 0.36 slices each DBO stage's positions at any token, but its V4 CuTe
# compressor needs them aligned. AFD aligns them itself
# (compat/patches/gpu_deepseek_v4_dbo.py), so only the native controls fail.
NATIVE_DBO_XFAIL = pytest.mark.xfail(
    reason="vLLM 0.36 native DBO passes misaligned positions to the V4 compressor",
    strict=True,
)
DBO_PARAMS = tuple(
    pytest.param(name, marks=NATIVE_DBO_XFAIL) if name.startswith("baseline-") else name
    for name in DSV4_GPU_DBO_SCENARIOS
)

GSM8K_DATASET_ID = "openai/gsm8k"
GSM8K_DATASET_CONFIG = "main"


@pytest.fixture(scope="module", autouse=True)
def prepare_e2e_assets() -> None:
    if required_env("AFD_E2E_BACKEND") != "gpu":
        raise RuntimeError("CUDA DSV4 E2E requires AFD_E2E_BACKEND=gpu")
    devices_from_env("AFD_E2E_DEVICES", DSV4_GPU_DEVICE_COUNT)
    # The Flash checkpoint is large: provision it explicitly instead of
    # starting an implicit model download after obtaining a GPU reservation.
    required_env("AFD_GPU_E2E_MODEL")
    download_dataset(GSM8K_DATASET_ID, GSM8K_DATASET_CONFIG)


def build_runner_command(scenario: str, output_dir: Path) -> list[str]:
    command = model_case_command(
        "tests.e2e.models.deepseek_v4_flash.cases", scenario, output_dir, backend="gpu"
    )
    command.extend(
        [
            "--startup-timeout",
            os.environ.get("AFD_GPU_E2E_STARTUP_TIMEOUT", "1800"),
            "--afd-port",
            os.environ.get("AFD_GPU_DSV4_E2E_AFD_PORT", "6457"),
            "--api-port-base",
            os.environ.get("AFD_GPU_DSV4_E2E_API_PORT", "19480"),
        ]
    )
    return command


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.parametrize("scenario", DSV4_GPU_BASIC_SCENARIOS)
def test_deepseek_v4_flash_gpu(scenario: str, tmp_path: Path) -> None:
    run_case_entry(build_runner_command(scenario, tmp_path), tmp_path)


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.parametrize("scenario", DBO_PARAMS)
def test_deepseek_v4_flash_gpu_dbo(scenario: str, tmp_path: Path) -> None:
    """Qualify DBO separately with the shared nonempty-stage execution oracle."""
    run_case_entry(build_runner_command(scenario, tmp_path), tmp_path)


@pytest.fixture(scope="module")
def native_reference(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One run of the native control, shared by the DeepEP M2N cases."""
    output_dir = tmp_path_factory.mktemp("native-reference")
    run_case_entry(
        build_runner_command(DSV4_GPU_NATIVE_REFERENCE_SCENARIO, output_dir), output_dir
    )
    return output_dir


@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.parametrize("scenario", DSV4_GPU_DEEPEP_M2N_SCENARIOS)
def test_deepseek_v4_flash_gpu_deepep_m2n_ffn_service(
    scenario: str, tmp_path: Path, native_reference: Path
) -> None:
    """DeepEP M2N on the FFN service; token logprobs must match native vLLM's."""
    run_case_entry(
        build_runner_command(scenario, tmp_path),
        tmp_path,
        env={**os.environ, NATIVE_REFERENCE_ENV: str(native_reference)},
    )
