# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CUDA Qwen3 MoE E2E scenarios."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.conftest import (
    download_dataset,
    download_model,
    preserve_environment_variable,
    run_case_entry,
)
from tests.e2e.environment import model_case_command
from tests.e2e.models.qwen3_moe.cases import (
    DEEPEP_M2N_FFN_SERVICE_SCENARIOS,
    DEEPEP_M2N_FP8_SCENARIOS,
    DEEPEP_M2N_NCCL_SCENARIOS,
    DEEPEP_M2N_SCENARIOS,
    SCENARIOS,
)

GSM8K_DATASET_ID = "openai/gsm8k"
GSM8K_DATASET_CONFIG = "main"
QWEN3_MOE_REPO_ID = "Qwen/Qwen3-30B-A3B"
QWEN3_MOE_FP8_REPO_ID = "Qwen/Qwen3-30B-A3B-FP8"
# Local path of the block-FP8 checkpoint the Humming and Marlin cases serve.
FP8_MODEL_ENV = "AFD_GPU_E2E_FP8_MODEL"


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} must be set")
    return value


def prepare_e2e_assets() -> None:
    """Ensure GSM8K and Qwen3-30B-A3B are available for the runner."""
    download_dataset(GSM8K_DATASET_ID, GSM8K_DATASET_CONFIG)

    if _required_env("AFD_E2E_BACKEND") != "gpu":
        raise RuntimeError("Qwen3 MoE E2E supports only the 'gpu' backend")

    existing = os.environ.get("AFD_GPU_E2E_MODEL")
    if existing:
        print(
            f"[e2e] Using existing model path {Path(existing).expanduser()}",
            flush=True,
        )
        return

    os.environ["AFD_GPU_E2E_MODEL"] = str(download_model(QWEN3_MOE_REPO_ID))


def build_runner_command(scenario: str, gsm8k_output_path: Path) -> list[str]:
    backend = _required_env("AFD_E2E_BACKEND")
    if backend != "gpu":
        raise RuntimeError("Qwen3 MoE E2E supports only the 'gpu' backend")

    return model_case_command(
        "tests.e2e.models.qwen3_moe.cases", scenario, gsm8k_output_path, backend=backend
    )


@pytest.fixture(scope="module", autouse=True)
def _prepare_e2e_assets() -> Iterator[None]:
    """Prepare shared E2E assets once for this test module."""
    with preserve_environment_variable("AFD_GPU_E2E_MODEL"):
        prepare_e2e_assets()
        yield


@pytest.mark.e2e
@pytest.mark.parametrize("scenario", SCENARIOS, ids=SCENARIOS)
def test_qwen3_moe(scenario: str, tmp_path: Path) -> None:
    command = build_runner_command(scenario, tmp_path / scenario)
    run_case_entry(command, tmp_path / scenario)


@pytest.mark.e2e
@pytest.mark.parametrize("scenario", DEEPEP_M2N_SCENARIOS, ids=DEEPEP_M2N_SCENARIOS)
def test_qwen3_moe_deepep_m2n(scenario: str, tmp_path: Path) -> None:
    command = build_runner_command(scenario, tmp_path / scenario)
    run_case_entry(command, tmp_path / scenario)


@pytest.mark.e2e
@pytest.mark.parametrize(
    "scenario",
    DEEPEP_M2N_FFN_SERVICE_SCENARIOS,
    ids=DEEPEP_M2N_FFN_SERVICE_SCENARIOS,
)
def test_qwen3_moe_deepep_m2n_ffn_service(scenario: str, tmp_path: Path) -> None:
    command = build_runner_command(scenario, tmp_path / scenario)
    run_case_entry(command, tmp_path / scenario)


@pytest.mark.e2e
@pytest.mark.parametrize(
    "scenario", DEEPEP_M2N_NCCL_SCENARIOS, ids=DEEPEP_M2N_NCCL_SCENARIOS
)
def test_qwen3_moe_deepep_m2n_nccl(scenario: str, tmp_path: Path) -> None:
    """Purpose: DeepEP M2N with ``transport: nccl``, the FFN on the standalone
    FFN service, should pass GSM8K."""
    command = build_runner_command(scenario, tmp_path / scenario)
    run_case_entry(command, tmp_path / scenario)


def _fp8_model_path() -> str:
    existing = os.environ.get(FP8_MODEL_ENV)
    if existing:
        print(f"[e2e] Using existing FP8 model path {existing}", flush=True)
        return str(Path(existing).expanduser())
    return str(download_model(QWEN3_MOE_FP8_REPO_ID))


@pytest.mark.e2e
@pytest.mark.parametrize(
    "scenario", DEEPEP_M2N_FP8_SCENARIOS, ids=DEEPEP_M2N_FP8_SCENARIOS
)
def test_qwen3_moe_deepep_m2n_fp8_experts(
    scenario: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The FFN runs vLLM's Humming (``deepep_v2`` wire) or Marlin
    (``standard`` wire) experts on the block-FP8 checkpoint."""
    if os.environ.get("AFD_DEEPEP_M2N_TRANSPORT") == "nixl_afd":
        pytest.skip(
            "nixl_afd has not run this case yet: "
            "https://github.com/vllm-project/afd-plugin/issues/735"
        )
    monkeypatch.setenv("AFD_GPU_E2E_MODEL", _fp8_model_path())
    command = build_runner_command(scenario, tmp_path / scenario)
    run_case_entry(command, tmp_path / scenario)
