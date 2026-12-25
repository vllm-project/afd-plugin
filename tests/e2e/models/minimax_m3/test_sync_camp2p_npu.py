# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""MiniMax native/AFD NPU lifecycle and accuracy cases; manual selection."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.conftest import run_case_entry
from tests.e2e.environment import devices_from_env, model_case_command, required_env
from tests.e2e.models.minimax_m3.cases import SCENARIOS


@pytest.mark.npu
@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.parametrize("scenario", tuple(SCENARIOS))
def test_minimax_m3_sync_camp2p(scenario: str, tmp_path: Path) -> None:
    if required_env("AFD_E2E_BACKEND") != "npu":
        raise RuntimeError("MiniMax-M3 E2E requires AFD_E2E_BACKEND=npu")
    ranks, _execution, baseline = SCENARIOS[scenario]
    devices_from_env("AFD_E2E_DEVICES", ranks if baseline else 2 * ranks)
    output_path = tmp_path / scenario
    command = model_case_command(
        "tests.e2e.models.minimax_m3.cases", scenario, output_path, backend="npu"
    )
    command.extend(
        [
            "--afd-host",
            os.environ.get("HCCL_IF_IP", "127.0.0.1"),
            "--startup-timeout",
            os.environ.get("AFD_NPU_E2E_STARTUP_TIMEOUT", "1800"),
        ]
    )
    env = os.environ.copy()
    env.setdefault("HCCL_BUFFSIZE", "2048")
    env.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    run_case_entry(command, output_path, env=env)
