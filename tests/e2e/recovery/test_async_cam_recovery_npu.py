# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Opt-in single-host recovery for independently numbered Async CAM services."""

import os
from pathlib import Path

import pytest

from tests.conftest import run_case_entry
from tests.e2e.environment import model_case_command, required_env
from tests.e2e.recovery.cases import IDS


@pytest.mark.e2e
@pytest.mark.npu
@pytest.mark.slow
@pytest.mark.parametrize("scenario", IDS)
def test_async_cam_recovery(scenario: str, tmp_path: Path) -> None:
    if required_env("AFD_E2E_BACKEND") != "npu":
        raise ValueError("Recovery requires AFD_E2E_BACKEND=npu")
    required_env("AFD_E2E_DEVICES")
    required_env("HCCL_SOCKET_IFNAME")
    output = tmp_path / scenario
    command = model_case_command(
        "tests.e2e.recovery.cases", scenario, output, backend="npu"
    )
    command.extend(
        [
            "--afd-host",
            required_env("HCCL_IF_IP"),
            "--startup-timeout",
            os.environ.get("AFD_NPU_E2E_STARTUP_TIMEOUT", "1800"),
        ]
    )
    run_case_entry(command, output)
