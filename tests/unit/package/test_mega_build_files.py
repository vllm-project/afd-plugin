# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Validate Mega SoC selection and native operator registration keys.
# Create: 2026-11-27
# Note: Host-only validation; device accuracy and execution require A5 tests.
# History: 2026-11-30 align the operator test notice with the MIT implementation.
"""Ascend ACLNN builds only produce the general Ascend extension."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest
import setuptools


def _extension_names(
    monkeypatch: pytest.MonkeyPatch,
    *,
    soc_version: str | None = None,
) -> list[str]:
    root = Path(__file__).resolve().parents[3]
    captured: dict[str, object] = {}

    def fake_setup(**kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(setuptools, "setup", fake_setup)
    monkeypatch.setenv("AFD_BUILD_ASCEND_OPS", "1")
    monkeypatch.setenv("AFD_BUILD_GPU_ASYNC_OPS", "0")
    monkeypatch.delenv("SOC_VERSION", raising=False)
    if soc_version is not None:
        monkeypatch.setenv("SOC_VERSION", soc_version)

    runpy.run_path(str(root / "setup.py"))

    ext_modules = captured["ext_modules"]
    return [ext.name for ext in ext_modules]  # type: ignore[attr-defined]


@pytest.mark.parametrize("soc_version", [None, "910c", "950", "ascend950dt_9582"])
def test_ascend_extension_for_each_soc(
    monkeypatch: pytest.MonkeyPatch, soc_version: str | None
):
    assert _extension_names(monkeypatch, soc_version=soc_version) == [
        "afd_plugin._C_ascend"
    ]
