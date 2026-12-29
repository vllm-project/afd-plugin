# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Validate Mega SoC selection and native operator registration keys.
# Create: 2026-11-27
# Note: Host-only validation; device accuracy and execution require A5 tests.
# History: 2026-11-30 align the operator test notice with the MIT implementation.
"""Validate the split MegaMoE extension selection.

Why: the Mega extension is declared only for 950 SoCs, and it shares the
``csrc/npu/pybind`` CMake project with the Ascend extension, so the declared
extension list changes with ``SOC_VERSION``.
"""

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


@pytest.mark.parametrize(
    ("soc_version", "expected"),
    [
        (None, ["afd_plugin._C_ascend"]),
        ("910c", ["afd_plugin._C_ascend"]),
        ("950", ["afd_plugin._C_ascend", "afd_plugin._C_afd_async_mega"]),
        (
            "ascend950dt_9582",
            ["afd_plugin._C_ascend", "afd_plugin._C_afd_async_mega"],
        ),
    ],
)
def test_split_mega_extension_follows_the_soc(
    monkeypatch: pytest.MonkeyPatch,
    soc_version: str | None,
    expected: list[str],
):
    assert _extension_names(monkeypatch, soc_version=soc_version) == expected
