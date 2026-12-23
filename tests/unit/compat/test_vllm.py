# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# mypy: disable-error-code="attr-defined"

import sys
from types import ModuleType, SimpleNamespace

import pytest

from afd_plugin.compat import vllm as compat


@pytest.mark.parametrize(
    ("device_type", "version", "compatible"),
    [
        ("cuda", "0.36.0rc1.dev564+gfc6955592", True),
        ("cuda", "0.36.0rc1.dev564+gfc6955592.cu130", True),
        ("cpu", "0.36.0rc1.dev564+gfc6955592.cpu", True),
        ("cuda", "0.36.0rc1.dev564+g123456789", False),
        ("cuda", "0.36.0", False),
        ("cuda", "0.34.0", False),
        ("npu", "0.36.0rc1.dev564+gfc6955592", False),
        ("npu", "0.34.0", True),
        ("npu", "0.34.0.dev42+g62d4bc3c", True),
        ("npu", "0.34.1", False),
        ("npu", "0.32.0", False),
        ("cuda", "unknown", False),
    ],
)
def test_patch_gate_checks_the_backend_pin(
    monkeypatch, device_type, version, compatible
):
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(device_type=device_type)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    runtime = ModuleType("vllm")
    runtime.__version__ = version
    monkeypatch.setitem(sys.modules, "vllm", runtime)

    assert compat.is_target_vllm_compatible() is compatible


@pytest.mark.parametrize("installed_version", ["0.32.0", None])
def test_version_error_reports_target_pin(monkeypatch, installed_version):
    monkeypatch.setattr(compat, "get_installed_vllm_version", lambda: installed_version)

    with pytest.raises(RuntimeError) as error:
        compat.assert_vllm_version_supported()
    assert str(error.value) == (
        "AFD plugin currently supports exactly vLLM "
        f"{compat.TARGET_VLLM_VERSION} on cuda; "
        f"installed vLLM version is {installed_version or 'not installed'}"
    )


@pytest.mark.parametrize("installed_version", ["0.32.0", None])
def test_version_warning_reports_target_pin(monkeypatch, installed_version):
    monkeypatch.setattr(compat, "get_installed_vllm_version", lambda: installed_version)

    with pytest.warns(RuntimeWarning) as recorded:
        compat.assert_vllm_version_supported(strict=False)
    assert str(recorded[0].message) == (
        "AFD plugin currently supports exactly vLLM "
        f"{compat.TARGET_VLLM_VERSION} on cuda; "
        f"installed vLLM version is {installed_version or 'not installed'}"
    )


def test_missing_runtime_keeps_cpu_safe_patch_imports(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setitem(sys.modules, "vllm.platforms", None)

    assert compat.is_target_vllm_compatible()
    assert not compat.is_target_vllm_compatible(allow_missing=False)
