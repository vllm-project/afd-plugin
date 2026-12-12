# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Validate Ascend build inputs and package selection.
# Create: 2026-05-25
# Note: Tests cover the optional Ascend extension and SoC selection.
# History: 2026-05-25 create

from __future__ import annotations

import importlib.util
import os
import runpy
import shutil
import subprocess
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path

import pytest
import setuptools

_ASCEND_ENV_VARS = (
    "ASCEND_HOME_PATH",
    "ASCEND_OPP_PATH",
    "ASCEND_TOOLKIT_HOME",
    "TORCH_NPU_PATH",
)


def _run_setup_py(
    monkeypatch: pytest.MonkeyPatch,
    *,
    afd_build_ascend_ops: str | None = None,
    has_torch_npu: bool = False,
    has_ascend_toolkit: bool = False,
    ascend_env_var: str | None = None,
    afd_build_gpu_async_ops: str = "0",
) -> list[str]:
    root = Path(__file__).resolve().parents[3]
    captured: dict[str, object] = {}

    def fake_setup(**kwargs: object) -> None:
        captured.update(kwargs)

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, package: str | None = None) -> ModuleSpec | None:
        if name == "torch_npu":
            return ModuleSpec(name, loader=None) if has_torch_npu else None
        return real_find_spec(name, package)

    real_path_exists = Path.exists

    def fake_path_exists(path: Path) -> bool:
        if path.as_posix() == "/usr/local/Ascend/ascend-toolkit/latest":
            return has_ascend_toolkit
        return real_path_exists(path)

    monkeypatch.setattr(setuptools, "setup", fake_setup)
    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(Path, "exists", fake_path_exists)
    monkeypatch.delenv("AFD_BUILD_ASCEND_OPS", raising=False)
    monkeypatch.setenv("AFD_BUILD_GPU_ASYNC_OPS", afd_build_gpu_async_ops)
    for name in _ASCEND_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    if afd_build_ascend_ops is not None:
        monkeypatch.setenv("AFD_BUILD_ASCEND_OPS", afd_build_ascend_ops)
    if ascend_env_var is not None:
        monkeypatch.setenv(ascend_env_var, "/opt/ascend")

    runpy.run_path(str(root / "setup.py"))

    ext_modules = captured["ext_modules"]
    return [ext.name for ext in ext_modules]  # type: ignore[attr-defined]


def test_ascend_ops_build_is_disabled_by_default_on_gpu(
    monkeypatch: pytest.MonkeyPatch,
):
    assert _run_setup_py(monkeypatch) == []


@pytest.mark.parametrize(
    ("ascend_enabled", "expected"),
    [
        ("0", ["afd_plugin._C_gpu_async"]),
        ("1", ["afd_plugin._C_ascend", "afd_plugin._C_gpu_async"]),
    ],
)
def test_gpu_async_extension_is_opt_in_and_independent_of_ascend(
    monkeypatch: pytest.MonkeyPatch, ascend_enabled: str, expected: list[str]
):
    assert (
        _run_setup_py(
            monkeypatch,
            afd_build_ascend_ops=ascend_enabled,
            afd_build_gpu_async_ops="1",
        )
        == expected
    )


@pytest.mark.parametrize(
    ("has_torch_npu", "has_ascend_toolkit", "ascend_env_var"),
    [
        (True, False, None),
        (False, True, None),
        (False, False, "ASCEND_HOME_PATH"),
    ],
)
def test_ascend_ops_build_is_enabled_by_default_on_npu(
    monkeypatch: pytest.MonkeyPatch,
    has_torch_npu: bool,
    has_ascend_toolkit: bool,
    ascend_env_var: str | None,
):
    assert _run_setup_py(
        monkeypatch,
        has_torch_npu=has_torch_npu,
        has_ascend_toolkit=has_ascend_toolkit,
        ascend_env_var=ascend_env_var,
    ) == ["afd_plugin._C_ascend"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1", ["afd_plugin._C_ascend"]),
        ("true", ["afd_plugin._C_ascend"]),
        (" yes ", ["afd_plugin._C_ascend"]),
        ("yes", ["afd_plugin._C_ascend"]),
        ("on", ["afd_plugin._C_ascend"]),
        ("0", []),
        ("false", []),
        (" no ", []),
        ("no", []),
        ("off", []),
    ],
)
def test_ascend_ops_build_env_overrides_platform_default(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
    expected: list[str],
):
    assert (
        _run_setup_py(
            monkeypatch,
            afd_build_ascend_ops=value,
            has_torch_npu=value in {"0", "false", "no", "off"},
        )
        == expected
    )


def test_ascend_ops_build_env_rejects_invalid_value(
    monkeypatch: pytest.MonkeyPatch,
):
    with pytest.raises(RuntimeError, match="AFD_BUILD_ASCEND_OPS"):
        _run_setup_py(monkeypatch, afd_build_ascend_ops="maybe")


def test_empty_ascend_ops_build_env_uses_platform_default(
    monkeypatch: pytest.MonkeyPatch,
):
    assert _run_setup_py(monkeypatch, afd_build_ascend_ops="") == []
    assert _run_setup_py(
        monkeypatch,
        afd_build_ascend_ops=" ",
        has_torch_npu=True,
    ) == ["afd_plugin._C_ascend"]


def _load_select_ops():
    """Import csrc/npu/scripts/select_ops.py, which is not an importable package."""
    root = Path(__file__).resolve().parents[3]
    path = root / "csrc/npu/scripts/select_ops.py"
    spec = importlib.util.spec_from_file_location("afd_select_ops", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_select_ops(
    *args: str, mx_source: str | None = None
) -> subprocess.CompletedProcess[str]:
    root = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env.pop("AFD_CANN_MX_SRC", None)
    if mx_source is not None:
        env["AFD_CANN_MX_SRC"] = mx_source
    return subprocess.run(
        [
            sys.executable,
            str(root / "csrc/npu/scripts/select_ops.py"),
            "--registry",
            str(root / "csrc/npu/ascend_kernels/operator_registry.json"),
            *args,
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("soc", "expected"),
    [
        (
            "ascend910_93",
            [
                "a2e",
                "e2a",
                "afd_async_dispatch_send",
                "afd_async_dispatch_recv",
                "afd_async_combine_send",
                "afd_async_combine_recv",
                "grouped_matmul_swiglu_quant_v2_layered",
                "grouped_matmul_layered",
                "afd_mega_moe_pull_native",
                "afd_mega_moe_comm",
            ],
        ),
        (
            "ascend950",
            [
                "a2e",
                "e2a",
                "afd_async_dispatch_send_arch35",
                "afd_async_dispatch_recv_arch35",
                "afd_async_combine_send_arch35",
                "afd_async_combine_recv_arch35",
                "afd_async_atten_send_arch35",
                "afd_async_mega_ffn_arch35",
                "afd_async_atten_recv_arch35",
            ],
        ),
    ],
)
@pytest.mark.parametrize("shmem", ["0", "1"])
def test_select_ops_resolves_registry_order(soc: str, expected: list[str], shmem: str):
    result = _run_select_ops("--soc", soc, "--shmem", shmem)

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == expected


def test_select_ops_adds_ascend950_layered_implementations_with_mx_source():
    args = ("--soc", "ascend950", "--shmem", "0")
    default = _run_select_ops(*args)
    enabled = _run_select_ops(*args, mx_source="/cann/ops-transformer/ascendc")

    assert default.returncode == enabled.returncode == 0
    expected = default.stdout.split()
    insert = expected.index("afd_async_atten_send_arch35")
    assert (
        enabled.stdout.split()
        == expected[:insert]
        + [
            "grouped_matmul_layered_arch35",
            "grouped_matmul_swiglu_quant_v2_layered_arch35",
        ]
        + expected[insert:]
    )


def test_select_ops_accepts_explicit_operator_subset():
    result = _run_select_ops("--soc", "ascend950", "--shmem", "0", "--ops", "e2a")

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["e2a"]


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (("--soc", "ascend310p", "--shmem", "0"), "not registered"),
        (("--soc", "ascend910_93", "--shmem", "0", "--ops", "nope"), "not in SOC"),
        (("--soc", "ascend910_93", "--shmem", "0", "--ops", "a2e;"), "empty entry"),
    ],
)
def test_select_ops_rejects_invalid_selection(args: tuple[str, ...], expected: str):
    """Registry validation replaces the previous unvalidated shell selection."""
    result = _run_select_ops(*args)

    assert result.returncode != 0
    assert expected in result.stderr


def test_select_ops_drops_shmem_operators_when_shmem_missing():
    select_ops = _load_select_ops()
    registry = {
        "soc_versions": {"ascend910_93": ["a2e", "e2a"]},
        "operator_meta": {"a2e": {"requires_shmem": True}, "e2a": {}},
    }

    assert select_ops.resolve(registry, ["a2e", "e2a"], False, None) == ["e2a"]
    assert select_ops.resolve(registry, ["a2e", "e2a"], True, None) == ["a2e", "e2a"]


@pytest.mark.parametrize(
    ("enabled", "variant", "expected"),
    [
        (False, "ordinary", True),
        (False, "layered", False),
        (True, "ordinary", False),
        (True, "partial", False),
        (True, "layered", True),
    ],
)
def test_layered_mx_binding_matches_packaged_opp(
    tmp_path: Path, enabled: bool, variant: str, expected: bool
):
    cc, nm = shutil.which("cc"), shutil.which("nm")
    if not (cc and nm and sys.platform.startswith("linux")):
        pytest.skip("Checking the CANN op API ELF exports requires Linux cc and nm")
    names = ["aclnnAfdAsyncDispatchSend"]
    if variant != "ordinary":
        names.extend(
            ["aclnnAfdMxGmm", "aclnnAfdMxGmmGetWorkspaceSize", "aclnnAfdMxGmmSwiglu"]
        )
    if variant == "layered":
        names.append("aclnnAfdMxGmmSwigluGetWorkspaceSize")
    library = tmp_path / "libafd_async_opapi.so"
    subprocess.run(
        [cc, "-shared", "-fPIC", "-x", "c", "-", "-o", str(library)],
        input="".join(f"void {name}(void) {{}}\n" for name in names),
        text=True,
        check=True,
    )
    script = (
        Path(__file__).resolve().parents[3]
        / "csrc/npu/scripts/verify_layered_mx_opp.py"
    )
    cmd = [sys.executable, str(script), str(tmp_path), "--nm", nm]
    if enabled:
        cmd.append("--enabled")
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert (result.returncode == 0) == expected, result.stderr
    if not expected:
        assert "MX binding/OPP mismatch" in result.stderr


def test_layered_mx_rejects_unknown_source_before_staging(tmp_path: Path):
    kernels = Path(__file__).resolve().parents[3] / "csrc/npu/ascend_kernels"
    script = (
        kernels / "grouped_matmul_layered_arch35/op_kernel/afd_adapt_cann_layered_mx.py"
    )
    source = tmp_path / "sdk"
    op = source / "grouped_matmul/op_kernel"
    op.mkdir(parents=True)
    (op / "grouped_matmul_apt.cpp").write_text("// unqualified entry\n")
    output = tmp_path / "generated"
    result = subprocess.run(
        [sys.executable, str(script), str(source), str(output)],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Incompatible CANN MX source" in result.stderr
    assert not output.exists()
