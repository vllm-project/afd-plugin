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

import re
import runpy
import shutil
import subprocess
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


@pytest.mark.parametrize("suffix", ["atten_send", "mega_ffn", "atten_recv"])
def test_mega_native_registration_uses_one_op_type(suffix: str):
    """All native registration keys must match the generated ACLNN op type."""
    root = Path(__file__).resolve().parents[3] / "csrc/npu/ascend_kernels"
    op = root / f"afd_async_{suffix}_arch35"
    definition = (op / f"op_host/{suffix}_def.cpp").read_text()
    op_match = re.search(r"OP_ADD\((\w+)\)", definition)
    assert op_match is not None, f"{op}: missing OP_ADD registration"
    op_type = op_match.group(1)
    declarations = [
        (op / f"op_host/{suffix}_infershape.cpp", "IMPL_OP_INFERSHAPE"),
        (op / f"op_host/op_tiling/arch35/{suffix}_tiling.cpp", "IMPL_OP_OPTILING"),
        (op / f"op_kernel/afd_async_{suffix}_tiling_key.h", "ASCENDC_TPL_ARGS_DECL"),
    ]
    for path, macro in declarations:
        registration = re.search(rf"{macro}\(\s*(\w+)", path.read_text())
        assert registration is not None, f"{path}: missing {macro} registration"
        registered = registration.group(1)
        assert registered == op_type, (
            f"{path.name}: {macro} registers {registered}, expected {op_type}"
        )
    api = (op / f"op_api/aclnn_afd_async_{suffix}.cpp").read_text()
    assert f"aclnnInner{op_type}GetWorkspaceSize(" in api


@pytest.fixture
def mega_sdk_probe(tmp_path: Path) -> Path:
    if shutil.which("cmake") is None:
        pytest.skip("cmake is required for the Mega SDK probe")
    common = tmp_path / "common"
    for header in (
        "op_kernel/mc2_moe_context.h",
        "op_kernel/mc2_kernel_utils.h",
        "op_kernel/mc2_exception_dump.h",
        "op_kernel/math_util.h",
        "blaze/gemm/block/block_mmad.h",
        "blaze/gemm/block/block_mmad_qbmm_mx.h",
        "blaze/gemm/utils/layout_struct.h",
        "blaze/gemm/tile/copy_weight_ub_to_l1.h",
        "blaze/gemm/tile/shift_w4_to_w8.h",
        "blaze/gemm/tile/tile_trait.h",
        "blaze/gemm/tile/copy_gm_to_ub.h",
        "tensor_api/include/tensor_api/tensor.h",
    ):
        path = common / header
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (common / "tensor_api/impl").mkdir()
    # A different OpBase tree must not supply the bare kernel header.
    (tmp_path / "include").mkdir()
    (tmp_path / "include/quantize_functions.h").touch()
    root = Path(__file__).resolve().parents[3]
    sdk = root / "csrc/npu/ascend_kernels/cmake_files/cmake/mega_sdk.cmake"
    probe = tmp_path / "probe.cmake"
    probe.write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        'set(MEGA_TRANSFORMER_COMMON_DIR "${CMAKE_CURRENT_LIST_DIR}/common")\n'
        'set(MEGA_OPBASE_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/include")\n'
        f'include("{sdk.as_posix()}")\n'
        "find_file(HEADER quantize_functions.h PATHS "
        "${MEGA_KERNEL_SDK_INCLUDES} NO_DEFAULT_PATH)\n"
        'file(WRITE "${CMAKE_CURRENT_LIST_DIR}/resolved.txt" "${HEADER}")\n',
        encoding="utf-8",
    )
    return probe


@pytest.mark.parametrize("layout", ["op_kernel", "moe/op_kernel", None])
def test_split_mega_resolves_quantization_from_selected_sdk(
    mega_sdk_probe: Path, layout: str | None
):
    root = mega_sdk_probe.parent
    if layout:
        header = root / "common" / layout / "quantize_functions.h"
        header.parent.mkdir(parents=True, exist_ok=True)
        header.touch()
    result = subprocess.run(
        ["cmake", "-P", str(mega_sdk_probe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if layout is None:
        assert result.returncode != 0
        assert "quantize_functions.h" in result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert Path((root / "resolved.txt").read_text()) == header
