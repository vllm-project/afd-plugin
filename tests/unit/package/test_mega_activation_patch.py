# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Check that unsupported SDK quantization is rejected instead of left unpatched."""

import runpy
from pathlib import Path

import pytest

PATCH = (
    Path(__file__).resolve().parents[3]
    / "csrc/npu/ascend_kernels/afd_mega_moe_pull_native/op_kernel"
    / "afd_mega_moe_patch_activation.py"
)
patched_activation = runpy.run_path(str(PATCH))["patched_activation"]


@pytest.mark.parametrize(
    ("scale", "tensor", "length"),
    [
        ("127.0f / rowAbsMax", "ubGateFp32", "tileLength"),
        ("127.f / GMubDequantScale", "ubOutputTmp", "ChunkTileLen"),
    ],
)
def test_layered_rounding_is_applied(scale, tensor, length):
    source = f"""
        auto ubQuantS32 = ubGateFp32.template ReinterpretCast<int32_t>();
        auto scale = {scale};
        AscendC::Cast(ubQuantS32, {tensor}, AscendC::RoundMode::CAST_RINT, {length});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetDeqScale(static_cast<half>(1.0));
        AscendC::Cast(ubQuantF16, ubQuantS32, AscendC::RoundMode::CAST_RINT, {length});
    """
    result = patched_activation(source)
    assert "1.0f / (" in result
    cast = f"Cast(ubQuantF16, {tensor}, AscendC::RoundMode::CAST_RINT, {length})"
    assert cast in result
    assert "ubQuantS32" not in result


def test_unknown_sdk_header_is_rejected():
    with pytest.raises(ValueError, match="unsupported CANN activation"):
        patched_activation("unrecognized SDK implementation")


@pytest.fixture
def multi_path_activation():
    # Minimal CANN 9.3 MC2 layout: two row paths and one batched path share
    # two different tile quantizers. Keep the final INT8 casts in both.
    row = """
        auto quantMultiplier = rowAbsMax > 0.0f ? 127.0f / rowAbsMax : 0.0f;
    """
    batch = """
        quantMultipliers[j] = maximum > 0.0f ? 127.0f / maximum : 0.0f;
    """
    tile = """
    auto ubQuantS32 = ubGateFp32.template ReinterpretCast<int32_t>();
    auto ubQuantF16 = ubGateFp32.template ReinterpretCast<half>();
    AscendC::Cast(ubQuantS32, ubGateFp32, AscendC::RoundMode::CAST_RINT, tileLength);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetDeqScale(static_cast<half>(1.0));
    AscendC::Cast(ubQuantF16, ubQuantS32, AscendC::RoundMode::CAST_RINT, tileLength);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(ubD, ubQuantF16, AscendC::RoundMode::CAST_RINT, tileLength);
    """
    return row * 2 + batch + tile * 2


def test_batched_and_row_paths_share_layered_rounding(multi_path_activation):
    result = patched_activation(multi_path_activation)
    for name, count in (("rowAbsMax", 2), ("maximum", 1)):
        guarded = f"{name} > 0.0f ? 1.0f / ({name} / 127.0f) : 0.0f"
        assert result.count(guarded) == count
    assert "ubQuantS32" not in result and "SetDeqScale" not in result
    for dst, src in (("ubQuantF16", "ubGateFp32"), ("ubD", "ubQuantF16")):
        cast = f"Cast({dst}, {src}, AscendC::RoundMode::CAST_RINT, tileLength);"
        assert result.count(cast) == 2


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ("127.0f / maximum", "unsupported_scale"),
        ("127.0f / rowAbsMax", "127.f / GMubDequantScale"),
        ("maximum > 0.0f", "other > 0.0f"),
        ("SetDeqScale", "DifferentScale"),
        ("ubQuantF16, ubQuantS32", "ubQuantF16, other"),
        ("ubD, ubQuantF16", "ubD, other"),
        ("auto ubQuantS32", "auto unsupportedBuffer"),
    ],
)
def test_partial_or_mixed_mc2_layout_is_rejected(
    multi_path_activation, original, replacement
):
    with pytest.raises(ValueError, match="unsupported CANN activation"):
        patched_activation(multi_path_activation.replace(original, replacement, 1))
