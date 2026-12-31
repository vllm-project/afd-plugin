# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Generate a Layered-compatible MC2 activation from the installed CANN header."""

import re
import sys
from pathlib import Path

_SINGLE_CAST_COUNT = 1
_BATCHED_CAST_COUNT = 2
_BATCHED_SCALE_COUNTS = (2, 1, 0)  # row, batch, legacy


def _patch_scales(source: str) -> tuple[str, int]:
    # MC2 stores absmax / 127. Round the multiplier from that same scale,
    # including the batched path, without changing the zero-row fallback.
    row = r"\b127\.0f\s*/\s*rowAbsMax\b"
    batch = r"\b127\.0f\s*/\s*maximum\b"
    legacy = r"\b127\.f\s*/\s*GMubDequantScale\b"
    counts = tuple(len(re.findall(expr, source)) for expr in (row, batch, legacy))
    if counts == _BATCHED_SCALE_COUNTS:
        # CANN 9.3: two row loops and a loop over batched maxima. Never
        # accept a partially adapted layout or move a divide outside its guard.
        guarded = (
            r"\b(rowAbsMax|maximum)\s*>\s*0\.0f\s*\?\s*"
            r"127\.0f\s*/\s*\1\b\s*:\s*0\.0f\b"
        )
        source, matched = re.subn(
            guarded, r"\1 > 0.0f ? 1.0f / (\1 / 127.0f) : 0.0f", source
        )
        if matched != sum(counts):
            raise ValueError("unsupported CANN activation scale guard")
        return source, _BATCHED_CAST_COUNT
    if "QuantizeAndCopyFourRows" in source:
        raise ValueError(f"unsupported CANN activation batched scales: {counts}")
    if counts == (1, 0, 0):
        return re.sub(row, "1.0f / (rowAbsMax / 127.0f)", source), _SINGLE_CAST_COUNT
    if counts == (0, 0, 1):
        scale = "(GMubDequantScale > 0.0f ? 1.0f / (GMubDequantScale / 127.f) : 0.0f)"
        return re.sub(legacy, scale, source), _SINGLE_CAST_COUNT
    raise ValueError(
        "unsupported CANN activation scale calculation: "
        f"row/batch/legacy matches={counts}"
    )


def patched_activation(source: str) -> str:
    source = source.replace(
        '"../template_linear_algebra_v2/', '"template_linear_algebra_v2/'
    )
    for header in ("get_tensor_addr.hpp", "gated_activation.hpp"):
        source = source.replace(f'"{header}"', f'"utils/{header}"')

    source, expected_casts = _patch_scales(source)
    pattern = (
        r"AscendC::Cast\(ubQuantS32, (\w+), AscendC::RoundMode::CAST_RINT, (\w+)\);"
        r"\s*AscendC::PipeBarrier<PIPE_V>\(\);"
        r"\s*AscendC::SetDeqScale\(static_cast<half>\(1(?:\.0)?\)\);"
        r"\s*AscendC::Cast\(ubQuantF16, ubQuantS32, "
        r"AscendC::RoundMode::CAST_RINT, \2\);"
    )
    if expected_casts == _BATCHED_CAST_COUNT:
        # Both QuantizeAndCopyTile and QuantizeAndCopyFourRows keep the
        # final FP16 -> INT8 conversion and the barrier that precedes it.
        pattern += (
            r"(?=\s*AscendC::PipeBarrier<PIPE_V>\(\);"
            r"\s*AscendC::Cast\(ubD, ubQuantF16, AscendC::RoundMode::CAST_RINT, \2\);)"
        )
    source, casts = re.subn(
        pattern,
        r"AscendC::Cast(ubQuantF16, \1, AscendC::RoundMode::CAST_RINT, \2);",
        source,
    )
    if casts != expected_casts:
        raise ValueError(
            "unsupported CANN activation quantization sequence: "
            f"expected {expected_casts} casts, found {casts}"
        )
    source, declarations = re.subn(
        r"^[ \t]*auto ubQuantS32 = .*?;\n", "", source, flags=re.MULTILINE
    )
    if expected_casts == _BATCHED_CAST_COUNT and (
        declarations != expected_casts or re.search(r"\bubQuantS32\b", source)
    ):
        raise ValueError("unsupported CANN activation INT32 intermediate")
    return source


if __name__ == "__main__":
    activation = patched_activation(Path(sys.argv[1]).read_text(encoding="utf-8"))
    Path(sys.argv[2]).write_bytes(activation.encode("utf-8"))
