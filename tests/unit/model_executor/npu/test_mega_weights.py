# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Byte reordering, independent of device format casting."""

import pytest

torch = pytest.importorskip("torch")

from afd_plugin.connectors.npu.async_mega.mega_weights import (  # noqa: E402
    _nz_bytes,
    convert_expert_weights_w8a8,
)


def test_nz_packing_preserves_checkpoint_bytes():
    data = torch.randint(0, 256, (2, 32, 48), dtype=torch.uint8)
    packed = _nz_bytes(data)
    assert packed.is_contiguous()
    for e in range(2):
        for k in range(3):
            for n in range(2):
                tile = data[e, n * 16 : (n + 1) * 16, k * 16 : (k + 1) * 16]
                assert torch.equal(packed[e, k, n], tile)


def test_w8a8_conversion_keeps_fp8_weights_and_group32_scales():
    hidden, intermediate, experts = 128, 64, 2
    weight1 = torch.zeros(experts, 2 * intermediate, hidden, dtype=torch.float8_e4m3fn)
    weight2 = torch.zeros(experts, hidden, intermediate, dtype=torch.float8_e4m3fn)
    scale1 = torch.zeros(experts, 2 * intermediate, hidden // 64, 2, dtype=torch.uint8)
    scale2 = torch.zeros(experts, hidden, intermediate // 64, 2, dtype=torch.uint8)

    weights = convert_expert_weights_w8a8(
        weight1,
        weight2,
        scale1,
        scale2,
        hidden=hidden,
        intermediate=intermediate,
    )

    assert weights == ([weight1], [weight2], [scale1], [scale2])
    assert weights[0][0].dtype == torch.float8_e4m3fn


def test_w8a8_conversion_rejects_wrong_weight_dtype():
    hidden, intermediate, experts = 128, 64, 1
    weight1 = torch.zeros(experts, 2 * intermediate, hidden, dtype=torch.bfloat16)
    weight2 = torch.zeros(experts, hidden, intermediate, dtype=torch.float8_e4m3fn)
    scale1 = torch.zeros(experts, 2 * intermediate, hidden // 64, 2, dtype=torch.uint8)
    scale2 = torch.zeros(experts, hidden, intermediate // 64, 2, dtype=torch.uint8)

    with pytest.raises(ValueError, match="FP8 E4M3"):
        convert_expert_weights_w8a8(
            weight1,
            weight2,
            scale1,
            scale2,
            hidden=hidden,
            intermediate=intermediate,
        )
