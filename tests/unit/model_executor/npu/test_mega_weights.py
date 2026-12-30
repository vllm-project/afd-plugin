# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Verify paired exponents independently of the device storage transform."""

import pytest

torch = pytest.importorskip("torch")

from afd_plugin.connectors.npu.async_mega.mega_weights import _scale_pairs  # noqa: E402


def test_scale_pairs_preserve_output_order_and_both_exponents():
    data = torch.arange(192, dtype=torch.uint8).reshape(3, 4, 8, 2).transpose(1, 2)
    packed = _scale_pairs(data)
    assert packed.shape == data.shape[:-1]
    assert packed.dtype == torch.int16 and packed.is_contiguous()
    assert torch.equal(packed.view(torch.uint8).reshape(data.shape), data)
