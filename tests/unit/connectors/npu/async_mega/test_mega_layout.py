# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU-only validation tests for the Ascend 950 MTE split geometry layout."""

from __future__ import annotations

import pytest

from afd_plugin.connectors.npu.async_mega.mega_layout import SplitLayout


@pytest.mark.parametrize(
    "kwargs",
    [
        {"attention_ranks": 0},
        {"capacity": 0},
        {"hidden": 1000},
        {"attn_ranks_per_dp": 3},
        {"combine_quant_mode": 2},
    ],
    ids=["zero-attn", "zero-capacity", "misaligned-hidden", "bad-dp", "bad-quant"],
)
def test_split_layout_rejects_invalid_geometry_with_live_doc_anchor(
    kwargs: dict[str, int],
) -> None:
    params: dict[str, int] = {
        "attention_ranks": 4,
        "moe_ranks": 4,
        "experts": 64,
        "capacity": 128,
        "hidden": 1024,
        "top_k": 4,
        "combine_quant_mode": 0,
        "attn_ranks_per_dp": 1,
    }
    params.update(kwargs)

    with pytest.raises(
        ValueError,
        match=r"docs/npu/CAM_ASYNC_MEGA_CONNECTOR_USER_GUIDE\.md#mte-split-geometry",
    ):
        SplitLayout(**params)
