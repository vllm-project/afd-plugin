# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Fixed 2PA + 2DA + 4F placement for the CAM V2 Flash eager path."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from afd_plugin.config import AFD_ASYNC_CONNECTOR, AFDConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

CamV2PDRole = Literal["pa", "da", "shared_ffn"]
CAM_V2_PD_ROLE_KEY: Final = "cam_v2_pd_role"
PA_SOURCE_MASK: Final = 0b0011
DA_SOURCE_MASK: Final = 0b1100
_PA_RANKS: Final = 2
_DA_RANKS: Final = 2
_FFN_RANKS: Final = 4


@dataclass(frozen=True, slots=True)
class CamV2PDPlacement:
    role: CamV2PDRole
    rank_offset: int
    local_ranks: int


def parse_cam_v2_pd_role(role: str | None) -> CamV2PDRole | None:
    if role is None:
        return None
    if role == "pa":
        return "pa"
    if role == "da":
        return "da"
    if role == "shared_ffn":
        return "shared_ffn"
    raise ValueError(
        f"cam_v2_pd_role must be 'pa', 'da', or 'shared_ffn', got {role!r}"
    )


def cam_v2_pd_placement(
    vllm_config: VllmConfig, afd_config: AFDConfig
) -> CamV2PDPlacement | None:
    """Describe role-local DP/TP placement and one common AFD world."""
    role = parse_cam_v2_pd_role(
        afd_config.connector_extra_config.get(CAM_V2_PD_ROLE_KEY)
    )
    if role is None:
        return None
    if (
        afd_config.connector != AFD_ASYNC_CONNECTOR
        or os.environ.get("AFD_CAM_V2_A5_FLASH") != "1"
        or not afd_config.async_dp
    ):
        raise ValueError("cam_v2_pd_role requires CAM V2 eager CAMAsyncAFDConnector")
    if (afd_config.num_attention_ranks, afd_config.num_ffn_ranks) != (
        _PA_RANKS + _DA_RANKS,
        _FFN_RANKS,
    ):
        raise ValueError(
            "CAM V2 PD requires four global Attention ranks and four FFN ranks"
        )
    parallel = vllm_config.parallel_config
    if (
        parallel.pipeline_parallel_size,
        parallel.prefill_context_parallel_size,
        parallel.decode_context_parallel_size,
    ) != (1, 1, 1):
        raise ValueError("CAM V2 PD requires PP, PCP, and DCP size 1")
    if role == "shared_ffn":
        expected_role, dp, tp, placement = (
            "ffn",
            _FFN_RANKS,
            1,
            CamV2PDPlacement(role, 0, _FFN_RANKS),
        )
    elif role == "pa":
        expected_role, dp, tp, placement = (
            "attention",
            1,
            _PA_RANKS,
            CamV2PDPlacement(role, 0, _PA_RANKS),
        )
    else:
        expected_role, dp, tp, placement = (
            "attention",
            1,
            _DA_RANKS,
            CamV2PDPlacement(role, _PA_RANKS, _DA_RANKS),
        )
    if (
        afd_config.role,
        parallel.data_parallel_size,
        parallel.tensor_parallel_size,
    ) != (expected_role, dp, tp):
        raise ValueError(
            f"CAM V2 PD {role} requires role={expected_role}, DP={dp}, TP={tp}"
        )
    return placement
