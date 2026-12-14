# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Role placement for the CAM V2 Flash eager path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from afd_plugin.config import AFD_ASYNC_CONNECTOR, AFDConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

CamV2PDRole = Literal["pa", "da", "shared_ffn"]
CAM_V2_PD_ROLE_KEY: Final = "cam_v2_pd_role"
PA_SOURCE_MASK: Final = 0b0011
DA_SOURCE_MASK: Final = 0b1100
DA_WINDOW_TOKENS: Final = 512
DA_MAX_WINDOWS: Final = 3
PA_ROUND_LIMIT: Final = 32768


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


def configured_da_window_count_enabled(afd_config: AFDConfig) -> bool:
    return (
        afd_config.connector == AFD_ASYNC_CONNECTOR
        and afd_config.connector_extra_config.get(CAM_V2_PD_ROLE_KEY) == "da"
    )


def cam_v2_independent_pa_sources(
    attention_ranks: int, attention_topology: str, tp: int
) -> bool:
    pa, da = cam_v2_role_source_masks(attention_ranks, attention_topology)
    if tp == max(pa.bit_count(), da.bit_count()):
        return False
    if tp == 1 and (pa, da) == (PA_SOURCE_MASK, DA_SOURCE_MASK):
        return True
    raise ValueError("CAM V2 requires one DP per role or mixed 2PA+2DA DP2/TP1")


def cam_v2_role_source_masks(attention_ranks: int, mode: str) -> tuple[int, int]:
    """Global A-rank masks shared by placement, owner and Poll."""
    if attention_ranks not in (2, 4):
        raise ValueError("CAM V2 requires 2A2F or 4A4F")
    all_sources = (1 << attention_ranks) - 1
    if mode == "pa":
        return all_sources, 0
    if mode == "da":
        return 0, all_sources
    if mode == "mixed":
        pa_sources = (1 << (attention_ranks // 2)) - 1
        return pa_sources, all_sources ^ pa_sources
    raise ValueError(f"Invalid CAM V2 PD topology {mode!r}")


def cam_v2_pd_placement(
    vllm_config: VllmConfig, afd_config: AFDConfig
) -> CamV2PDPlacement | None:
    """Describe role-local DP/TP placement and one common AFD world."""
    role = parse_cam_v2_pd_role(
        afd_config.connector_extra_config.get(CAM_V2_PD_ROLE_KEY)
    )
    if role is None:
        return None
    if afd_config.connector != AFD_ASYNC_CONNECTOR or not afd_config.async_dp:
        raise ValueError("cam_v2_pd_role requires CAM V2 eager CAMAsyncAFDConnector")
    attn = afd_config.num_attention_ranks
    ffn = afd_config.num_ffn_ranks
    if attn != ffn:
        raise ValueError("CAM V2 PD requires matching global Attention and FFN counts")
    extra = afd_config.connector_extra_config
    mode = extra.get("attention_topology", "mixed")
    pa_mask, da_mask = cam_v2_role_source_masks(attn, mode)
    pa_ranks, da_ranks = pa_mask.bit_count(), da_mask.bit_count()
    independent_pa = cam_v2_independent_pa_sources(
        attn, mode, int(extra.get("attn_ranks_per_dp", 1))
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
            ffn,
            1,
            CamV2PDPlacement(role, 0, ffn),
        )
    elif role == "pa":
        expected_role, dp, tp, placement = (
            "attention",
            pa_ranks if independent_pa else 1,
            1 if independent_pa else pa_ranks,
            CamV2PDPlacement(role, 0, pa_ranks),
        )
    else:
        expected_role, dp, tp, placement = (
            "attention",
            da_ranks if independent_pa else 1,
            1 if independent_pa else da_ranks,
            CamV2PDPlacement(role, pa_ranks, da_ranks),
        )
    if placement.local_ranks == 0:
        raise ValueError(f"CAM V2 PD role {role} is disabled in this topology")
    if (
        afd_config.role,
        parallel.data_parallel_size,
        parallel.tensor_parallel_size,
    ) != (expected_role, dp, tp):
        raise ValueError(
            f"CAM V2 PD {role} requires role={expected_role}, DP={dp}, TP={tp}"
        )
    return placement
