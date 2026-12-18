# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Role placement for the CAM V2 Flash eager path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from afd_plugin.config import AFD_ASYNC_CONNECTOR, AFDConfig
from afd_plugin.config_utils import (
    coerce_extra_positive_int,
    coerce_optional_extra_positive_int,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

CamV2PDRole = Literal["pa", "da", "shared_ffn"]
CAM_V2_PD_ROLE_KEY: Final = "cam_v2_pd_role"
DA_WINDOW_TOKENS: Final = 512
DA_MAX_WINDOWS: Final = 3
PA_ROUND_LIMIT: Final = 32768
CAM_V2_SOURCE_BUCKETS: Final = (4, 8, 16)
CAM_V2_MAX_ROLE_SOURCES: Final = CAM_V2_SOURCE_BUCKETS[-1]
CAM_V2_LAYOUT_SHIFT: Final = 8
CAM_V2_MAX_FFN_RANKS: Final = 16


def cam_v2_source_slots(attention_ranks: int, ffn_ranks: int) -> int:
    """Width of the device source table. No padded slot is a process."""
    if not 1 <= ffn_ranks <= CAM_V2_MAX_FFN_RANKS:
        raise ValueError("Unsupported CAM V2 FFN width")
    if not 1 <= attention_ranks <= CAM_V2_MAX_ROLE_SOURCES:
        raise ValueError("CAM V2 supports 1..16 Attention ranks per active role")
    if ffn_ranks == 2 and attention_ranks <= 2:
        return 2
    return next(n for n in CAM_V2_SOURCE_BUCKETS if n >= attention_ranks)


def cam_v2_layout_id(slots: int, ffn_ranks: int) -> int:
    """Same key as AfdNativeCapacity::LayoutId, never a process count."""
    if slots <= CAM_V2_SOURCE_BUCKETS[0]:
        return slots + ffn_ranks
    return (slots << CAM_V2_LAYOUT_SHIFT) | ffn_ranks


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


def cam_v2_role_source_masks(
    attention_ranks: int,
    mode: str,
    tp: int = 1,
    num_pa_dps: int | None = None,
) -> tuple[int, int]:
    """Global masks for startup. Only whole contiguous DPs can change role."""
    if tp < 1 or attention_ranks < 1 or attention_ranks % tp:
        raise ValueError("CAM V2 requires complete Attention DPs within each role")
    if mode == "mixed":
        total_dps = attention_ranks // tp
        count = total_dps // 2 if num_pa_dps is None else num_pa_dps
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or not 0 < count < total_dps
        ):
            raise ValueError(
                "mixed CAM V2 requires complete Attention DPs in both roles, "
                "check num_pa_dps"
            )
        pa_ranks = count * tp
    elif mode in ("pa", "da"):
        if num_pa_dps is not None:
            raise ValueError("num_pa_dps requires mixed attention_topology")
        pa_ranks = attention_ranks if mode == "pa" else 0
    else:
        raise ValueError(f"Invalid CAM V2 PD topology {mode!r}")
    if max(pa_ranks, attention_ranks - pa_ranks) > CAM_V2_MAX_ROLE_SOURCES:
        raise ValueError("CAM V2 supports 1..16 Attention ranks per active role")
    pa = (1 << pa_ranks) - 1
    return pa, ((1 << attention_ranks) - 1) ^ pa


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
    extra = afd_config.connector_extra_config
    mode = extra.get("attention_topology", "mixed")
    width = coerce_extra_positive_int(
        extra.get("attn_ranks_per_dp", 1), field_name="attn_ranks_per_dp"
    )
    pa_dps = coerce_optional_extra_positive_int(
        extra.get("num_pa_dps"), field_name="num_pa_dps"
    )
    pa_mask, da_mask = cam_v2_role_source_masks(attn, mode, width, pa_dps)
    pa_ranks, da_ranks = pa_mask.bit_count(), da_mask.bit_count()
    cam_v2_source_slots(max(pa_ranks, da_ranks), ffn)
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
            pa_ranks // width,
            width,
            CamV2PDPlacement(role, 0, pa_ranks),
        )
    else:
        expected_role, dp, tp, placement = (
            "attention",
            da_ranks // width,
            width,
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
