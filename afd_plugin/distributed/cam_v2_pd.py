# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Role placement for the CAM V2 Flash eager path."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from afd_plugin.config import AFD_ASYNC_CONNECTOR, AFDConfig
from afd_plugin.config_utils import (
    cam_dynamic_quant,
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
_V41_TEXT_MODEL_TYPES: Final = ("deepseek_v41", "deepseek_v41_text")
_V41_PA_EARLY_EOS_DP_SIZE: Final = 4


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


@dataclass(frozen=True, slots=True)
class CamV2MeshLinks:
    local_id: int
    instance: str
    plane: str
    peer_eids: dict[int, str]


def cam_v2_mesh_links(rank: dict, topo_file_path: str) -> CamV2MeshLinks:
    """Resolve the local UB_MEM port per peer from the driver's Layer 0 graph."""
    local = int(rank["local_id"])
    layers = [
        layer
        for layer in rank["level_list"]
        if int(layer["net_layer"]) == 0 and layer["net_type"] == "TOPO_FILE_DESC"
    ]
    if len(layers) != 1:
        raise ValueError("CAM V2 requires a Layer 1 fabric or a local UB_MEM mesh")
    layer = layers[0]
    ports: dict[str, str] = {}
    planes: set[str] = set()
    for address in layer["rank_addr_list"]:
        if address["addr_type"] != "EID":
            continue
        eid = address["addr"]
        if len(eid) != 32 or len(bytes.fromhex(eid)) != 16:
            raise ValueError("Invalid CAM V2 mesh EID")
        planes.add(address["plane_id"])
        for port in address["ports"]:
            if port in ports:
                raise ValueError(f"Duplicate CAM V2 mesh port {port}")
            ports[port] = eid
    if len(planes) != 1 or not layer["net_instance_id"]:
        raise ValueError("CAM V2 mesh requires a single instance and plane")
    peers: dict[int, str] = {}
    topology = json.loads(Path(topo_file_path).read_text())
    for edge in topology["edge_list"]:
        if (
            int(edge["net_layer"]) != 0
            or edge["link_type"] != "PEER2PEER"
            or "UB_MEM" not in edge["protocols"]
        ):
            continue
        a, b = int(edge["local_a"]), int(edge["local_b"])
        if local not in (a, b):
            continue
        peer, names = (
            (b, edge["local_a_ports"]) if local == a else (a, edge["local_b_ports"])
        )
        if len(names) != 1 or names[0] not in ports or peer in peers or peer == local:
            raise ValueError(f"Missing or ambiguous mesh port for {local} to {peer}")
        peers[peer] = ports[names[0]]
    if not peers or len(set(peers.values())) != len(peers):
        raise ValueError("CAM V2 requires a distinct UB_MEM endpoint for each peer")
    return CamV2MeshLinks(local, layer["net_instance_id"], planes.pop(), peers)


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


def uses_shared_pa_engram(config: VllmConfig) -> bool:
    """Shared host tables avoid an Engram gather across asynchronous DPs."""
    engram = config.engram_config
    return (
        engram is not None
        and engram.cpu_offload
        and engram.dp_shared_memory
        and not engram.embedding_across_dp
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
    pcp = parallel.prefill_context_parallel_size
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        raise ValueError("CAM V2 PD requires PP and DCP size 1")
    if pcp != 1 and not (
        role == "pa"
        and mode == "pa"
        and width == pcp
        and parallel.tensor_parallel_size == 1
        and vllm_config.model_config.hf_text_config.model_type in _V41_TEXT_MODEL_TYPES
        and vllm_config.model_config.enforce_eager
        and vllm_config.speculative_config is None
        and cam_dynamic_quant(extra) == 0
    ):
        raise ValueError(
            "CAM V2 PCP requires eager V4.1 PA-only, TP1, dynamicQuant=0, "
            "attn_ranks_per_dp=PCP and no speculative decoding"
        )
    # Both peers must support the PA session's drain protocol before joining.
    if (
        mode == "pa"
        and role in ("pa", "shared_ffn")
        and afd_config.ffn_compute_backend != "native"
        and vllm_config.model_config.hf_text_config.model_type in _V41_TEXT_MODEL_TYPES
    ):
        raise ValueError("CAM V2 V4.1 PA requires native FFN on both services")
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
            width // pcp,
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
    v41_multi_dp_only = (
        role == "pa"
        and dp > 1
        and pcp == width == 1
        and (
            mode == "pa"
            or (afd_config.ffn_compute_backend == "native" and parallel.enable_dbo)
        )
        and vllm_config.model_config.hf_text_config.model_type in _V41_TEXT_MODEL_TYPES
    )
    # Lift this restriction once staggered requests no longer stop early.
    if v41_multi_dp_only and dp == _V41_PA_EARLY_EOS_DP_SIZE:
        raise ValueError(
            "CAM V2 V4.1 PA DP4/PCP1 can produce premature EOS even with DBO "
            "disabled. Use DP2/PCP2 with attn_ranks_per_dp=2."
        )
    # Even with PCP1 and DBO off, co-located DPs can form an Engram group.
    # Private tables gather hashes using metadata absent from async forwards.
    needs_shared_engram = pcp > 1 or (
        v41_multi_dp_only
        and vllm_config.speculative_config is None
        and cam_dynamic_quant(extra) == 0
    )
    if needs_shared_engram and not uses_shared_pa_engram(vllm_config):
        raise ValueError(
            "CAM V2 V4.1 PA replay requires shared Engram with cpu_offload=true, "
            "dp_shared_memory=true and embedding_across_dp=false"
        )
    return placement
