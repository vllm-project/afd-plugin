# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepEP M2N AFD connector: expert-routed Attention <-> FFN transport.

Based on DeepEP and DeepGEMM and inspired by FastAFD adaptations. Routing
runs on the Attention side: each Attention rank sends only
the routed copies of its tokens, straight to the FFN ranks that own the chosen
experts; FFN ranks run their local experts on what they receive and send the
weighted results back, where combine sums each token's top-k contributions.

Topology:
    One AFD role world ordered ``[F0, F1, ..., A0, A1, ...]`` (as the P2P
    connector) for the handshake, the model checks and the control plane.
    DeepEP sees the ranks as a symmetric EP group in which FFN rank ``g``
    owns real experts ``[g * E/F, (g + 1) * E/F)`` and Attention ranks own
    dummy expert slots (see ``layout.py``). Any Attention:FFN ratio works;
    ``num_experts`` must be divisible by the FFN rank count.

Placement:
    Every NVLink domain (on HGX, every pod) holds the same number of ranks,
    and either the FFN ranks fill the first domains or every domain holds the
    same number of FFN ranks, with FFN DP ranks rising in pod order (2 x 4A1F
    is two pods of one FFN and four Attention ranks). The handshake derives
    the transport's physical rank order from the ranks' NVLink domains
    (``plan_transport_layout``) and picks the transport's FFN-prefix or
    per-domain mode; nothing is configured.

Data path (per MoE layer and stage, identical order on every rank):
    Attention: ``send_attn_output(h, ctx, topk_ids=, topk_weights=)``
        dispatches; ``recv_ffn_output(ref, ubatch_idx)`` combines and returns
        ``[tokens, hidden]``.
    FFN: ``recv_attn_output(ubatch_idx)`` dispatches with no tokens and
        returns the received rows; ``run_experts(payload, weights)`` runs the
        local experts (the MoE FFN); ``send_ffn_output(out, ctx)`` combines.
    Both calls are collectives over all ranks: every rank must issue them for
    every MoE layer and stage, including ranks with no tokens.

Attention tensor parallelism:
    Every Attention TP rank is its own union rank. TP peers hold the same
    tokens, so each dispatches only its slice: the model pads the DP rank's
    ``N`` tokens to a multiple of the TP size, TP rank ``r`` dispatches rows
    ``[r * ceil(N/TP), (r + 1) * ceil(N/TP))`` and the TP group all-gathers the
    combined rows. Attention reports its TP size in the handshake; the FFN,
    which runs without TP, adopts it to plan the per-rank token counts.

Control plane:
    The existing ``AFDControlPayload`` is enough. Every rank derives the same
    per-stage plan from it (dispatch bucket, host sync, graph mode), so no
    per-layer control traffic exists. Attention rank 0 sends each step's
    payload to every FFN rank over the AFD world's NCCL group.

Transport:
    Dispatch and combine run on the transport ``connector_extra_config``
    names (``transport``; see ``transport.py``), which builds one lane per
    in-flight micro-batch. Attention ranks call ``source_dispatch`` and
    ``source_collect``, FFN ranks ``worker_receive`` and ``worker_reply``.
    The default and only registered transport is afdEP-comm
    (``afdep_comm.py``). The connector module itself does not import any
    transport library.

Scope: BF16 or FP8 (block-128, fp32 scales) payload; eager, ``torch.compile``
(dispatch/combine are custom ops) and CUDA graphs; up to two lanes (DBO);
one or several nodes (ranks in different NVLink domains use NCCL GIN over
RDMA; see ``network.py``).
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed.distributed_c10d import _abort_process_group
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled

from afd_plugin.config import AFDConfig
from afd_plugin.connectors.base import (
    AFDControlPlane,
    AFDControlPlaneClosedError,
    AFDRoutedExpertsConnector,
    ConnectorExtraInfo,
)
from afd_plugin.connectors.gpu.deepep_m2n import capture_edges, deepgemm
from afd_plugin.connectors.gpu.deepep_m2n.experts import (
    EXPERT_BACKENDS,
    DeepEPM2NExperts,
    ExpertBackend,
)
from afd_plugin.connectors.gpu.deepep_m2n.layout import (
    ATTENTION_ROLE,
    FFN_ROLE,
    DeepEPM2NLayout,
    RankPlacement,
    TransportLayout,
    plan_transport_layout,
)
from afd_plugin.connectors.gpu.deepep_m2n.mxfp4_experts import (
    MARLIN_EXPERT_BACKEND,
    MARLIN_TILE_SIZE,
    MXFP4_MARLIN_WEIGHTS,
    Mxfp4MarlinExpertWeights,
    has_mxfp4_experts,
    marlin_mxfp4_expected_tensors,
)
from afd_plugin.connectors.gpu.deepep_m2n.network import (
    NetworkConfig,
    NetworkPlan,
    RankTopology,
    apply_gin_environment,
    discover_local_topology,
    plan_network,
)
from afd_plugin.connectors.gpu.deepep_m2n.transport import (
    DEFAULT_TRANSPORT,
    TRANSPORTS,
    CombineGridHandle,
    CombineStreamLane,
    LaneBuildContext,
    M2NDispatchHandle,
    M2NLane,
    M2NLanes,
    load_transport,
)
from afd_plugin.connectors.metadata import (
    FP8_DTYPE,
    AFDA2FTransferPayload,
    AFDControlPayload,
    AFDDPMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
    AFDTransferState,
    FFNLocalExperts,
    LocalExpertWeights,
    recv_control_payload,
    send_control_payload,
)
from afd_plugin.distributed import init_afd_process_group

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
    )

logger = init_logger(__name__)

PROTOCOL_VERSION = "deepep_m2n/3"
BF16_PAYLOAD = "bf16"
# FP8 e4m3 rows with one fp32 scale per row and 128 channels (SM90 recipe).
FP8_PAYLOAD = "fp8_block128_fp32"
PAYLOAD_FORMATS = (BF16_PAYLOAD, FP8_PAYLOAD)
FP8_GROUP_SIZE = 128
# Expert weight formats the FFN may load for each payload format. MXFP4
# experts run as W4A16 Marlin on BF16 rows.
BF16_WEIGHTS = "bf16"
FP8_BLOCK128_WEIGHTS = "fp8_block128"
PAYLOAD_ALLOWED_WEIGHT_FORMATS: Mapping[str, frozenset[str]] = {
    BF16_PAYLOAD: frozenset({BF16_WEIGHTS, MXFP4_MARLIN_WEIGHTS}),
    FP8_PAYLOAD: frozenset({FP8_BLOCK128_WEIGHTS}),
}
# vLLM's all2all backend on the FFN. The connector already moved the rows, so
# vLLM's own MoE all-to-all never runs; this backend allocates no buffers and
# keeps vLLM's DeepEP out of the process.
IDLE_ALL2ALL_BACKEND = "allgather_reducescatter"
# DeepEP V2 needs Hopper (SM90) or newer.
MIN_SM_MAJOR = 9
PROCESS_GROUP_NAME = "afd_deepep_m2n"
# CPU (gloo) group for the handshake and DeepEP's communicator bootstrap,
# created before any NCCL communicator so the network plan can still set NCCL_*.
BOOTSTRAP_GROUP_NAME = "afd_deepep_m2n_bootstrap"
# CPU (gloo) group in transport order for the lanes, created only when that
# order differs from the role world (per-domain FFN placement).
TRANSPORT_GROUP_NAME = "afd_deepep_m2n_transport"
# FastAFD passes 120 s for both the CPU wait and the GPU spin timeouts.
DEFAULT_TIMEOUT_S = 120
# Only Attention rank 0 sends the per-step control payload.
CONTROL_SENDER_ATTN_RANK = 0
# Lanes = in-flight micro-batches (DBO uses two).
MAX_LANES = 2


@dataclass(frozen=True)
class DeepEPM2NConfig(ConnectorExtraInfo):
    """``connector_extra_config`` for ``DeepEPM2NAFDConnector``.

    Attributes:
        transport: Dispatch/combine backend, a ``transport.TRANSPORTS`` name;
            the default ``afdep`` is afdEP-comm. Must match on every rank.
        capacity_tokens_per_rank: Max tokens one Attention rank dispatches per
            call (with Attention TP, its slice); sizes the transport buffers.
            ``None`` uses the larger of vLLM's ``max_num_batched_tokens`` and
            its largest CUDA-graph capture size, divided by the Attention TP
            size (``resolve_capacity_tokens_per_rank``).
        num_lanes: In-flight micro-batches (one DeepEP buffer each). ``None``
            uses vLLM's micro-batch count: two under DBO, otherwise one
            (``resolve_num_lanes``).
        payload_format: Dispatch wire format.
        expert_backend: ``deepgemm`` (fast), ``fused_experts`` (reference) or
            ``marlin`` (MXFP4 experts after vLLM's Marlin repack; required for
            MXFP4 checkpoints and rejected for others, checked on the FFN).
        network: Fabric settings (GIN, hybrid mode, traffic class); see
            ``network.NetworkConfig``. NICs are NCCL's own per-GPU choice.
        bucket_granularity: Dispatch bucket is rounded up to this multiple,
            then up to the next rung of the bucket ladder (``bucket_ladder``)
            or, above the ladder, to the capacity, so every step uses one of a
            few DeepEP kernel sets compiled at startup.
        num_sms: SMs DeepEP kernels use; ``0`` = a fixed fraction of the
            device's SMs (24 on H100).
        num_qps: RDMA queue pairs per DeepEP buffer; ``0`` = DeepEP's default.
        expert_num_sms: SMs the FFN's DeepGEMM expert kernels use; ``0`` = all.
            DeepGEMM splits its tiles statically over a persistent grid, so a
            transport kernel of the other DBO lane holding even one SM delays
            a share of every overlapping GEMM. Size the grid to the SMs that
            transport leaves free while it waits. Must be even (DeepGEMM
            launches 2-CTA clusters).
        cpu_timeout_s / gpu_timeout_s: DeepEP host-wait and kernel-spin
            timeouts.
        cpu_sync_min_tokens: Eager steps whose bucket is below this skip the
            host sync that reads receive counts; FFN ranks then allocate the
            worst-case receive size instead. ``0`` always syncs in eager mode.
        combine_sm_handoff: Experimental. FFN, CUDA graphs with two lanes
            (DBO), one NVLink domain: a lane's expert pass waits until every
            block of the other lane's preceding combine has started, so the
            combine can get its SMs before DeepGEMM's persistent grid takes
            them all (see ``_gate_on_other_lanes_combine``). Off by default;
            helps when the FFN waits for Attention, since the combine back to
            Attention is then on the critical path; when the FFN is the
            bottleneck the gate only delays the expert pass. CUDA treats the
            trigger as best effort, so the expert pass may instead wait for the
            combine to finish. Elsewhere it stays off, with a warning.
    """

    transport: str = DEFAULT_TRANSPORT
    capacity_tokens_per_rank: int | None = None
    num_lanes: int | None = None
    payload_format: str = "bf16"
    expert_backend: ExpertBackend = "deepgemm"
    network: NetworkConfig = field(default_factory=NetworkConfig)
    bucket_granularity: int = 1
    num_sms: int = 0
    num_qps: int = 0
    expert_num_sms: int = 0
    cpu_timeout_s: int = DEFAULT_TIMEOUT_S
    gpu_timeout_s: int = DEFAULT_TIMEOUT_S
    cpu_sync_min_tokens: int = 0
    combine_sm_handoff: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> DeepEPM2NConfig:
        raw = dict(raw or {})
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown DeepEPM2NAFDConnector options: {unknown}")
        raw["network"] = NetworkConfig.from_mapping(raw.get("network"))
        config = cls(**raw)
        config.validate()
        return config

    def validate(self) -> None:
        if self.transport not in TRANSPORTS:
            raise ValueError(f"transport must be one of {tuple(TRANSPORTS)}")
        if (
            self.capacity_tokens_per_rank is not None
            and self.capacity_tokens_per_rank <= 0
        ):
            raise ValueError("capacity_tokens_per_rank must be positive")
        if self.num_lanes is not None and not 1 <= self.num_lanes <= MAX_LANES:
            raise ValueError(f"num_lanes must be in [1, {MAX_LANES}]")
        if self.payload_format not in PAYLOAD_FORMATS:
            raise ValueError(f"payload_format must be one of {PAYLOAD_FORMATS}")
        if self.expert_backend not in EXPERT_BACKENDS:
            raise ValueError(f"expert_backend must be one of {EXPERT_BACKENDS}")
        if self.bucket_granularity <= 0:
            raise ValueError("bucket_granularity must be positive")
        if self.num_sms < 0:
            raise ValueError("num_sms must be non-negative")
        if self.expert_num_sms < 0 or self.expert_num_sms % 2:
            raise ValueError("expert_num_sms must be a non-negative even number")
        if self.cpu_sync_min_tokens < 0:
            raise ValueError("cpu_sync_min_tokens must be non-negative")
        if self.num_qps < 0:
            raise ValueError("num_qps must be non-negative")
        if self.cpu_timeout_s <= 0 or self.gpu_timeout_s <= 0:
            raise ValueError("cpu_timeout_s and gpu_timeout_s must be positive")
        if not isinstance(self.combine_sm_handoff, bool):
            raise ValueError("combine_sm_handoff must be a boolean")

    def to_mapping(self) -> dict[str, Any]:
        return {**asdict(self), "network": self.network.to_mapping()}


# Attention derives the capacity from its own vLLM config and the FFN adopts
# it in the handshake (the FFN does not know the Attention TP size). The lane
# count is derived on both roles and must match, so Attention and FFN must
# share the DBO setting.
def resolve_capacity_tokens_per_rank(
    config: DeepEPM2NConfig, vllm_config: VllmConfig
) -> int:
    """Largest dispatch one Attention rank may issue: its TP slice of a prefill
    chunk or of the largest decode graph, whichever is bigger."""
    if config.capacity_tokens_per_rank is not None:
        return config.capacity_tokens_per_rank
    max_tokens = max(
        vllm_config.scheduler_config.max_num_batched_tokens,
        vllm_config.compilation_config.max_cudagraph_capture_size,
    )
    return -(-max_tokens // vllm_config.parallel_config.tensor_parallel_size)


def resolve_num_lanes(config: DeepEPM2NConfig, vllm_config: VllmConfig) -> int:
    """One lane per vLLM micro-batch, so a DBO deployment gets two."""
    if config.num_lanes is not None:
        return config.num_lanes
    parallel_config = vllm_config.parallel_config
    num_lanes = parallel_config.num_ubatches if parallel_config.use_ubatching else 1
    if num_lanes > MAX_LANES:
        raise ValueError(
            f"vLLM runs {num_lanes} micro-batches; DeepEP M2N supports at most "
            f"{MAX_LANES} lanes"
        )
    return num_lanes


@dataclass(frozen=True)
class StagePlan:
    """Per-stage values every rank derives from the same control payload."""

    tokens_per_attn_rank: tuple[int, ...]
    bucket: int
    do_cpu_sync: bool
    graph_mode: bool


def tokens_per_attention_rank(
    dp_metadata: AFDDPMetadata, attn_size: int, attn_tp_size: int
) -> tuple[int, ...]:
    """Token count every Attention rank dispatches for one stage.

    DP metadata lists one count per DP rank. The TP peers of a DP rank hold
    the same tokens and each dispatches a ``ceil(count / attn_tp_size)`` slice
    (the last slices include padding rows that route nowhere).
    """
    counts = [int(count) for count in dp_metadata.num_tokens_across_dp_cpu.flatten()]
    if len(counts) * attn_tp_size != attn_size:
        raise ValueError(
            f"DP metadata has {len(counts)} token counts; with Attention TP "
            f"{attn_tp_size} that does not cover {attn_size} Attention ranks"
        )
    return tuple(
        -(-count // attn_tp_size) for count in counts for _ in range(attn_tp_size)
    )


def plan_stage(
    dp_metadata: AFDDPMetadata,
    *,
    attn_size: int,
    attn_tp_size: int,
    capacity_tokens_per_rank: int,
    bucket_granularity: int,
    graph_mode: bool,
    bucket_ladder: Sequence[int],
    cpu_sync_min_tokens: int = 0,
) -> StagePlan:
    tokens = tokens_per_attention_rank(dp_metadata, attn_size, attn_tp_size)
    max_tokens = max(1, max(tokens))
    bucket = -(-max_tokens // bucket_granularity) * bucket_granularity
    if bucket > capacity_tokens_per_rank:
        raise ValueError(
            f"dispatch bucket {bucket} exceeds capacity_tokens_per_rank="
            f"{capacity_tokens_per_rank}"
        )
    # Graph capture/replay cannot block on the host. Eager steps read the real
    # receive counts so DeepEP allocates by actual rather than worst-case size,
    # unless the bucket is small enough that skipping the host round trip wins.
    do_cpu_sync = not graph_mode and bucket >= cpu_sync_min_tokens
    # DeepEP compiles its dispatch and combine kernels per bucket (it is a
    # template argument), so a bucket per token count runs nvcc on the request
    # path. Buckets therefore come from a fixed set, compiled at startup
    # (``precompile_buckets``). Above the ladder only synced eager steps
    # remain, which size receives by the real counts: they all use the
    # capacity. Smaller buckets may skip the sync (graph mode, or below
    # ``cpu_sync_min_tokens``) and allocate the worst case for their bucket,
    # so they round up only to the next rung: graph steps already sit on one
    # (vLLM pads them to a capture size). The rule depends only on the token
    # counts, because every rank must pass DeepEP the same bucket whatever
    # mode it plans the step in (an FFN eager fallback keeps Attention's
    # replay flag, so today the ranks plan alike).
    if not bucket_ladder or bucket > bucket_ladder[-1]:
        bucket = capacity_tokens_per_rank
    else:
        bucket = next(rung for rung in bucket_ladder if rung >= bucket)
    return StagePlan(
        tokens_per_attn_rank=tokens,
        bucket=bucket,
        do_cpu_sync=do_cpu_sync,
        graph_mode=graph_mode,
    )


def no_sync_bucket_limit(
    *,
    capacity_tokens_per_rank: int,
    max_cudagraph_capture_size: int,
    attn_tp_size: int,
    bucket_granularity: int,
    cpu_sync_min_tokens: int,
) -> int:
    """Largest bucket a stage can dispatch without the host sync.

    ``plan_stage`` skips the sync in graph mode, where a DP rank's tokens are
    at most the largest CUDA-graph capture size and each Attention TP rank
    dispatches its slice, and in eager mode below ``cpu_sync_min_tokens``.
    Every other step syncs, and an Attention rank then receives no rows.
    """
    graph_tokens = -(-max_cudagraph_capture_size // attn_tp_size)
    graph_bucket = -(-graph_tokens // bucket_granularity) * bucket_granularity
    return min(capacity_tokens_per_rank, max(graph_bucket, cpu_sync_min_tokens - 1))


def bucket_ladder(
    *,
    capacity_tokens_per_rank: int,
    cudagraph_capture_sizes: Sequence[int],
    attn_tp_size: int,
    bucket_granularity: int,
    cpu_sync_min_tokens: int,
) -> tuple[int, ...]:
    """Sorted buckets that steps at or below the no-sync limit round up to.

    The rungs are the per-rank CUDA-graph buckets (each capture size's
    Attention TP slice, rounded to ``bucket_granularity``) plus the no-sync
    limit as the top rung. Empty when no step can skip the host sync (no
    graphs and ``cpu_sync_min_tokens`` 0): every eager step then uses the
    capacity.
    """
    limit = no_sync_bucket_limit(
        capacity_tokens_per_rank=capacity_tokens_per_rank,
        max_cudagraph_capture_size=max(cudagraph_capture_sizes, default=0),
        attn_tp_size=attn_tp_size,
        bucket_granularity=bucket_granularity,
        cpu_sync_min_tokens=cpu_sync_min_tokens,
    )
    if limit < 1:
        return ()
    rungs = {limit}
    for size in cudagraph_capture_sizes:
        tokens = -(-size // attn_tp_size)
        rung = -(-tokens // bucket_granularity) * bucket_granularity
        if 1 <= rung <= limit:
            rungs.add(rung)
    return tuple(sorted(rungs))


def precompile_buckets(
    ladder: Sequence[int], capacity_tokens_per_rank: int, cpu_sync_min_tokens: int
) -> tuple[tuple[int, bool], ...]:
    """``(bucket, do_cpu_sync)`` pairs ``plan_stage`` can give an eager step.

    A synced step lands on a rung at or above ``cpu_sync_min_tokens`` or on the
    capacity; a step below the threshold skips the sync and rounds up to the
    first rung that covers it. Graph steps also skip the sync, but CUDA-graph
    capture compiles their kernels already.
    """
    buckets = [(rung, True) for rung in ladder if rung >= cpu_sync_min_tokens]
    buckets.append((capacity_tokens_per_rank, True))
    if cpu_sync_min_tokens > 0 and ladder:
        covering = next(
            (rung for rung in ladder if rung >= cpu_sync_min_tokens - 1), ladder[-1]
        )
        buckets += [(rung, False) for rung in ladder if rung <= covering]
    return tuple(dict.fromkeys(buckets))


@dataclass(frozen=True)
class HandshakeResult:
    expert_alignment: int
    network_plan: NetworkPlan
    # Reported by Attention; FFN ranks adopt them.
    attn_tp_size: int
    capacity_tokens_per_rank: int
    bucket_ladder: tuple[int, ...]
    transport: TransportLayout


def expert_weight_format(quant_config: QuantizationConfig | None) -> str:
    """Expert weight format vLLM will load, named like ``payload_format``."""
    if quant_config is None:
        return BF16_WEIGHTS
    if isinstance(quant_config, Fp8Config) and quant_config.weight_block_size == [
        FP8_GROUP_SIZE,
        FP8_GROUP_SIZE,
    ]:
        return FP8_BLOCK128_WEIGHTS
    return f"unsupported ({quant_config.get_name()})"


def ffn_expert_weight_format(vllm_config: VllmConfig) -> str:
    """Expert weight format of an FFN deployment, MXFP4 included.

    MXFP4 experts are readable only after vLLM's Marlin repack, so they count
    as ``mxfp4_marlin_w4a16`` with ``moe_backend=marlin`` and as unsupported
    with any other backend.
    """
    if has_mxfp4_experts(vllm_config):
        moe_backend = str(vllm_config.kernel_config.moe_backend)
        if moe_backend == MARLIN_EXPERT_BACKEND:
            return MXFP4_MARLIN_WEIGHTS
        return f"unsupported (mxfp4 with moe_backend={moe_backend})"
    return expert_weight_format(vllm_config.quant_config)


def local_weight_format(weights: LocalExpertWeights) -> str:
    """Format name of loaded expert weights, as ``ffn_expert_weight_format``."""
    if isinstance(weights, Mxfp4MarlinExpertWeights):
        return weights.weight_format
    return FP8_BLOCK128_WEIGHTS if weights.is_fp8 else BF16_WEIGHTS


def ffn_deployment_info(vllm_config: VllmConfig) -> dict[str, Any]:
    """FFN-side vLLM settings that decide which experts each rank loads."""
    parallel_config = vllm_config.parallel_config
    return {
        "expert_parallel": parallel_config.enable_expert_parallel,
        "ep_size": parallel_config.data_parallel_size
        * parallel_config.tensor_parallel_size,
        "tensor_parallel_size": parallel_config.tensor_parallel_size,
        "expert_placement_strategy": parallel_config.expert_placement_strategy,
        "eplb": parallel_config.enable_eplb,
        "all2all_backend": parallel_config.all2all_backend,
        "weight_format": ffn_expert_weight_format(vllm_config),
    }


def local_handshake_info(
    *,
    role: str,
    role_rank: int,
    world_rank: int,
    config: DeepEPM2NConfig,
    hidden_size: int,
    dtype: torch.dtype,
    num_experts: int,
    top_k: int,
    num_lanes: int,
    capacity_tokens_per_rank: int | None,
    bucket_ladder: Sequence[int] | None,
    attn_tp_size: int | None,
    compute_gate_on_attention: bool,
    expert_alignment: int | None,
    ffn_deployment: dict[str, Any] | None,
    sm: tuple[int, int],
    topology: RankTopology,
) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL_VERSION,
        "role": role,
        "role_rank": role_rank,
        "world_rank": world_rank,
        "sm": list(sm),
        "transport": config.transport,
        "payload_format": config.payload_format,
        "hidden_size": hidden_size,
        "dtype": str(dtype),
        "num_experts": num_experts,
        "top_k": top_k,
        "num_lanes": num_lanes,
        "capacity_tokens_per_rank": capacity_tokens_per_rank,
        "bucket_ladder": None if bucket_ladder is None else list(bucket_ladder),
        "bucket_granularity": config.bucket_granularity,
        "cpu_sync_min_tokens": config.cpu_sync_min_tokens,
        "attn_tp_size": attn_tp_size,
        "compute_gate_on_attention": compute_gate_on_attention,
        "network": str(config.network.to_mapping()),
        "expert_alignment": expert_alignment,
        "ffn_deployment": ffn_deployment,
        "topology": topology.to_mapping(),
    }


_MUST_MATCH = (
    "protocol",
    "transport",
    "payload_format",
    "hidden_size",
    "dtype",
    "num_experts",
    "top_k",
    "num_lanes",
    "compute_gate_on_attention",
    "network",
    "bucket_granularity",
    "cpu_sync_min_tokens",
)


def _check_ffn_deployment(
    world_rank: int,
    deployment: dict[str, Any] | None,
    layout: DeepEPM2NLayout,
    payload_format: str,
) -> None:
    """vLLM must place experts on FFN ranks exactly as DeepEP routes them.

    Otherwise rows reach a rank that holds other experts and the results are
    silently wrong. Every rank runs this, so Attention fails with the FFN.
    """
    if deployment is None:
        raise RuntimeError(f"FFN world rank {world_rank} sent no deployment info")
    allowed_formats = PAYLOAD_ALLOWED_WEIGHT_FORMATS[payload_format]
    expected: dict[str, Any] = {
        "expert_parallel": True,
        "ep_size": layout.ffn_size,
        "tensor_parallel_size": 1,
        "expert_placement_strategy": "linear",
        "eplb": False,
        "all2all_backend": IDLE_ALL2ALL_BACKEND,
    }
    mismatches = {
        key: deployment[key]
        for key, value in expected.items()
        if deployment[key] != value
    }
    if deployment["weight_format"] not in allowed_formats:
        mismatches["weight_format"] = deployment["weight_format"]
        expected["weight_format"] = f"one of {sorted(allowed_formats)}"
    if mismatches:
        required = {key: expected[key] for key in mismatches}
        raise RuntimeError(
            f"FFN world rank {world_rank} is deployed with {mismatches}; "
            f"DeepEP M2N with payload_format={payload_format!r} needs {required}"
        )


def validate_handshake(
    infos: list[dict[str, Any]], layout: DeepEPM2NLayout, network: NetworkConfig
) -> HandshakeResult:
    """Fail fast, before any buffer allocation, if ranks disagree."""
    if len(infos) != layout.union_size:
        raise RuntimeError(
            f"handshake has {len(infos)} ranks, expected {layout.union_size}"
        )
    for world_rank, info in enumerate(infos):
        expected_role = "ffn" if world_rank < layout.ffn_size else "attention"
        if info["world_rank"] != world_rank or info["role"] != expected_role:
            raise RuntimeError(
                f"world rank {world_rank} reported role={info['role']!r} "
                f"world_rank={info['world_rank']}, expected {expected_role!r}"
            )
        if info["sm"][0] < MIN_SM_MAJOR:
            raise RuntimeError(
                f"world rank {world_rank} has SM{info['sm'][0]}{info['sm'][1]}; "
                f"DeepEP M2N needs SM{MIN_SM_MAJOR}0 or newer"
            )
    for key in _MUST_MATCH:
        values = {str(info[key]) for info in infos}
        if len(values) != 1:
            raise RuntimeError(f"ranks disagree on {key}: {sorted(values)}")
    if not infos[0]["compute_gate_on_attention"]:
        raise RuntimeError(
            "DeepEP M2N routes tokens on Attention: set "
            "compute_gate_on_attention=true on both roles"
        )
    for world_rank, info in enumerate(infos[: layout.ffn_size]):
        _check_ffn_deployment(
            world_rank, info["ffn_deployment"], layout, info["payload_format"]
        )
    weight_formats = {
        info["ffn_deployment"]["weight_format"] for info in infos[: layout.ffn_size]
    }
    if len(weight_formats) != 1:
        raise RuntimeError(
            f"FFN ranks disagree on the expert weight format: {sorted(weight_formats)}"
        )
    alignments = {info["expert_alignment"] for info in infos[: layout.ffn_size]}
    if len(alignments) != 1 or None in alignments:
        raise RuntimeError(f"FFN ranks disagree on expert_alignment: {alignments}")
    attn_infos = infos[layout.ffn_size :]
    tp_sizes = {info["attn_tp_size"] for info in attn_infos}
    if len(tp_sizes) != 1 or None in tp_sizes:
        raise RuntimeError(f"Attention ranks disagree on their TP size: {tp_sizes}")
    attn_tp_size = int(tp_sizes.pop())
    if attn_tp_size <= 0 or layout.attn_size % attn_tp_size != 0:
        raise RuntimeError(
            f"Attention TP size {attn_tp_size} does not divide the "
            f"{layout.attn_size} Attention ranks"
        )
    # Attention resolves the capacity (it knows its TP size); an FFN rank
    # reports one only when it is configured explicitly, and it must agree.
    capacities = {info["capacity_tokens_per_rank"] for info in attn_infos}
    capacities |= {
        info["capacity_tokens_per_rank"]
        for info in infos[: layout.ffn_size]
        if info["capacity_tokens_per_rank"] is not None
    }
    if len(capacities) != 1 or None in capacities:
        raise RuntimeError(
            "ranks disagree on capacity_tokens_per_rank: "
            f"{sorted(map(str, capacities))}"
        )
    # Attention resolves it from its CUDA-graph sizes; plan_stage needs the
    # same ladder on every rank to pick the same bucket.
    ladders = {
        None if info["bucket_ladder"] is None else tuple(info["bucket_ladder"])
        for info in attn_infos
    }
    if len(ladders) != 1 or None in ladders:
        raise RuntimeError(
            f"Attention ranks disagree on bucket_ladder: {sorted(map(str, ladders))}"
        )
    # Every rank evaluates the same plans on the same list. The network plan
    # sees the ranks in the transport order the lanes will see.
    topologies = [RankTopology.from_mapping(info["topology"]) for info in infos]
    transport = plan_transport_layout(
        [
            RankPlacement(info["role"], info["role_rank"], topology.nvlink_domain)
            for info, topology in zip(infos, topologies, strict=True)
        ],
        layout.ffn_size,
    )
    plan = plan_network(
        [
            RankTopology(
                world_rank=transport.transport_rank(info["role"], info["role_rank"]),
                host=topology.host,
                nvlink_domain=topology.nvlink_domain,
            )
            for info, topology in zip(infos, topologies, strict=True)
        ],
        network,
    )
    return HandshakeResult(
        expert_alignment=int(alignments.pop()),
        network_plan=plan,
        attn_tp_size=attn_tp_size,
        capacity_tokens_per_rank=int(capacities.pop()),
        bucket_ladder=ladders.pop() or (),
        transport=transport,
    )


def _describe_tensor(tensor: torch.Tensor | None) -> list[Any] | None:
    return None if tensor is None else [str(tensor.dtype), list(tensor.shape)]


def local_model_info(
    moe_layer_indices: Sequence[int] | None,
    local_experts: Mapping[int, FFNLocalExperts] | None,
) -> dict[str, Any] | None:
    """What this rank loaded, in a picklable form; ``None`` if not reported."""
    if moe_layer_indices is None:
        return None
    experts = None
    if local_experts is not None:
        experts = {
            layer_idx: {
                "ids": list(layer_experts.expert_ids),
                "weight_format": local_weight_format(layer_experts.weights),
                "w13": _describe_tensor(layer_experts.weights.w13),
                "w2": _describe_tensor(layer_experts.weights.w2),
                "w13_scale": _describe_tensor(layer_experts.weights.w13_scale),
                "w2_scale": _describe_tensor(layer_experts.weights.w2_scale),
            }
            for layer_idx, layer_experts in local_experts.items()
        }
    return {"moe_layers": list(moe_layer_indices), "experts": experts}


def _expected_expert_tensors(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    payload_format: str,
    weight_format: str,
) -> dict[str, list[Any] | None]:
    """dtype and shape of every ``LocalExpertWeights`` tensor."""
    if weight_format == MXFP4_MARLIN_WEIGHTS:
        return dict(
            marlin_mxfp4_expected_tensors(num_experts, hidden_size, intermediate_size)
        )
    if payload_format == BF16_PAYLOAD:
        weight_dtype = str(torch.bfloat16)
        w13_scale = w2_scale = None
    else:
        weight_dtype = str(FP8_DTYPE)
        hidden_blocks = -(-hidden_size // FP8_GROUP_SIZE)
        intermediate_blocks = -(-intermediate_size // FP8_GROUP_SIZE)
        w13_scale = [
            str(torch.float32),
            [num_experts, -(-2 * intermediate_size // FP8_GROUP_SIZE), hidden_blocks],
        ]
        w2_scale = [
            str(torch.float32),
            [num_experts, hidden_blocks, intermediate_blocks],
        ]
    return {
        "w13": [weight_dtype, [num_experts, 2 * intermediate_size, hidden_size]],
        "w2": [weight_dtype, [num_experts, hidden_size, intermediate_size]],
        "w13_scale": w13_scale,
        "w2_scale": w2_scale,
    }


def validate_model_infos(
    infos: list[dict[str, Any] | None],
    layout: DeepEPM2NLayout,
    *,
    hidden_size: int,
    payload_format: str,
) -> None:
    """After weights load, check what every rank actually holds.

    All ranks must run the same MoE layers (dispatch and combine are
    collectives issued once per MoE layer), and every FFN rank must hold
    exactly the experts DeepEP routes to it, in the payload's format. Ranks
    that report nothing (``None``) are skipped; an FFN rank must report its
    experts once any rank reports.
    """
    reported = [
        (world_rank, info) for world_rank, info in enumerate(infos) if info is not None
    ]
    if not reported:
        return
    layer_lists = {str(info["moe_layers"]) for _, info in reported}
    if len(layer_lists) != 1:
        raise RuntimeError(f"ranks disagree on MoE layers: {sorted(layer_lists)}")
    moe_layers = reported[0][1]["moe_layers"]
    for world_rank in range(layout.ffn_size):
        info = infos[world_rank]
        if info is None or info["experts"] is None:
            raise RuntimeError(f"FFN world rank {world_rank} reported no local experts")
        experts = info["experts"]
        if sorted(experts) != sorted(moe_layers):
            raise RuntimeError(
                f"FFN world rank {world_rank} holds experts for layers "
                f"{sorted(experts)}, expected MoE layers {moe_layers}"
            )
        expected_ids = list(layout.expert_range(world_rank))
        for layer_idx, described in experts.items():
            if described["ids"] != expected_ids:
                raise RuntimeError(
                    f"FFN world rank {world_rank} layer {layer_idx} holds experts "
                    f"{described['ids']}, but DeepEP M2N routes experts "
                    f"[{expected_ids[0]}, {expected_ids[-1] + 1}) to it: use "
                    "linear expert placement with EP size = num_ffn_ranks"
                )
            weight_format = described["weight_format"]
            if weight_format not in PAYLOAD_ALLOWED_WEIGHT_FORMATS[payload_format]:
                raise RuntimeError(
                    f"FFN world rank {world_rank} layer {layer_idx} expert weights "
                    f"{weight_format!r} do not match payload_format="
                    f"{payload_format!r}"
                )
            # w2 is [E, H, I] in FusedMoE layout and [E, I / 16, 2 H] after
            # the Marlin repack.
            intermediate_size = (
                described["w2"][1][1] * MARLIN_TILE_SIZE
                if weight_format == MXFP4_MARLIN_WEIGHTS
                else described["w2"][1][2]
            )
            expected = _expected_expert_tensors(
                layout.experts_per_rank,
                hidden_size,
                intermediate_size,
                payload_format,
                weight_format,
            )
            wrong = {
                name: described[name]
                for name, value in expected.items()
                if described[name] != value
            }
            if wrong:
                required = {name: expected[name] for name in wrong}
                raise RuntimeError(
                    f"FFN world rank {world_rank} layer {layer_idx} expert tensors "
                    f"{wrong} do not match payload_format={payload_format!r}, "
                    f"expected {required}"
                )


@dataclass(slots=True)
class DeepEPM2NTransferState(AFDTransferState):
    """FFN-side state from ``recv_attn_output`` needed by experts and combine."""

    handle: M2NDispatchHandle
    recv_topk_weights: torch.Tensor
    recv_count_psum: torch.Tensor
    recv_counts_host: list[int]
    recv_scale: torch.Tensor | None
    lane: int
    # Recorded on the lane stream after dispatch; experts wait on it.
    ready_event: torch.cuda.Event
    # Recorded on the caller's stream after this lane's experts; the combine
    # waits on it instead of on everything the caller queued.
    experts_done: torch.cuda.Event | None = None


# Custom ops cannot take Python objects, so they find their connector by id
# (same pattern as the P2P connector's communicator registry).
_CONNECTORS: dict[int, DeepEPM2NAFDConnector] = {}
_CONNECTOR_IDS = itertools.count()
_DISPATCH_OP = "afd_deepep_m2n_dispatch"
_COMBINE_OP = "afd_deepep_m2n_combine"


def _live_stage_idx(traced_stage_idx: int) -> int:
    """The stage of the calling micro-batch, read when the op body runs.

    ``torch.compile`` freezes the ``stage_idx`` op argument at trace time, and
    vLLM's DBO micro-batch threads share one compiled graph, so every thread
    would pass the same stage. Inside a DBO thread the vLLM micro-batch id is
    the stage (one AFD stage per micro-batch); otherwise, as in direct eager
    calls, the argument is right.
    """
    return dbo_current_ubatch_id() if dbo_enabled() else traced_stage_idx


def _dispatch_op_impl(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    connector_id: int,
    stage_idx: int,
) -> None:
    _CONNECTORS[connector_id].dispatch_attention(
        hidden_states, topk_ids, topk_weights, _live_stage_idx(stage_idx)
    )


def _dispatch_op_fake(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    connector_id: int,
    stage_idx: int,
) -> None:
    return None


def _combine_op_impl(out: torch.Tensor, connector_id: int, stage_idx: int) -> None:
    _CONNECTORS[connector_id].combine_attention(out, _live_stage_idx(stage_idx))


def _combine_op_fake(out: torch.Tensor, connector_id: int, stage_idx: int) -> None:
    return None


def _register_custom_ops() -> None:
    """Register the Attention-side ops once per process.

    Wrapping dispatch and combine in opaque custom ops keeps them intact under
    ``torch.compile``. ``hidden_states`` / ``out`` are declared mutated so the
    side-effecting ops are never dropped or reordered.
    """
    if not hasattr(torch.ops.vllm, _DISPATCH_OP):
        direct_register_custom_op(
            op_name=_DISPATCH_OP,
            op_func=_dispatch_op_impl,
            mutates_args=["hidden_states"],
            fake_impl=_dispatch_op_fake,
        )
    if not hasattr(torch.ops.vllm, _COMBINE_OP):
        direct_register_custom_op(
            op_name=_COMBINE_OP,
            op_func=_combine_op_impl,
            mutates_args=["out"],
            fake_impl=_combine_op_fake,
        )


def _keep_alive_on(stream: torch.cuda.Stream, *tensors: torch.Tensor | None) -> None:
    """Tell the caching allocator ``tensors`` are used on ``stream``.

    Also while capturing a CUDA graph: within one capture the allocator reuses
    a freed graph-pool block for the next allocation on the freeing stream,
    which would overwrite data a lane still reads on replay (a micro-batch's
    hidden states under its dispatch, combine output under the copy). PyTorch
    tracks stream uses recorded during capture and keeps such blocks out of
    reuse until the capture ends.
    """
    for tensor in tensors:
        if tensor is not None:
            tensor.record_stream(stream)


class DeepEPM2NAFDConnector(AFDRoutedExpertsConnector):
    """Expert-routed Attention <-> FFN connector over a DeepEP-style transport.

    Each stage (micro-batch) has a lane: its own transport buffer and
    communication stream (``transport.M2NLane``), and a lane stream on which
    the connector issues that
    lane's dispatch and combine. Lane work joins the caller's stream only
    where results are consumed (``recv_ffn_output``, ``run_experts``,
    ``synchronize_lanes``), so two lanes can overlap communication with
    compute (DBO order ``D0 D1 C0 C1``). With one lane everything runs on the
    caller's stream, which avoids the fork/join cost in eager mode.

    CUDA graphs: capture with ``is_graph_capturing``/``is_graph_replaying``
    payloads (no host sync, fixed worst-case shapes) after one warm-up step at
    the same bucket (it JIT-compiles the kernels and caches the Attention-side
    zero buffer). FFN ranks call ``synchronize_lanes`` before the capture ends.

    FFN memory: a lane's received rows and its expert output live in that
    lane's caching-allocator pool, without ``record_stream`` on the caller's
    stream. The caller's stream uses them only in that lane's experts, which
    the lane's combine waits for, and the lane's next allocation is used only
    by work issued after that combine. So the lane can reuse a freed block at
    once, also within one CUDA-graph capture: a capture holds about two
    layers' rows per lane, not every layer's.

    Lifecycle: the runner creates the connector and calls
    ``init_afd_connector`` after weights load: transport import, handshake
    and network plan, post-load checks, NCCL control group, then the lanes.
    """

    @classmethod
    def parse_extra_config(cls, raw: Mapping[str, Any] | None) -> DeepEPM2NConfig:
        return DeepEPM2NConfig.from_mapping(raw)

    def __init__(
        self,
        rank: int,
        local_rank: int,
        vllm_config: VllmConfig,
        afd_config: AFDConfig,
        role_rank: int,
    ) -> None:
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        if not isinstance(self.extra_info, DeepEPM2NConfig):
            raise TypeError("DeepEPM2NAFDConnector expects DeepEPM2NConfig extra info")
        self.config = self.extra_info
        text_config = vllm_config.model_config.hf_text_config
        self.hidden_size: int = text_config.hidden_size
        self.top_k: int = text_config.num_experts_per_tok
        self.dtype: torch.dtype = vllm_config.model_config.dtype
        if self.dtype != torch.bfloat16:
            raise ValueError(f"DeepEP M2N needs a bfloat16 model, got {self.dtype}")
        self.layout = DeepEPM2NLayout(
            ffn_size=afd_config.num_ffn_ranks,
            attn_size=afd_config.num_attention_ranks,
            num_experts=vllm_config.model_config.get_num_experts(),
        )
        self.attn_size = self.layout.attn_size
        self.ffn_size = self.layout.ffn_size
        self.is_ffn = afd_config.role == "ffn"
        self.is_fp8_payload = self.config.payload_format == FP8_PAYLOAD
        self.payload_dtype = FP8_DTYPE if self.is_fp8_payload else self.dtype
        # SM100+: power-of-two (UE8M0) FP8 payload scales, the ones DeepGEMM's
        # FP8 kernels there read (set at init, on the rank's device).
        self.fp8_ue8m0_scales = False
        if self.is_fp8_payload and self.hidden_size % FP8_GROUP_SIZE != 0:
            raise ValueError(f"FP8 payload needs hidden_size % {FP8_GROUP_SIZE} == 0")
        if self.is_ffn and has_mxfp4_experts(vllm_config) != (
            self.config.expert_backend == MARLIN_EXPERT_BACKEND
        ):
            raise ValueError(
                f"expert_backend={self.config.expert_backend!r} does not match the "
                "checkpoint's experts: MXFP4 experts need expert_backend "
                f"{MARLIN_EXPERT_BACKEND!r}, and only they can use it"
            )
        self.world_rank = self.layout.world_rank(afd_config.role, role_rank)
        # The FFN runs without TP and learns the Attention TP size and the
        # resulting capacity in the handshake (``_handshake``).
        self.attn_tp_size: int | None = (
            None if self.is_ffn else vllm_config.parallel_config.tensor_parallel_size
        )
        self.capacity_tokens_per_rank: int | None = (
            self.config.capacity_tokens_per_rank
            if self.is_ffn
            else resolve_capacity_tokens_per_rank(self.config, vllm_config)
        )
        # Buckets below the capacity (``plan_stage``); Attention derives them
        # from its CUDA-graph sizes, the FFN adopts them in the handshake.
        self.bucket_ladder: tuple[int, ...] | None = None
        if not self.is_ffn:
            assert self.attn_tp_size is not None
            assert self.capacity_tokens_per_rank is not None
            self.bucket_ladder = bucket_ladder(
                capacity_tokens_per_rank=self.capacity_tokens_per_rank,
                cudagraph_capture_sizes=(
                    vllm_config.compilation_config.cudagraph_capture_sizes or ()
                ),
                attn_tp_size=self.attn_tp_size,
                bucket_granularity=self.config.bucket_granularity,
                cpu_sync_min_tokens=self.config.cpu_sync_min_tokens,
            )
        self.num_lanes = resolve_num_lanes(self.config, vllm_config)
        # ``local_rank`` is vLLM's logical local rank (the world group's). The
        # worker runs on its visible ordinal, which differs under
        # ``--device-ids`` or a reordered CUDA_VISIBLE_DEVICES; vLLM has
        # registered the assigned ids by the time the runner builds us.
        self.device = torch.device(
            "cuda", current_platform.logical_device_id_to_visible_device_id(local_rank)
        )
        self._rendezvous = f"tcp://{afd_config.host}:{afd_config.port}"
        self._timeout = timedelta(seconds=afd_config.afd_process_group_timeout_s)
        self.group: dist.ProcessGroup | None = None
        self.bootstrap_group: dist.ProcessGroup | None = None
        # The lanes' group: the bootstrap group, or one in transport order.
        self.transport_group: dist.ProcessGroup | None = None
        self.transport: TransportLayout | None = None
        self.network_plan: NetworkPlan | None = None
        self.lanes: M2NLanes[Any] | None = None
        self.lane_streams: list[torch.cuda.Stream] = []
        self.experts: DeepEPM2NExperts | None = None
        self.expert_alignment = 1
        self.stage_plans: dict[int, StagePlan] = {}
        # FFN side: combine completion per lane, joined by synchronize_lanes.
        self._lane_done: dict[int, torch.cuda.Event] = {}
        # FFN side: lanes join the caller's stream once per step, at an event
        # recorded before any experts of the step (see _join_step).
        self._step_fork: torch.cuda.Event | None = None
        self._step_fork_capturing = False
        self._lanes_joined: set[int] = set()
        # FFN combine SM handoff (``combine_sm_handoff``), resolved at init.
        self._combine_sm_handoff = False
        # One-element kernel target that takes each launch-started edge.
        self._handoff_gate: torch.Tensor | None = None
        # While capturing: the latest combine's lane and kernel node.
        self._pending_combine: tuple[int, Any] | None = None
        # Expert passes gated and combines skipped in the current capture.
        self._handoff_edges = 0
        self._handoff_skipped = 0
        self._op_id = next(_CONNECTOR_IDS)
        self._initialized = False
        self.control_plane: DeepEPM2NAFDControlPlane = DeepEPM2NAFDControlPlane(self)

    # ==============================
    # Lifecycle
    # ==============================

    def _handshake(self) -> None:
        """Collective: join the AFD world, check compatibility, plan the network.

        Uses gloo only. Sets the DeepEP environment the buffers read when
        ``init_afd_connector`` creates them.
        """
        self.bootstrap_group = init_afd_process_group(
            backend="gloo",
            init_method=self._rendezvous,
            world_size=self.layout.union_size,
            rank=self.world_rank,
            group_name=BOOTSTRAP_GROUP_NAME,
            timeout=self._timeout,
        )
        local_alignment = None
        if self.is_ffn:
            local_alignment = (
                DeepEPM2NExperts.deepgemm_alignment()
                if self.config.expert_backend == "deepgemm"
                else 1
            )
        info = local_handshake_info(
            role=self.afd_config.role,
            role_rank=self.role_rank,
            world_rank=self.world_rank,
            config=self.config,
            hidden_size=self.hidden_size,
            dtype=self.dtype,
            num_experts=self.layout.num_experts,
            top_k=self.top_k,
            num_lanes=self.num_lanes,
            capacity_tokens_per_rank=self.capacity_tokens_per_rank,
            bucket_ladder=self.bucket_ladder,
            attn_tp_size=self.attn_tp_size,
            compute_gate_on_attention=self.afd_config.compute_gate_on_attention,
            expert_alignment=local_alignment,
            ffn_deployment=(
                ffn_deployment_info(self.vllm_config) if self.is_ffn else None
            ),
            sm=torch.cuda.get_device_capability(self.device),
            topology=discover_local_topology(self.world_rank, self.device),
        )
        infos: list[dict[str, Any] | None] = [None] * self.layout.union_size
        dist.all_gather_object(infos, info, group=self.bootstrap_group)
        result = validate_handshake(
            [info for info in infos if info is not None],
            self.layout,
            self.config.network,
        )
        self.expert_alignment = result.expert_alignment
        self.network_plan = result.network_plan
        self.attn_tp_size = result.attn_tp_size
        self.capacity_tokens_per_rank = result.capacity_tokens_per_rank
        self.bucket_ladder = result.bucket_ladder
        self.transport = result.transport
        if self.transport.is_identity:
            self.transport_group = self.bootstrap_group
        else:
            # Transport rank 0 is FFN rank 0, the process that hosts the
            # rendezvous store, so this group joins the same store.
            self.transport_group = init_afd_process_group(
                backend="gloo",
                init_method=self._rendezvous,
                world_size=self.layout.union_size,
                rank=self.transport.transport_rank(
                    self.afd_config.role, self.role_rank
                ),
                group_name=TRANSPORT_GROUP_NAME,
                timeout=self._timeout,
            )
        if self.world_rank == 0:
            logger.info("DeepEP M2N network plan: %s", self.network_plan.summary())
            logger.info("DeepEP M2N transport: %s", self.transport.summary())
        # DeepEP reads the GIN switch when each buffer is created.
        apply_gin_environment(self.network_plan)

    def init_afd_connector(
        self,
        *,
        moe_layer_indices: Sequence[int] | None = None,
        local_experts: Mapping[int, FFNLocalExperts] | None = None,
    ) -> None:
        """Collective: check what every rank loaded, then create buffers.

        Args:
            moe_layer_indices: MoE layers this rank's model runs, in order.
                ``None`` skips the post-load checks for this rank.
            local_experts: FFN only: this rank's experts per MoE layer, as
                vLLM loaded them.
        """
        if self._initialized:
            return
        if local_experts is not None and not self.is_ffn:
            raise ValueError("only FFN ranks hold local experts")
        torch.cuda.set_device(self.device)
        self.fp8_ue8m0_scales = self.is_fp8_payload and deepgemm.uses_ue8m0_scales(
            self.device
        )
        # Import the transport's library before any collective, so a missing
        # install fails here rather than after the peers built their groups.
        backend = load_transport(self.config.transport)
        self._handshake()
        _register_custom_ops()
        assert self.bootstrap_group is not None and self.network_plan is not None
        assert self.capacity_tokens_per_rank is not None
        model_infos: list[dict[str, Any] | None] = [None] * self.layout.union_size
        dist.all_gather_object(
            model_infos,
            local_model_info(moe_layer_indices, local_experts),
            group=self.bootstrap_group,
        )
        validate_model_infos(
            model_infos,
            self.layout,
            hidden_size=self.hidden_size,
            payload_format=self.config.payload_format,
        )
        # Never the lanes' bootstrap group: the control plane's close() aborts
        # this group to cancel a pending receive.
        self.group = init_afd_process_group(
            backend="nccl",
            init_method=self._rendezvous,
            world_size=self.layout.union_size,
            rank=self.world_rank,
            group_name=PROCESS_GROUP_NAME,
            timeout=self._timeout,
        )
        try:
            self.lanes = backend.build_lanes(self._lane_build_context())
            self._check_lane_roles()
            # One lane runs on the caller's stream: no fork/join cost.
            if self.num_lanes > 1:
                self.lane_streams = [
                    torch.cuda.Stream(self.device) for _ in range(self.num_lanes)
                ]
            if self.is_ffn:
                self.experts = DeepEPM2NExperts(
                    self.config.expert_backend,
                    self.expert_alignment,
                    self.config.expert_num_sms,
                )
                # Before any CUDA-graph capture (SM100+ FP8 requantizes them).
                for layer_experts in (local_experts or {}).values():
                    self.experts.prepare_weights(layer_experts.weights)
                self._init_combine_sm_handoff()
            self._precompile_dispatch_kernels()
        except Exception:
            self.close()
            raise
        _CONNECTORS[self._op_id] = self
        self._initialized = True

    def _lane_build_context(self) -> LaneBuildContext:
        """What the transport needs to build the lanes, after the handshake."""
        assert self.transport_group is not None and self.transport is not None
        assert self.network_plan is not None
        assert self.capacity_tokens_per_rank is not None
        return LaneBuildContext(
            group=self.transport_group,
            num_lanes=self.num_lanes,
            transport_layout=self.transport,
            network_plan=self.network_plan,
            ffn_ranks=self.ffn_size,
            attention_ranks=self.attn_size,
            num_experts=self.layout.num_experts,
            hidden_size=self.hidden_size,
            top_k=self.top_k,
            capacity_tokens_per_rank=self.capacity_tokens_per_rank,
            expert_alignment=self.expert_alignment,
            use_fp8_payload=self.is_fp8_payload,
            num_sms=self.config.num_sms,
            num_qps=self.config.num_qps,
            cpu_timeout_s=self.config.cpu_timeout_s,
            gpu_timeout_s=self.config.gpu_timeout_s,
        )

    def _check_lane_roles(self) -> None:
        """Check the transport puts this rank where the plugin's layout does.

        Both compute the FFN placement; if they disagreed, an FFN rank would
        receive rows for experts it did not load and return wrong results
        without any error.
        """
        lane = self._lanes(0)
        role = FFN_ROLE if self.is_ffn else ATTENTION_ROLE
        mismatch = None
        if lane.role != role or (self.is_ffn and lane.role_rank != self.role_rank):
            mismatch = (
                f"transport {self.config.transport!r} placed world rank "
                f"{self.world_rank} as "
                f"{lane.role} {lane.role_rank}, but the DeepEP M2N layout "
                f"has it as {role} {self.role_rank}"
            )
        # Closing the lanes is collective. All ranks must choose between
        # teardown and kernel warmup together, even if just one disagrees.
        assert self.bootstrap_group is not None
        mismatches: list[str | None] = [None] * self.layout.union_size
        dist.all_gather_object(mismatches, mismatch, group=self.bootstrap_group)
        for error in mismatches:
            if error is not None:
                raise RuntimeError(error)

    def close(self) -> None:
        """Cancel the control receive and destroy the lanes; safe after
        partial init and on repeat calls."""
        self.control_plane.close()
        _CONNECTORS.pop(self._op_id, None)
        if self.lanes is not None:
            self.lanes.close()
        if (
            self.transport_group is not None
            and self.transport_group is not self.bootstrap_group
        ):
            dist.destroy_process_group(self.transport_group)
        self.transport_group = None
        self.lanes = None
        self.lane_streams = []
        self._lane_done.clear()
        self._reset_step_fork()
        self._combine_sm_handoff = False
        self._handoff_gate = None
        self._pending_combine = None
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def domain(self) -> tuple[int, int]:
        """DeepEP ``(scale-out ranks, scale-up ranks)``: NVLink domains and
        ranks per domain in hybrid mode (2 x 4A1F: ``(2, 5)``), ``(1, world)``
        when everything is in one NVLink domain."""
        self._check_initialized()
        scaleout_ranks, scaleup_ranks = self._lanes(0).logical_domain
        return scaleout_ranks, scaleup_ranks

    # ==============================
    # Attention side
    # ==============================

    def send_attn_output(
        self,
        hidden_states: torch.Tensor,
        context: AFDTransferContext,
        *,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        """Dispatch each token to the FFN ranks owning its top-k experts.

        Args:
            hidden_states: ``[tokens, hidden]`` BF16 Attention output.
            context: Transfer context; ``metadata.stage_idx`` selects the lane
                (inside a vLLM DBO micro-batch thread, its micro-batch id does).
            topk_ids: ``[tokens, top_k]`` real expert ids. Required: routing
                runs on the Attention side with this connector.
            topk_weights: ``[tokens, top_k]`` routing weights. Required.
        """
        self._check_initialized()
        if topk_ids is None or topk_weights is None:
            raise ValueError("DeepEPM2NAFDConnector needs topk_ids and topk_weights")
        if not context.metadata.validate_tensor_shape(tuple(hidden_states.shape)):
            raise ValueError(
                f"hidden_states shape {tuple(hidden_states.shape)} does not match "
                f"{context.metadata.total_tokens} tokens"
            )
        torch.ops.vllm.afd_deepep_m2n_dispatch(
            hidden_states,
            topk_ids,
            topk_weights,
            self._op_id,
            context.metadata.stage_idx,
        )

    def recv_ffn_output(
        self,
        ref_tensor: torch.Tensor,
        ubatch_idx: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Combine into ``ref_tensor``: ``sum_k weight_k * expert_k(token)``."""
        self._check_initialized()
        torch.ops.vllm.afd_deepep_m2n_combine(ref_tensor, self._op_id, ubatch_idx)
        return ref_tensor

    def dispatch_attention(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        stage_idx: int,
    ) -> None:
        """Eager body of the dispatch custom op (runs on the stage's lane)."""
        self._check_initialized()
        lane, plan = self._lanes(stage_idx), self._stage_plan(stage_idx)
        lane_stream = self._lane_stream(stage_idx)
        self._fork_to(lane_stream)
        with torch.cuda.stream(lane_stream):
            x, x_scale = hidden_states, None
            if self.is_fp8_payload:
                x, x_scale = per_token_group_quant_fp8(
                    hidden_states, FP8_GROUP_SIZE, use_ue8m0=self.fp8_ue8m0_scales
                )
            # The transport takes exact dtypes and contiguous tensors; the lane
            # raises if the stage's previous exchange was not collected.
            lane.source_dispatch(
                x.contiguous(),
                topk_ids.to(lane.topk_idx_dtype).contiguous(),
                topk_weights.float().contiguous(),
                x_scale,
                bucket=plan.bucket,
                read_host_counts=plan.do_cpu_sync,
            )
        _keep_alive_on(lane_stream, hidden_states, topk_ids, topk_weights)

    def combine_attention(self, out: torch.Tensor, stage_idx: int) -> None:
        """Eager body of the combine custom op: lane combine, then copy to out."""
        self._check_initialized()
        lane_stream = self._lane_stream(stage_idx)
        with torch.cuda.stream(lane_stream):
            combined = self._lanes(stage_idx).source_collect()
        if combined.shape != out.shape:
            raise RuntimeError(
                f"combined shape {tuple(combined.shape)} != out {tuple(out.shape)}"
            )
        current = torch.cuda.current_stream(self.device)
        if lane_stream != current:
            current.wait_stream(lane_stream)
            _keep_alive_on(current, combined)
        out.copy_(combined)

    # ==============================
    # FFN side
    # ==============================

    def recv_attn_output(
        self,
        ubatch_idx: int = 0,
        **kwargs: Any,
    ) -> AFDA2FTransferPayload:
        """Dispatch with no tokens; return the rows routed to local experts.

        The dispatch runs on the stage's lane; ``run_experts`` waits for it, so
        a later lane's dispatch can overlap this lane's experts. The lane does
        not wait for the caller's stream: its inputs are empty, and this
        lane's previous combine, which waits for the experts that read the
        lane's last rows, is ahead of it on the lane (see _join_step). The
        same order lets the rows stay in the lane's allocator pool (see the
        class docstring).
        """
        self._check_initialized()
        lane, plan = self._lanes(ubatch_idx), self._stage_plan(ubatch_idx)
        lane_stream = self._lane_stream(ubatch_idx)
        self._join_step(ubatch_idx, lane_stream)
        with torch.cuda.stream(lane_stream):
            result = lane.worker_receive(
                bucket=plan.bucket, read_host_counts=plan.do_cpu_sync
            )
            ready_event = torch.cuda.Event()
            ready_event.record(lane_stream)
        state = DeepEPM2NTransferState(
            handle=result.handle,
            recv_topk_weights=result.recv_topk_weights,
            recv_count_psum=result.recv_count_psum,
            recv_counts_host=result.recv_counts_host,
            recv_scale=result.recv_scale,
            lane=ubatch_idx,
            ready_event=ready_event,
        )
        metadata = AFDTransferMetadata.create_ffn_metadata(
            layer_idx=0,
            stage_idx=ubatch_idx,
            seq_lens=[result.handle.recv_shape[0]],
        )
        return AFDA2FTransferPayload(
            hidden_states=result.recv_x,
            context=AFDTransferContext(metadata=metadata, states=state),
        )

    def run_experts(
        self, payload: AFDA2FTransferPayload, weights: LocalExpertWeights
    ) -> torch.Tensor:
        """MoE FFN on received rows: top-k weighted local-expert outputs."""
        self._check_initialized()
        if self.experts is None:
            raise RuntimeError("run_experts is only available on FFN ranks")
        state = self._transfer_state(payload.context)
        current = torch.cuda.current_stream(self.device)
        current.wait_event(state.ready_event)
        if self._handoff_capturing():
            self._gate_on_other_lanes_combine(state.lane, current)
        # In the lane's pool, like the rows (see the class docstring).
        with torch.cuda.stream(self._lane_stream(state.lane)):
            out = torch.empty(
                payload.hidden_states.shape, dtype=torch.bfloat16, device=self.device
            )
        out = self.experts(
            payload.hidden_states,
            state.recv_scale,
            state.recv_topk_weights,
            state.recv_count_psum,
            weights,
            out=out,
        )
        if self.lane_streams:
            experts_done = torch.cuda.Event()
            experts_done.record(current)
            state.experts_done = experts_done
        return out

    def send_ffn_output(
        self,
        ffn_output: torch.Tensor,
        context: AFDTransferContext,
        **kwargs: Any,
    ) -> None:
        """Combine on the lane: send each weighted row back to its token's rank.

        The lane waits only for this lane's experts (``run_experts``), not for
        other lanes' experts queued after them on the caller's stream; under
        DBO that wait would hold the other micro-batch's Attention.
        """
        self._check_initialized()
        state = self._transfer_state(context)
        lane_stream = self._lane_stream(state.lane)
        if state.experts_done is not None and lane_stream != torch.cuda.current_stream(
            self.device
        ):
            lane_stream.wait_event(state.experts_done)
            self._lanes_joined.add(state.lane)
        else:
            # Output not produced by run_experts: order after everything.
            self._fork_to(lane_stream)
        _keep_alive_on(lane_stream, ffn_output)
        lane = self._lanes(state.lane)
        with torch.cuda.stream(lane_stream):
            lane.worker_reply(ffn_output.contiguous(), state.handle)
            done = torch.cuda.Event()
            done.record(lane_stream)
        self._lane_done[state.lane] = done
        if self._handoff_capturing():
            self._note_combine_kernel(state.lane, lane, state.handle)

    def synchronize_lanes(self) -> None:
        """Make the caller's stream wait for every lane's outstanding combine.

        FFN ranks call this once per step (and before ending a CUDA-graph
        capture, which requires all forked streams to rejoin).
        """
        current = torch.cuda.current_stream(self.device)
        for done in self._lane_done.values():
            current.wait_event(done)
        self._lane_done.clear()
        self._reset_step_fork()
        self._end_handoff_step()

    # ==============================
    # FFN combine SM handoff (combine_sm_handoff)
    # ==============================

    @property
    def combine_sm_handoff(self) -> bool:
        """Whether captured FFN steps hand SMs to each combine first; the
        routed runner then issues each lane's combine right after its experts
        while capturing (D0 E0 C0 D1 E1 C1 per layer)."""
        return self._combine_sm_handoff

    def _init_combine_sm_handoff(self) -> None:
        """FFN init: enable the handoff where it applies.

        It needs a second lane, whose next expert pass is what a combine hands
        SMs to, and one NVLink domain, where afdEP-comm's FFN combine is one
        cooperative kernel (several domains append a completion kernel).
        """
        if not self.config.combine_sm_handoff:
            return
        if not isinstance(self._lanes(0), CombineStreamLane):
            logger.warning(
                "DeepEP M2N combine_sm_handoff needs a transport whose lanes "
                "expose the combine's stream; transport %r does not, so it "
                "stays off",
                self.config.transport,
            )
            return
        scaleout_ranks, _ = self._lanes(0).logical_domain
        if self.num_lanes != MAX_LANES or scaleout_ranks != 1:
            logger.warning(
                "DeepEP M2N combine_sm_handoff needs %d lanes (DBO) in one NVLink "
                "domain; this deployment has %d lane(s) in %d domain(s), so it "
                "stays off",
                MAX_LANES,
                self.num_lanes,
                scaleout_ranks,
            )
            return
        # Allocated outside any capture: the caching allocator cannot run on
        # a stream while an annotated edge is pending (see capture_edges).
        self._handoff_gate = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self._combine_sm_handoff = True
        logger.info("DeepEP M2N combine_sm_handoff is on for captured FFN steps")

    def _handoff_capturing(self) -> bool:
        return self._combine_sm_handoff and torch.cuda.is_current_stream_capturing()

    def _note_combine_kernel(
        self, lane_idx: int, lane: M2NLane[Any], handle: M2NDispatchHandle
    ) -> None:
        """Keep the kernel node of the combine ``worker_reply`` just captured.

        In one NVLink domain afdEP-comm's FFN combine is one cooperative
        kernel of ``num_sms`` blocks, the last node on the lane's
        communication stream (``CombineStreamLane``, ``CombineGridHandle``).
        Anything else (another afdEP-comm version or transport) is skipped.
        """
        num_sms = handle.num_sms if isinstance(handle, CombineGridHandle) else 0
        node = None
        if num_sms > 0 and isinstance(lane, CombineStreamLane):
            node = capture_edges.launched_kernel(lane.comm_stream, grid_x=num_sms)
        if node is None:
            self._pending_combine = None
            self._handoff_skipped += 1
            logger.warning_once(
                "DeepEP M2N combine_sm_handoff: the combine is not one %d-block "
                "kernel on the lane's communication stream; expert passes after "
                "it start without waiting for it",
                num_sms,
            )
            return
        self._pending_combine = (lane_idx, node)

    def _gate_on_other_lanes_combine(
        self, lane_idx: int, current: torch.cuda.Stream
    ) -> None:
        """Start this lane's expert pass only once the other lane's combine runs.

        Under DBO the combine and the other lane's next expert pass become
        ready together, when the expert pass before them ends. The combine is
        high priority but cooperative, so it waits for free SMs, while the
        expert pass on the caller's stream fills every SM with persistent
        DeepGEMM blocks first; the combine then waits for the whole pass. With
        a launch-started edge from the combine kernel, the expert pass starts
        on the SMs the combine leaves and takes the rest when it exits. The
        caller has already joined this lane's rows (``ready_event``), so the
        expert kernels follow both.
        """
        pending, self._pending_combine = self._pending_combine, None
        if pending is None or pending[0] == lane_idx:
            return
        assert self._handoff_gate is not None
        capture_edges.gate_on_launch_started(current, pending[1], self._handoff_gate)
        self._handoff_edges += 1

    def _end_handoff_step(self) -> None:
        """At a step's end no combine carries over; report a captured step."""
        self._pending_combine = None
        if not (self._handoff_edges or self._handoff_skipped):
            return
        logger.info_once(
            "DeepEP M2N combine_sm_handoff: first captured FFN graph gates %d "
            "expert passes on the other lane's combine, %d combines skipped",
            self._handoff_edges,
            self._handoff_skipped,
        )
        logger.debug(
            "DeepEP M2N combine_sm_handoff: %d expert passes gated, %d combines "
            "skipped in this graph",
            self._handoff_edges,
            self._handoff_skipped,
        )
        self._handoff_edges = self._handoff_skipped = 0

    # ==============================
    # Internals
    # ==============================

    def _stage_plan(self, stage_idx: int) -> StagePlan:
        plan = self.stage_plans.get(stage_idx)
        if plan is None:
            raise RuntimeError(
                f"no plan for stage {stage_idx}; call "
                "control_plane.update_state_from_dp_metadata first"
            )
        return plan

    def _lanes(self, stage_idx: int) -> M2NLane[Any]:
        num_lanes = 0 if self.lanes is None else len(self.lanes)
        if self.lanes is None or not 0 <= stage_idx < num_lanes:
            raise RuntimeError(f"stage {stage_idx} has no lane ({num_lanes})")
        return self.lanes[stage_idx]

    def _lane_stream(self, stage_idx: int) -> torch.cuda.Stream:
        self._lanes(stage_idx)
        if not self.lane_streams:
            return torch.cuda.current_stream(self.device)
        return self.lane_streams[stage_idx]

    def _fork_to(self, lane_stream: torch.cuda.Stream) -> None:
        """Order ``lane_stream`` after the caller's work (no-op for one lane)."""
        current = torch.cuda.current_stream(self.device)
        if lane_stream != current:
            lane_stream.wait_stream(current)

    def _join_step(self, lane: int, lane_stream: torch.cuda.Stream) -> None:
        """Order ``lane_stream`` after the caller's work from before this step.

        The first FFN lane operation of a step records one event on the
        caller's stream, before any of the step's experts; each lane waits on
        it once. This orders the lane after the previous step and, while
        capturing, joins the lane to the capture. Later operations on the lane
        are ordered by the lane itself. A change of capture mode starts over.
        """
        current = torch.cuda.current_stream(self.device)
        if lane_stream == current:
            return
        capturing = torch.cuda.is_current_stream_capturing()
        if self._step_fork is not None and capturing != self._step_fork_capturing:
            self._reset_step_fork()
        if lane in self._lanes_joined:
            return
        if self._step_fork is None:
            self._step_fork = torch.cuda.Event()
            self._step_fork.record(current)
            self._step_fork_capturing = capturing
        lane_stream.wait_event(self._step_fork)
        self._lanes_joined.add(lane)

    def _reset_step_fork(self) -> None:
        self._step_fork = None
        self._step_fork_capturing = False
        self._lanes_joined.clear()

    def _precompile_dispatch_kernels(self) -> None:
        """Compile every eager dispatch/combine variant before serving.

        Collective: every rank runs one empty dispatch and combine per lane
        for each ``precompile_buckets`` pair, in the same order, so DeepEP's
        JIT builds them now instead of on the first step of each size. Graph
        buckets compile during CUDA-graph capture.
        """
        assert self.bucket_ladder is not None
        assert self.capacity_tokens_per_rank is not None
        buckets = precompile_buckets(
            self.bucket_ladder,
            self.capacity_tokens_per_rank,
            self.config.cpu_sync_min_tokens,
        )
        assert self.lanes is not None
        start = time.perf_counter()
        for lane in self.lanes:
            for bucket, do_cpu_sync in buckets:
                if self.is_ffn:
                    received = lane.worker_receive(
                        bucket=bucket, read_host_counts=do_cpu_sync
                    )
                    rows = torch.zeros(
                        received.handle.recv_shape, dtype=self.dtype, device=self.device
                    )
                    lane.worker_reply(rows, received.handle)
                else:
                    lane.source_dispatch(
                        *self._empty_source_tensors(lane),
                        bucket=bucket,
                        read_host_counts=do_cpu_sync,
                    )
                    lane.source_collect()
        torch.cuda.synchronize(self.device)
        logger.info(
            "DeepEP M2N precompiled %d dispatch buckets x %d lanes in %.1f s: %s",
            len(buckets),
            len(self.lanes),
            time.perf_counter() - start,
            buckets,
        )

    def _empty_source_tensors(
        self, lane: M2NLane[Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``source_dispatch`` inputs for an Attention rank that sends no tokens."""
        x = torch.empty(
            (0, self.hidden_size), dtype=self.payload_dtype, device=self.device
        )
        topk_ids = torch.empty(
            (0, self.top_k), dtype=lane.topk_idx_dtype, device=self.device
        )
        topk_weights = torch.empty(
            (0, self.top_k), dtype=torch.float32, device=self.device
        )
        x_scale = (
            torch.empty(
                (0, self.hidden_size // FP8_GROUP_SIZE),
                dtype=torch.float32,
                device=self.device,
            )
            if self.is_fp8_payload
            else None
        )
        return x, topk_ids, topk_weights, x_scale

    @staticmethod
    def _transfer_state(context: AFDTransferContext) -> DeepEPM2NTransferState:
        if not isinstance(context.states, DeepEPM2NTransferState):
            raise RuntimeError("context does not come from DeepEPM2N recv_attn_output")
        return context.states

    def _check_initialized(self) -> None:
        if not self._initialized:
            raise RuntimeError("DeepEPM2NAFDConnector is not initialized")


class DeepEPM2NAFDControlPlane(AFDControlPlane):
    """Per-step plan derivation plus payload delivery to every FFN rank."""

    def __init__(self, connector: DeepEPM2NAFDConnector) -> None:
        self.connector = connector
        self._closed = False

    def close(self) -> None:
        """Cancel a pending receive by aborting the connector's control group."""
        self._closed = True
        group = self.connector.group
        if group is not None:
            # A graceful shutdown would wait for the idle unmatched receive.
            # The group is the control plane's own, so the lanes keep theirs.
            _abort_process_group(group)
            self.connector.group = None

    def _check_closed(self) -> None:
        if self._closed:
            raise AFDControlPlaneClosedError("DeepEPM2N control plane is closed")

    def update_state_from_dp_metadata(self, payload: AFDControlPayload) -> None:
        connector = self.connector
        if len(payload.dp_metadata_list) > connector.num_lanes:
            raise ValueError(
                f"{len(payload.dp_metadata_list)} stages exceed "
                f"num_lanes={connector.num_lanes}"
            )
        graph_mode = payload.is_graph_capturing or payload.is_graph_replaying
        if (
            connector.attn_tp_size is None
            or connector.capacity_tokens_per_rank is None
            or connector.bucket_ladder is None
        ):
            raise RuntimeError("DeepEPM2N control plane used before the handshake")
        connector.stage_plans = {
            stage_idx: plan_stage(
                dp_metadata,
                attn_size=connector.attn_size,
                attn_tp_size=connector.attn_tp_size,
                capacity_tokens_per_rank=connector.capacity_tokens_per_rank,
                bucket_granularity=connector.config.bucket_granularity,
                graph_mode=graph_mode,
                bucket_ladder=connector.bucket_ladder,
                cpu_sync_min_tokens=connector.config.cpu_sync_min_tokens,
            )
            for stage_idx, dp_metadata in payload.dp_metadata_list.items()
        }

    def send_dp_metadata_list(self, payload: AFDControlPayload) -> None:
        connector = self.connector
        if connector.is_ffn or connector.role_rank != CONTROL_SENDER_ATTN_RANK:
            return
        if connector.group is None:
            raise RuntimeError("DeepEPM2N control plane is not initialized")
        send_control_payload(
            payload,
            dst=list(range(connector.ffn_size)),
            group=connector.group,
            device=connector.device,
        )

    def recv_dp_metadata_list(self) -> AFDControlPayload:
        connector = self.connector
        group = connector.group
        self._check_closed()
        if group is None:
            raise RuntimeError("DeepEPM2N control plane is not initialized")
        try:
            return recv_control_payload(
                src=connector.layout.world_rank("attention", CONTROL_SENDER_ATTN_RANK),
                group=group,
                device=connector.device,
                check_closed=self._check_closed,
            )
        except AFDControlPlaneClosedError:
            raise
        except Exception as error:
            # The abort fails the pending receive with an error that depends on
            # where the receive was (NCCL, or torch's lookup of the group).
            if self._closed:
                raise AFDControlPlaneClosedError(
                    "DeepEPM2N control plane is closed"
                ) from error
            raise
