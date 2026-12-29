# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepEP M2N AFD connector: expert-routed Attention <-> FFN transport.

Based on DeepEP and inspired by FastAFD adaptations. Routing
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
        returns the received rows; ``run_experts(payload, experts)`` runs
        the layer's experts (vLLM's kernel, see
        ``model_executor/ffn/gpu/routed_experts.py``) on them as
        ``RoutedRows``; ``send_ffn_output(out, ctx)`` combines. The FFN's
        experts set the receive layout after the weights load: expert-major
        (rows grouped per local expert, aligned to the kernel's M alignment)
        when every MoE layer reads the groups in place (vLLM's grouped
        DeepGEMM), else token-major (one row per token with its local expert
        ids, one reply row per token).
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
    binary-packed payload to every FFN rank over a dedicated CPU TCP channel
    (``TCP_NODELAY``), avoiding GPU HtoD/NCCL/sync overhead on the step
    boundary while supporting sub-millisecond local cancellation on shutdown.

Transport:
    Dispatch and combine run on the transport ``connector_extra_config``
    names (``transport``; see ``transport.py``), which builds one lane per
    in-flight micro-batch. Attention ranks call ``source_dispatch`` and
    ``source_collect``, FFN ranks ``worker_receive`` and ``worker_reply``.
    The default transport is afdEP-comm (``afdep_comm.py``); ``nccl``
    (``nccl.py``) moves the same rows with NCCL point-to-point transfers
    only, and ``nixl_afd`` (``nixl_afd.py``) with NIXL AFD. The connector
    module itself does not import any transport library.

Scope: BF16 or FP8 (block-128, fp32 scales, rounded to powers of two when
vLLM's quantization rounds them on the FFN) payload, chosen from the FFN's
experts kernels as vLLM's DeepEP V2 chooses its dispatch format; eager,
``torch.compile`` (dispatch/combine are custom ops) and CUDA graphs; up to
two lanes (DBO); one or several nodes (with afdEP-comm, ranks in different
NVLink domains use NCCL GIN over RDMA; see ``network.py``).
"""

from __future__ import annotations

import contextlib
import itertools
import os
import select
import socket
import struct
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import set_num_sms
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled

from afd_plugin.config import AFDConfig
from afd_plugin.connectors.base import (
    AFDControlPlane,
    AFDControlPlaneClosedError,
    AFDRoutedExpertsConnector,
    ConnectorExtraInfo,
)
from afd_plugin.connectors.gpu.deepep_m2n import capture_edges
from afd_plugin.connectors.gpu.deepep_m2n.layout import (
    ATTENTION_ROLE,
    FFN_ROLE,
    DeepEPM2NLayout,
    RankPlacement,
    TransportLayout,
    plan_transport_layout,
    role_world_layout,
)
from afd_plugin.connectors.gpu.deepep_m2n.network import (
    NetworkConfig,
    NetworkPlan,
    RankTopology,
    apply_gin_environment,
    discover_local_topology,
    flat_network_plan,
    plan_network,
)
from afd_plugin.connectors.gpu.deepep_m2n.transport import (
    DEFAULT_TRANSPORT,
    TRANSPORTS,
    AdaptiveNumSMsLane,
    CombineGridHandle,
    CombineStreamLane,
    LaneBuildContext,
    M2NDispatchHandle,
    M2NLane,
    M2NLanes,
    TokenCountsLane,
    TransportTraits,
    load_transport,
)
from afd_plugin.connectors.metadata import (
    BF16_PAYLOAD_FORMAT,
    FP8_BLOCK128_PAYLOAD_FORMAT,
    FP8_BLOCK_SIZE,
    FP8_DTYPE,
    AFDA2FTransferPayload,
    AFDControlPayload,
    AFDDPMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
    AFDTransferState,
    ExpertsSpec,
    LayerExperts,
    RoutedRows,
    pack_control_payload,
    unpack_control_payload,
)
from afd_plugin.distributed import init_afd_process_group

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# 3: ``transport`` must match on every rank.
# 4: the FFN reports an ExpertsSpec instead of expert tensors, and expert
# groups are no longer padded to a negotiated alignment.
# 5: ``receive_layout`` (token-major receive) must match on every rank.
# 6: the FFN's ExpertsSpec carries ``expert_alignment``; every rank adopts it
# for the expert-major receive layout.
# 7: the receive layout comes from the agreed ``expert_alignment``, not
# from ``receive_layout``.
# 8: the FFN runs each layer as vLLM's FusedMoEKernel on global expert ids and
# reports the one ``payload_format`` it takes (``fp8_use_ue8m0`` replaces
# ``fp8_scale_pow2``); the ``payload_format`` option is gone.
# 9: the control plane delivers binary-packed payloads over a dedicated CPU
# TCP channel instead of an NCCL process group.
# 10: the handshake includes ``num_sms_by_bucket`` so ranks agree on per-bucket
# transport SM counts.
PROTOCOL_VERSION = "deepep_m2n/10"
# Removed option: the wire format follows the FFN's experts kernels.
DEPRECATED_PAYLOAD_FORMAT_OPTION = "payload_format"
# ExpertsSpec.expert_alignment of experts that read no grouped rows: the
# token-major receive. Above it selects the expert-major receive.
DEFAULT_EXPERT_ALIGNMENT = 1
# vLLM's all2all backend on the FFN. The connector already moved the rows, so
# vLLM's own MoE all-to-all never runs; this backend allocates no buffers and
# keeps vLLM's DeepEP out of the process.
IDLE_ALL2ALL_BACKEND = "allgather_reducescatter"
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
# Control TCP framing: 4-byte little-endian body length + binary payload.
_CONTROL_FRAME_HEADER = struct.Struct("<I")
_CONTROL_FRAME_HEADER_BYTES = _CONTROL_FRAME_HEADER.size
_CONTROL_PEER_HELLO = struct.Struct("<I")
_CONTROL_PEER_HELLO_BYTES = _CONTROL_PEER_HELLO.size
_CONTROL_RECV_CHUNK_BYTES = 4096
_CONTROL_LISTEN_BACKLOG_MIN = 16
_TCP_QUICKACK: int | None = getattr(socket, "TCP_QUICKACK", None)
# Lanes = in-flight micro-batches (DBO uses two).
MAX_LANES = 2
# Highest CUDA stream priority so Attention-side dispatch preparation does not
# queue behind full-GPU Mixer/Shared kernels on the compute stream.
ATTENTION_LANE_STREAM_PRIORITY = -1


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
        num_lanes: In-flight micro-batches (one transport lane each). ``None``
            uses vLLM's micro-batch count: two under DBO, otherwise one
            (``resolve_num_lanes``).
        network: Fabric settings (GIN, hybrid mode, traffic class); see
            ``network.NetworkConfig``. NICs are NCCL's own per-GPU choice.
            Read by ``afdep`` only, as are ``num_sms`` and ``num_qps``:
            ``nccl`` and ``nixl_afd`` warn that they ignore them
            (``TransportTraits.ignored_options``).
        bucket_granularity: Dispatch bucket is rounded up to this multiple,
            then up to the next rung of the bucket ladder (``bucket_ladder``)
            or, above the ladder, to the capacity, so every step uses one of a
            few DeepEP kernel sets compiled at startup.
        num_sms: SMs DeepEP kernels use; ``0`` = a fixed fraction of the
            device's SMs (24 on H100).
        num_sms_by_bucket: Optional bucket-threshold table mapping a minimum
            dispatch bucket (tokens per Attention rank) to an explicit transport
            SM count (``0`` = transport default). For any bucket, the largest
            threshold ``<= bucket`` applies; smaller buckets fall back to
            ``num_sms``. Lets small buckets keep higher SM counts for low-latency
            collectives while large buckets trim transport SMs to reduce compute
            SM contention. ``afdep`` only.
        num_qps: RDMA queue pairs per DeepEP buffer; ``0`` = DeepEP's default.
        expert_num_sms: SMs vLLM's DeepGEMM kernels use on the FFN; ``0`` =
            all. DeepGEMM splits its tiles statically over a persistent grid,
            so a transport kernel of the other DBO lane holding even one SM
            delays a share of every overlapping GEMM. Size the grid to the SMs
            that transport leaves free while it waits. Must be even (DeepGEMM
            launches 2-CTA clusters). Needs DeepGEMM.
        cpu_timeout_s / gpu_timeout_s: DeepEP host-wait and kernel-spin
            timeouts.
        cpu_sync_min_tokens: Eager steps whose bucket is below this skip the
            host sync that reads receive counts; FFN ranks then allocate the
            worst-case receive size instead. ``0`` always syncs in eager mode.
        combine_sm_handoff: Experimental. FFN, CUDA graphs with two lanes
            (DBO), one NVLink domain: a lane's expert pass waits until every
            block of the other lane's preceding combine has started, so the
            combine can get its SMs before the experts kernel's grid takes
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
    network: NetworkConfig = field(default_factory=NetworkConfig)
    bucket_granularity: int = 1
    num_sms: int = 0
    num_sms_by_bucket: tuple[tuple[int, int], ...] = ()
    num_qps: int = 0
    expert_num_sms: int = 0
    cpu_timeout_s: int = DEFAULT_TIMEOUT_S
    gpu_timeout_s: int = DEFAULT_TIMEOUT_S
    cpu_sync_min_tokens: int = 0
    combine_sm_handoff: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> DeepEPM2NConfig:
        raw = dict(raw or {})
        if raw.pop(DEPRECATED_PAYLOAD_FORMAT_OPTION, None) is not None:
            logger.warning(
                "DeepEPM2NAFDConnector option %r is deprecated and ignored: the "
                "wire format follows the FFN's experts kernels, as vLLM's DeepEP "
                "V2 dispatch does; remove it from connector_extra_config",
                DEPRECATED_PAYLOAD_FORMAT_OPTION,
            )
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown DeepEPM2NAFDConnector options: {unknown}")
        raw["network"] = NetworkConfig.from_mapping(raw.get("network"))
        if "num_sms_by_bucket" in raw:
            raw["num_sms_by_bucket"] = _parse_num_sms_by_bucket(
                raw["num_sms_by_bucket"]
            )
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
        if self.bucket_granularity <= 0:
            raise ValueError("bucket_granularity must be positive")
        if self.num_sms < 0:
            raise ValueError("num_sms must be non-negative")
        seen_buckets: set[int] = set()
        prev_bucket = 0
        for min_bucket, sms in self.num_sms_by_bucket:
            if type(min_bucket) is not int or min_bucket <= 0:
                raise ValueError("num_sms_by_bucket keys must be positive integers")
            if type(sms) is not int or sms < 0:
                raise ValueError(
                    "num_sms_by_bucket values must be non-negative integers"
                )
            if min_bucket in seen_buckets or min_bucket <= prev_bucket:
                raise ValueError(
                    "num_sms_by_bucket entries must have unique ascending buckets"
                )
            seen_buckets.add(min_bucket)
            prev_bucket = min_bucket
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
        return {
            **asdict(self),
            "num_sms_by_bucket": {
                str(min_bucket): sms for min_bucket, sms in self.num_sms_by_bucket
            },
            "network": self.network.to_mapping(),
        }


def _parse_num_sms_by_bucket(
    raw: Any,
) -> tuple[tuple[int, int], ...]:
    if raw is None:
        return ()
    entries: list[tuple[int, int]] = []
    if isinstance(raw, Mapping):
        items: Iterable[tuple[Any, Any]] = raw.items()
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        items = []
        for entry in raw:
            if (
                not isinstance(entry, Sequence)
                or isinstance(entry, (str, bytes))
                or len(entry) != 2
            ):
                raise ValueError(
                    "num_sms_by_bucket must be a mapping of min_bucket -> num_sms"
                )
            items.append((entry[0], entry[1]))
    else:
        raise ValueError("num_sms_by_bucket must be a mapping of min_bucket -> num_sms")
    seen: set[int] = set()
    for raw_bucket, raw_sms in items:
        if isinstance(raw_bucket, bool) or isinstance(raw_sms, bool):
            raise ValueError("num_sms_by_bucket keys and values must be integers")
        try:
            min_bucket = int(raw_bucket)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"num_sms_by_bucket key {raw_bucket!r} is not an integer"
            ) from exc
        if type(raw_sms) is not int:
            raise ValueError(f"num_sms_by_bucket value {raw_sms!r} must be an integer")
        if min_bucket <= 0:
            raise ValueError("num_sms_by_bucket keys must be positive integers")
        if raw_sms < 0:
            raise ValueError("num_sms_by_bucket values must be non-negative integers")
        if min_bucket in seen:
            raise ValueError(f"duplicate num_sms_by_bucket key: {min_bucket}")
        seen.add(min_bucket)
        entries.append((min_bucket, raw_sms))
    entries.sort(key=lambda pair: pair[0])
    return tuple(entries)


def resolve_bucket_num_sms(
    bucket: int,
    default_num_sms: int,
    num_sms_by_bucket: Sequence[tuple[int, int]] = (),
) -> int:
    """Resolve the transport SM count for ``bucket`` (``0`` = transport default)."""
    resolved = default_num_sms
    for min_bucket, sms in num_sms_by_bucket:
        if bucket >= min_bucket:
            resolved = sms
        else:
            break
    return resolved


# Attention derives the capacity from its own vLLM config and the FFN adopts
# it in the handshake (the FFN does not know the Attention TP size). The lane
# count is derived on both roles and must match, so Attention and FFN must
# share the DBO setting.
def resolve_expert_hidden_size(text_config: Any) -> int:
    """Return the activation width exchanged with routed experts.

    Latent-MoE models (such as Mistral 5) project tokens into a narrower latent
    space before routed experts, so the transport sizes its buffers to
    ``moe_latent_size`` when set and falls back to ``hidden_size``.
    """
    latent_size = getattr(text_config, "moe_latent_size", None)
    if latent_size is not None:
        return int(latent_size)
    return int(text_config.hidden_size)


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
    num_sms: int = 0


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
    default_num_sms: int = 0,
    num_sms_by_bucket: Sequence[tuple[int, int]] = (),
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
        num_sms=resolve_bucket_num_sms(bucket, default_num_sms, num_sms_by_bucket),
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
    network_plan: NetworkPlan
    # Reported by Attention; FFN ranks adopt them.
    attn_tp_size: int
    capacity_tokens_per_rank: int
    bucket_ladder: tuple[int, ...]
    transport: TransportLayout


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
    }


def local_handshake_info(
    *,
    role: str,
    role_rank: int,
    world_rank: int,
    config: DeepEPM2NConfig,
    traits: TransportTraits,
    hidden_size: int,
    dtype: torch.dtype,
    num_experts: int,
    top_k: int,
    num_lanes: int,
    capacity_tokens_per_rank: int | None,
    bucket_ladder: Sequence[int] | None,
    attn_tp_size: int | None,
    compute_gate_on_attention: bool,
    ffn_deployment: dict[str, Any] | None,
    sm: tuple[int, int],
    topology: RankTopology,
) -> dict[str, Any]:
    """This rank's handshake record; ``validate_handshake`` compares them.

    ``traits`` are the selected transport's: a ``network`` setting it ignores
    is reported as the defaults, so ranks need not agree on it.
    """
    return {
        "protocol": PROTOCOL_VERSION,
        "role": role,
        "role_rank": role_rank,
        "world_rank": world_rank,
        "sm": list(sm),
        "transport": config.transport,
        "hidden_size": hidden_size,
        "dtype": str(dtype),
        "num_experts": num_experts,
        "top_k": top_k,
        "num_lanes": num_lanes,
        "capacity_tokens_per_rank": capacity_tokens_per_rank,
        "bucket_ladder": None if bucket_ladder is None else list(bucket_ladder),
        "bucket_granularity": config.bucket_granularity,
        "cpu_sync_min_tokens": config.cpu_sync_min_tokens,
        "num_sms_by_bucket": [list(pair) for pair in config.num_sms_by_bucket],
        "attn_tp_size": attn_tp_size,
        "compute_gate_on_attention": compute_gate_on_attention,
        "network": str(handshake_network(config, traits).to_mapping()),
        "ffn_deployment": ffn_deployment,
        "topology": topology.to_mapping(),
    }


_MUST_MATCH = (
    "protocol",
    "hidden_size",
    "dtype",
    "num_experts",
    "top_k",
    "num_lanes",
    "compute_gate_on_attention",
    "network",
    "bucket_granularity",
    "cpu_sync_min_tokens",
    "num_sms_by_bucket",
)


def _check_ffn_deployment(
    world_rank: int,
    deployment: dict[str, Any] | None,
    layout: DeepEPM2NLayout,
) -> None:
    """vLLM must place experts on FFN ranks exactly as DeepEP routes them.

    Otherwise rows reach a rank that holds other experts and the results are
    silently wrong. Every rank runs this, so Attention fails with the FFN.
    """
    if deployment is None:
        raise RuntimeError(f"FFN world rank {world_rank} sent no deployment info")
    expected = {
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
    if mismatches:
        required = {key: expected[key] for key in mismatches}
        raise RuntimeError(
            f"FFN world rank {world_rank} is deployed with {mismatches}; "
            f"DeepEP M2N needs {required}"
        )


def _require_match(infos: list[dict[str, Any]], key: str) -> None:
    values = {str(info[key]) for info in infos}
    if len(values) != 1:
        raise RuntimeError(f"ranks disagree on {key}: {sorted(values)}")


def validate_handshake(
    infos: list[dict[str, Any]],
    layout: DeepEPM2NLayout,
    network: NetworkConfig,
    traits: TransportTraits,
) -> HandshakeResult:
    """Fail fast, before any buffer allocation, if ranks disagree.

    ``traits`` are the selected transport's: its oldest GPU, and whether the
    ranks need NVLink placement or the transport takes the role world as is.
    """
    if len(infos) != layout.union_size:
        raise RuntimeError(
            f"handshake has {len(infos)} ranks, expected {layout.union_size}"
        )
    # Before the per-rank checks: each rank applies its own transport's
    # traits, so a transport mismatch would otherwise surface as a GPU
    # generation error on some ranks.
    _require_match(infos, "transport")
    for world_rank, info in enumerate(infos):
        expected_role = "ffn" if world_rank < layout.ffn_size else "attention"
        if info["world_rank"] != world_rank or info["role"] != expected_role:
            raise RuntimeError(
                f"world rank {world_rank} reported role={info['role']!r} "
                f"world_rank={info['world_rank']}, expected {expected_role!r}"
            )
        if tuple(info["sm"]) < traits.min_compute_capability:
            major, minor = traits.min_compute_capability
            raise RuntimeError(
                f"world rank {world_rank} has SM{info['sm'][0]}{info['sm'][1]}; "
                f"the transport needs SM{major}{minor} or newer"
            )
    for key in _MUST_MATCH:
        _require_match(infos, key)
    if not infos[0]["compute_gate_on_attention"]:
        raise RuntimeError(
            "DeepEP M2N routes tokens on Attention: set "
            "compute_gate_on_attention=true on both roles"
        )
    for world_rank, info in enumerate(infos[: layout.ffn_size]):
        _check_ffn_deployment(world_rank, info["ffn_deployment"], layout)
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
    transport, plan = _plan_transport(infos, layout, network, traits)
    return HandshakeResult(
        network_plan=plan,
        attn_tp_size=attn_tp_size,
        capacity_tokens_per_rank=int(capacities.pop()),
        bucket_ladder=ladders.pop() or (),
        transport=transport,
    )


def _plan_transport(
    infos: list[dict[str, Any]],
    layout: DeepEPM2NLayout,
    network: NetworkConfig,
    traits: TransportTraits,
) -> tuple[TransportLayout, NetworkPlan]:
    """The lanes' rank order and network plan; the same on every rank.

    A transport without NVLink placement takes the role world in any pod
    placement. Otherwise the network plan sees the ranks in the transport
    order the lanes will see.
    """
    if not traits.nvlink_placement:
        return (
            role_world_layout(layout.ffn_size, layout.attn_size),
            flat_network_plan(layout.union_size, network),
        )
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
    return transport, plan


def ignored_options(config: DeepEPM2NConfig, traits: TransportTraits) -> list[str]:
    """Options set away from their defaults that the transport does not read."""
    defaults = DeepEPM2NConfig()
    return sorted(
        name
        for name in traits.ignored_options
        if getattr(config, name) != getattr(defaults, name)
    )


def handshake_network(
    config: DeepEPM2NConfig, traits: TransportTraits
) -> NetworkConfig:
    """The network settings the handshake compares and plans with.

    The defaults when the transport ignores ``network``, so a setting it does
    not read neither fails the handshake nor sets the GIN environment.
    """
    return NetworkConfig() if "network" in traits.ignored_options else config.network


def local_model_info(
    moe_layer_indices: Sequence[int] | None,
    experts_spec: ExpertsSpec | None,
) -> dict[str, Any] | None:
    """What this rank loaded, in a picklable form; ``None`` if not reported."""
    if moe_layer_indices is None:
        return None
    return {
        "moe_layers": list(moe_layer_indices),
        "experts": None if experts_spec is None else experts_spec.to_mapping(),
    }


@dataclass(frozen=True)
class AgreedExperts:
    """What every rank adopts from the FFN ranks' ``ExpertsSpec``.

    Attributes:
        payload_format: The dispatch wire format the FFN's experts take.
        fp8_use_ue8m0: Attention quantizes the FP8 payload with scales
            rounded up to powers of two, as vLLM's quantization rounds them
            on the FFN.
        expert_alignment: Row alignment of each local expert's group.
        grouped_rows: Whether the FFN receives rows grouped per local expert
            (``do_expand=True``) rather than one row per token.
    """

    payload_format: str = BF16_PAYLOAD_FORMAT
    fp8_use_ue8m0: bool = False
    expert_alignment: int = DEFAULT_EXPERT_ALIGNMENT
    grouped_rows: bool = False


def validate_model_infos(
    infos: list[dict[str, Any] | None],
    layout: DeepEPM2NLayout,
) -> AgreedExperts:
    """After weights load, check what every rank actually holds.

    All ranks must run the same MoE layers (dispatch and combine are
    collectives issued once per MoE layer), and every FFN rank must hold
    exactly the experts DeepEP routes to it, with the same experts kernels on
    every FFN rank. Ranks that report
    nothing (``None``) are skipped; an FFN rank must report its experts once
    any rank reports.

    Returns:
        The wire format, the FP8 scale rounding and the expert group
        alignment the FFN's experts ask for (BF16 and token-major when no
        rank reports); every rank adopts them.
    """
    reported = [
        (world_rank, info) for world_rank, info in enumerate(infos) if info is not None
    ]
    if not reported:
        return AgreedExperts()
    layer_lists = {str(info["moe_layers"]) for _, info in reported}
    if len(layer_lists) != 1:
        raise RuntimeError(f"ranks disagree on MoE layers: {sorted(layer_lists)}")
    moe_layers = reported[0][1]["moe_layers"]
    specs = []
    for world_rank in range(layout.ffn_size):
        info = infos[world_rank]
        if info is None or info["experts"] is None:
            raise RuntimeError(f"FFN world rank {world_rank} reported no local experts")
        spec = info["experts"]
        expert_ids = spec["expert_ids"]
        if sorted(expert_ids) != sorted(moe_layers):
            raise RuntimeError(
                f"FFN world rank {world_rank} holds experts for layers "
                f"{sorted(expert_ids)}, expected MoE layers {moe_layers}"
            )
        expected_ids = list(layout.expert_range(world_rank))
        for layer_idx, ids in expert_ids.items():
            if ids != expected_ids:
                raise RuntimeError(
                    f"FFN world rank {world_rank} layer {layer_idx} holds experts "
                    f"{ids}, but DeepEP M2N routes experts "
                    f"[{expected_ids[0]}, {expected_ids[-1] + 1}) to it: use "
                    "linear expert placement with EP size = num_ffn_ranks"
                )
        specs.append(spec)
    kernels = {
        str(
            (
                spec["descriptor"],
                spec["payload_format"],
                spec["fp8_use_ue8m0"],
                spec["expert_alignment"],
                bool(
                    spec.get(
                        "grouped_rows",
                        int(spec["expert_alignment"]) > DEFAULT_EXPERT_ALIGNMENT,
                    )
                ),
            )
        )
        for spec in specs
    }
    if len(kernels) != 1:
        raise RuntimeError(f"FFN ranks run different experts: {sorted(kernels)}")
    alignment = int(specs[0]["expert_alignment"])
    if alignment < 1:
        raise RuntimeError(f"FFN experts ask for expert_alignment={alignment}")
    grouped_rows = bool(
        specs[0].get("grouped_rows", alignment > DEFAULT_EXPERT_ALIGNMENT)
    )
    if not grouped_rows and alignment > DEFAULT_EXPERT_ALIGNMENT:
        raise RuntimeError(
            f"FFN experts ask for non-grouped expert_alignment={alignment}"
        )
    return AgreedExperts(
        payload_format=str(specs[0]["payload_format"]),
        fp8_use_ue8m0=bool(specs[0]["fp8_use_ue8m0"]),
        expert_alignment=alignment,
        grouped_rows=grouped_rows,
    )


@dataclass(slots=True)
class DeepEPM2NTransferState(AFDTransferState):
    """FFN-side state from ``recv_attn_output`` needed by experts and combine."""

    handle: M2NDispatchHandle
    # Token-major: ``[rows, top_k]`` local expert ids (-1: elsewhere or
    # padding) and weights. Expert-major: no ids, ``[rows]`` weights.
    recv_topk_idx: torch.Tensor | None
    recv_topk_weights: torch.Tensor
    recv_count_psum: torch.Tensor
    recv_counts_host: list[int]
    # Device [1] int32 received tokens: token-major rows [0, count) are live.
    recv_token_count: torch.Tensor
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


def _combine_op_impl(
    ref_tensor: torch.Tensor, connector_id: int, stage_idx: int
) -> torch.Tensor:
    return _CONNECTORS[connector_id].combine_attention(
        ref_tensor, _live_stage_idx(stage_idx)
    )


def _combine_op_fake(
    ref_tensor: torch.Tensor, connector_id: int, stage_idx: int
) -> torch.Tensor:
    del connector_id, stage_idx
    return torch.empty_like(ref_tensor)


def _register_custom_ops() -> None:
    """Register the Attention-side ops once per process.

    Wrapping dispatch and combine in opaque custom ops keeps them intact under
    ``torch.compile``. ``hidden_states`` / ``ref_tensor`` are declared mutated
    so TorchInductor keeps dispatch and combine ordered even when a caller
    passes a distinct reference tensor, while combine returns the collected
    tensor directly without copying into ``ref_tensor``.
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
            mutates_args=["ref_tensor"],
            fake_impl=_combine_op_fake,
        )


def _use_token_counts(lane: M2NLane[Any], plan: StagePlan) -> None:
    """Hand an eager stage's per-rank token counts to a lane that sizes its
    transfers by them (``TokenCountsLane``); CUDA-graph stages keep the
    bucket, which is fixed per capture. Every rank plans the same stage."""
    if isinstance(lane, TokenCountsLane) and not plan.graph_mode:
        lane.use_token_counts(plan.tokens_per_attn_rank)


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
    ``synchronize_lanes``), so communication can overlap with local compute
    (DBO order ``D0 D1 C0 C1``, shared experts, or Mistral 5's Shortcut
    Attention/MoE overlap without DBO). Attention always creates a dedicated
    lane stream; single-lane FFN runs on the caller's stream to avoid fork/join
    cost.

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
    and network plan, post-load checks, CPU TCP control channel, then the
    lanes.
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
        self.hidden_size: int = resolve_expert_hidden_size(text_config)
        # vLLM resolves the HF field's spellings (Gemma 4: top_k_experts).
        self.top_k: int = vllm_config.model_config.get_num_experts_per_tok()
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
        # Agreed in init_afd_connector: the wire format the FFN's experts take
        # and the receive layout.
        self.payload_format = BF16_PAYLOAD_FORMAT
        self.is_fp8_payload = False
        self.payload_dtype = self.dtype
        self.expert_alignment = DEFAULT_EXPERT_ALIGNMENT
        self._grouped_rows = False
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
        self.bootstrap_group: dist.ProcessGroup | None = None
        # The lanes' group: the bootstrap group, or one in transport order.
        self.transport_group: dist.ProcessGroup | None = None
        self.transport: TransportLayout | None = None
        self.network_plan: NetworkPlan | None = None
        self._peer_hosts: tuple[str, ...] = ()
        self.lanes: M2NLanes[Any] | None = None
        self.lane_streams: list[torch.cuda.Stream] = []
        # Agreed in init_afd_connector: round FP8 payload scales to powers
        # of two, as vLLM's quantization does on the FFN.
        self.fp8_use_ue8m0 = False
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
        # Attention-side dispatch SM handoff: while capturing, gate caller
        # compute on the cooperative dispatch kernel's launch-started port so
        # large Mixer/Shared GEMMs do not starve dispatch.
        self._dispatch_sm_handoff = False
        self._dispatch_handoff_gate: torch.Tensor | None = None
        self._dispatch_handoff_edges = 0
        self._dispatch_handoff_skipped = 0
        self._op_id = next(_CONNECTOR_IDS)
        self._initialized = False
        self.control_plane: DeepEPM2NAFDControlPlane = DeepEPM2NAFDControlPlane(self)

    # ==============================
    # Lifecycle
    # ==============================

    def _handshake(self, traits: TransportTraits) -> None:
        """Collective: join the AFD world, check compatibility, plan the network.

        Uses gloo only. Sets the DeepEP environment the buffers read when
        ``init_afd_connector`` creates them. ``traits`` are the selected
        transport's.
        """
        self.bootstrap_group = init_afd_process_group(
            backend="gloo",
            init_method=self._rendezvous,
            world_size=self.layout.union_size,
            rank=self.world_rank,
            group_name=BOOTSTRAP_GROUP_NAME,
            timeout=self._timeout,
        )
        info = local_handshake_info(
            role=self.afd_config.role,
            role_rank=self.role_rank,
            world_rank=self.world_rank,
            config=self.config,
            traits=traits,
            hidden_size=self.hidden_size,
            dtype=self.dtype,
            num_experts=self.layout.num_experts,
            top_k=self.top_k,
            num_lanes=self.num_lanes,
            capacity_tokens_per_rank=self.capacity_tokens_per_rank,
            bucket_ladder=self.bucket_ladder,
            attn_tp_size=self.attn_tp_size,
            compute_gate_on_attention=self.afd_config.compute_gate_on_attention,
            ffn_deployment=(
                ffn_deployment_info(self.vllm_config) if self.is_ffn else None
            ),
            sm=torch.cuda.get_device_capability(self.device),
            topology=discover_local_topology(self.world_rank, self.device),
        )
        infos: list[dict[str, Any] | None] = [None] * self.layout.union_size
        dist.all_gather_object(infos, info, group=self.bootstrap_group)
        gathered_infos = [info for info in infos if info is not None]
        result = validate_handshake(
            gathered_infos,
            self.layout,
            handshake_network(self.config, traits),
            traits,
        )
        self._peer_hosts = tuple(
            str(item["topology"]["host"]) for item in gathered_infos
        )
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
        experts_spec: ExpertsSpec | None = None,
    ) -> None:
        """Collective: check what every rank loaded, then create buffers.

        Args:
            moe_layer_indices: MoE layers this rank's model runs, in order.
                ``None`` skips the post-load checks for this rank.
            experts_spec: FFN only: this rank's experts.
        """
        if self._initialized:
            return
        if experts_spec is not None and not self.is_ffn:
            raise ValueError("only FFN ranks hold local experts")
        if self.is_ffn and self.config.expert_num_sms:
            self._limit_expert_sms(self.config.expert_num_sms)
        if self.config.num_sms_by_bucket:
            device_sms = torch.cuda.get_device_properties(
                self.device
            ).multi_processor_count
            max_bucket_sms = max(sms for _, sms in self.config.num_sms_by_bucket)
            if max_bucket_sms > device_sms:
                raise ValueError(
                    f"num_sms_by_bucket max SM count {max_bucket_sms} exceeds "
                    f"the device's {device_sms} SMs"
                )
        torch.cuda.set_device(self.device)
        # Import the transport's library before any collective, so a missing
        # install fails here rather than after the peers built their groups.
        backend = load_transport(self.config.transport)
        unused = ignored_options(self.config, backend.traits)
        if unused:
            logger.warning(
                "DeepEP M2N transport %r ignores %s",
                self.config.transport,
                ", ".join(unused),
            )
        self._handshake(backend.traits)
        _register_custom_ops()
        assert self.bootstrap_group is not None and self.network_plan is not None
        assert self.capacity_tokens_per_rank is not None
        model_infos: list[dict[str, Any] | None] = [None] * self.layout.union_size
        dist.all_gather_object(
            model_infos,
            local_model_info(moe_layer_indices, experts_spec),
            group=self.bootstrap_group,
        )
        agreed = validate_model_infos(model_infos, self.layout)
        # Same infos on every rank: all agree on the wire and the layout
        # before the lanes are built.
        if (
            agreed.payload_format == FP8_BLOCK128_PAYLOAD_FORMAT
            and self.hidden_size % FP8_BLOCK_SIZE != 0
        ):
            raise ValueError(f"FP8 payload needs hidden_size % {FP8_BLOCK_SIZE} == 0")
        self.payload_format = agreed.payload_format
        self.is_fp8_payload = self.payload_format == FP8_BLOCK128_PAYLOAD_FORMAT
        self.payload_dtype = FP8_DTYPE if self.is_fp8_payload else self.dtype
        self.fp8_use_ue8m0 = self.is_fp8_payload and agreed.fp8_use_ue8m0
        # A transport that delivers only token rows overrides the experts'
        # preference for grouped rows; they then permute the rows themselves.
        grouped_receive = backend.traits.expert_major_receive
        self.expert_alignment = (
            agreed.expert_alignment if grouped_receive else DEFAULT_EXPERT_ALIGNMENT
        )
        self._grouped_rows = agreed.grouped_rows and grouped_receive
        if self.world_rank == 0:
            logger.info(
                "DeepEP M2N wire: %s%s; receive: %s",
                self.payload_format,
                ", UE8M0 scales" if self.fp8_use_ue8m0 else "",
                "do_expand=False (token-major)"
                if self.token_major
                else "do_expand=True (expert-major, expert_input_alignment="
                f"{self.expert_alignment})",
            )
        try:
            self.control_plane.connect(self.bootstrap_group)
            self.lanes = backend.build_lanes(self._lane_build_context())
            self._check_lane_roles()
            # Attention always uses a dedicated lane stream so single-lane
            # models that overlap remote routed experts with local Attention or
            # shared compute (e.g. Mistral 5 Shortcut MoE) do not serialize
            # dispatch/combine on the compute stream. Single-lane FFN keeps
            # running on the caller's stream to avoid fork/join cost.
            if self.num_lanes > 1 or not self.is_ffn:
                stream_kwargs = (
                    {"priority": ATTENTION_LANE_STREAM_PRIORITY}
                    if not self.is_ffn
                    else {}
                )
                self.lane_streams = [
                    torch.cuda.Stream(self.device, **stream_kwargs)
                    for _ in range(self.num_lanes)
                ]
            if self.is_ffn:
                self._init_combine_sm_handoff()
            else:
                self._init_dispatch_sm_handoff()
            self._precompile_dispatch_kernels()
        except Exception:
            self.close()
            raise
        _CONNECTORS[self._op_id] = self
        self._initialized = True

    def _limit_expert_sms(self, num_sms: int) -> None:
        """Size vLLM's DeepGEMM grid to leave the transport its SMs."""
        device_sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        if num_sms > device_sms:
            raise ValueError(
                f"expert_num_sms={num_sms} exceeds the device's {device_sms} SMs"
            )
        set_num_sms(num_sms)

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
            token_major=self.token_major,
            use_fp8_payload=self.is_fp8_payload,
            num_sms=self.config.num_sms,
            num_qps=self.config.num_qps,
            cpu_timeout_s=self.config.cpu_timeout_s,
            gpu_timeout_s=self.config.gpu_timeout_s,
            num_sms_by_bucket=self.config.num_sms_by_bucket,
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
        self._dispatch_sm_handoff = False
        self._dispatch_handoff_gate = None
        self._dispatch_handoff_edges = 0
        self._dispatch_handoff_skipped = 0
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def topk_idx_dtype(self) -> torch.dtype | None:
        """Expert-id dtype the transport lanes consume without casting."""
        if not self.lanes:
            return None
        return self.lanes[0].topk_idx_dtype

    @property
    def token_major(self) -> bool:
        """FFN receives one row per token with its local expert ids, not rows
        grouped per local expert."""
        return not (
            self._grouped_rows or self.expert_alignment > DEFAULT_EXPERT_ALIGNMENT
        )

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
        """Combine and return ``sum_k weight_k * expert_k(token)``."""
        self._check_initialized()
        return torch.ops.vllm.afd_deepep_m2n_combine(
            ref_tensor, self._op_id, ubatch_idx
        )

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
        _use_token_counts(lane, plan)
        with torch.cuda.stream(lane_stream):
            x, x_scale = hidden_states, None
            if self.is_fp8_payload:
                # vLLM's block-FP8 input quantization, as
                # moe_kernel_quantize_input runs it, with the FFN's rounding.
                x, x_scale = per_token_group_quant_fp8(
                    hidden_states, FP8_BLOCK_SIZE, use_ue8m0=self.fp8_use_ue8m0
                )
            lane_topk_ids = (
                topk_ids
                if topk_ids.dtype == lane.topk_idx_dtype
                else topk_ids.to(lane.topk_idx_dtype)
            )
            lane_topk_weights = (
                topk_weights
                if topk_weights.dtype == torch.float32
                else topk_weights.float()
            )
            # The transport takes exact dtypes and contiguous tensors; the lane
            # raises if the stage's previous exchange was not collected.
            self._select_lane_num_sms(lane, plan.num_sms)
            lane.source_dispatch(
                x.contiguous(),
                lane_topk_ids.contiguous(),
                lane_topk_weights.contiguous(),
                x_scale,
                bucket=plan.bucket,
                read_host_counts=plan.do_cpu_sync,
            )
        _keep_alive_on(lane_stream, hidden_states, topk_ids, topk_weights)
        if self._dispatch_handoff_capturing():
            self._gate_caller_on_dispatch(lane, expected_num_sms=plan.num_sms)

    def combine_attention(
        self, ref_tensor: torch.Tensor, stage_idx: int
    ) -> torch.Tensor:
        """Eager body of the combine custom op: defer launch, collect, return."""
        self._check_initialized()
        lane_stream = self._lane_stream(stage_idx)
        # Order combine after caller-stream compute so CUDA graph capture does
        # not start source_collect() right after dispatch and spin SMs while
        # Mixer/Shared Expert (or DBO's other micro-batch) are running.
        self._fork_to(lane_stream)
        with torch.cuda.stream(lane_stream):
            combined = self._lanes(stage_idx).source_collect()
        if combined.shape != ref_tensor.shape:
            raise RuntimeError(
                f"combined shape {tuple(combined.shape)} != "
                f"ref {tuple(ref_tensor.shape)}"
            )
        current = torch.cuda.current_stream(self.device)
        if lane_stream != current:
            current.wait_stream(lane_stream)
            _keep_alive_on(current, combined)
        # The nccl transport sums in fp32; the caller expects its own dtype, as
        # the op's fake impl declares.
        return combined.to(ref_tensor.dtype)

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
        _use_token_counts(lane, plan)
        with torch.cuda.stream(lane_stream):
            self._select_lane_num_sms(lane, plan.num_sms)
            result = lane.worker_receive(
                bucket=plan.bucket, read_host_counts=plan.do_cpu_sync
            )
            ready_event = torch.cuda.Event()
            ready_event.record(lane_stream)
        state = DeepEPM2NTransferState(
            handle=result.handle,
            recv_topk_idx=result.recv_topk_idx,
            recv_topk_weights=result.recv_topk_weights,
            recv_count_psum=result.recv_count_psum,
            recv_counts_host=result.recv_counts_host,
            recv_token_count=result.recv_token_count,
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

    @property
    def max_received_rows(self) -> tuple[int, int]:
        """FFN only: the largest ``(rows, top_k)`` of any ``RoutedRows``.

        Token-major: one row per received token, ``top_k`` routes.
        Expert-major: up to ``min(top_k, experts_per_rank)`` rows per token,
        one route each, plus each group's alignment padding.
        """
        self._check_initialized()
        if not self.is_ffn:
            raise RuntimeError("max_received_rows is only available on FFN ranks")
        assert self.capacity_tokens_per_rank is not None
        tokens = self.attn_size * self.capacity_tokens_per_rank
        if self.token_major:
            return tokens, self.top_k
        experts = self.layout.experts_per_rank
        alignment = self.expert_alignment
        # Every group may end with up to alignment - 1 padding rows.
        rows = tokens * min(self.top_k, experts) + (alignment - 1) * experts
        return -(-rows // alignment) * alignment, 1

    def run_experts(
        self, payload: AFDA2FTransferPayload, experts: LayerExperts
    ) -> torch.Tensor:
        """Run ``experts`` on the received rows; returns the weighted output.

        Token-major: one output row per token, its weighted sum over this
        rank's experts. Expert-major: one row per (token, local expert),
        given to the experts as group ends (``RoutedRows.expert_ends``).
        """
        self._check_initialized()
        if not self.is_ffn:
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
        experts(self._routed_rows(payload.hidden_states, state), out)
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
        """Combine on the lane: send each output row back to its token's rank.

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
    # Attention dispatch SM handoff
    # ==============================

    @property
    def dispatch_sm_handoff(self) -> bool:
        """Whether captured Attention steps hand SMs to dispatch before local
        compute starts."""
        return self._dispatch_sm_handoff

    def _init_dispatch_sm_handoff(self) -> None:
        """Attention init: enable dispatch launch-started handoff when the
        transport exposes ``comm_stream``.

        Works in both single-domain (one cooperative dispatch kernel at the
        capture tail) and multi-domain deployments (where afdEP-comm appends
        a 1-block completion kernel after the cooperative dispatch kernel).
        """
        if not isinstance(self._lanes(0), CombineStreamLane):
            return
        # Allocated outside any capture (see capture_edges).
        self._dispatch_handoff_gate = torch.zeros(
            (1,), dtype=torch.int32, device=self.device
        )
        self._dispatch_sm_handoff = True
        logger.info("DeepEP M2N Attention dispatch SM handoff is on for captured steps")

    def _dispatch_handoff_capturing(self) -> bool:
        return self._dispatch_sm_handoff and torch.cuda.is_current_stream_capturing()

    def _gate_caller_on_dispatch(
        self, lane: M2NLane[Any], *, expected_num_sms: int = 0
    ) -> None:
        """Start subsequent compute on the caller stream only once every block
        of the cooperative ``dispatch_impl`` kernel has begun running.

        Without this edge, a full-GPU Mixer/Shared GEMM on the caller stream
        can occupy almost every SM before ``dispatch_impl`` launches on
        ``comm_stream``, starving the cooperative dispatch until that GEMM
        drains.
        """
        node = None
        if isinstance(lane, CombineStreamLane):
            expected_grid = expected_num_sms or self.config.num_sms or None
            single_domain = (
                self.network_plan is not None and self.network_plan.num_domains == 1
            )
            node = capture_edges.launched_kernel(
                lane.comm_stream,
                grid_x=expected_grid,
                min_grid_x=2,
                max_predecessor_hops=0 if single_domain else 1,
            )
        if node is None:
            self._dispatch_handoff_skipped += 1
            logger.warning_once(
                "DeepEP M2N Attention dispatch SM handoff: dispatch did not "
                "capture as a single kernel on the lane's communication "
                "stream; local compute starts without waiting for it"
            )
            return
        assert self._dispatch_handoff_gate is not None
        current = torch.cuda.current_stream(self.device)
        capture_edges.gate_on_launch_started(current, node, self._dispatch_handoff_gate)
        self._dispatch_handoff_edges += 1
        logger.info_once(
            "DeepEP M2N Attention dispatch SM handoff: gating captured local "
            "compute on dispatch launch-started"
        )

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
        expert pass on the caller's stream fills every SM with the experts
        kernel's blocks first; the combine then waits for the whole pass. With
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

    def _routed_rows(
        self, x: torch.Tensor, state: DeepEPM2NTransferState
    ) -> RoutedRows:
        """The received rows as ``RoutedRows``, without copying them, with
        vLLM's DeepEP V2 receive metadata: the live-row prefix sum of a
        token-major receive, the group ends of an expert-major one."""
        if self.token_major:
            if state.recv_topk_idx is None:
                raise RuntimeError("token-major receive returned no expert ids")
            return RoutedRows(
                x=x,
                x_scale=state.recv_scale,
                topk_ids=state.recv_topk_idx,
                topk_weights=state.recv_topk_weights,
                # afdEP-comm reports the received total; a one-element prefix
                # sum carries it as vLLM's psum_recv_per_rank[-1].
                psum_recv_per_rank=state.recv_token_count,
            )
        num_rows = x.shape[0]
        topk_weights = state.recv_topk_weights[:num_rows].float().view(num_rows, 1)
        return RoutedRows(
            x=x,
            x_scale=state.recv_scale,
            topk_ids=None,
            topk_weights=topk_weights,
            expert_ends=state.recv_count_psum,
            expert_input_alignment=self.expert_alignment,
        )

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

    @staticmethod
    def _select_lane_num_sms(lane: M2NLane[Any], num_sms: int) -> None:
        if isinstance(lane, AdaptiveNumSMsLane):
            lane.select_num_sms(num_sms)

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
                bucket_num_sms = resolve_bucket_num_sms(
                    bucket, self.config.num_sms, self.config.num_sms_by_bucket
                )
                self._select_lane_num_sms(lane, bucket_num_sms)
                if self.is_ffn:
                    received = lane.worker_receive(
                        bucket=bucket, read_host_counts=do_cpu_sync
                    )
                    rows = torch.zeros(
                        received.handle.recv_shape,
                        dtype=self.dtype,
                        device=self.device,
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
                (0, self.hidden_size // FP8_BLOCK_SIZE),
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


def _configure_control_socket(sock: socket.socket) -> None:
    if sock.family in (socket.AF_INET, socket.AF_INET6):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def _enable_tcp_quickack(sock: socket.socket) -> None:
    if _TCP_QUICKACK is not None and sock.family in (socket.AF_INET, socket.AF_INET6):
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.IPPROTO_TCP, _TCP_QUICKACK, 1)


def _resolve_control_bind_address(
    rendezvous_host: str, rendezvous_port: int
) -> tuple[int, str, str]:
    """Return ``(address_family, bind_any, advertise_ip)`` reachable by peers."""
    if rendezvous_host in ("", "0.0.0.0"):
        return socket.AF_INET, "0.0.0.0", "127.0.0.1"
    if rendezvous_host == "::":
        return socket.AF_INET6, "::", "::1"
    infos = socket.getaddrinfo(
        rendezvous_host, rendezvous_port, type=socket.SOCK_STREAM
    )
    ipv4 = [entry for entry in infos if entry[0] == socket.AF_INET]
    family, _, _, _, sockaddr = ipv4[0] if ipv4 else infos[0]
    bind_any = "0.0.0.0" if family == socket.AF_INET else "::"
    peer_ip = str(sockaddr[0])
    with socket.socket(family, socket.SOCK_DGRAM) as probe:
        probe.connect(sockaddr)
        advertise_ip = str(probe.getsockname()[0])
    if advertise_ip in ("0.0.0.0", "::"):
        advertise_ip = peer_ip
    return int(family), bind_any, advertise_ip


def _recv_exact_with_timeout(sock: socket.socket, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = sock.recv(size - len(buf))
        if not chunk:
            raise RuntimeError("DeepEPM2N control handshake peer closed early")
        buf.extend(chunk)
    return bytes(buf)


def _close_socket_quietly(sock: socket.socket | None) -> None:
    if sock is None:
        return
    with contextlib.suppress(OSError):
        sock.close()


def _close_fd_quietly(fd: int | None) -> None:
    if fd is None:
        return
    with contextlib.suppress(OSError):
        os.close(fd)


class DeepEPM2NAFDControlPlane(AFDControlPlane):
    """Per-step plan derivation plus binary CPU TCP delivery to every FFN rank."""

    def __init__(self, connector: DeepEPM2NAFDConnector) -> None:
        self.connector = connector
        self._closed = False
        self._lock = threading.Lock()
        self._in_recv = 0
        self._send_socks: tuple[socket.socket, ...] | None = None
        self._recv_sock: socket.socket | None = None
        self._cancel_r: int | None = None
        self._cancel_w: int | None = None
        self._rx_buf = bytearray()

    def connect(self, bootstrap_group: dist.ProcessGroup) -> None:
        """Collective over ``bootstrap_group``: connect Attention 0 to all FFN ranks."""
        connector = self.connector
        timeout_s = connector._timeout.total_seconds()
        is_sender = (
            not connector.is_ffn and connector.role_rank == CONTROL_SENDER_ATTN_RANK
        )
        listen_sock: socket.socket | None = None
        local_endpoint: tuple[int, str, int] | None = None
        try:
            if is_sender:
                family, bind_any, advertise_ip = _resolve_control_bind_address(
                    connector.afd_config.host, connector.afd_config.port
                )
                listen_sock = socket.socket(family, socket.SOCK_STREAM)
                listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listen_sock.bind((bind_any, 0))
                listen_sock.listen(max(connector.ffn_size, _CONTROL_LISTEN_BACKLOG_MIN))
                listen_sock.settimeout(timeout_s)
                listen_port = int(listen_sock.getsockname()[1])
                local_endpoint = (family, advertise_ip, listen_port)

            endpoints: list[tuple[int, str, int] | None] = [
                None
            ] * connector.layout.union_size
            dist.all_gather_object(endpoints, local_endpoint, group=bootstrap_group)
            sender_world = connector.layout.world_rank(
                "attention", CONTROL_SENDER_ATTN_RANK
            )
            endpoint = endpoints[sender_world]
            if endpoint is None:
                raise RuntimeError(
                    "Attention rank 0 did not publish a control-plane endpoint"
                )
            family, host_ip, port = endpoint

            if is_sender:
                assert listen_sock is not None
                accepted: list[tuple[int, socket.socket]] = []
                try:
                    for _ in range(connector.ffn_size):
                        peer_sock, _ = listen_sock.accept()
                        peer_sock.settimeout(timeout_s)
                        _configure_control_socket(peer_sock)
                        (ffn_role_rank,) = _CONTROL_PEER_HELLO.unpack(
                            _recv_exact_with_timeout(
                                peer_sock, _CONTROL_PEER_HELLO_BYTES
                            )
                        )
                        peer_sock.settimeout(None)
                        accepted.append((ffn_role_rank, peer_sock))
                except Exception:
                    for _, peer_sock in accepted:
                        _close_socket_quietly(peer_sock)
                    raise
                sender_host = (
                    connector._peer_hosts[sender_world]
                    if sender_world < len(connector._peer_hosts)
                    else ""
                )

                def _send_priority(item: tuple[int, socket.socket]) -> tuple[int, int]:
                    ffn_rank = item[0]
                    peer_host = (
                        connector._peer_hosts[ffn_rank]
                        if ffn_rank < len(connector._peer_hosts)
                        else ""
                    )
                    # Dispatch remote-node TCP packets first while they traverse
                    # the NIC, then local loopback FFN peers.
                    is_local = int(bool(sender_host) and peer_host == sender_host)
                    return (is_local, ffn_rank)

                accepted.sort(key=_send_priority)
                with self._lock:
                    self._send_socks = tuple(sock for _, sock in accepted)
            elif connector.is_ffn:
                client = socket.socket(family, socket.SOCK_STREAM)
                try:
                    client.settimeout(timeout_s)
                    client.connect((host_ip, port))
                    _configure_control_socket(client)
                    client.sendall(_CONTROL_PEER_HELLO.pack(connector.role_rank))
                    client.settimeout(None)
                    _enable_tcp_quickack(client)
                except Exception:
                    _close_socket_quietly(client)
                    raise
                self._attach_recv_socket(client)
        finally:
            _close_socket_quietly(listen_sock)

    def _attach_send_sockets(self, socks: Sequence[socket.socket]) -> None:
        for sock in socks:
            _configure_control_socket(sock)
        with self._lock:
            self._send_socks = tuple(socks)

    def _attach_recv_socket(self, sock: socket.socket) -> None:
        _configure_control_socket(sock)
        cancel_r, cancel_w = os.pipe()
        with self._lock:
            self._recv_sock = sock
            self._cancel_r = cancel_r
            self._cancel_w = cancel_w
            self._rx_buf.clear()

    def _release_resources_locked(self) -> None:
        send_socks, self._send_socks = self._send_socks, None
        recv_sock, self._recv_sock = self._recv_sock, None
        cancel_r, self._cancel_r = self._cancel_r, None
        cancel_w, self._cancel_w = self._cancel_w, None
        self._rx_buf.clear()
        if send_socks is not None:
            for sock in send_socks:
                _close_socket_quietly(sock)
        _close_socket_quietly(recv_sock)
        _close_fd_quietly(cancel_r)
        _close_fd_quietly(cancel_w)

    def close(self) -> None:
        """Cancel a pending receive via the wakeup pipe and release TCP sockets."""
        with self._lock:
            self._closed = True
            cancel_w = self._cancel_w
            recv_sock = self._recv_sock
            in_recv = self._in_recv
            if in_recv == 0:
                self._release_resources_locked()
                return
        if cancel_w is not None:
            with contextlib.suppress(OSError):
                os.write(cancel_w, b"\x01")
        if recv_sock is not None:
            with contextlib.suppress(OSError):
                recv_sock.shutdown(socket.SHUT_RDWR)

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
                default_num_sms=connector.config.num_sms,
                num_sms_by_bucket=connector.config.num_sms_by_bucket,
            )
            for stage_idx, dp_metadata in payload.dp_metadata_list.items()
        }

    def send_dp_metadata_list(self, payload: AFDControlPayload) -> None:
        connector = self.connector
        if connector.is_ffn or connector.role_rank != CONTROL_SENDER_ATTN_RANK:
            return
        send_socks = self._send_socks
        if send_socks is None:
            raise RuntimeError("DeepEPM2N control plane is not initialized")
        body = pack_control_payload(payload)
        frame = _CONTROL_FRAME_HEADER.pack(len(body)) + body
        for sock in send_socks:
            sock.sendall(frame)

    def recv_dp_metadata_list(self) -> AFDControlPayload:
        with self._lock:
            self._check_closed()
            sock = self._recv_sock
            cancel_r = self._cancel_r
            if sock is None or cancel_r is None:
                raise RuntimeError("DeepEPM2N control plane is not initialized")
            self._in_recv += 1
        try:
            while True:
                self._check_closed()
                if len(self._rx_buf) >= _CONTROL_FRAME_HEADER_BYTES:
                    (body_len,) = _CONTROL_FRAME_HEADER.unpack_from(self._rx_buf, 0)
                    frame_len = _CONTROL_FRAME_HEADER_BYTES + body_len
                    if len(self._rx_buf) >= frame_len:
                        body = bytes(
                            self._rx_buf[_CONTROL_FRAME_HEADER_BYTES:frame_len]
                        )
                        del self._rx_buf[:frame_len]
                        return unpack_control_payload(body)
                readable, _, _ = select.select([sock, cancel_r], [], [])
                if cancel_r in readable or self._closed:
                    raise AFDControlPlaneClosedError(
                        "DeepEPM2N control plane is closed"
                    )
                chunk = sock.recv(_CONTROL_RECV_CHUNK_BYTES)
                if not chunk:
                    if self._closed:
                        raise AFDControlPlaneClosedError(
                            "DeepEPM2N control plane is closed"
                        )
                    raise RuntimeError(
                        "DeepEPM2N control plane peer closed the connection"
                    )
                _enable_tcp_quickack(sock)
                self._rx_buf.extend(chunk)
        except AFDControlPlaneClosedError:
            raise
        except Exception as error:
            if self._closed:
                raise AFDControlPlaneClosedError(
                    "DeepEPM2N control plane is closed"
                ) from error
            raise
        finally:
            with self._lock:
                self._in_recv -= 1
                if self._closed and self._in_recv == 0:
                    self._release_resources_locked()
