# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD metadata objects shared by runtime classes and model wrappers."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
from vllm.forward_context import DPMetadata

if TYPE_CHECKING:
    from torch.distributed.distributed_c10d import ProcessGroup

    from afd_plugin.connectors.base import AFDConnectorBase

FP8_DTYPE = torch.float8_e4m3fn


@dataclass(slots=True)
class AFDDPMetadata:
    """Serializable DPMetadata-compatible payload for AFD control traffic."""

    num_tokens_across_dp_cpu: torch.Tensor
    max_tokens_across_dp_cpu: torch.Tensor | None = None
    local_sizes: list[int] | None = None

    def __post_init__(self) -> None:
        self.num_tokens_across_dp_cpu = torch.as_tensor(
            self.num_tokens_across_dp_cpu,
            dtype=torch.int32,
            device="cpu",
        )
        if self.max_tokens_across_dp_cpu is None:
            self.max_tokens_across_dp_cpu = self.num_tokens_across_dp_cpu.max()
        else:
            self.max_tokens_across_dp_cpu = torch.as_tensor(
                self.max_tokens_across_dp_cpu,
                dtype=torch.int32,
                device="cpu",
            )

    @contextmanager
    def sp_local_sizes(
        self,
        sequence_parallel_size: int,
        pcp_size: int = 1,
        use_ep: bool = False,
    ) -> Generator[list[int]]:
        num_tokens = self.num_tokens_across_dp_cpu
        if pcp_size > 1:
            num_tokens = (
                num_tokens.repeat_interleave(pcp_size)
                if use_ep
                else num_tokens * pcp_size
            )
        local_sizes: list[int] = (
            ((num_tokens + sequence_parallel_size - 1) // sequence_parallel_size)
            .repeat_interleave(sequence_parallel_size)
            .tolist()
        )
        self.local_sizes = local_sizes
        try:
            yield local_sizes
        finally:
            self.local_sizes = None

    def get_chunk_sizes_across_dp_rank(self) -> list[int] | None:
        return self.local_sizes

    def cu_tokens_across_sp(self, sp_size: int) -> torch.Tensor:
        num_tokens = self.num_tokens_across_dp_cpu
        num_tokens_across_sp_cpu = (num_tokens - 1 + sp_size) // sp_size
        num_tokens_across_sp_cpu = num_tokens_across_sp_cpu.repeat_interleave(
            sp_size,
        )
        return torch.cumsum(num_tokens_across_sp_cpu, dim=0)

    @contextmanager
    def chunked_sizes(
        self,
        sequence_parallel_size: int,
        max_chunk_size_per_rank: int,
        chunk_idx: int,
    ) -> Generator[list[int]]:
        sp_tokens = (
            (
                (self.num_tokens_across_dp_cpu + sequence_parallel_size - 1)
                // sequence_parallel_size
            )
            .repeat_interleave(sequence_parallel_size)
            .tolist()
        )
        self.local_sizes = [
            max(
                1,
                min(
                    max_chunk_size_per_rank,
                    size - max_chunk_size_per_rank * chunk_idx,
                ),
            )
            for size in sp_tokens
        ]
        try:
            yield self.local_sizes
        finally:
            self.local_sizes = None


AFDSingleDPMetadata = AFDDPMetadata


@dataclass(slots=True)
class AFDControlPayload:
    """Structured DP metadata control-plane payload.

    This object is the envelope used by connector control-plane methods:
    ``update_state_from_dp_metadata()``, ``send_dp_metadata_list()``, and
    ``recv_dp_metadata_list()``.

    Attributes:
        dp_metadata_list: Mapping from stage or ubatch index to DP token
            metadata. Values are normalized to ``AFDDPMetadata`` in
            ``__post_init__`` so connector implementations can rely on a stable
            plugin-owned representation instead of vLLM-internal DP metadata
            objects.
        is_graph_capturing: Whether the Attention side is currently executing
            a graph-capture path. Connectors use this to decide how to prepare
            local buffers or backend state before data-path operations.
        is_warmup: Whether the payload belongs to a warmup step. This is
            separate from graph capture because warmup may prepare state without
            representing a real serving step.
        is_graph_replaying: Whether the Attention side is currently replaying a
            captured graph for this step. FFN may replay only when this is True
            and a matching local graph exists.
        is_profile: Whether the payload belongs to an initial memory-profile
            forward. NPU FFN workers use this to preserve Ascend's balanced
            dummy MoE routing in the split-process AFD execution model.
        quant_mode: The A2E transport quantization mode the Attention role is
            configured with. The mode decides the packet layout and the
            activation width, so the FFN role compares it with its own before
            the first transfer and refuses a mismatched pair. A peer that does
            not declare a mode is treated as ``0``.
    """

    dp_metadata_list: dict[int, AFDDPMetadata]
    is_graph_capturing: bool
    is_warmup: bool
    is_graph_replaying: bool = False
    is_profile: bool = False
    quant_mode: int = 0

    def __post_init__(self) -> None:
        self.dp_metadata_list = {
            # stage_idx: _ensure_afd_dp_metadata(dp_metadata)
            stage_idx: AFDDPMetadata(
                num_tokens_across_dp_cpu=dp_metadata.num_tokens_across_dp_cpu,
            )
            if isinstance(dp_metadata, DPMetadata)
            else dp_metadata
            for stage_idx, dp_metadata in self.dp_metadata_list.items()
        }


@dataclass(slots=True)
class AFDTransferState:
    """Base class for backend-specific connector transfer state.

    Backends subclass ``AFDTransferState`` to carry per-transfer state between
    the receive and send phases of one AFD exchange. The concrete instance is
    held by ``AFDTransferContext.states``. Transfers without additional state
    leave the slot as ``None``.
    """


class AFDExpertRoutingSpec(NamedTuple):
    """Model-owned contract for receiving optional experts routing tensors."""

    router_logits_width: int
    router_logits_dtype: torch.dtype


@dataclass(slots=True)
class AFDTransferMetadata:
    """Communication metadata for one AFD Attention/FFN exchange.

    ``AFDTransferMetadata`` describes the logical tensor transfer for a single
    layer/stage pair. It is intentionally backend-neutral; backend-specific
    state lives on ``AFDTransferState`` instead.

    Attributes:
        layer_idx: Model layer index associated with this transfer.
        stage_idx: Stage or ubatch index associated with this transfer.
        seq_lens: Per-peer or per-split token lengths. The sum of this list is
            the expected leading dimension for tensors validated against this
            metadata. For one-to-one transfers this is usually a single-item
            list; for fan-in/fan-out paths it can describe split sizes. An
            entry may be ``0``: with expert-routed transports (DeepEP M2N) an
            FFN rank can receive no rows for a layer while still taking part
            in the collective.
    """

    layer_idx: int
    stage_idx: int
    seq_lens: list[int]

    def __post_init__(self) -> None:
        if not self.seq_lens:
            raise ValueError("seq_lens cannot be empty")
        if any(length < 0 for length in self.seq_lens):
            raise ValueError("all sequence lengths must be non-negative")

    @property
    def total_tokens(self) -> int:
        return sum(self.seq_lens)

    @classmethod
    def create_attention_metadata(
        cls,
        *,
        layer_idx: int,
        stage_idx: int,
        seq_len: int,
    ) -> AFDTransferMetadata:
        return cls(
            layer_idx=layer_idx,
            stage_idx=stage_idx,
            seq_lens=[seq_len],
        )

    @classmethod
    def create_ffn_metadata(
        cls,
        *,
        layer_idx: int,
        stage_idx: int,
        seq_lens: list[int],
    ) -> AFDTransferMetadata:
        return cls(
            layer_idx=layer_idx,
            stage_idx=stage_idx,
            seq_lens=list(seq_lens),
        )

    def validate_tensor_shape(self, tensor_shape: tuple[int, ...]) -> bool:
        return len(tensor_shape) > 0 and tensor_shape[0] == self.total_tokens


@dataclass(slots=True)
class AFDTransferContext:
    """Transfer metadata plus transfer state for one AFD exchange.

    ``AFDTransferContext`` is the object connectors pass through their data
    path. It binds the backend-neutral ``AFDTransferMetadata`` describing the
    layer/stage/token layout to an optional ``AFDTransferState`` subclass
    carrying the backend's per-transfer payloads.

    ``states`` is a pluggable slot for backend-specific connectors. Ordinary
    transfers leave it ``None``. Consumers read it only on paths that populate
    it. Keeping the default ``None`` — rather than a
    ``field(default_factory=AFDTransferState)`` — also keeps the generated
    ``__init__`` traceable by ``torch.compile``/Dynamo, which fails on the
    factory call and is exercised where attention forwards build the context
    under compilation.

    Attributes:
        metadata: Metadata describing the layer/stage and token layout.
        states: Optional ``AFDTransferState`` subclass. ``None`` when the
            transfer has no additional state.
    """

    metadata: AFDTransferMetadata
    states: AFDTransferState | None = None


@dataclass(slots=True)
class AFDA2FTransferPayload:
    """Unified Attention-to-FFN receive payload.

    ``recv_attn_output()`` returns this object on the FFN side. It carries the
    received hidden states alongside the ``AFDTransferContext`` describing the
    transfer. FFN runners pass the context through the FFN compute and back
    into ``send_ffn_output()``.

    Attributes:
        hidden_states: Hidden-state tensor received from the Attention side.
        context: Transfer context describing the received transfer, including
            transfer metadata and backend-produced transfer state.
        router_logits: Optional Attention-side routing tensor.
        input_ids: Optional token-aligned identifiers required by the remote
            FFN implementation.
        topk_ids: Optional expert indices selected by an Attention-side gate,
            shaped ``(tokens, topk)``. Present instead of ``input_ids`` when the
            Attention role transported its gate result over the ids channel.
        topk_weights: Optional routing weights paired with ``topk_ids``, same
            shape. The FFN side consumes them as the gate weights and applies
            no model-level routed scaling.
        activation_scale: Optional E8M0 MX scale for a pre-quantized activation,
            shaped ``(tokens, ceil(hidden_size / 32))`` as
            ``torch.float8_e8m0fnu``. Present only when the transport carried an
            MXFP8 activation, and it describes the same rows as ``hidden_states``.
    """

    hidden_states: torch.Tensor
    context: AFDTransferContext
    router_logits: torch.Tensor | None = None
    input_ids: torch.Tensor | None = None
    topk_ids: torch.Tensor | None = None
    topk_weights: torch.Tensor | None = None
    activation_scale: torch.Tensor | None = None


@dataclass(slots=True)
class AFDF2ATransferPayload:
    """Unified FFN -> Attention payload for separated routed/shared outputs."""

    routed_output: torch.Tensor
    shared_output: torch.Tensor | None = None


@dataclass(slots=True)
class AFDForwardContextMetadata:
    """Forward-context metadata visible to plugin-owned model wrappers."""

    tokens_start_loc: list[int]
    requests_start_loc: list[int]
    stage_idx: int
    connector: AFDConnectorBase
    tokens_lens: list[int]
    num_stages: int
    transaction_id: str | None = None
    tokens_unpadded_lens: list[int] = field(default_factory=list)

    def clone(self) -> AFDForwardContextMetadata:
        cloned = copy.copy(self)
        cloned.tokens_start_loc = list(self.tokens_start_loc)
        cloned.requests_start_loc = list(self.requests_start_loc)
        cloned.tokens_lens = list(self.tokens_lens)
        cloned.tokens_unpadded_lens = list(self.tokens_unpadded_lens)
        return cloned


@dataclass(frozen=True, slots=True)
class RoutedRows:
    """Rows one ``recv_attn_output`` delivered to this FFN rank, as experts see them.

    A view the connector builds from its transfer payload and receive state,
    without copying. One shape serves every receive layout: one row per
    (token, local expert) pair with ``K = 1``, or one row per token with
    ``K = top_k``.

    Attributes:
        x: ``[R, H]`` BF16 rows, or FP8 e4m3 rows on the FP8 wire. ``R`` may
            exceed the live rows (receive buffer or graph bucket); inactive
            rows may hold garbage.
        x_scale: FP8 wire only: ``[R, H / 128]`` fp32 per-row, per-128-channel
            scales.
        topk_ids: ``[R, K]`` int32 or int64 local expert slot
            (``0 .. E_local - 1``); ``-1`` marks an inactive route (expert on
            another rank, tail or padding row). ``None`` for grouped rows that
            give ``expert_ends`` instead (``route_ids`` derives the ids).
        topk_weights: ``[R, K]`` fp32 routing weights, or ``None`` for an
            unweighted result (``K`` must be 1; the caller weights later).
        expert_counts: Optional ``[E_local]`` int32 device count of active
            rows per slot, passed when the connector already has it so kernels
            that count rows themselves can skip that pass. Never read on the
            host.
        expert_ends: Grouped rows (``K = 1``) only: ``[E_local]`` int32
            inclusive end row of each slot's group, DeepGEMM's prefix-sum
            layout. Slot ``e`` owns rows ``[align_up(expert_ends[e - 1],
            expert_alignment), expert_ends[e])``; alignment gaps and rows past
            the last end are inactive. Kernels that read this layout in place
            (DeepGEMM's grouped GEMM) skip building slot ids.
        expert_alignment: Row alignment of each group's start (``1``: groups
            are packed back to back).
    """

    x: torch.Tensor
    x_scale: torch.Tensor | None
    topk_ids: torch.Tensor | None
    topk_weights: torch.Tensor | None
    expert_counts: torch.Tensor | None = None
    expert_ends: torch.Tensor | None = None
    expert_alignment: int = 1

    def __post_init__(self) -> None:
        if self.topk_ids is None and self.expert_ends is None:
            raise ValueError("RoutedRows needs topk_ids or expert_ends")
        if self.expert_alignment < 1:
            raise ValueError(
                f"expert_alignment must be positive, got {self.expert_alignment}"
            )
        if (
            self.expert_ends is not None
            and self.topk_ids is not None
            and self.topk_ids.shape[1] != 1
        ):
            raise ValueError("grouped rows (expert_ends) have one route each")

    @property
    def num_rows(self) -> int:
        return int(self.x.shape[0])

    @property
    def top_k(self) -> int:
        return 1 if self.topk_ids is None else int(self.topk_ids.shape[1])

    def route_ids(self) -> torch.Tensor:
        """``[R, K]`` int32 slot ids: ``topk_ids``, or derived from the groups."""
        if self.topk_ids is not None:
            return self.topk_ids
        assert self.expert_ends is not None
        return grouped_topk_ids(
            self.expert_ends, self.num_rows, alignment=self.expert_alignment
        )

    def slot_counts(self) -> torch.Tensor | None:
        """``[E_local]`` int32 active rows per slot on the device, if known."""
        if self.expert_counts is not None or self.expert_ends is None:
            return self.expert_counts
        return grouped_counts(self.expert_ends, self.expert_alignment)


LayerExperts = Callable[[RoutedRows, torch.Tensor], None]
"""One MoE layer's experts on this FFN rank.

``experts(rows, out)`` writes ``out[r] = sum_k topk_weights[r, k] *
expert_{topk_ids[r, k]}(x[r])`` in BF16 over the active ``k`` (weight 1 when
``topk_weights`` is ``None``); inactive rows of ``out`` may hold anything. It
runs on the caller's current stream, never reads device memory on the host and
is CUDA-graph capturable once its workspaces are reserved.
"""

BF16_PAYLOAD_FORMAT = "bf16"
# FP8 e4m3 rows with one fp32 scale per row and 128 channels (SM90 recipe).
FP8_BLOCK128_PAYLOAD_FORMAT = "fp8_block128_fp32"
# Deprecated DeepEP M2N ``expert_backend`` values -> the ``--moe-backend``
# the FFN's experts run on, while that flag is ``auto``.
LEGACY_EXPERT_BACKENDS: Mapping[str, str] = MappingProxyType(
    {"deepgemm": "deep_gemm", "fused_experts": "triton"}
)


@dataclass(frozen=True)
class ExpertsSpec:
    """What a routed-experts connector checks across ranks in its handshake.

    Attributes:
        expert_ids: MoE layer -> global ids of this rank's experts, in slot
            order.
        payload_formats: Wire formats the experts accept as input
            (``BF16_PAYLOAD_FORMAT``, ``FP8_BLOCK128_PAYLOAD_FORMAT``).
        fp8_scale_pow2: The experts read FP8 input scales as powers of two
            (DeepGEMM E8M0 mode), so the FP8 wire must be quantized with
            scales rounded up to a power of two.
        descriptor: JSON-safe description of the kernels and weights; must be
            equal on every FFN rank.
        expert_alignment: Row alignment the experts want each slot's group to
            start at when the connector delivers rows grouped per slot
            (``RoutedRows.expert_ends``). Kernels that read that layout in
            place (DeepGEMM's grouped GEMM) ask for their M alignment; ``1``
            packs groups back to back.
    """

    expert_ids: Mapping[int, tuple[int, ...]]
    payload_formats: frozenset[str]
    fp8_scale_pow2: bool = False
    descriptor: Mapping[str, Any] = field(default_factory=dict)
    expert_alignment: int = 1

    def to_mapping(self) -> dict[str, Any]:
        """A picklable, JSON-safe form for the handshake."""
        return {
            "expert_ids": {
                int(layer_idx): list(ids) for layer_idx, ids in self.expert_ids.items()
            },
            "payload_formats": sorted(self.payload_formats),
            "fp8_scale_pow2": self.fp8_scale_pow2,
            "descriptor": dict(self.descriptor),
            "expert_alignment": self.expert_alignment,
        }


def grouped_starts(group_ends: torch.Tensor, alignment: int = 1) -> torch.Tensor:
    """``[E_local]`` first row of each slot's group: the previous group's end
    rounded up to ``alignment`` (DeepGEMM's prefix-sum layout)."""
    previous = torch.cat((group_ends.new_zeros(1), group_ends[:-1]))
    if alignment == 1:
        return previous
    return (previous + alignment - 1) // alignment * alignment


def grouped_counts(group_ends: torch.Tensor, alignment: int = 1) -> torch.Tensor:
    """``[E_local]`` active rows per slot of grouped rows, on the device."""
    return (group_ends - grouped_starts(group_ends, alignment)).clamp_min_(0)


def grouped_topk_ids(
    group_ends: torch.Tensor,
    num_rows: int,
    out: torch.Tensor | None = None,
    *,
    alignment: int = 1,
) -> torch.Tensor:
    """``[num_rows, 1]`` int32 slot ids of rows grouped per slot.

    ``group_ends`` is the ``[E_local]`` inclusive end row of each slot's
    group, and each group starts at the previous end rounded up to
    ``alignment``: slot ``e`` owns rows ``[align_up(group_ends[e - 1]),
    group_ends[e])``. Alignment gaps and rows at or past ``group_ends[-1]``
    get ``-1``. Runs on the device without a host read, so it is CUDA-graph
    capturable.
    """
    rows = torch.arange(num_rows, device=group_ends.device, dtype=group_ends.dtype)
    ids = torch.searchsorted(group_ends, rows, right=True, out_int32=True)
    num_slots = group_ends.shape[0]
    inactive = ids >= num_slots
    if alignment > 1:
        starts = grouped_starts(group_ends, alignment)
        inactive |= rows < starts[ids.clamp(max=num_slots - 1)]
    ids.masked_fill_(inactive, -1)
    if out is None:
        return ids.view(num_rows, 1)
    out.view(num_rows).copy_(ids)
    return out


def _to_int(value: object) -> int:
    item = getattr(value, "item", None)
    return int(cast(Any, item() if callable(item) else value))


def encode_control_payload(payload: AFDControlPayload) -> bytes:
    """Serialize an ``AFDControlPayload`` to a compact JSON byte string.

    Only ``num_tokens_across_dp_cpu`` / ``max_tokens_across_dp_cpu`` per stage,
    the graph-capturing, warmup, replay, and profile flags, and the sender's A2E
    ``quant_mode`` are carried.
    These are the fields the FFN-side connectors read back after decode. A
    plugin-owned minimal schema keeps the wire format decoupled from
    vLLM-internal DP metadata objects.
    """
    metadata_payload: dict[str, dict[str, int | list[int]]] = {}
    for stage_idx, dp_metadata in payload.dp_metadata_list.items():
        stage_payload: dict[str, int | list[int]] = {
            "num_tokens_across_dp_cpu": dp_metadata.num_tokens_across_dp_cpu.tolist(),
            "max_tokens_across_dp_cpu": _to_int(dp_metadata.max_tokens_across_dp_cpu),
        }
        metadata_payload[str(int(stage_idx))] = stage_payload

    wire_payload = {
        "dp_metadata_list": metadata_payload,
        "is_graph_capturing": bool(payload.is_graph_capturing),
        "is_warmup": bool(payload.is_warmup),
        "is_graph_replaying": bool(payload.is_graph_replaying),
        "is_profile": bool(payload.is_profile),
        "quant_mode": int(payload.quant_mode),
    }
    return json.dumps(wire_payload, separators=(",", ":"), sort_keys=True).encode(
        "utf-8",
    )


def decode_control_payload(payload_bytes: bytes) -> AFDControlPayload:
    """Rebuild an ``AFDControlPayload`` from ``encode_control_payload``."""
    payload = json.loads(payload_bytes.decode("utf-8"))
    dp_metadata_list = {
        int(stage_idx): AFDDPMetadata(
            num_tokens_across_dp_cpu=torch.tensor(
                [int(value) for value in metadata["num_tokens_across_dp_cpu"]],
                dtype=torch.int32,
                device="cpu",
            ),
            max_tokens_across_dp_cpu=torch.tensor(
                int(metadata["max_tokens_across_dp_cpu"]),
                dtype=torch.int32,
                device="cpu",
            ),
        )
        for stage_idx, metadata in payload["dp_metadata_list"].items()
    }
    return AFDControlPayload(
        dp_metadata_list=dp_metadata_list,
        is_graph_capturing=bool(payload.get("is_graph_capturing", False)),
        is_warmup=bool(payload.get("is_warmup", False)),
        is_graph_replaying=bool(payload.get("is_graph_replaying", False)),
        is_profile=bool(payload.get("is_profile", False)),
        # An older peer does not declare a mode, and its only mode is BF16.
        quant_mode=int(payload.get("quant_mode", 0)),
    )


def send_control_payload(
    payload: AFDControlPayload,
    *,
    dst: int | list[int] | tuple[int, ...],
    group: ProcessGroup,
    device: torch.device,
) -> None:
    """Encode and send a DP-metadata payload to ``dst`` over ``group``.

    The payload is sent as two messages: a ``long`` size tensor followed by the
    ``uint8`` object tensor, both staged on ``device`` so the caller controls
    whether the backend transport sees CUDA/NPU or CPU tensors.
    """
    object_bytes = encode_control_payload(payload)
    object_tensor_cpu = torch.frombuffer(bytearray(object_bytes), dtype=torch.uint8)
    object_tensor = object_tensor_cpu.to(device)
    size_tensor = torch.tensor(
        [object_tensor.numel()],
        dtype=torch.long,
        device=device,
    )
    dsts = [dst] if isinstance(dst, int) else dst
    for d in dsts:
        torch.distributed.send(size_tensor, dst=d, group=group)
        torch.distributed.send(object_tensor, dst=d, group=group)


def recv_control_payload(
    *,
    src: int,
    group: ProcessGroup,
    device: torch.device,
    check_closed: Callable[[], None] | None = None,
) -> AFDControlPayload:
    """Receive a payload, checking local cancellation after device waits."""

    def recv_tensor(tensor: torch.Tensor) -> int:
        try:
            return torch.distributed.recv(tensor, src=src, group=group)
        except ValueError as error:
            # Torch's rank lookup can race the owned PG's local unregistration.
            if (
                check_closed is not None
                and str(error).startswith("Group ")
                and str(error).endswith(
                    "is not registered, please create group with "
                    "torch.distributed.new_group API"
                )
            ):
                # The base contract imports this codec; defer the circular import.
                from afd_plugin.connectors.base import AFDControlPlaneClosedError

                try:
                    check_closed()
                except AFDControlPlaneClosedError as closed_error:
                    raise closed_error from error
            raise

    size_tensor = torch.empty(1, dtype=torch.long, device=device)
    rank_size = recv_tensor(size_tensor)
    raw_size = size_tensor.item()
    if check_closed is not None:
        check_closed()
    object_tensor = torch.empty(
        int(raw_size),
        dtype=torch.uint8,
        device=device,
    )
    rank_object = recv_tensor(object_tensor)
    if rank_object != rank_size:
        raise RuntimeError("received AFD DP metadata fragments from different ranks")
    object_tensor_cpu = object_tensor.cpu()
    if check_closed is not None:
        check_closed()
    return decode_control_payload(object_tensor_cpu.numpy().tobytes())


__all__ = [
    "AFDExpertRoutingSpec",
    "AFDTransferState",
    "AFDTransferContext",
    "AFDTransferMetadata",
    "AFDDPMetadata",
    "AFDControlPayload",
    "AFDF2ATransferPayload",
    "AFDForwardContextMetadata",
    "AFDA2FTransferPayload",
    "AFDSingleDPMetadata",
    "BF16_PAYLOAD_FORMAT",
    "ExpertsSpec",
    "FP8_BLOCK128_PAYLOAD_FORMAT",
    "FP8_DTYPE",
    "LEGACY_EXPERT_BACKENDS",
    "LayerExperts",
    "RoutedRows",
    "decode_control_payload",
    "encode_control_payload",
    "grouped_counts",
    "grouped_starts",
    "grouped_topk_ids",
    "recv_control_payload",
    "send_control_payload",
]
