# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD metadata objects shared by runtime classes and model wrappers."""

from __future__ import annotations

import copy
import json
import struct
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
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
    """Rows one ``recv_attn_output`` delivered to this FFN rank.

    A view over the connector's receive state (no copy): one row per token
    with ``K = top_k``, or one row per (token, local expert) with ``K = 1``.
    The fields follow vLLM's DeepEP V2 receive (``DeepEPV2PrepareAndFinalize``
    and its ``ExpertTokensMetadata``); the experts turn them into vLLM's
    prepare result (global expert ids and ``ExpertTokensMetadata``).

    Attributes:
        x: ``[R, H]`` BF16 rows, or FP8 e4m3 rows on the FP8 wire. ``R`` may
            exceed the live rows (receive buffer or graph bucket); rows that
            are not live hold unspecified values.
        x_scale: FP8 wire only: ``[R, H / 128]`` fp32 per-row, per-128-channel
            scales.
        topk_ids: ``[R, K]`` int32 or int64 local expert slot
            (``0 .. E_local - 1``) as the transport returns it; ``-1`` marks
            an inactive route (expert on another rank). ``None`` for grouped
            rows that give ``expert_ends`` instead (``route_ids`` derives the
            ids).
        topk_weights: ``[R, K]`` fp32 routing weights.
        psum_recv_per_rank: Token rows: device int32 prefix sum of the rows
            received per source, as vLLM's ``ExpertTokensMetadata`` carries
            it; rows ``[0, psum_recv_per_rank[-1])`` are live and later rows
            padding, whatever their ids say. ``None`` when every row is live.
            Never read on the host.
        expert_ends: Grouped rows (``K = 1``) only: ``[E_local]`` int32 end
            row (exclusive) of each slot's group, DeepGEMM's prefix-sum
            layout. Slot ``e`` owns rows ``[align_up(expert_ends[e - 1],
            expert_input_alignment), expert_ends[e])``; other rows are
            inactive.
        expert_input_alignment: Row alignment of each group's start (``1``:
            packed), vLLM's ``ExpertTokensMetadata.expert_input_alignment``.
    """

    x: torch.Tensor
    x_scale: torch.Tensor | None
    topk_ids: torch.Tensor | None
    topk_weights: torch.Tensor
    psum_recv_per_rank: torch.Tensor | None = None
    expert_ends: torch.Tensor | None = None
    expert_input_alignment: int = 1

    def __post_init__(self) -> None:
        if self.topk_ids is None and self.expert_ends is None:
            raise ValueError("RoutedRows needs topk_ids or expert_ends")
        if self.expert_input_alignment < 1:
            raise ValueError(
                "expert_input_alignment must be positive, got "
                f"{self.expert_input_alignment}"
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
            self.expert_ends, self.num_rows, alignment=self.expert_input_alignment
        )

    def slot_counts(self) -> torch.Tensor | None:
        """``[E_local]`` int32 active rows per slot of grouped rows on the
        device; ``None`` for token rows."""
        if self.expert_ends is None:
            return None
        return grouped_counts(self.expert_ends, self.expert_input_alignment)


LayerExperts = Callable[[RoutedRows, torch.Tensor], None]
"""One MoE layer's experts on this FFN rank.

``experts(rows, out)`` writes ``out[r] = sum_k topk_weights[r, k] *
expert_{topk_ids[r, k]}(x[r])`` in BF16 over the active ``k``; inactive rows
of ``out`` are undefined. Runs on
the caller's stream without host reads; CUDA-graph capturable once its
workspaces are reserved.
"""

BF16_PAYLOAD_FORMAT = "bf16"
# FP8 e4m3 rows with one fp32 scale per row and 128 channels (SM90 recipe).
FP8_BLOCK128_PAYLOAD_FORMAT = "fp8_block128_fp32"
# Channels per fp32 scale in FP8_BLOCK128_PAYLOAD_FORMAT (and the weight block).
FP8_BLOCK_SIZE = 128


@dataclass(frozen=True)
class ExpertsSpec:
    """What a routed-experts connector checks across ranks in its handshake.

    Attributes:
        expert_ids: MoE layer -> global ids of this rank's experts, in slot
            order.
        payload_format: The wire format the experts take, chosen as vLLM's
            DeepEP V2 chooses its dispatch format (``BF16_PAYLOAD_FORMAT``
            or ``FP8_BLOCK128_PAYLOAD_FORMAT``).
        fp8_use_ue8m0: FP8 input scales are rounded up to powers of two, as
            vLLM's quantization rounds them on this rank
            (``is_deep_gemm_e8m0_used()``); Attention quantizes the FP8 wire
            the same way.
        descriptor: JSON-safe description of the kernels and weights; must be
            equal on every FFN rank.
        expert_alignment: Row alignment of each slot's group in grouped rows
            (``RoutedRows.expert_ends``). DeepGEMM's grouped GEMM asks for its
            M alignment (128); packed grouped kernels (Humming) use ``1`` with
            ``grouped_rows=True``; ``1`` with ``grouped_rows=False`` selects
            token-major.
        grouped_rows: Whether the FFN receives rows grouped per local expert
            (``do_expand=True``). ``None`` derives it from
            ``expert_alignment > 1``.
    """

    expert_ids: Mapping[int, tuple[int, ...]]
    payload_format: str = BF16_PAYLOAD_FORMAT
    fp8_use_ue8m0: bool = False
    descriptor: Mapping[str, Any] = field(default_factory=dict)
    expert_alignment: int = 1
    grouped_rows: bool | None = None

    def __post_init__(self) -> None:
        if self.grouped_rows is False and self.expert_alignment > 1:
            raise ValueError(
                "grouped_rows=False requires expert_alignment=1, got "
                f"{self.expert_alignment}"
            )

    @property
    def is_grouped(self) -> bool:
        """Whether the FFN receives rows grouped per local expert."""
        if self.grouped_rows is not None:
            return self.grouped_rows
        return self.expert_alignment > 1

    def to_mapping(self) -> dict[str, Any]:
        """A picklable, JSON-safe form for the handshake."""
        return {
            "expert_ids": {
                int(layer_idx): list(ids) for layer_idx, ids in self.expert_ids.items()
            },
            "payload_format": self.payload_format,
            "fp8_use_ue8m0": self.fp8_use_ue8m0,
            "descriptor": dict(self.descriptor),
            "expert_alignment": self.expert_alignment,
            "grouped_rows": self.is_grouped,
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

    Slot ``e`` owns rows ``[align_up(group_ends[e - 1]), group_ends[e])``;
    alignment gaps and rows past ``group_ends[-1]`` get ``-1``. No host
    read, so CUDA-graph capturable. ``out`` (``[num_rows, 1]`` int32,
    contiguous) receives the ids in place.
    """
    rows = torch.arange(num_rows, device=group_ends.device, dtype=group_ends.dtype)
    ids = torch.searchsorted(
        group_ends,
        rows,
        right=True,
        out_int32=True,
        out=None if out is None else out.view(num_rows),
    )
    num_slots = group_ends.shape[0]
    inactive = ids >= num_slots
    if alignment > 1:
        starts = grouped_starts(group_ends, alignment)
        inactive |= rows < starts[ids.clamp(max=num_slots - 1)]
    ids.masked_fill_(inactive, -1)
    return ids.view(num_rows, 1) if out is None else out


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


_CONTROL_FLAG_GRAPH_CAPTURING = 1 << 0
_CONTROL_FLAG_WARMUP = 1 << 1
_CONTROL_FLAG_GRAPH_REPLAYING = 1 << 2
_CONTROL_FLAG_PROFILE = 1 << 3
_CONTROL_HEADER_WORDS = 3
_CONTROL_STAGE_HEADER_WORDS = 3
_CONTROL_WORD_BYTES = 4


def pack_control_payload(payload: AFDControlPayload) -> bytes:
    """Pack an ``AFDControlPayload`` into little-endian ``int32`` words.

    Carries the exact same fields as ``encode_control_payload`` without JSON
    or UTF-8 overhead, for CPU-only binary control channels.
    """
    flags = (
        (_CONTROL_FLAG_GRAPH_CAPTURING if payload.is_graph_capturing else 0)
        | (_CONTROL_FLAG_WARMUP if payload.is_warmup else 0)
        | (_CONTROL_FLAG_GRAPH_REPLAYING if payload.is_graph_replaying else 0)
        | (_CONTROL_FLAG_PROFILE if payload.is_profile else 0)
    )
    stage_items = sorted(
        (int(stage_idx), dp_metadata)
        for stage_idx, dp_metadata in payload.dp_metadata_list.items()
    )
    words: list[int] = [flags, int(payload.quant_mode), len(stage_items)]
    for stage_idx, dp_metadata in stage_items:
        counts = [int(value) for value in dp_metadata.num_tokens_across_dp_cpu.tolist()]
        words.append(stage_idx)
        words.append(_to_int(dp_metadata.max_tokens_across_dp_cpu))
        words.append(len(counts))
        words.extend(counts)
    return struct.pack(f"<{len(words)}i", *words)


def unpack_control_payload(payload_bytes: bytes | memoryview) -> AFDControlPayload:
    """Rebuild an ``AFDControlPayload`` from ``pack_control_payload``."""
    raw = memoryview(payload_bytes)
    if (
        len(raw) < _CONTROL_HEADER_WORDS * _CONTROL_WORD_BYTES
        or len(raw) % _CONTROL_WORD_BYTES != 0
    ):
        raise ValueError(f"invalid binary AFD control payload length: {len(raw)} bytes")
    word_count = len(raw) // _CONTROL_WORD_BYTES
    words = struct.unpack(f"<{word_count}i", raw)
    flags, quant_mode, num_stages = words[0], words[1], words[2]
    if num_stages < 0:
        raise ValueError(f"invalid binary AFD control stage count: {num_stages}")
    cursor = _CONTROL_HEADER_WORDS
    dp_metadata_list: dict[int, AFDDPMetadata] = {}
    for _ in range(num_stages):
        if cursor + _CONTROL_STAGE_HEADER_WORDS > word_count:
            raise ValueError("truncated binary AFD control stage header")
        stage_idx = words[cursor]
        max_tokens = words[cursor + 1]
        num_dp = words[cursor + 2]
        cursor += _CONTROL_STAGE_HEADER_WORDS
        if num_dp < 0 or cursor + num_dp > word_count:
            raise ValueError("truncated binary AFD control DP token counts")
        counts = words[cursor : cursor + num_dp]
        cursor += num_dp
        dp_metadata_list[stage_idx] = AFDDPMetadata(
            num_tokens_across_dp_cpu=torch.tensor(
                counts, dtype=torch.int32, device="cpu"
            ),
            max_tokens_across_dp_cpu=torch.tensor(
                max_tokens, dtype=torch.int32, device="cpu"
            ),
        )
    if cursor != word_count:
        raise ValueError(
            f"unexpected trailing words in binary AFD control payload: "
            f"{word_count - cursor}"
        )
    return AFDControlPayload(
        dp_metadata_list=dp_metadata_list,
        is_graph_capturing=bool(flags & _CONTROL_FLAG_GRAPH_CAPTURING),
        is_warmup=bool(flags & _CONTROL_FLAG_WARMUP),
        is_graph_replaying=bool(flags & _CONTROL_FLAG_GRAPH_REPLAYING),
        is_profile=bool(flags & _CONTROL_FLAG_PROFILE),
        quant_mode=quant_mode,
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
    "FP8_BLOCK_SIZE",
    "FP8_DTYPE",
    "LayerExperts",
    "RoutedRows",
    "decode_control_payload",
    "encode_control_payload",
    "grouped_counts",
    "grouped_starts",
    "grouped_topk_ids",
    "pack_control_payload",
    "recv_control_payload",
    "send_control_payload",
    "unpack_control_payload",
]
