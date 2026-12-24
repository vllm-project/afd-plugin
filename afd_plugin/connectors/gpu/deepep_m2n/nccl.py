# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NCCL transport of the DeepEP M2N connector.

Dispatch and combine are NCCL point-to-point transfers through vLLM's
``PyNcclCommunicator``: no DeepEP, NVSHMEM or GIN. NCCL picks NVLink, PCIe,
shared memory, InfiniBand/RoCE or TCP sockets to each peer itself, so any
pod placement and any SM80-or-newer GPU work. It is the functional fallback
of the M2N connector, not its fast path: every FFN rank receives every
Attention rank's tokens.

Wire (dense, token-major; the FFN's ``RoutedRows`` as afdEP-comm delivers
them, so the FFN wires are unchanged):
    Dispatch: every Attention rank sends the same block to every FFN rank:
    its rows (BF16, or FP8 and block-128 fp32 scales), their global
    top-k expert ids (int32, ``-1`` on padding rows) and weights (fp32). An
    FFN rank receives all Attention ranks' blocks back to back, turns the ids
    into local slots (``-1`` for experts on other ranks) and hands the rows
    to its experts as one token-major receive.
    Combine: the FFN zeroes the rows of tokens with no local expert and sends
    each Attention rank its block back; Attention sums the FFN ranks' partial
    rows in fp32, as DeepEP's combine does, and hands the connector the fp32
    sum, which it casts once into its output.

Block sizes:
    NCCL transfer sizes are host values both ends must agree on; every rank
    derives them from the stage plan without communicating. A CUDA-graph
    stage sends ``bucket`` rows per Attention rank (fixed per capture; vLLM
    pads graph batches to a capture size, so little of it is padding). An
    eager stage sends each Attention rank's exact token count
    (``TokenCountsLane``), so a prefill chunk is not padded to the capacity.

Each lane has its own communicator, so the two DBO lanes never share an NCCL
queue; each phase issues all of a rank's transfers in one NCCL group on the
caller's (the lane's) stream. Buffers come from the caching allocator on that
stream, so a CUDA-graph capture keeps them in its pool.

Startup:
    Every rank reports its PyNCCL availability and whether its PyTorch
    allocator runs with ``expandable_segments:True`` over the transport's
    gloo group, before any communicator exists. A rank that cannot run the
    transport then fails its peers with a message naming it, instead of
    leaving them in ``ncclCommInitRank`` or in an exchange that never
    completes.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final, Protocol, TypeAlias

import torch
import torch.distributed as dist
import vllm.envs as envs
from vllm.device_allocator.alloc_conf import (
    expandable_segments_enabled,
    expandable_segments_enabled_from_env,
)
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary

from afd_plugin.connectors.gpu.deepep_m2n.layout import (
    ATTENTION_ROLE,
    FFN_ROLE,
    TransportLayout,
)
from afd_plugin.connectors.gpu.deepep_m2n.transport import (
    LaneBuildContext,
    M2NLanes,
    M2NTransport,
    TransportTraits,
)
from afd_plugin.connectors.metadata import FP8_BLOCK_SIZE, FP8_DTYPE

# Expert id of a route to another FFN rank's experts and of a padding row.
INACTIVE_EXPERT: Final = -1
IDS_DTYPE: Final = torch.int32
WEIGHTS_DTYPE: Final = torch.float32
COMBINE_DTYPE: Final = torch.bfloat16
SUM_DTYPE: Final = torch.float32
# Nothing in the transport needs more than NCCL and vLLM's FFN kernels.
NCCL_MIN_COMPUTE_CAPABILITY: Final = (8, 0)
# DeepEP kernel, RDMA and timeout settings; NCCL has none of them.
NCCL_IGNORED_OPTIONS: Final = frozenset(
    {
        "num_sms",
        "num_sms_by_bucket",
        "num_qps",
        "cpu_timeout_s",
        "gpu_timeout_s",
        "network",
    }
)
NCCL_ROOT_RANK: Final = 0
# An FFN rank whose PyTorch allocator ran with ``expandable_segments:True``
# hung on its first exchange with no error, its peers waiting in NCCL.
# Attention receives the combine into the same caching-allocator buffers, so
# every rank is checked. Unlike a dead peer, which leaves a rank waiting with
# no timeout, a rank can detect this setting on itself at startup.
EXPANDABLE_SEGMENTS_SETTING: Final = "expandable_segments:True"

# One point-to-point transfer: a contiguous tensor and the peer's rank in the
# lane's communicator.
Transfer: TypeAlias = tuple[torch.Tensor, int]


class PeerExchange(Protocol):
    """A lane's communicator: one phase's transfers in one NCCL group."""

    def exchange(self, sends: Sequence[Transfer], recvs: Sequence[Transfer]) -> None:
        """Issue ``sends`` and ``recvs`` together on the current stream."""
        ...

    def close(self) -> None: ...


class PyNcclExchange:
    """``PeerExchange`` over vLLM's ``PyNcclCommunicator``."""

    def __init__(self, communicator: PyNcclCommunicator) -> None:
        self.communicator = communicator

    def exchange(self, sends: Sequence[Transfer], recvs: Sequence[Transfer]) -> None:
        communicator = self.communicator
        stream = torch.cuda.current_stream(communicator.device)
        communicator.group_start()
        for tensor, peer in sends:
            communicator.send(tensor, peer, stream=stream)
        for tensor, peer in recvs:
            communicator.recv(tensor, peer, stream=stream)
        communicator.group_end()

    def close(self) -> None:
        self.communicator.destroy()


def pynccl_unavailable_reason() -> str | None:
    """Why this process cannot build a ``PyNcclCommunicator``, or ``None``.

    vLLM returns a disabled communicator under ``VLLM_DISABLE_PYNCCL``: it
    never joins ``ncclCommInitRank`` and its transfers do nothing.
    """
    if envs.VLLM_DISABLE_PYNCCL:
        return "VLLM_DISABLE_PYNCCL is set"
    try:
        NCCLLibrary()
    except Exception as error:
        return f"the NCCL library does not load ({error})"
    return None


def uses_expandable_segments() -> bool:
    """Whether this process's PyTorch allocator runs with expandable segments.

    vLLM's reader of the live allocator settings, which sees runtime writes;
    when it cannot read them, the environment in torch's precedence
    (``PYTORCH_ALLOC_CONF`` before ``PYTORCH_CUDA_ALLOC_CONF``).
    """
    live = expandable_segments_enabled()
    return expandable_segments_enabled_from_env() if live is None else live


@dataclass(frozen=True)
class StartupReasons:
    """What one transport rank reports to the startup preflight.

    Attributes:
        pynccl: Why the rank cannot build a ``PyNcclCommunicator``, or
            ``None``.
        expandable_segments: The rank's allocator runs with
            ``expandable_segments:True``.
    """

    pynccl: str | None
    expandable_segments: bool


def local_startup_reasons() -> StartupReasons:
    """What this process reports to the startup preflight (no collective)."""
    return StartupReasons(
        pynccl=pynccl_unavailable_reason(),
        expandable_segments=uses_expandable_segments(),
    )


def gather_startup_reasons(group: dist.ProcessGroup) -> list[StartupReasons]:
    """Collective (gloo): every transport rank's ``StartupReasons``."""
    reasons = [StartupReasons(None, False)] * group.size()
    dist.all_gather_object(reasons, local_startup_reasons(), group=group)
    return reasons


def check_startup_everywhere(
    reasons: Sequence[StartupReasons], layout: TransportLayout
) -> None:
    """Raise if any transport rank cannot run the transport.

    ``reasons`` holds every transport rank's ``StartupReasons``. Every rank
    checks the same list, so all fail together and name the ranks that would
    otherwise block them: a rank without PyNCCL never joins
    ``ncclCommInitRank``, and a rank with expandable segments can hang on its
    first exchange with no error.
    """
    without_pynccl = [
        f"{role} rank {role_rank}: {record.pynccl}"
        for (role, role_rank), record in zip(layout.order, reasons, strict=True)
        if record.pynccl is not None
    ]
    if without_pynccl:
        raise RuntimeError(
            "DeepEP M2N transport 'nccl' needs PyNCCL on every rank; "
            + "; ".join(without_pynccl)
        )
    with_expandable_segments = [
        f"{role} rank {role_rank}"
        for (role, role_rank), record in zip(layout.order, reasons, strict=True)
        if record.expandable_segments
    ]
    if with_expandable_segments:
        raise RuntimeError(
            f"DeepEP M2N transport 'nccl' cannot run with "
            f"{EXPANDABLE_SEGMENTS_SETTING}; unset it in PYTORCH_ALLOC_CONF or "
            "PYTORCH_CUDA_ALLOC_CONF on: " + "; ".join(with_expandable_segments)
        )


def new_communicator(
    group: dist.ProcessGroup, device: torch.device
) -> PyNcclCommunicator:
    """Collective: an NCCL communicator over ``group``'s ranks, in its order.

    Group rank 0 mints the NCCL id and broadcasts it over ``group`` (gloo).
    Call ``check_startup_everywhere`` first: a rank without PyNCCL would
    otherwise leave its peers in ``ncclCommInitRank``.
    """
    rank = group.rank()
    unique_id: list[bytes | None] = [
        bytes(NCCLLibrary().ncclGetUniqueId().internal)
        if rank == NCCL_ROOT_RANK
        else None
    ]
    dist.broadcast_object_list(unique_id, group=group, group_src=NCCL_ROOT_RANK)
    assert unique_id[0] is not None
    communicator = PyNcclCommunicator.from_unique_id_bytes(
        unique_id[0], rank, group.size(), device
    )
    if communicator.disabled:
        raise RuntimeError("vLLM returned a disabled PyNCCL communicator")
    return communicator


@dataclass(frozen=True)
class NcclHandle:
    """FFN receipt of one dispatch.

    Attributes:
        recv_shape: ``(rows, hidden)`` of the received rows.
        blocks: ``(peer, first row, rows)`` of each Attention rank's block.
        inactive: ``[rows, 1]`` rows with no route to this rank's experts
            (padding rows, tokens routed elsewhere); the reply zeroes them.
    """

    recv_shape: tuple[int, int]
    blocks: tuple[tuple[int, int, int], ...]
    inactive: torch.Tensor


@dataclass(frozen=True)
class NcclReceiveResult:
    """``M2NReceiveResult`` of a token-major NCCL receive."""

    recv_x: torch.Tensor
    recv_scale: torch.Tensor | None
    recv_topk_idx: torch.Tensor
    recv_topk_weights: torch.Tensor
    recv_count_psum: torch.Tensor
    recv_counts_host: list[int]
    recv_token_count: torch.Tensor
    handle: NcclHandle


def _capturing() -> bool:
    """Whether the current CUDA stream is capturing a graph (``False``
    without CUDA)."""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _padded(tensor: torch.Tensor, rows: int, fill: float) -> torch.Tensor:
    """``tensor`` with ``fill`` rows appended up to ``rows``, contiguous (no
    copy when it already is and has them)."""
    if tensor.shape[0] == rows:
        return tensor.contiguous()
    out = tensor.new_full((rows, *tensor.shape[1:]), fill)
    out[: tensor.shape[0]].copy_(tensor)
    return out


class NcclLane:
    """One in-flight exchange (``M2NLane``) over its own communicator.

    Attention ranks send in dispatch and receive in combine, FFN ranks the
    reverse. Peers are communicator ranks: ``ffn_peers[f]`` is FFN rank
    ``f``, ``attention_peers[a]`` Attention rank ``a``.
    """

    def __init__(
        self,
        *,
        exchange: PeerExchange,
        role: str,
        role_rank: int,
        ffn_peers: Sequence[int],
        attention_peers: Sequence[int],
        num_experts: int,
        hidden_size: int,
        top_k: int,
        use_fp8_payload: bool,
        device: torch.device,
    ) -> None:
        if role not in (FFN_ROLE, ATTENTION_ROLE):
            raise ValueError(f"unknown role {role!r}")
        self._exchange = exchange
        self._role = role
        self._role_rank = role_rank
        self._ffn_peers = tuple(ffn_peers)
        self._attention_peers = tuple(attention_peers)
        self._experts_per_rank = num_experts // len(self._ffn_peers)
        self._hidden_size = hidden_size
        self._top_k = top_k
        self._use_fp8_payload = use_fp8_payload
        self._device = device
        # Set by use_token_counts for the next dispatch (eager stages).
        self._token_counts: tuple[int, ...] | None = None
        # Attention: (tokens, rows per block) of the dispatch to collect.
        self._pending: tuple[int, int] | None = None

    @property
    def role(self) -> str:
        return self._role

    @property
    def role_rank(self) -> int:
        return self._role_rank

    @property
    def topk_idx_dtype(self) -> torch.dtype:
        return IDS_DTYPE

    @property
    def logical_domain(self) -> tuple[int, int]:
        """One logical domain of every rank: NCCL picks each peer's path."""
        return 1, len(self._ffn_peers) + len(self._attention_peers)

    def use_token_counts(self, tokens_per_attention_rank: tuple[int, ...]) -> None:
        """``TokenCountsLane``: size the next dispatch and its combine by
        these counts instead of the bucket.

        Eager stages only. A CUDA graph keeps the transfer sizes it was
        captured with, while the peers size each replay from the stage plan,
        so counts handed during a capture would mismatch every replay that
        follows (NCCL checks no sizes and waits with no timeout).
        """
        if _capturing():
            raise RuntimeError(
                "eager token counts during a CUDA-graph capture: a captured "
                "exchange keeps its capture-time sizes on every replay"
            )
        if len(tokens_per_attention_rank) != len(self._attention_peers):
            raise ValueError(
                f"{len(tokens_per_attention_rank)} token counts for "
                f"{len(self._attention_peers)} Attention ranks"
            )
        self._token_counts = tuple(tokens_per_attention_rank)

    def source_dispatch(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        x_scale: torch.Tensor | None = None,
        /,
        *,
        bucket: int,
        read_host_counts: bool = False,
    ) -> None:
        """Attention: send this rank's block to every FFN rank."""
        self._check_role(ATTENTION_ROLE)
        if self._pending is not None:
            raise RuntimeError("the lane's previous dispatch was not collected")
        rows = self._block_rows(bucket)[self._role_rank]
        tokens = x.shape[0]
        if tokens > rows:
            raise ValueError(
                f"{tokens} tokens exceed the {rows} rows of this rank's block"
            )
        if self._use_fp8_payload:
            if x_scale is None:
                raise ValueError("an FP8 payload needs x_scale")
            # PyNCCL moves FP8 tensors as bytes itself.
            payload = [_padded(x, rows, 0), _padded(x_scale, rows, 0)]
        else:
            payload = [_padded(x, rows, 0)]
        payload += [
            _padded(topk_ids, rows, INACTIVE_EXPERT),
            _padded(topk_weights, rows, 0),
        ]
        sends = [(tensor, peer) for peer in self._ffn_peers for tensor in payload]
        self._exchange.exchange(sends if rows else (), ())
        self._pending = (tokens, rows)

    def source_collect(self) -> torch.Tensor:
        """Attention: ``[tokens, hidden]`` fp32 sum of the FFN ranks' replies.

        fp32, not bf16: the connector copies the result into its bf16 output
        anyway, so a bf16 copy here would be one more pass and buffer.
        """
        self._check_role(ATTENTION_ROLE)
        if self._pending is None:
            raise RuntimeError("source_collect without a dispatch")
        tokens, rows = self._pending
        self._pending = None
        replies = torch.empty(
            (len(self._ffn_peers), rows, self._hidden_size),
            dtype=COMBINE_DTYPE,
            device=self._device,
        )
        if rows:
            self._exchange.exchange(
                (), [(replies[i], peer) for i, peer in enumerate(self._ffn_peers)]
            )
        return replies[:, :tokens].sum(dim=0, dtype=SUM_DTYPE)

    def worker_receive(
        self, *, bucket: int, read_host_counts: bool = False
    ) -> NcclReceiveResult:
        """FFN: every Attention rank's block, back to back, with local ids."""
        self._check_role(FFN_ROLE)
        sizes = self._block_rows(bucket)
        num_rows = sum(sizes)
        x = self._empty(
            (num_rows, self._hidden_size),
            FP8_DTYPE if self._use_fp8_payload else COMBINE_DTYPE,
        )
        scale = (
            self._empty((num_rows, self._hidden_size // FP8_BLOCK_SIZE), WEIGHTS_DTYPE)
            if self._use_fp8_payload
            else None
        )
        ids = self._empty((num_rows, self._top_k), IDS_DTYPE)
        weights = self._empty((num_rows, self._top_k), WEIGHTS_DTYPE)
        payload = [x] if scale is None else [x, scale]
        payload += [ids, weights]
        recvs: list[Transfer] = []
        blocks: list[tuple[int, int, int]] = []
        start = 0
        for peer, rows in zip(self._attention_peers, sizes, strict=True):
            recvs += [
                (tensor[start : start + rows], peer) for tensor in payload if rows
            ]
            blocks.append((peer, start, rows))
            start += rows
        self._exchange.exchange((), recvs)
        local = ids - self._role_rank * self._experts_per_rank
        is_local = (local >= 0) & (local < self._experts_per_rank)
        local_ids = torch.where(is_local, local, INACTIVE_EXPERT).to(IDS_DTYPE)
        return NcclReceiveResult(
            recv_x=x,
            recv_scale=scale,
            recv_topk_idx=local_ids,
            recv_topk_weights=weights,
            recv_count_psum=self._empty((0,), IDS_DTYPE),
            recv_counts_host=[],
            recv_token_count=torch.full(
                (1,), num_rows, dtype=IDS_DTYPE, device=self._device
            ),
            handle=NcclHandle(
                recv_shape=(num_rows, self._hidden_size),
                blocks=tuple(blocks),
                inactive=~is_local.any(dim=1, keepdim=True),
            ),
        )

    def worker_reply(self, rows: torch.Tensor, receipt: NcclHandle) -> None:
        """FFN: send each Attention rank its block of ``rows`` back.

        Zeroes ``rows`` of tokens with no local expert in place: the experts
        leave them undefined, and Attention adds every FFN rank's reply.
        """
        self._check_role(FFN_ROLE)
        if tuple(rows.shape) != receipt.recv_shape:
            raise ValueError(
                f"reply rows {tuple(rows.shape)} != received {receipt.recv_shape}"
            )
        rows.masked_fill_(receipt.inactive, 0)
        self._exchange.exchange(
            [
                (rows[start : start + count], peer)
                for peer, start, count in receipt.blocks
                if count
            ],
            (),
        )

    def close(self) -> None:
        self._exchange.close()

    def _block_rows(self, bucket: int) -> tuple[int, ...]:
        """Rows each Attention rank sends in this exchange: its token count
        when an eager stage set them (consumed here), else the bucket."""
        counts, self._token_counts = self._token_counts, None
        if counts is None:
            return (bucket,) * len(self._attention_peers)
        return counts

    def _empty(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device=self._device)

    def _check_role(self, role: str) -> None:
        if self._role != role:
            raise RuntimeError(f"a {self._role} lane cannot run the {role} side")


class NcclLanes:
    """``M2NLanes`` of NCCL lanes."""

    def __init__(self, lanes: Sequence[NcclLane]) -> None:
        self._lanes = tuple(lanes)

    def __len__(self) -> int:
        return len(self._lanes)

    def __getitem__(self, lane: int) -> NcclLane:
        return self._lanes[lane]

    def __iter__(self) -> Iterator[NcclLane]:
        return iter(self._lanes)

    def close(self) -> None:
        for lane in self._lanes:
            lane.close()
        self._lanes = ()


class NcclTransport(M2NTransport):
    """One NCCL communicator per lane over the role world ``[F0.., A0..]``."""

    traits = TransportTraits(
        min_compute_capability=NCCL_MIN_COMPUTE_CAPABILITY,
        nvlink_placement=False,
        expert_major_receive=False,
        ignored_options=NCCL_IGNORED_OPTIONS,
    )

    def build_lanes(self, context: LaneBuildContext) -> M2NLanes[NcclHandle]:
        if not context.token_major:
            raise RuntimeError("the NCCL transport receives token-major rows only")
        layout = context.transport_layout
        check_startup_everywhere(gather_startup_reasons(context.group), layout)
        role, role_rank = layout.order[context.group.rank()]
        device = torch.device("cuda", torch.cuda.current_device())
        lanes: list[NcclLane] = []
        try:
            for _ in range(context.num_lanes):
                lanes.append(
                    NcclLane(
                        exchange=PyNcclExchange(
                            new_communicator(context.group, device)
                        ),
                        role=role,
                        role_rank=role_rank,
                        ffn_peers=[
                            layout.transport_rank(FFN_ROLE, rank)
                            for rank in range(context.ffn_ranks)
                        ],
                        attention_peers=[
                            layout.transport_rank(ATTENTION_ROLE, rank)
                            for rank in range(context.attention_ranks)
                        ],
                        num_experts=context.num_experts,
                        hidden_size=context.hidden_size,
                        top_k=context.top_k,
                        use_fp8_payload=context.use_fp8_payload,
                        device=device,
                    )
                )
        except Exception:
            NcclLanes(lanes).close()
            raise
        result: M2NLanes[NcclHandle] = NcclLanes(lanes)
        return result
