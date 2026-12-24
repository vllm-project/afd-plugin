# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The DeepEP M2N connector's transport contract and registry.

The connector plans the stages, owns the lane streams and hands the received
rows to the FFN's experts; a transport only moves rows. Each transport builds
``M2NLanes``, one ``M2NLane`` per in-flight micro-batch, from a
``LaneBuildContext`` the connector fills after the handshake. A lane exposes
the role API the connector calls: Attention ranks ``source_dispatch`` and
``source_collect``, FFN ranks ``worker_receive`` and ``worker_reply``.

``connector_extra_config.transport`` names the transport. The registry maps
the name to the module that implements it, imported only when the connector
initializes, so a transport's library is needed only where that transport is
selected. A transport's ``TransportTraits`` tell the connector's handshake
what the transport needs from the deployment (GPU generation, NVLink
placement, receive layouts).
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Protocol,
    TypeVar,
    runtime_checkable,
)

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist

    from afd_plugin.connectors.gpu.deepep_m2n.layout import TransportLayout
    from afd_plugin.connectors.gpu.deepep_m2n.network import NetworkPlan

AFDEP_COMM_TRANSPORT: Final[str] = "afdep"
NCCL_TRANSPORT: Final[str] = "nccl"
NIXL_AFD_TRANSPORT: Final[str] = "nixl_afd"
DEFAULT_TRANSPORT: Final[str] = AFDEP_COMM_TRANSPORT
# Transport name -> (module, class). Imported lazily by ``load_transport``.
TRANSPORTS: Final[Mapping[str, tuple[str, str]]] = MappingProxyType(
    {
        AFDEP_COMM_TRANSPORT: (
            "afd_plugin.connectors.gpu.deepep_m2n.afdep_comm",
            "AfdepCommTransport",
        ),
        NCCL_TRANSPORT: (
            "afd_plugin.connectors.gpu.deepep_m2n.nccl",
            "NcclTransport",
        ),
        NIXL_AFD_TRANSPORT: (
            "afd_plugin.connectors.gpu.deepep_m2n.nixl_afd",
            "NixlAFDTransport",
        ),
    }
)


class M2NDispatchHandle(Protocol):
    """FFN-side receipt of one dispatch, handed back to ``worker_reply``."""

    @property
    def recv_shape(self) -> tuple[int, int]: ...


# A transport's own receipt type. A lane takes back only the receipts it
# handed out, so the lane protocols carry the concrete type instead of
# accepting any ``M2NDispatchHandle`` (which no concrete lane can promise).
HandleT = TypeVar("HandleT", bound=M2NDispatchHandle)
HandleT_co = TypeVar("HandleT_co", bound=M2NDispatchHandle, covariant=True)


class M2NReceiveResult(Protocol[HandleT_co]):
    """Rows an FFN rank received, token-major or grouped per local expert.

    Attributes:
        recv_x: ``[rows, hidden]`` payload rows (BF16, or FP8 with
            ``recv_scale``).
        recv_scale: ``[rows, hidden / 128]`` fp32 scales of an FP8 payload.
        recv_topk_idx: Token-major: ``[rows, top_k]`` local expert ids,
            ``-1`` for experts on other ranks and for padding rows.
            Expert-major: ``None``.
        recv_topk_weights: Token-major: ``[rows, top_k]`` routing weights
            (ignored where the id is ``-1``). Expert-major: ``[rows]``
            routing weight of each row.
        recv_count_psum: Expert-major: ``[local experts]`` prefix sum of the
            rows per expert, each group padded to the expert alignment.
        recv_counts_host: Expert-major: each local expert's group size in the
            receive buffer (its rows rounded up to the expert alignment),
            read on the host when the dispatch synced counts; otherwise not
            meaningful.
        recv_token_count: Device ``[1]`` int32 count of received tokens.
            Token-major: rows ``[0, count)`` are live, later rows padding.
        handle: The receipt ``worker_reply`` combines with.
    """

    @property
    def recv_x(self) -> torch.Tensor: ...

    @property
    def recv_scale(self) -> torch.Tensor | None: ...

    @property
    def recv_topk_idx(self) -> torch.Tensor | None: ...

    @property
    def recv_topk_weights(self) -> torch.Tensor: ...

    @property
    def recv_count_psum(self) -> torch.Tensor: ...

    @property
    def recv_counts_host(self) -> list[int]: ...

    @property
    def recv_token_count(self) -> torch.Tensor: ...

    @property
    def handle(self) -> HandleT_co: ...


class M2NLane(Protocol[HandleT]):
    """One in-flight exchange (micro-batch) of a transport.

    Every rank issues the same calls in the same order: they are collectives
    over all ranks, also for ranks with no tokens. ``bucket`` is the dispatch
    size every rank derives from the same stage plan; ``read_host_counts``
    syncs the receive counts to the host (never while capturing a graph).
    The ``source_dispatch`` tensors are positional, so a transport may name
    them as it likes (afdEP-comm calls them ``ids`` and ``weights``).
    """

    @property
    def role(self) -> str: ...

    @property
    def role_rank(self) -> int: ...

    @property
    def topk_idx_dtype(self) -> torch.dtype: ...

    @property
    def logical_domain(self) -> tuple[int, int]:
        """``(scale-out ranks, scale-up ranks)`` the transport runs over."""
        ...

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
        """Attention: send each token to the FFN ranks of its top-k experts."""
        ...

    def source_collect(self) -> torch.Tensor:
        """Attention: ``[tokens, hidden]`` sum of the weighted expert outputs."""
        ...

    def worker_receive(
        self, *, bucket: int, read_host_counts: bool = False
    ) -> M2NReceiveResult[HandleT]:
        """FFN: the rows routed to this rank's experts."""
        ...

    def worker_reply(self, rows: torch.Tensor, receipt: HandleT) -> None:
        """FFN: send each weighted output row back to its token's rank
        (token-major: the token's sum over this rank's experts)."""
        ...


@runtime_checkable
class TokenCountsLane(Protocol):
    """Optional lane capability: exact per-source sizes for eager stages.

    A transport whose transfer sizes are host values every rank must agree on
    (NCCL) sends ``bucket`` rows per Attention rank by default. Before an
    eager (not CUDA-graph) stage's dispatch, the connector hands such a lane
    the stage plan's token count of every Attention rank, which every rank
    derives from the same control payload; that dispatch and its combine
    then move exactly those rows. A dispatch without a preceding call uses
    the bucket.
    """

    def use_token_counts(self, tokens_per_attention_rank: tuple[int, ...]) -> None:
        """Size the next dispatch and its combine by these counts.

        Raises ``RuntimeError`` during a CUDA-graph capture, whose exchanges
        keep their capture-time sizes on every replay.
        """
        ...


@runtime_checkable
class CombineStreamLane(Protocol):
    """Optional lane capability that ``combine_sm_handoff`` needs.

    In one NVLink domain the lane's ``worker_reply`` captures its combine as
    one cooperative kernel, the last node on ``comm_stream``, whose grid is
    the receipt's ``num_sms`` (``CombineGridHandle``). The connector checks
    the captured node and skips the handoff when it does not match.
    """

    @property
    def comm_stream(self) -> Any:
        """The stream ``worker_reply`` launches the combine on."""
        ...


@runtime_checkable
class CombineGridHandle(Protocol):
    """Optional receipt capability: the combine's grid size along x."""

    @property
    def num_sms(self) -> int: ...


@runtime_checkable
class AdaptiveNumSMsLane(Protocol):
    """Optional lane capability: select transport kernel SMs per exchange."""

    def select_num_sms(self, num_sms: int) -> None:
        """Select the transport buffer configured for ``num_sms``."""
        ...


class M2NLanes(Protocol[HandleT]):
    """A transport's lanes, built and closed together (both collective)."""

    def __len__(self) -> int: ...

    def __getitem__(self, lane: int) -> M2NLane[HandleT]: ...

    def __iter__(self) -> Iterator[M2NLane[HandleT]]: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class LaneBuildContext:
    """What the connector knows after the handshake, for building the lanes.

    Attributes:
        group: CPU group of all ranks in transport order.
        num_lanes: Lanes to build (in-flight micro-batches).
        transport_layout: Physical rank order and NVLink domains.
        network_plan: Fabric plan from the handshake.
        ffn_ranks / attention_ranks: Rank count of each role.
        num_experts: Real (routed) experts of the model.
        hidden_size: Row width.
        top_k: Experts per token.
        capacity_tokens_per_rank: Largest dispatch of one Attention rank.
        expert_alignment: Row alignment of each expert group on the FFN
            (expert-major receive).
        token_major: FFN receives one row per token with its local expert
            ids and replies one row per token; otherwise one row per
            (token, local expert), grouped per expert.
        use_fp8_payload: Dispatch FP8 rows with block-128 fp32 scales.
        num_sms / num_qps: Transport kernel SMs and RDMA queue pairs; ``0``
            leaves the choice to the transport.
        cpu_timeout_s / gpu_timeout_s: Host-wait and kernel-spin timeouts.
    """

    group: dist.ProcessGroup
    num_lanes: int
    transport_layout: TransportLayout
    network_plan: NetworkPlan
    ffn_ranks: int
    attention_ranks: int
    num_experts: int
    hidden_size: int
    top_k: int
    capacity_tokens_per_rank: int
    expert_alignment: int
    token_major: bool
    use_fp8_payload: bool
    num_sms: int
    num_qps: int
    cpu_timeout_s: int
    gpu_timeout_s: int
    num_sms_by_bucket: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class TransportTraits:
    """What a transport needs from the deployment, read by the handshake.

    Every transport declares its own (``M2NTransport.traits``): none is
    inherited from another transport.

    Attributes:
        min_compute_capability: Oldest GPU ``(major, minor)`` the transport
            runs on; the handshake rejects older ranks.
        nvlink_placement: The transport addresses ranks by NVLink domain: the
            handshake orders the ranks domain by domain
            (``plan_transport_layout``) and plans RDMA between domains
            (``plan_network``). Otherwise the lanes see the role world
            ``[F0.., A0..]`` in any placement and the transport picks the
            path to each peer itself.
        expert_major_receive: The transport can deliver rows grouped per
            local expert. Otherwise the FFN receives token-major rows, also
            when its experts would read grouped rows in place.
        ignored_options: ``connector_extra_config`` keys the transport does
            not read; the connector warns when one is set.
    """

    min_compute_capability: tuple[int, int]
    nvlink_placement: bool
    expert_major_receive: bool
    ignored_options: frozenset[str] = frozenset()


# afdEP-comm's (DeepEP V2) traits. Here rather than in afdep_comm.py, so the
# handshake and its tests read them without afdEP-comm installed.
AFDEP_TRANSPORT_TRAITS: Final[TransportTraits] = TransportTraits(
    min_compute_capability=(9, 0),
    nvlink_placement=True,
    expert_major_receive=True,
)
# NIXL AFD's traits, here for the same reason. NIXL picks its kernel SMs and
# its network setup itself, so it reads none of the options listed.
NIXL_AFD_TRANSPORT_TRAITS: Final[TransportTraits] = TransportTraits(
    min_compute_capability=(9, 0),
    nvlink_placement=True,
    expert_major_receive=True,
    ignored_options=frozenset({"num_sms", "num_sms_by_bucket", "num_qps", "network"}),
)


class M2NTransport(ABC):
    """A dispatch/combine backend of the DeepEP M2N connector.

    A transport class sets ``traits``; defining one without them raises
    ``TypeError``, so a new transport cannot run under another's GPU and
    placement requirements by omission.
    """

    traits: ClassVar[TransportTraits]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not isinstance(cls.__dict__.get("traits"), TransportTraits):
            raise TypeError(
                f"transport {cls.__name__} must set traits to its TransportTraits"
            )

    @abstractmethod
    def build_lanes(self, context: LaneBuildContext) -> M2NLanes[Any]:
        """Collective: build ``context.num_lanes`` lanes on ``context.group``.

        An implementation returns its concrete ``M2NLanes[Handle]``, which is
        where its lanes are checked against the protocol. The connector never
        looks inside a receipt beyond ``recv_shape`` and gives each lane back
        its own, so it holds the lanes as ``M2NLanes[Any]``.
        """


def load_transport(name: str) -> M2NTransport:
    """Import the registered transport ``name`` and return an instance."""
    if name not in TRANSPORTS:
        raise ValueError(f"transport must be one of {tuple(TRANSPORTS)}, got {name!r}")
    module_name, class_name = TRANSPORTS[name]
    transport_class: type[M2NTransport] = getattr(
        importlib.import_module(module_name), class_name
    )
    return transport_class()
