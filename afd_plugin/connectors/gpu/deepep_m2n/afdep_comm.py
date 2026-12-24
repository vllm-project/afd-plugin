# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""afdEP-comm transport of the DeepEP M2N connector.

Dispatch and combine run on afdEP-comm (https://github.com/afdEP/afdEP-comm),
through its role API: one ``afdep.Buffer`` per lane, built together as
``afdep.Lanes``. Attention ranks only send in dispatch and only receive in
combine, FFN ranks the reverse. Compared with FastAFD's DeepEP M2N (DeepEP V2
over one symmetric group with dummy expert slots on Attention ranks), it
drops the entry barriers, the all-rank count exchange and exits, and sizes
buffers and kernels by role.

afdEP-comm adds DeepEP's empty Attention expert blocks itself, so it takes
the real expert count. It supports both placements ``plan_transport_layout``
produces: FFN prefix (``ffn_ranks_per_domain=0``) and per-domain mode.
``afdep.Lanes`` and ``afdep.Buffer`` already provide the ``M2NLanes`` and
``M2NLane`` API.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, Final, Literal, TypeAlias

from afdep import Config, Lanes

from afd_plugin.connectors.gpu.deepep_m2n.transport import (
    AFDEP_TRANSPORT_TRAITS,
    LaneBuildContext,
    M2NLanes,
    M2NTransport,
)

if TYPE_CHECKING:
    import torch
    from afdep import DispatchHandle

# afdEP-comm's names for the two payloads (``afdep.Config.payload``).
AfdepPayload: TypeAlias = Literal["bf16", "fp8"]
AFDEP_BF16_PAYLOAD: Final[AfdepPayload] = "bf16"
AFDEP_FP8_PAYLOAD: Final[AfdepPayload] = "fp8"
# Same env var afdep.Lanes uses so multiple Buffers in one process each get
# their own CUDA communication stream.
_PER_BUFFER_COMM_STREAM_ENV: Final[str] = "AFD_DEEPEP_PER_BUFFER_COMM_STREAM"


def _sms_bucket_capacities(
    capacity_tokens_per_rank: int,
    default_num_sms: int,
    num_sms_by_bucket: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return ``[(num_sms, max_bucket_capacity), ...]`` for every reachable SM tier.

    Each distinct ``num_sms`` gets its own ``afdep.Buffer`` sized only to the
    largest bucket that maps to it, keeping persistent per-buffer exit/channel
    counters isolated while adding negligible VRAM for small-bucket tiers.
    """
    max_cap_by_sms: dict[int, int] = {}
    ordered_sms: list[int] = []

    def _record(sms: int, end_bucket: int) -> None:
        if end_bucket <= 0:
            return
        if sms not in max_cap_by_sms:
            ordered_sms.append(sms)
            max_cap_by_sms[sms] = end_bucket
        else:
            max_cap_by_sms[sms] = max(max_cap_by_sms[sms], end_bucket)

    cur_start = 1
    cur_sms = default_num_sms
    for min_bucket, next_sms in num_sms_by_bucket:
        if min_bucket > capacity_tokens_per_rank:
            break
        if min_bucket > cur_start:
            _record(cur_sms, min_bucket - 1)
        cur_start = min_bucket
        cur_sms = next_sms
    if cur_start <= capacity_tokens_per_rank:
        _record(cur_sms, capacity_tokens_per_rank)
    return [(sms, max_cap_by_sms[sms]) for sms in ordered_sms]


class AfdepLane:
    """Multi-buffer ``afdep.Buffer`` facade selecting one buffer per SM tier."""

    def __init__(
        self,
        buffers_by_sms: dict[int, Any],
        default_sms: int,
    ) -> None:
        self._buffers_by_sms = buffers_by_sms
        self._active = buffers_by_sms.get(
            default_sms, next(iter(buffers_by_sms.values()))
        )

    @property
    def role(self) -> str:
        return str(self._active.role)

    @property
    def role_rank(self) -> int:
        return int(self._active.role_rank)

    @property
    def topk_idx_dtype(self) -> torch.dtype:
        return self._active.topk_idx_dtype

    @property
    def logical_domain(self) -> tuple[int, int]:
        return self._active.logical_domain

    @property
    def comm_stream(self) -> Any:
        return self._active.comm_stream

    def select_num_sms(self, num_sms: int) -> None:
        """Select the dedicated ``afdep.Buffer`` built for ``num_sms``."""
        buffer = self._buffers_by_sms.get(num_sms)
        if buffer is None:
            raise ValueError(
                f"no afdep Buffer built for num_sms={num_sms}; "
                f"available={sorted(self._buffers_by_sms)}"
            )
        self._active = buffer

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
        self._active.source_dispatch(
            x,
            topk_ids,
            topk_weights,
            x_scale,
            bucket=bucket,
            read_host_counts=read_host_counts,
        )

    def source_collect(self) -> torch.Tensor:
        return self._active.source_collect()

    def worker_receive(self, *, bucket: int, read_host_counts: bool = False) -> Any:
        return self._active.worker_receive(
            bucket=bucket, read_host_counts=read_host_counts
        )

    def worker_reply(self, rows: torch.Tensor, receipt: DispatchHandle) -> None:
        self._active.worker_reply(rows, receipt)


class AfdepLanes:
    """One ``AfdepLane`` per micro-batch backed by per-SM-tier ``afdep.Lanes``."""

    def __init__(
        self,
        lanes_by_sms: list[tuple[int, Any]],
        num_lanes: int,
        default_sms: int,
    ) -> None:
        self._groups = lanes_by_sms
        self._lanes = tuple(
            AfdepLane(
                {sms: group[lane_idx] for sms, group in lanes_by_sms},
                default_sms=default_sms,
            )
            for lane_idx in range(num_lanes)
        )

    def __len__(self) -> int:
        return len(self._lanes)

    def __getitem__(self, lane: int) -> AfdepLane:
        return self._lanes[lane]

    def __iter__(self) -> Iterator[AfdepLane]:
        return iter(self._lanes)

    def close(self) -> None:
        for _, group in reversed(self._groups):
            group.close()


class AfdepCommTransport(M2NTransport):
    """One afdEP-comm ``Buffer`` per lane (and per SM tier when adaptive)."""

    traits = AFDEP_TRANSPORT_TRAITS

    @staticmethod
    def _build_config(
        context: LaneBuildContext, *, capacity_tokens_per_rank: int, num_sms: int
    ) -> Config:
        return Config(
            capacity_tokens_per_rank=capacity_tokens_per_rank,
            hidden_size=context.hidden_size,
            # Real experts; afdEP-comm adds DeepEP's empty Attention blocks.
            num_experts=context.num_experts,
            top_k=context.top_k,
            # FFN ranks are transport ranks [0, F) (FFN prefix), or the first
            # ``ffn_ranks_per_domain`` of every NVLink domain (per-domain mode).
            ffn_ranks=context.ffn_ranks,
            attention_ranks=context.attention_ranks,
            ffn_ranks_per_domain=context.transport_layout.ffn_ranks_per_domain,
            expert_alignment=context.expert_alignment,
            # DeepEP's dispatch argument: False receives token-major rows
            # (afdEP-comm 1.3.0); their replies stay BF16.
            do_expand=not context.token_major,
            payload=(
                AFDEP_FP8_PAYLOAD if context.use_fp8_payload else AFDEP_BF16_PAYLOAD
            ),
            allow_hybrid_mode=context.network_plan.hybrid,
            num_sms=num_sms,
            num_qps=context.num_qps,
            rdma_traffic_class=context.network_plan.rdma_traffic_class,
            cpu_timeout_s=context.cpu_timeout_s,
            gpu_timeout_s=context.gpu_timeout_s,
        )

    def build_lanes(self, context: LaneBuildContext) -> M2NLanes[DispatchHandle]:
        if not context.num_sms_by_bucket:
            config = self._build_config(
                context,
                capacity_tokens_per_rank=context.capacity_tokens_per_rank,
                num_sms=context.num_sms,
            )
            # Checks ``Lanes``/``Buffer`` against the protocols wherever the type
            # checker sees afdEP-comm; with ``DispatchHandle`` as the receipt type.
            lanes: M2NLanes[DispatchHandle] = Lanes(
                group=context.group, config=config, lanes=context.num_lanes
            )
            return lanes

        tiers = _sms_bucket_capacities(
            context.capacity_tokens_per_rank,
            context.num_sms,
            context.num_sms_by_bucket,
        )
        if len(tiers) == 1:
            sms, max_cap = tiers[0]
            config = self._build_config(
                context, capacity_tokens_per_rank=max_cap, num_sms=sms
            )
            single_lanes: M2NLanes[DispatchHandle] = Lanes(
                group=context.group, config=config, lanes=context.num_lanes
            )
            return single_lanes

        previous = os.environ.get(_PER_BUFFER_COMM_STREAM_ENV)
        os.environ[_PER_BUFFER_COMM_STREAM_ENV] = "1"
        built: list[tuple[int, Any]] = []
        try:
            for sms, max_cap in tiers:
                config = self._build_config(
                    context, capacity_tokens_per_rank=max_cap, num_sms=sms
                )
                built.append(
                    (
                        sms,
                        Lanes(
                            group=context.group, config=config, lanes=context.num_lanes
                        ),
                    )
                )
        except BaseException:
            for _, group in reversed(built):
                group.close()
            raise
        finally:
            if previous is None:
                os.environ.pop(_PER_BUFFER_COMM_STREAM_ENV, None)
            else:
                os.environ[_PER_BUFFER_COMM_STREAM_ENV] = previous
        return AfdepLanes(built, context.num_lanes, default_sms=context.num_sms)
