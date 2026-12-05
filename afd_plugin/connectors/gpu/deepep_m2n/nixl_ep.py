# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NIXL EP transport of the DeepEP M2N connector.

Dispatch and combine run on NIXL EP's ``ElasticBuffer`` in AFD mode (``role``,
``num_slots``): one buffer on the transport group with a slot per lane.

NIXL picks its kernel SMs and network setup itself: ``num_sms``, ``num_qps``
and the ``network`` settings are validated but not passed to it. AFD mode runs
within one NVLink domain; this transport is not tested across domains.

Slot use as in NIXL's ``runtime/ep/tests/elastic/test_afd_slots.py``
(https://github.com/ai-dynamo/nixl, branch ``experimental/nixl_ep_v2_afd``).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from nixl.runtime import ep

from afd_plugin.connectors.gpu.deepep_m2n.transport import (
    LaneBuildContext,
    M2NLanes,
    M2NTransport,
)


@dataclass(frozen=True)
class NixlDispatchHandle:
    ep_handle: ep.EPHandle
    recv_x: torch.Tensor

    @property
    def recv_shape(self) -> tuple[int, int]:
        rows, hidden = self.recv_x.shape
        return rows, hidden


@dataclass(frozen=True)
class NixlReceiveResult:
    recv_x: torch.Tensor
    recv_scale: torch.Tensor | None
    recv_topk_weights: torch.Tensor
    recv_count_psum: torch.Tensor
    recv_counts_host: list[int]
    handle: NixlDispatchHandle


class NixlLane:
    """One slot of the lanes' NIXL buffer; one exchange in flight."""

    def __init__(
        self,
        buffer: ep.ElasticBuffer,
        slot: int,
        *,
        role: str,
        role_rank: int,
        expert_alignment: int,
    ) -> None:
        self.buffer = buffer
        self.slot = slot
        self.role = role
        self.role_rank = role_rank
        self.expert_alignment = expert_alignment
        self.topk_idx_dtype = ep.topk_idx_t
        self.logical_domain = buffer.get_logical_domain_size()
        self._pending: ep.EPHandle | None = None

    def source_dispatch(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        x_scale: torch.Tensor | None = None,
        *,
        bucket: int,
        read_host_counts: bool = False,
    ) -> None:
        # Host counts are an FFN-side output; the sender has none to read.
        self._pending, _ = self.buffer.dispatch_send(
            x if x_scale is None else (x, x_scale),
            ids,
            weights,
            slot=self.slot,
            num_max_tokens_per_rank=bucket,
            expert_alignment=self.expert_alignment,
            do_expand=True,
        )

    def source_collect(self) -> torch.Tensor:
        combined, _, done = self.buffer.combine_recv(self._pending)
        # With several slots the reply lands on the slot's own stream.
        if done.event is not None:
            done.current_stream_wait()
        return combined

    def worker_receive(
        self, *, bucket: int, read_host_counts: bool = False
    ) -> NixlReceiveResult:
        # Expanded layout: rows grouped per local expert, one weight per row,
        # as experts.py expects.
        payload, _, recv_weights, ep_handle, _ = self.buffer.dispatch_recv(
            slot=self.slot,
            with_weights=True,
            do_cpu_sync=read_host_counts,
            do_expand=True,
            num_max_tokens_per_rank=bucket,
            expert_alignment=self.expert_alignment,
        )
        recv_x, recv_scale = payload if isinstance(payload, tuple) else (payload, None)
        return NixlReceiveResult(
            recv_x=recv_x,
            recv_scale=recv_scale,
            recv_topk_weights=recv_weights,
            recv_count_psum=ep_handle.psum_num_recv_tokens_per_expert,
            recv_counts_host=list(ep_handle.num_recv_tokens_per_expert_list),
            handle=NixlDispatchHandle(ep_handle, recv_x),
        )

    def worker_reply(self, rows: torch.Tensor, receipt: NixlDispatchHandle) -> None:
        self.buffer.combine_send(rows, receipt.ep_handle)


class NixlLanes:
    """The lanes: the slots of one NIXL buffer."""

    def __init__(self, buffer: ep.ElasticBuffer, lanes: tuple[NixlLane, ...]) -> None:
        self._buffer = buffer
        self._lanes = lanes

    def __len__(self) -> int:
        return len(self._lanes)

    def __getitem__(self, lane: int) -> NixlLane:
        return self._lanes[lane]

    def __iter__(self) -> Iterator[NixlLane]:
        return iter(self._lanes)

    def close(self) -> None:
        self._buffer.destroy()


class NixlEPTransport(M2NTransport):
    """One NIXL EP ``ElasticBuffer`` on the transport group, a slot per lane."""

    def build_lanes(self, context: LaneBuildContext) -> M2NLanes[NixlDispatchHandle]:
        group = context.group
        roles = [role for role, _ in context.transport_layout.order]
        role = roles[group.rank()]
        buffer = ep.ElasticBuffer(
            group=group,
            # The AFD rendezvous store the group was built on. Without a store
            # NIXL picks its host by ``dist.get_rank(group)``, which under the
            # plugin's identity rank map is not the transport rank.
            store=group.get_group_store(),
            bootstrap_id="nixl_ep/lanes",
            num_group_scaleup_ranks=context.transport_layout.domain_size,
            num_max_tokens_per_rank=context.capacity_tokens_per_rank,
            hidden=context.hidden_size,
            num_topk=context.top_k,
            use_fp8_dispatch=context.use_fp8_payload,
            num_experts_per_rank=context.num_experts // context.ffn_ranks,
            num_cpu_timeout_secs=context.cpu_timeout_s,
            num_gpu_timeout_secs=context.gpu_timeout_s,
            explicitly_destroy=True,
            role=ep.AFDRole(role),
            num_slots=context.num_lanes,
        )
        # NIXL numbers FFN ranks by rank id (expert e -> FFN e // experts per
        # rank); the connector checks this against its layout.
        role_rank = roles[: buffer.rank_id].count(role)
        return NixlLanes(
            buffer,
            tuple(
                NixlLane(
                    buffer,
                    slot,
                    role=role,
                    role_rank=role_rank,
                    expert_alignment=context.expert_alignment,
                )
                for slot in range(context.num_lanes)
            ),
        )
