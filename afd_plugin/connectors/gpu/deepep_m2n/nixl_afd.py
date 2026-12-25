# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NIXL AFD transport of the DeepEP M2N connector.

Dispatch and combine run on NIXL's ``ElasticBuffer`` in AFD mode
(``role``): one buffer per lane on the transport group, as afdEP-comm does.

Each buffer launches its kernels on NIXL's default SM count
(``num_launch_sms``) and NIXL sets up its network itself, so the transport's
traits list ``num_sms``, ``num_qps`` and ``network`` as ignored. Across NVLink
domains NIXL runs hybrid AFD (RDMA between domains).

Experimental: needs NIXL with AFD mode: NIXL's ``dev/nixl_afd`` branch
(under review in https://github.com/ai-dynamo/nixl/pull/2917), not merged
into NIXL ``main`` yet.
Buffer setup as in NIXL's ``runtime/ep/tests/elastic/test_afd.py``.

NIXL AFD options not used yet: #735.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.distributed as dist
from nixl.runtime import ep

from afd_plugin.connectors.gpu.deepep_m2n.transport import (
    NIXL_AFD_TRANSPORT_TRAITS,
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
    recv_topk_idx: torch.Tensor | None
    recv_topk_weights: torch.Tensor
    recv_count_psum: torch.Tensor
    recv_counts_host: list[int]
    recv_token_count: torch.Tensor
    handle: NixlDispatchHandle


class NixlLane:
    """One NIXL buffer; one exchange in flight."""

    def __init__(
        self,
        buffer: ep.ElasticBuffer,
        *,
        role: str,
        role_rank: int,
        expert_alignment: int,
        token_major: bool,
    ) -> None:
        self.buffer = buffer
        self.role = role
        self.role_rank = role_rank
        self.expert_alignment = expert_alignment
        # NIXL's compact receive is token-major; expanded is grouped per expert.
        self.do_expand = not token_major
        self.topk_idx_dtype = ep.topk_idx_t
        self.logical_domain = (
            buffer.max_num_scaleout_ranks,
            buffer.max_num_scaleup_ranks,
        )
        self._pending: ep.EPHandle | None = None

    # The connector relies on the lane to refuse a second exchange per stage.
    def _begin(self) -> None:
        if self._pending is not None:
            raise RuntimeError("nixl_afd lane already has an exchange in flight")

    def _end(self) -> ep.EPHandle:
        if self._pending is None:
            raise RuntimeError("nixl_afd lane has no exchange in flight")
        pending, self._pending = self._pending, None
        return pending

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
        self._begin()
        self._pending, _ = self.buffer.dispatch_send(
            x if x_scale is None else (x, x_scale),
            ids,
            weights,
            num_max_tokens_per_rank=bucket,
            expert_alignment=self.expert_alignment,
            do_expand=self.do_expand,
        )

    def source_collect(self) -> torch.Tensor:
        combined, _, _ = self.buffer.combine_recv(self._end())
        return combined

    def worker_receive(
        self, *, bucket: int, read_host_counts: bool = False
    ) -> NixlReceiveResult:
        self._begin()
        payload, recv_ids, recv_weights, ep_handle, _ = self.buffer.dispatch_recv(
            with_weights=True,
            do_cpu_sync=read_host_counts,
            do_expand=self.do_expand,
            num_max_tokens_per_rank=bucket,
            expert_alignment=self.expert_alignment,
        )
        self._pending = ep_handle
        recv_x, recv_scale = payload if isinstance(payload, tuple) else (payload, None)
        # On the device, so valid without the host sync and in graphs.
        count = ep_handle.num_recv_tokens_device.view(1)
        if not self.do_expand and not read_host_counts:
            # Without the host sync NIXL returns its maximum rows and leaves the
            # ids past the received count unset; the experts expect -1 there.
            rows = torch.arange(len(recv_ids), device=recv_ids.device)
            recv_ids.masked_fill_((rows >= count)[:, None], -1)
        return NixlReceiveResult(
            recv_x=recv_x,
            recv_scale=recv_scale,
            recv_topk_idx=None if self.do_expand else recv_ids,
            recv_topk_weights=recv_weights,
            recv_count_psum=ep_handle.psum_num_recv_tokens_per_expert,
            recv_counts_host=list(ep_handle.num_recv_tokens_per_expert_list),
            recv_token_count=count,
            handle=NixlDispatchHandle(ep_handle, recv_x),
        )

    def worker_reply(self, rows: torch.Tensor, receipt: NixlDispatchHandle) -> None:
        self._end()
        self.buffer.combine_send(rows, receipt.ep_handle)


class NixlLanes:
    """The lanes, a NIXL buffer each."""

    def __init__(self, lanes: tuple[NixlLane, ...], group: dist.ProcessGroup) -> None:
        self._lanes = lanes
        self._group = group

    def __len__(self) -> int:
        return len(self._lanes)

    def __getitem__(self, lane: int) -> NixlLane:
        return self._lanes[lane]

    def __iter__(self) -> Iterator[NixlLane]:
        return iter(self._lanes)

    def close(self) -> None:
        # Collective, as NIXL's README asks before destroy(): drain each
        # buffer's transport, then meet every peer on the host.
        torch.cuda.synchronize()
        for lane in self._lanes:
            lane.buffer.barrier(with_cpu_sync=True)
        dist.barrier(group=self._group)
        for lane in self._lanes:
            lane.buffer.destroy()


class NixlAFDTransport(M2NTransport):
    """A NIXL ``ElasticBuffer`` per lane on the transport group."""

    traits = NIXL_AFD_TRANSPORT_TRAITS

    def build_lanes(self, context: LaneBuildContext) -> M2NLanes[NixlDispatchHandle]:
        layout = context.transport_layout
        group = context.group
        rank, world = group.rank(), group.size()
        roles = [role for role, _ in layout.order]
        role = roles[rank]
        buffers: list[ep.ElasticBuffer] = []
        try:
            for _ in range(context.num_lanes):
                buffers.append(
                    ep.ElasticBuffer(
                        world_rank=rank,
                        max_num_scaleout_ranks=layout.num_domains,
                        max_num_scaleup_ranks=layout.domain_size,
                        num_max_tokens_per_rank=context.capacity_tokens_per_rank,
                        hidden=context.hidden_size,
                        num_experts_per_rank=context.num_experts // context.ffn_ranks,
                        num_topk=context.top_k,
                        use_fp8_dispatch=context.use_fp8_payload,
                        store=group.get_group_store(),
                        num_cpu_timeout_secs=context.cpu_timeout_s,
                        num_gpu_timeout_secs=context.gpu_timeout_s,
                        explicitly_destroy=True,
                        role=ep.AFDRole(role),
                        # The AFD peers are fixed; unset, NIXL sizes each role
                        # for world - 1 ranks.
                        max_attention_ranks=context.attention_ranks,
                        max_ffn_ranks=context.ffn_ranks,
                    )
                )
            peers = [peer for peer in range(world) if peer != rank]
            for lane, buffer in enumerate(buffers):
                # Buffers on one store with the same rank ids need their own keys.
                buffer.connect_ranks(
                    peers,
                    key_prefix=f"nixl_afd/lane{lane}",
                    timeout_secs=context.cpu_timeout_s,
                )
            # NIXL activates AFD peers together, after all of them have connected.
            dist.barrier(group=group)
            for buffer in buffers:
                buffer.set_active_ranks(list(range(world)))
        except BaseException:
            # The connector never gets these buffers, so its close() cannot.
            for buffer in buffers:
                buffer.destroy()
            raise
        # NIXL orders FFN ranks by rank (set_active_ranks sorts them); role_rank
        # counts the same way.
        role_rank = roles[:rank].count(role)
        return NixlLanes(
            tuple(
                NixlLane(
                    buffer,
                    role=role,
                    role_rank=role_rank,
                    expert_alignment=context.expert_alignment,
                    token_major=context.token_major,
                )
                for buffer in buffers
            ),
            group,
        )
