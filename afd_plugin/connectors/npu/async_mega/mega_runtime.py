# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Shared registered MTE window and per-request ownership."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.distributed as distributed

from afd_plugin.compat.npu.ops import ensure_mega_ops_available

from .mega_layout import SplitLayout

ensure_mega_ops_available()

from afd_plugin._C_afd_async_mega import (  # noqa: E402
    SPLIT_SEQUENCE_MAX,
    CommContextManager,
)

_PAIR_INVALID_DP = -1
_PAIR_INVALID_SEQUENCE = 0
_PAIR_MAX_SOURCES = 2


def split_sequence(iteration: int) -> int:
    """Map a one-based per-DP iteration to the wire generation."""
    if iteration < 1:
        raise ValueError("Split iterations start at 1")
    return (iteration - 1) % SPLIT_SEQUENCE_MAX + 1


class SplitBuffer:
    def __init__(
        self,
        group: distributed.ProcessGroup,
        attention_ranks: int,
        moe_ranks: int,
        num_experts: int,
        capacity: int,
        hidden: int,
        intermediate: int,
        top_k: int,
        shared_experts: int = 0,
        dispatch_dtype: torch.dtype = torch.float8_e4m3fn,
        combine_quant_mode: int = 0,
        prefetch: bool = False,
        activation_mode: int = 0,
        activation_submode: int = 0,
        activation_parameters: Sequence[float] = (3.4028234663852886e38, 1.702, 1.0),
        attn_ranks_per_dp: int = 1,
    ) -> None:
        self.rank = distributed.get_rank(group)
        self.layout = SplitLayout(
            attention_ranks,
            moe_ranks,
            num_experts,
            capacity,
            hidden,
            top_k,
            prefetch,
            combine_quant_mode,
            is_attention=self.rank < attention_ranks,
            attn_ranks_per_dp=attn_ranks_per_dp,
        )
        if (
            attention_ranks < 1
            or moe_ranks < 1
            or self.layout.world_size > 768
            or num_experts % moe_ranks
            or distributed.get_world_size(group) != self.layout.world_size
        ):
            raise ValueError(
                "Use a union group ordered [Attention ranks, MoE ranks], "
                "with E divisible by M"
            )
        if dispatch_dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            raise ValueError(
                "Split MTE supports FP8 activations (A8W8 or A8W4), not A4W4"
            )
        if (
            not 256 <= intermediate <= 4096
            or intermediate % 128
            or not 0 <= shared_experts <= 4
        ):
            raise ValueError("Invalid intermediate width or shared expert count")
        self.group = group
        self.shared_experts = shared_experts
        self.activation_parameters = list(activation_parameters)
        self.launch = 0
        self._configuration = [
            attention_ranks,
            moe_ranks,
            num_experts,
            capacity,
            hidden,
            intermediate * 2,
            top_k,
            4 if dispatch_dtype == torch.float8_e4m3fn else 3,
            combine_quant_mode,
            int(prefetch),
            self.layout.buffer_bytes,
            0,
            shared_experts,
            0,
            0,
            activation_mode,
            activation_submode,
        ]
        # Complete the warmup before host-side topology queries and channel creation.
        check = torch.zeros(1, device="npu")
        distributed.all_reduce(check, group=group)
        torch.npu.synchronize()
        name = group._get_backend(torch.device("npu")).get_hccl_comm_name(
            self.rank, init_comm=True
        )
        self.manager = CommContextManager(
            name,
            self.layout.world_size,
            backend="channel",
            opName="mega_split_mte",
            customCclBufferSize=self.layout.buffer_bytes,
        )
        self.context = self.manager.create_context()
        if self.manager.topo_type != 0:
            raise ValueError(
                "This split protocol requires a same-supernode MTE topology; "
                "URMA is unchanged"
            )
        torch.npu.synchronize()
        distributed.barrier(group=group)

    def configuration(
        self, dp_ranks: list[int], sequence: int, tokens: int
    ) -> list[int]:
        width = self.layout.attn_ranks_per_dp
        start = self.rank // width * width
        if sorted(dp_ranks) != list(range(start, start + width)):
            raise ValueError(
                "dp_ranks must match this Attention rank's contiguous DP group"
            )
        if not 1 <= sequence <= SPLIT_SEQUENCE_MAX:
            raise ValueError(
                f"Use consecutive per-DP sequences in [1, {SPLIT_SEQUENCE_MAX}], "
                "wrapping to 1"
            )
        return self.launch_configuration(sequence, tokens)

    def launch_configuration(self, sequence_or_dp_width: int, tokens: int) -> list[int]:
        self.launch = self.launch % SPLIT_SEQUENCE_MAX + 1
        values = self._configuration.copy()
        values[11], values[13], values[14] = sequence_or_dp_width, tokens, self.launch
        return values

    def pair_configuration(
        self, sources: Sequence[tuple[int, int]]
    ) -> list[int]:
        """Return the test-only 22-value F configuration for an explicit plan.

        ``sources`` carries one or two ``(dp_index, sequence)`` pairs.  The
        legacy 17-value path stays on ``launch_configuration``; this method is
        the only place that appends the explicit-plan fields.  The binding and
        host tiling reject these explicit plans until device protocol support
        is implemented.
        """
        if self.rank < self.layout.attention_ranks:
            raise ValueError("explicit pair plans must run on a MoE rank")
        if not 1 <= len(sources) <= _PAIR_MAX_SOURCES:
            raise ValueError("explicit pair plan requires one or two sources")

        dp_count = self.layout.attention_ranks // self.layout.attn_ranks_per_dp
        seen: set[int] = set()
        normalized: list[tuple[int, int]] = []
        for source in sources:
            if len(source) != 2:
                raise ValueError("each source must be a (dp, sequence) pair")
            dp, sequence = source
            if isinstance(dp, bool) or not isinstance(dp, int):
                raise ValueError("source DP must be an integer")
            if isinstance(sequence, bool) or not isinstance(sequence, int):
                raise ValueError("source sequence must be an integer")
            if not 0 <= dp < dp_count:
                raise ValueError(f"source DP {dp} is outside [0, {dp_count})")
            if not 1 <= sequence <= SPLIT_SEQUENCE_MAX:
                raise ValueError(
                    f"Use per-source sequences in [1, {SPLIT_SEQUENCE_MAX}], "
                    "wrapping to 1"
                )
            if dp in seen:
                raise ValueError("explicit pair plan selects the same DP twice")
            seen.add(dp)
            normalized.append((dp, sequence))

        first = normalized[0]
        second = (
            normalized[1]
            if len(normalized) == 2
            else (_PAIR_INVALID_DP, _PAIR_INVALID_SEQUENCE)
        )
        self.launch = self.launch % SPLIT_SEQUENCE_MAX + 1
        values = self._configuration.copy()
        values[11] = self.layout.attn_ranks_per_dp
        values[13] = self.layout.capacity
        values[14] = self.launch
        values.extend(
            (len(normalized), first[0], first[1], second[0], second[1])
        )
        return values

    def destroy(self) -> None:
        # Caller drains all role streams and synchronizes the union group first.
        self.manager.destroy()


def create_mega_split_buffer(
    group: distributed.ProcessGroup,
    attention_ranks: int,
    moe_ranks: int,
    num_experts: int,
    capacity: int,
    hidden: int,
    intermediate: int,
    top_k: int,
    shared_experts: int = 0,
    dispatch_dtype: torch.dtype = torch.float8_e4m3fn,
    combine_quant_mode: int = 0,
    prefetch: bool = False,
    activation_mode: int = 0,
    activation_submode: int = 0,
    activation_parameters: Sequence[float] = (3.4028234663852886e38, 1.702, 1.0),
    attn_ranks_per_dp: int = 1,
) -> SplitBuffer:
    return SplitBuffer(
        group=group,
        attention_ranks=attention_ranks,
        moe_ranks=moe_ranks,
        num_experts=num_experts,
        capacity=capacity,
        hidden=hidden,
        intermediate=intermediate,
        top_k=top_k,
        shared_experts=shared_experts,
        dispatch_dtype=dispatch_dtype,
        combine_quant_mode=combine_quant_mode,
        prefetch=prefetch,
        activation_mode=activation_mode,
        activation_submode=activation_submode,
        activation_parameters=activation_parameters,
        attn_ranks_per_dp=attn_ranks_per_dp,
    )


@dataclass
class DispatchTicket:
    snapshot_data: torch.Tensor
    snapshot_scales: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    dp_ranks: list[int]
    sequence: int
    configuration: list[int]
    completion: torch.Tensor


def atten_send(
    activations: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    buffer: SplitBuffer,
    dp_ranks: list[int],
    sequence: int,
    layer_index: int = 0,
) -> DispatchTicket:
    if not isinstance(layer_index, int) or not 0 <= layer_index < 2**24:
        raise ValueError("layer_index must be an integer in [0, 2**24)")
    if buffer.rank not in dp_ranks:
        raise ValueError("dispatch_send must run on an Attention member of this DP")
    configuration = buffer.configuration(dp_ranks, sequence, activations.shape[0])
    topk_weights = topk_weights.float().contiguous()
    send = torch.ops.afd_ascend.afd_async_atten_send
    snapshot_data, snapshot_scales, completion = send(
        buffer.context,
        activations,
        topk_ids,
        topk_weights,
        configuration,
        dp_ranks,
        buffer.activation_parameters,
        layer_index,
    )
    return DispatchTicket(
        snapshot_data,
        snapshot_scales,
        topk_ids,
        topk_weights,
        list(dp_ranks),
        sequence,
        configuration,
        completion,
    )


def atten_recv(
    ticket: DispatchTicket,
    buffer: SplitBuffer,
    shared_weight1: list[torch.Tensor] | None = None,
    shared_weight2: list[torch.Tensor] | None = None,
    shared_scales1: list[torch.Tensor] | None = None,
    shared_scales2: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    if buffer.rank not in ticket.dp_ranks:
        raise ValueError(
            "combine_recv must consume this Attention rank's dispatch ticket"
        )
    if buffer.shared_experts == 0:
        # The CANN dynamic-input signature needs a dtype even when no dense
        # expert executes.
        dtype = (
            torch.float8_e4m3fn if ticket.configuration[7] == 4 else torch.float8_e5m2
        )
        empty_dtype = torch.empty(0, device=buffer.context.device, dtype=dtype)
        empty_scale = torch.empty(
            0, device=buffer.context.device, dtype=torch.float8_e8m0fnu
        )
        shared_weight1 = shared_weight2 = [empty_dtype]
        shared_scales1 = shared_scales2 = [empty_scale]
    recv = torch.ops.afd_ascend.afd_async_atten_recv
    output, completion = recv(
        buffer.context,
        ticket.topk_ids,
        ticket.topk_weights,
        ticket.snapshot_data,
        ticket.snapshot_scales,
        shared_weight1,
        shared_weight2,
        shared_scales1,
        shared_scales2,
        ticket.configuration,
        ticket.dp_ranks,
        buffer.activation_parameters,
    )
    return output


def mega_ffn(
    weight1: list[torch.Tensor],
    weight2: list[torch.Tensor],
    weight_scales1: list[torch.Tensor],
    weight_scales2: list[torch.Tensor],
    buffer: SplitBuffer,
) -> torch.Tensor:
    if buffer.rank < buffer.layout.attention_ranks:
        raise ValueError("fused_moe must run on a MoE rank")
    configuration = buffer.launch_configuration(
        buffer.layout.attn_ranks_per_dp, buffer.layout.capacity
    )
    return torch.ops.afd_ascend.afd_async_mega_ffn(
        buffer.context,
        weight1,
        weight2,
        weight_scales1,
        weight_scales2,
        configuration,
        buffer.activation_parameters,
    )


def mega_ffn_pair(
    weight1: list[torch.Tensor],
    weight2: list[torch.Tensor],
    weight_scales1: list[torch.Tensor],
    weight_scales2: list[torch.Tensor],
    buffer: SplitBuffer,
    sources: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """Test-only explicit-plan entry point, rejected until device support lands."""
    if buffer.rank < buffer.layout.attention_ranks:
        raise ValueError("fused_moe must run on a MoE rank")
    configuration = buffer.pair_configuration(sources)
    return torch.ops.afd_ascend.afd_async_mega_ffn(
        buffer.context,
        weight1,
        weight2,
        weight_scales1,
        weight_scales2,
        configuration,
        buffer.activation_parameters,
    )
