# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Only the type contract remains for the legacy single-window connector."""

from typing import TYPE_CHECKING

if not TYPE_CHECKING:
    raise RuntimeError(
        "CAMAsyncMegaAFDConnector requires the retired A5 CANN operators. "
        "This branch supports standalone DeepGEMM operators only."
    )

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Protocol

    import torch
    import torch.distributed as distributed

    SPLIT_SEQUENCE_MAX: int

    class SplitBuffer(Protocol):
        def stop_idle_ffn(self) -> None: ...
        def destroy(self) -> None: ...

    class DispatchTicket(Protocol):
        completion: torch.Tensor

    def split_sequence(iteration: int) -> int: ...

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
    ) -> SplitBuffer: ...

    def atten_send(
        activations: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        buffer: SplitBuffer,
        dp_ranks: list[int],
        sequence: int,
        layer_index: int = 0,
    ) -> DispatchTicket: ...

    def atten_recv(
        ticket: DispatchTicket,
        buffer: SplitBuffer,
        shared_weight1: list[torch.Tensor] | None = None,
        shared_weight2: list[torch.Tensor] | None = None,
        shared_scales1: list[torch.Tensor] | None = None,
        shared_scales2: list[torch.Tensor] | None = None,
    ) -> torch.Tensor: ...

    def mega_ffn(
        weight1: list[torch.Tensor],
        weight2: list[torch.Tensor],
        weight_scales1: list[torch.Tensor],
        weight_scales2: list[torch.Tensor],
        buffer: SplitBuffer,
    ) -> torch.Tensor: ...
