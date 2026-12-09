# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""vLLM's DeepEP V2 receive on the FFN: the ``deepep_v2`` wire.

``DeepEPV2WorkerPrepareAndFinalize`` hands the experts kernel what vLLM's
``DeepEPV2PrepareAndFinalize._receiver`` hands it under native DP+EP:

- global expert ids (local slot + the rank's first expert), ``-1`` for routes
  to other ranks and for every row at or past the received token count, with
  the layer's own ``expert_map`` and expert count;
- ``ExpertTokensMetadata`` with the received-row prefix sum
  (``psum_recv_per_rank``) of a token-major receive, or the per-expert device
  counts of grouped rows for the kernels that read them;
- the rows quantized as vLLM's prepare step quantizes them (a tensor-wide
  dynamic scale over the received rows only), or the FP8 wire's rows and
  scales as they arrive.

Its format is ``PaddedStandard``, so vLLM pairs it only with kernels that
accept padded rows (Triton, DeepGEMM, Humming), as it pairs native DeepEP V2.
"""

from __future__ import annotations

from typing import Final

import torch
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    DeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (
    TritonOrDeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceDelegate,
)
from vllm.model_executor.layers.fused_moe.utils import (
    masked_amax_scale,
    moe_kernel_quantize_input,
)
from vllm.utils.deep_gemm import DeepGemmQuantScaleFMT

from afd_plugin.connectors.metadata import (
    BF16_PAYLOAD_FORMAT,
    DEEPEP_V2_WIRE,
    FP8_BLOCK128_PAYLOAD_FORMAT,
    FP8_BLOCK_SIZE,
    FP8_DTYPE,
    RoutedRows,
    grouped_topk_ids,
)
from afd_plugin.model_executor.ffn.gpu.expert_ids import globalize_topk_ids
from afd_plugin.model_executor.ffn.gpu.wires.base import AFDWorkerPrepareAndFinalize

# Kernels whose permute takes per-expert device counts instead of counting.
COUNT_CONSUMING_EXPERTS: Final = (TritonOrDeepGemmExperts, DeepGemmExperts)


def takes_fp8_block128_input(fused_experts: mk.FusedMoEExpertsModular) -> bool:
    """The kernel's input is what the FP8 wire carries: dynamic per-row FP8
    with one fp32 scale per 128 channels, quantized before the kernel."""
    block_shape = fused_experts.block_shape
    return (
        fused_experts.quant_dtype == FP8_DTYPE
        and block_shape is not None
        and block_shape[-1] == FP8_BLOCK_SIZE
        and not fused_experts.per_act_token_quant
        and fused_experts.a1_scale is None
        and not fused_experts.expects_unquantized_inputs
    )


def takes_fp8_wire(fused_experts: mk.FusedMoEExpertsModular) -> bool:
    """The kernel takes the FP8 wire's input as it arrives: block-128 FP8
    with row-major fp32 scales. vLLM's DeepEP V2 quantizes before dispatch
    for block-quantized kernels (``_quantize_before_dispatch``); the wire
    carries no packed UE8M0 (DeepGEMM's SM100 format) or transposed scales.
    """
    if not takes_fp8_block128_input(fused_experts):
        return False
    if fused_experts.quant_config.is_scale_transposed:
        return False
    return not (
        isinstance(fused_experts, COUNT_CONSUMING_EXPERTS)
        and DeepGemmQuantScaleFMT.from_oracle() == DeepGemmQuantScaleFMT.UE8M0
    )


def payload_formats(kernels: list[mk.FusedMoEExpertsModular]) -> frozenset[str]:
    """Wire formats every layer's kernel accepts.

    BF16 always works (quantized on receive as vLLM's prepare step would).
    FP8 needs every layer to take the FP8 wire's input as it arrives.
    """
    if kernels and all(takes_fp8_wire(kernel) for kernel in kernels):
        return frozenset({BF16_PAYLOAD_FORMAT, FP8_BLOCK128_PAYLOAD_FORMAT})
    return frozenset({BF16_PAYLOAD_FORMAT})


def quantize_rows(
    quant_config: FusedMoEQuantConfig, rows: RoutedRows
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """BF16 rows quantized for the kernel as vLLM's prepare step does.

    Rows past ``psum_recv_per_rank[-1]`` hold unspecified values, so a
    tensor-wide scale reduces over the live rows only, as
    ``DeepEPV2PrepareAndFinalize`` does.
    """
    scale = (
        quant_config.a1_gscale if quant_config.use_nvfp4_w4a4 else quant_config.a1_scale
    )
    if (
        rows.psum_recv_per_rank is not None
        and rows.x.numel() != 0
        and quant_config.act_scale_is_tensor_wide(scale)
    ):
        scale = masked_amax_scale(
            rows.x,
            quant_config.quant_dtype,
            num_valid=rows.psum_recv_per_rank[-1:],
        )
    return moe_kernel_quantize_input(
        rows.x,
        scale,
        quant_dtype=quant_config.quant_dtype,
        per_act_token_quant=quant_config.per_act_token_quant,
        block_shape=quant_config.block_shape,
        is_scale_swizzled=quant_config.is_scale_swizzled,
        is_scale_transposed=quant_config.is_scale_transposed,
        mx_alignment=quant_config.mx_alignment,
    )


class ReceiveBuffers:
    """Device buffers every layer's prepare step shares.

    The layers run one at a time on the caller's stream, also across
    micro-batches, and each layer's kernel consumes its ids and weights before
    the next layer's prepare, as with the workspaces.
    """

    def __init__(self) -> None:
        self.max_rows = 0
        self.max_top_k = 0
        self.topk_ids: torch.Tensor | None = None
        self.ones: torch.Tensor | None = None

    def reserve(self, max_rows: int, top_k: int, device: torch.device) -> None:
        """Allocate for ``max_rows`` rows of ``top_k``, before warm-up and
        graph capture, so captured graphs never allocate."""
        self.topk_ids = torch.empty(max_rows * top_k, dtype=torch.int32, device=device)
        self.ones = torch.ones(max_rows * top_k, dtype=torch.float32, device=device)
        self.max_rows, self.max_top_k = max_rows, top_k

    def check(self, num_rows: int, top_k: int) -> None:
        if num_rows > self.max_rows or top_k > self.max_top_k:
            raise RuntimeError(
                f"{num_rows} rows of top-{top_k} exceed the reserved "
                f"{self.max_rows} rows of top-{self.max_top_k}; call reserve()"
            )


class DeepEPV2WorkerPrepareAndFinalize(AFDWorkerPrepareAndFinalize):
    """vLLM's DeepEP V2 receive on rows the connector already received.

    One per MoE layer: ``post_init_setup`` records what the layer's kernel
    reads. The connector's lanes, buckets and combine stay outside.
    """

    wire = DEEPEP_V2_WIRE
    FORMAT = mk.FusedMoEActivationFormat.PaddedStandard

    def __init__(
        self,
        *,
        rank_expert_offset: int,
        num_local_experts: int,
        num_experts: int,
        buffers: ReceiveBuffers,
    ) -> None:
        super().__init__()
        self.rank_expert_offset = rank_expert_offset
        self.num_local_experts = num_local_experts
        self.num_experts = num_experts
        self.buffers = buffers
        self._kernel_name = "?"
        self._takes_expert_counts = False
        self._takes_fp8_input = False

    @property
    def inactive_id(self) -> int:
        """Global id of an inactive route or padding row: ``-1``, as vLLM's
        DeepEP V2 receive marks them."""
        return -1

    def kernel_expert_space(
        self, expert_map: torch.Tensor | None
    ) -> tuple[int, torch.Tensor | None]:
        """``(global_num_experts, expert_map)`` the kernel is called with: the
        layer's own (``expert_map`` is ``None`` without EP)."""
        return self.num_experts, expert_map

    def post_init_setup(self, fused_experts: mk.FusedMoEExperts) -> None:
        """Record what the paired kernel reads (``FusedMoEKernel`` calls this
        once, before checking the pairing)."""
        assert isinstance(fused_experts, mk.FusedMoEExpertsModular)
        self._kernel_name = type(fused_experts).__name__
        self._takes_expert_counts = isinstance(fused_experts, COUNT_CONSUMING_EXPERTS)
        self._takes_fp8_input = takes_fp8_block128_input(fused_experts)

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.PrepareResultType:
        if apply_router_weight_on_input:
            raise NotImplementedError(
                "router weights applied on the input are not supported"
            )
        rows = self.bound_rows()
        num_rows, top_k = rows.num_rows, rows.top_k
        self.buffers.check(num_rows, top_k)
        if rows.topk_weights is None and top_k != 1:
            raise ValueError("unweighted rows must have one route each")
        assert self.buffers.ones is not None
        weights = (
            rows.topk_weights
            if rows.topk_weights is not None
            else self.buffers.ones[:num_rows].view(num_rows, 1)
        )
        if rows.x_scale is not None:
            if not self._takes_fp8_input:
                raise ValueError(f"{self._kernel_name} takes no FP8 block-128 input")
            # The transport may return the scales MN-major (DeepEP lays them
            # out for DeepGEMM's own GEMM), but vLLM's kernels take them as
            # vLLM's prepare step makes them, row-major: DeepGEMM's permute
            # reads each row's scales as contiguous and would otherwise mix up
            # groups.
            x, x_scale = rows.x.contiguous(), rows.x_scale.contiguous()
        elif defer_input_quant:
            x, x_scale = rows.x, None
        else:
            x, x_scale = quantize_rows(quant_config, rows)
        return (
            x,
            x_scale,
            self._expert_tokens_meta(rows),
            self._global_ids(rows),
            weights,
        )

    def _global_ids(self, rows: RoutedRows) -> torch.Tensor:
        """``[R, K]`` int32 global ids in the shared buffer, as vLLM's DeepEP
        V2 receive globalizes them (one launch, no host read)."""
        assert self.buffers.topk_ids is not None
        num_rows, top_k = rows.num_rows, rows.top_k
        topk_ids = self.buffers.topk_ids[: num_rows * top_k].view(num_rows, top_k)
        if rows.topk_ids is not None:
            local_ids = rows.topk_ids.contiguous()
        else:
            # Grouped rows: derive the slot ids straight into the buffer.
            assert rows.expert_ends is not None
            local_ids = grouped_topk_ids(
                rows.expert_ends,
                num_rows,
                topk_ids,
                alignment=rows.expert_input_alignment,
            )
        return globalize_topk_ids(
            local_ids,
            topk_ids,
            rank_expert_offset=self.rank_expert_offset,
            num_local_experts=self.num_local_experts,
            inactive_id=self.inactive_id,
            psum_recv_per_rank=rows.psum_recv_per_rank,
        )

    def _expert_tokens_meta(self, rows: RoutedRows) -> mk.ExpertTokensMetadata | None:
        """The received-row prefix sum of a token-major receive, and the
        per-expert device counts of grouped rows for the kernels that read
        them."""
        counts = rows.slot_counts() if self._takes_expert_counts else None
        if counts is None and rows.psum_recv_per_rank is None:
            return None
        return mk.ExpertTokensMetadata(
            expert_num_tokens=counts,
            expert_num_tokens_cpu=None,
            psum_recv_per_rank=rows.psum_recv_per_rank,
        )

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        """Weight and reduce each row's routes into ``output``, as vLLM's
        local prepare/finalize does; the connector sends ``output`` back."""
        if isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate):
            weight_and_reduce_impl = TopKWeightAndReduceContiguous()
        weight_and_reduce_impl.apply(
            output=output,
            fused_expert_output=fused_expert_output,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )


__all__ = [
    "COUNT_CONSUMING_EXPERTS",
    "DeepEPV2WorkerPrepareAndFinalize",
    "ReceiveBuffers",
    "payload_formats",
    "quantize_rows",
    "takes_fp8_block128_input",
    "takes_fp8_wire",
]
