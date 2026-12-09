# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""This FFN rank's routed experts, run on vLLM's modular experts kernels.

Attention routes the tokens; the connector delivers the rows routed to this
rank's experts. vLLM builds every MoE layer and processes its weights for the
kernel ``--moe-backend`` selects, and this module runs that kernel
(``FusedMoEExpertsModular.apply``) on the delivered rows, without vLLM's
router, prepare/finalize or all-to-all. The kernel gets what vLLM's DeepEP V2
receive (``DeepEPV2PrepareAndFinalize``) would hand it: global expert ids with
the layer's ``expert_map``, ``ExpertTokensMetadata`` with the received row
prefix sum, and input quantized as vLLM's prepare step quantizes it.

- ``decomposed_routed_experts`` wraps the FFN model's construction so every
  ``RoutedExperts`` gets a modular kernel (``require_decomposed_backend``).
- ``FFNRoutedExperts`` binds each MoE layer's kernel after the load,
  describes the experts for the handshake (``spec``), reserves the
  workspaces (``reserve``) and returns one ``LayerExperts`` per layer
  (``layer``). Any modular kernel runs; AFD parity is GPU-tested for
  ``TritonExperts`` (BF16, block FP8) and DeepGEMM (block FP8).

Grouped rows (``RoutedRows.expert_ends``) on a DeepGEMM FP8 layer run vLLM's
grouped GEMM on the connector's layout in place instead of ``apply``'s
permute and gather (``m_grouped_fp8_gemm_nt_contiguous``,
``silu_mul_per_token_group_quant_fp8_colmajor``), with the routing weight
folded into the second GEMM's fp32 input scales. Temporary: once the
supported vLLM has PR 71667 (``ExpertTokensMetadata.expert_input_ends``),
pass the ends to ``DeepGemmExperts.apply`` instead.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from math import prod
from typing import Any, Final

import torch
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    DeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (
    TritonOrDeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    ExpertTokensMetadata,
    FusedMoEActivationFormat,
    FusedMoEExpertsModular,
    TopKWeightAndReduce,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import triton_weight
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import (
    masked_amax_scale,
    moe_kernel_quantize_input,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
    silu_mul_per_token_group_quant_fp8_colmajor,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    DeepGemmQuantScaleFMT,
    get_mk_alignment_for_contiguous_layout,
    is_deep_gemm_e8m0_used,
    m_grouped_fp8_gemm_nt_contiguous,
    mk_alignment_scope,
)

from afd_plugin.connectors.metadata import (
    BF16_PAYLOAD_FORMAT,
    FP8_BLOCK128_PAYLOAD_FORMAT,
    FP8_BLOCK_SIZE,
    FP8_DTYPE,
    ExpertsSpec,
    LayerExperts,
    RoutedRows,
    grouped_topk_ids,
)
from afd_plugin.model_executor.ffn.experts_shell import RoutedExpertsModel
from afd_plugin.model_executor.ffn.gpu.expert_ids import globalize_topk_ids

logger = logging.getLogger(__name__)

# vLLM's experts kernels in the Standard format (not PaddedStandard) that the
# FFN runs on received rows, on vLLM's Standard contract (every id a valid
# expert, see _id_space). vLLM's DeepEP V2 pairs only PaddedStandard kernels;
# any other Standard kernel fails at load. Qualified names, so the FFN imports
# no optional kernel package.
_FUSED_MOE_EXPERTS: Final = "vllm.model_executor.layers.fused_moe.experts"
_STANDARD_EXPERTS: Final = frozenset(
    f"{_FUSED_MOE_EXPERTS}.{name}"
    for name in (
        "marlin_moe.MarlinExperts",
        "cutlass_moe.CutlassExpertsFp8",
        "cutlass_moe.CutlassExpertsFp4",
        "cutlass_moe.CutlassExpertsMxfp4",
        "cutlass_moe.CutlassExpertsW4A8Fp8",
        "flashinfer_cutlass_moe.FlashInferExperts",
    )
)
# Kernels whose permute takes per-expert device counts instead of counting.
_COUNT_CONSUMING_EXPERTS: Final = (TritonOrDeepGemmExperts, DeepGemmExperts)
# TritonOrDeepGemmExperts runs Triton, not DeepGEMM, when the expert
# intermediate size is at most this (vLLM v0.34.0 ``_valid_deep_gemm``,
# skipped with E8M0 scales). The grouped path follows the same choice.
_TRITON_MAX_INTERMEDIATE: Final = 512


class DecomposedRoutedExperts(RoutedExperts):
    """vLLM's ``RoutedExperts`` that accepts only a modular experts kernel.

    Sets ``FusedMoEConfig.require_decomposed_backend`` before the kernel is
    picked, so vLLM's oracle skips monolithic kernels (router fused in) and
    an explicit monolithic ``--moe-backend`` fails before the weights load.
    """

    # Patch reason: vLLM has no setting that makes the MoE oracle return a
    # modular kernel for every layer of a model.
    # Patch functionality: set require_decomposed_backend on the layer's
    # FusedMoEConfig before RoutedExperts.__init__ selects the kernel; the rest
    # is vLLM's own constructor.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.34.0, vllm/model_executor/layers/fused_moe/routed_experts.py
    # Commit: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
    def __init__(
        self,
        layer_name: str,
        params_dtype: torch.dtype,
        moe_config: FusedMoEConfig,
        quant_config: QuantizationConfig | None,
        expert_map_manager: ExpertMapManager,
        ckpt_gate_proj_name: str = "gate_proj",
        ckpt_down_proj_name: str = "down_proj",
        ckpt_up_proj_name: str | None = "up_proj",
        is_fused_checkpoint_transposed: bool = False,
        renormalize: bool = True,
        use_grouped_topk: bool = False,
        num_expert_group: int | None = None,
        topk_group: int | None = None,
        custom_routing_function: Callable | None = None,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
        swiglu_limit: float | None = None,
        swiglu_alpha: float | None = None,
        swiglu_beta: float | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        apply_router_weight_on_input: bool = False,
        hash_indices_table: torch.Tensor | None = None,
    ):
        # ### PATCH START: modular experts kernels only.
        moe_config.require_decomposed_backend = True
        # ### PATCH END: modular experts kernels only.
        super().__init__(
            layer_name,
            params_dtype,
            moe_config,
            quant_config,
            expert_map_manager,
            ckpt_gate_proj_name,
            ckpt_down_proj_name,
            ckpt_up_proj_name,
            is_fused_checkpoint_transposed,
            renormalize,
            use_grouped_topk,
            num_expert_group,
            topk_group,
            custom_routing_function,
            scoring_func,
            routed_scaling_factor,
            swiglu_limit,
            swiglu_alpha,
            swiglu_beta,
            e_score_correction_bias,
            apply_router_weight_on_input,
            hash_indices_table,
        )


@contextmanager
def decomposed_routed_experts() -> Iterator[None]:
    """Build every ``RoutedExperts`` as ``DecomposedRoutedExperts`` meanwhile.

    ``RoutedExperts`` is a vLLM ``PluggableLayer``, so an out-of-tree class
    registered under its name covers every model and MoE layer. The
    registration is removed on exit.
    """
    name = RoutedExperts.__name__
    if name in op_registry_oot:
        raise RuntimeError(
            f"vLLM's {name} is already replaced by "
            f"{op_registry_oot[name].__qualname__}; the routed-experts FFN "
            "needs its own subclass to keep monolithic experts kernels out"
        )
    op_registry_oot[name] = DecomposedRoutedExperts
    try:
        yield
    finally:
        del op_registry_oot[name]


def _local_expert_ids(routed_experts: RoutedExperts) -> tuple[int, ...]:
    expert_map = routed_experts.expert_map_manager.expert_map
    if expert_map is None:
        return tuple(range(routed_experts.global_num_experts))
    return tuple(torch.where(expert_map != -1)[0].tolist())


def _qualified_name(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


@dataclass(frozen=True)
class _LayerKernel:
    """One MoE layer's bound vLLM experts kernel and weights."""

    fused_experts: FusedMoEExpertsModular
    w1: torch.Tensor
    w2: torch.Tensor
    activation: MoEActivation
    hidden_size: int
    num_local_experts: int
    # vLLM's id space: global expert ids, the first local one at the offset.
    rank_expert_offset: int
    global_num_experts: int
    # The layer's vLLM expert map (None without EP), or for a kernel that
    # needs every id to be a valid expert, that map with one more entry: the
    # sentinel expert inactive_id, mapped to -1.
    expert_map: torch.Tensor | None
    # Id of an inactive route: -1 for kernels that take padded rows (vLLM's
    # PaddedStandard format), else the sentinel expert.
    inactive_id: int
    takes_fp8_input: bool
    takes_expert_counts: bool
    reduce: TopKWeightAndReduce
    # Runs grouped rows with vLLM's grouped DeepGEMM in place (_run_grouped).
    reads_grouped_rows: bool = False

    def problem_size(self, num_rows: int, top_k: int) -> tuple[int, int]:
        """``(N, K)`` of ``workspace_shapes``, as the kernel derives them."""
        rows = torch.empty((num_rows, self.hidden_size), device="meta")
        ids = torch.empty((num_rows, top_k), dtype=torch.int32, device="meta")
        _, _, n, k, _ = self.fused_experts.moe_problem_size(rows, self.w1, self.w2, ids)
        return n, k

    def workspace_shapes(
        self, num_rows: int, top_k: int
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        n, k = self.problem_size(num_rows, top_k)
        return self.fused_experts.workspace_shapes(
            num_rows,
            n,
            k,
            top_k,
            self.global_num_experts,
            self.num_local_experts,
            None,
            self.activation,
        )


def _takes_fp8_block128_input(fused_experts: FusedMoEExpertsModular) -> bool:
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


def _reads_grouped_rows(
    fused_experts: FusedMoEExpertsModular,
    w1: torch.Tensor,
    w2: torch.Tensor,
    activation: MoEActivation,
) -> bool:
    """The layer can run grouped rows on vLLM's grouped DeepGEMM in place:
    a DeepGEMM kernel class with block-128 FP8 weights and input, plain SiLU,
    weight dimensions aligned to DeepGEMM's M alignment, and fp32 scales
    (SM90; SM100's packed UE8M0 scales cannot take the folded routing
    weight). ``TritonOrDeepGemmExperts`` qualifies only for the shapes where
    vLLM itself would run DeepGEMM."""
    if not isinstance(fused_experts, _COUNT_CONSUMING_EXPERTS):
        return False
    if (
        isinstance(fused_experts, TritonOrDeepGemmExperts)
        and not is_deep_gemm_e8m0_used()
        and w2.shape[2] <= _TRITON_MAX_INTERMEDIATE
    ):
        return False
    quant_config = fused_experts.quant_config
    alignment = get_mk_alignment_for_contiguous_layout()[0]
    return (
        _takes_fp8_block128_input(fused_experts)
        and activation == MoEActivation.SILU
        and quant_config.gemm1_clamp_limit is None
        and quant_config.gemm1_alpha in (None, 1.0)
        and quant_config.gemm1_beta in (None, 0.0)
        and fused_experts.w1_scale is not None
        and fused_experts.w2_scale is not None
        and w1.dtype == FP8_DTYPE
        and w2.dtype == FP8_DTYPE
        and w1.is_contiguous()
        and w2.is_contiguous()
        and w1.shape[1] % alignment == 0
        and w1.shape[2] % alignment == 0
        and w2.shape[1] % alignment == 0
        and w2.shape[2] % alignment == 0
        and current_platform.is_device_capability_family(90)
        and DeepGemmQuantScaleFMT.from_oracle() != DeepGemmQuantScaleFMT.UE8M0
    )


def _is_standard_experts(kernel_cls: type[FusedMoEExpertsModular]) -> bool:
    """A ``Standard``-format kernel the FFN runs: on the allow-list, by
    exact class (a subclass may change what it reads)."""
    return (
        kernel_cls.activation_format() == FusedMoEActivationFormat.Standard
        and _qualified_name(kernel_cls) in _STANDARD_EXPERTS
    )


def _id_space(
    where: str,
    routed_experts: RoutedExperts,
    *,
    takes_padded_rows: bool,
    device: torch.device,
) -> tuple[int, int, torch.Tensor | None, int]:
    """The ids the layer's kernel is called with, as vLLM calls it under EP.

    Returns ``(rank_expert_offset, global_num_experts, expert_map,
    inactive_id)``. Kernels that take padded rows (``PaddedStandard``) get
    vLLM's DeepEP V2 contract: global ids, ``-1`` for inactive routes, the
    layer's own expert map. Other kernels get vLLM's ``Standard`` contract,
    where every id is a valid expert and the map marks the ones held
    elsewhere: inactive routes and padding rows become a sentinel expert
    ``E`` that one extra map entry sends to ``-1``.
    """
    local_ids = _local_expert_ids(routed_experts)
    num_local_experts = routed_experts.local_num_experts
    offset = local_ids[0] if local_ids else 0
    if local_ids != tuple(range(offset, offset + num_local_experts)):
        raise RuntimeError(
            f"{where}: this rank holds experts {list(local_ids)}; the routed-"
            "experts FFN needs one contiguous range (linear expert placement)"
        )
    num_experts = routed_experts.global_num_experts
    layer_map = routed_experts.expert_map_manager.expert_map
    if layer_map is not None:
        layer_map = layer_map.to(device=device, dtype=torch.int32)
    if takes_padded_rows:
        return offset, num_experts, layer_map, -1
    base = (
        layer_map
        if layer_map is not None
        else torch.arange(num_experts, dtype=torch.int32, device=device)
    )
    sentinel = torch.full((1,), -1, dtype=torch.int32, device=device)
    return offset, num_experts + 1, torch.cat((base, sentinel)), num_experts


def _bind_layer(layer_idx: int, routed_experts: RoutedExperts) -> _LayerKernel:
    """Validate one MoE layer's vLLM kernel (fails closed) and bind it."""
    where = f"MoE layer {layer_idx}"
    moe_kernel = routed_experts.quant_method.moe_kernel
    # Backstop for a layer built outside decomposed_routed_experts.
    if moe_kernel is None or moe_kernel.is_monolithic:
        raise RuntimeError(
            f"{where}: vLLM built no modular experts kernel; the routed-experts "
            "FFN runs the layer's FusedMoEExpertsModular on routed rows, so set "
            "a --moe-backend with a modular kernel"
        )
    fused_experts = moe_kernel.fused_experts
    assert isinstance(fused_experts, FusedMoEExpertsModular)
    kernel_cls = type(fused_experts)
    activation_format = kernel_cls.activation_format()
    takes_padded_rows = activation_format.is_superset(
        FusedMoEActivationFormat.PaddedStandard
    )
    if not takes_padded_rows and not _is_standard_experts(kernel_cls):
        standard = sorted(name.rsplit(".", 1)[1] for name in _STANDARD_EXPERTS)
        raise RuntimeError(
            f"{where}: {kernel_cls.__name__} takes {activation_format.name} "
            "rows; the routed-experts FFN runs kernels that take padded rows "
            "(vLLM's PaddedStandard format, as vLLM's DeepEP V2 pairs them) "
            f"and the Standard kernels {standard}"
        )
    if routed_experts.apply_router_weight_on_input:
        raise RuntimeError(
            f"{where}: router weights applied on the input are not supported"
        )
    moe_config = routed_experts.moe_config
    if moe_config.hidden_dim_unpadded not in (None, moe_config.hidden_dim):
        raise RuntimeError(
            f"{where}: {kernel_cls.__name__} pads the hidden size "
            f"{moe_config.hidden_dim_unpadded} -> {moe_config.hidden_dim}; "
            "received rows are not padded"
        )
    reduce = fused_experts.finalize_weight_and_reduce_impl()
    if isinstance(reduce, TopKWeightAndReduceDelegate):
        reduce = TopKWeightAndReduceContiguous()
    num_local_experts = routed_experts.local_num_experts
    device = routed_experts.w13_weight.device
    rank_expert_offset, global_num_experts, expert_map, inactive_id = _id_space(
        where,
        routed_experts,
        takes_padded_rows=takes_padded_rows,
        device=device,
    )
    w1 = triton_weight(routed_experts, "w13_weight")
    w2 = triton_weight(routed_experts, "w2_weight")
    return _LayerKernel(
        fused_experts=fused_experts,
        w1=w1,
        w2=w2,
        activation=routed_experts.activation,
        hidden_size=moe_config.hidden_dim,
        num_local_experts=num_local_experts,
        rank_expert_offset=rank_expert_offset,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        inactive_id=inactive_id,
        takes_fp8_input=_takes_fp8_block128_input(fused_experts),
        takes_expert_counts=isinstance(fused_experts, _COUNT_CONSUMING_EXPERTS),
        reduce=reduce,
        reads_grouped_rows=_reads_grouped_rows(
            fused_experts, w1, w2, routed_experts.activation
        ),
    )


def _takes_fp8_wire(kernel: _LayerKernel) -> bool:
    """The kernel takes the FP8 wire's input as it arrives: block-128 FP8
    with row-major fp32 scales. vLLM's DeepEP V2 quantizes before dispatch
    for block-quantized kernels (``_quantize_before_dispatch``); the wire
    carries no packed UE8M0 (DeepGEMM's SM100 format) or transposed scales.
    """
    if not kernel.takes_fp8_input:
        return False
    if kernel.fused_experts.quant_config.is_scale_transposed:
        return False
    return not (
        kernel.takes_expert_counts
        and DeepGemmQuantScaleFMT.from_oracle() == DeepGemmQuantScaleFMT.UE8M0
    )


def _log_bound_kernels(kernels: dict[int, _LayerKernel]) -> None:
    """Log the vLLM experts kernel each MoE layer runs, once per class."""
    layers_by_kernel: dict[str, list[int]] = {}
    for layer_idx, kernel in kernels.items():
        name = _qualified_name(type(kernel.fused_experts))
        layers_by_kernel.setdefault(name, []).append(layer_idx)
    for name, layers in layers_by_kernel.items():
        logger.info(
            "Routed experts: %d MoE layers (%d..%d) run %s",
            len(layers),
            layers[0],
            layers[-1],
            name,
        )


def _describe(kernel: _LayerKernel) -> dict[str, Any]:
    fused_experts = kernel.fused_experts
    return {
        "experts": _qualified_name(type(fused_experts)),
        "quant_dtype": str(fused_experts.quant_dtype),
        "weight_quant_dtype": str(fused_experts.weight_quant_dtype),
        "block_shape": fused_experts.block_shape,
        "activation": str(kernel.activation),
        "w1": [str(kernel.w1.dtype), list(kernel.w1.shape)],
        "w2": [str(kernel.w2.dtype), list(kernel.w2.shape)],
        "reads_grouped_rows": kernel.reads_grouped_rows,
    }


def _quantize_input(
    fused_experts: FusedMoEExpertsModular, rows: RoutedRows
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """BF16 rows quantized for the kernel as vLLM's prepare step does.

    Rows past ``psum_recv_per_rank[-1]`` hold unspecified values, so a
    tensor-wide scale reduces over the live rows only, as
    ``DeepEPV2PrepareAndFinalize`` does.
    """
    if fused_experts.expects_unquantized_inputs:
        return rows.x, None
    quant_config = fused_experts.quant_config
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


def _expert_tokens_meta(
    kernel: _LayerKernel, rows: RoutedRows
) -> ExpertTokensMetadata | None:
    """vLLM's ``ExpertTokensMetadata`` for the rows: the received-row prefix
    sum of a token-major receive, and the per-expert device counts of grouped
    rows for the kernels that read them."""
    counts = rows.slot_counts() if kernel.takes_expert_counts else None
    if counts is None and rows.psum_recv_per_rank is None:
        return None
    return ExpertTokensMetadata(
        expert_num_tokens=counts,
        expert_num_tokens_cpu=None,
        psum_recv_per_rank=rows.psum_recv_per_rank,
    )


class FFNRoutedExperts:
    """This FFN rank's routed experts for every MoE layer, on vLLM's kernels.

    Built after each (re)load. All layers share one set of workspaces: they
    run one at a time on the caller's stream, also across micro-batches.
    """

    def __init__(self, model: RoutedExpertsModel) -> None:
        """Bind and validate every MoE layer's kernel and build ``spec``."""
        self.moe_layer_indices: tuple[int, ...] = tuple(
            model.get_experts_layer_indices()
        )
        self._kernels: dict[int, _LayerKernel] = {}
        expert_ids: dict[int, tuple[int, ...]] = {}
        for layer_idx in self.moe_layer_indices:
            routed_experts = model.get_routed_experts(layer_idx)
            self._kernels[layer_idx] = _bind_layer(layer_idx, routed_experts)
            expert_ids[layer_idx] = _local_expert_ids(routed_experts)
        _log_bound_kernels(self._kernels)
        payload_formats = self._input_formats()
        # Grouped rows run in place only if every layer can: the connector
        # pads the groups for all layers alike.
        self._grouped = bool(self._kernels) and all(
            kernel.reads_grouped_rows for kernel in self._kernels.values()
        )
        self._expert_alignment = (
            get_mk_alignment_for_contiguous_layout()[0] if self._grouped else 1
        )
        self._fp8_ue8m0 = self._grouped and is_deep_gemm_e8m0_used()
        if self._grouped:
            logger.info(
                "Routed experts read rows grouped per expert in place "
                "(vLLM grouped DeepGEMM, group alignment %d)",
                self._expert_alignment,
            )
        self.spec = ExpertsSpec(
            expert_ids=expert_ids,
            payload_formats=payload_formats,
            # vLLM's default for block-FP8 activation scales on this rank.
            fp8_use_ue8m0=(
                FP8_BLOCK128_PAYLOAD_FORMAT in payload_formats
                and is_deep_gemm_e8m0_used()
            ),
            descriptor={
                str(layer_idx): _describe(kernel)
                for layer_idx, kernel in self._kernels.items()
            },
            expert_alignment=self._expert_alignment,
        )
        self._max_rows = 0
        self._max_top_k = 0
        self._workspace13: torch.Tensor | None = None
        self._workspace2: torch.Tensor | None = None
        self._topk_ids: torch.Tensor | None = None
        self._ones: torch.Tensor | None = None
        # One callable per layer, built once: the runner asks for each layer
        # on every step.
        self._layers: dict[int, LayerExperts] = {
            layer_idx: partial(self._run, kernel)
            for layer_idx, kernel in self._kernels.items()
        }

    def _input_formats(self) -> frozenset[str]:
        """Wire formats every layer accepts.

        BF16 always works (quantized here as vLLM's prepare step would). FP8
        needs every layer to take the FP8 wire's input as it arrives.
        """
        kernels = self._kernels.values()
        if kernels and all(_takes_fp8_wire(kernel) for kernel in kernels):
            return frozenset({BF16_PAYLOAD_FORMAT, FP8_BLOCK128_PAYLOAD_FORMAT})
        return frozenset({BF16_PAYLOAD_FORMAT})

    def reserve(self, max_rows: int, top_k: int) -> None:
        """Allocate the workspaces for ``max_rows`` rows of ``top_k`` (the
        connector's ``max_received_rows``), before warm-up and graph capture,
        so captured graphs never allocate."""
        if not self._kernels or max_rows <= 0:
            return
        device = next(iter(self._kernels.values())).w1.device
        workspace13 = workspace2 = 0
        # The layers share the workspaces, so they must agree on their dtype.
        dtypes = {
            kernel.fused_experts.workspace_dtype(torch.bfloat16)
            for kernel in self._kernels.values()
        }
        if len(dtypes) != 1:
            raise RuntimeError(
                "MoE layers need different workspace dtypes "
                f"{sorted(map(str, dtypes))}; the routed-experts FFN shares one "
                "set of workspaces"
            )
        dtype = dtypes.pop()
        for kernel in self._kernels.values():
            shape13, shape2, out_shape = kernel.workspace_shapes(max_rows, top_k)
            workspace13 = max(workspace13, prod(shape13), prod(out_shape))
            workspace2 = max(workspace2, prod(shape2))
            if kernel.reads_grouped_rows and top_k == 1:
                # _run_grouped: BF16 gate/up rows in workspace2, the FP8
                # activation (half the width) in workspace13's bytes.
                gate_up = kernel.w1.shape[1]
                workspace2 = max(workspace2, max_rows * gate_up)
                workspace13 = max(
                    workspace13, -(-max_rows * (gate_up // 2) // dtype.itemsize)
                )
        self._workspace13 = torch.empty(workspace13, dtype=dtype, device=device)
        self._workspace2 = torch.empty(workspace2, dtype=dtype, device=device)
        self._topk_ids = torch.empty(max_rows * top_k, dtype=torch.int32, device=device)
        self._ones = torch.ones(max_rows * top_k, dtype=torch.float32, device=device)
        self._max_rows, self._max_top_k = max_rows, top_k

    def layer(self, layer_idx: int) -> LayerExperts:
        """MoE layer ``layer_idx``'s experts as ``experts(rows, out)``."""
        return self._layers[layer_idx]

    def _run(self, kernel: _LayerKernel, rows: RoutedRows, out: torch.Tensor) -> None:
        num_rows, top_k = rows.num_rows, rows.top_k
        # A zero-row GEMM is invalid for some kernels (Marlin). The row count
        # is a shape, so captured graphs never take this branch.
        if num_rows == 0:
            return
        if num_rows > self._max_rows or top_k > self._max_top_k:
            raise RuntimeError(
                f"{num_rows} rows of top-{top_k} exceed the reserved "
                f"{self._max_rows} rows of top-{self._max_top_k}; call reserve()"
            )
        assert self._topk_ids is not None and self._ones is not None
        assert self._workspace13 is not None and self._workspace2 is not None
        if rows.topk_weights is None and top_k != 1:
            raise ValueError("unweighted rows must have one route each")
        if self._takes_grouped(kernel, rows, out):
            self._run_grouped(kernel, rows, out)
            return
        topk_ids = self._global_topk_ids(kernel, rows)
        topk_weights = (
            rows.topk_weights
            if rows.topk_weights is not None
            else self._ones[:num_rows].view(num_rows, 1)
        )
        fused_experts = kernel.fused_experts
        if rows.x_scale is not None:
            if not kernel.takes_fp8_input:
                raise ValueError(
                    f"{type(fused_experts).__name__} takes no FP8 block-128 input"
                )
            # The transport may return the scales MN-major (DeepEP lays them out
            # for DeepGEMM's own GEMM), but vLLM's kernels take them as vLLM's
            # prepare step makes them, row-major: DeepGEMM's permute reads each
            # row's scales as contiguous and would otherwise mix up groups.
            x, x_scale = rows.x.contiguous(), rows.x_scale.contiguous()
        else:
            x, x_scale = _quantize_input(fused_experts, rows)
        shape13, shape2, fused_shape = kernel.workspace_shapes(num_rows, top_k)
        workspace13 = self._workspace13[: prod(shape13)].view(shape13)
        workspace2 = self._workspace2[: prod(shape2)].view(shape2)
        # A kernel that weights and reduces itself writes straight into out.
        writes_out = (
            isinstance(kernel.reduce, TopKWeightAndReduceNoOP)
            and tuple(fused_shape) == tuple(out.shape)
            and fused_experts.workspace_dtype(out.dtype) == out.dtype
            and out.is_contiguous()
        )
        fused_out = out
        if not writes_out:
            fused_out = self._workspace13[: prod(fused_shape)].view(fused_shape)
        unfinalized = fused_experts.apply(
            output=fused_out,
            hidden_states=x,
            w1=kernel.w1,
            w2=kernel.w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=kernel.activation,
            global_num_experts=kernel.global_num_experts,
            expert_map=kernel.expert_map,
            a1q_scale=x_scale,
            a2_scale=fused_experts.a2_scale,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=_expert_tokens_meta(kernel, rows),
            apply_router_weight_on_input=False,
        )
        if unfinalized is not None:
            raise RuntimeError(
                f"{type(fused_experts).__name__} left its top-k reduction open"
            )
        if not writes_out:
            kernel.reduce.apply(
                output=out,
                fused_expert_output=fused_out,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                apply_router_weight_on_input=False,
            )

    def _global_topk_ids(self, kernel: _LayerKernel, rows: RoutedRows) -> torch.Tensor:
        """``[R, K]`` int32 global ids in the reserved buffer, as vLLM's DeepEP
        V2 receive globalizes them (one launch, no host read)."""
        assert self._topk_ids is not None
        num_rows, top_k = rows.num_rows, rows.top_k
        topk_ids = self._topk_ids[: num_rows * top_k].view(num_rows, top_k)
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
            rank_expert_offset=kernel.rank_expert_offset,
            num_local_experts=kernel.num_local_experts,
            inactive_id=kernel.inactive_id,
            psum_recv_per_rank=rows.psum_recv_per_rank,
        )

    def _takes_grouped(
        self, kernel: _LayerKernel, rows: RoutedRows, out: torch.Tensor
    ) -> bool:
        """Host-side shape checks only, so a captured graph keeps its path."""
        return (
            self._grouped
            and kernel.reads_grouped_rows
            and rows.expert_ends is not None
            and rows.expert_input_alignment == self._expert_alignment
            and rows.topk_weights is not None
            # vLLM's activation kernel takes whole 128-row blocks; the
            # transport rounds its receive rows up to the group alignment.
            and rows.num_rows % FP8_BLOCK_SIZE == 0
            and out.dtype == torch.bfloat16
            and out.is_contiguous()
            and tuple(out.shape) == (rows.num_rows, kernel.hidden_size)
        )

    def _run_grouped(
        self, kernel: _LayerKernel, rows: RoutedRows, out: torch.Tensor
    ) -> None:
        """Grouped rows on vLLM's grouped DeepGEMM, in the connector's layout:
        GEMM, SiLU-mul with FP8 requant, GEMM over the groups of
        ``rows.expert_ends``, as ``DeepGemmExperts.apply`` runs between its
        permute and gather. Alignment gaps and tail rows of ``out`` are not
        written."""
        assert rows.expert_ends is not None and rows.topk_weights is not None
        assert self._workspace13 is not None and self._workspace2 is not None
        num_rows = rows.num_rows
        x, x_scale = rows.x, rows.x_scale
        if x_scale is None:
            # BF16 wire: quantize as vLLM's prepare step would for DeepGEMM,
            # with the scales MN-major (DeepGEMM's own layout).
            x, x_scale = per_token_group_quant_fp8(
                x,
                FP8_BLOCK_SIZE,
                column_major_scales=True,
                use_ue8m0=self._fp8_ue8m0,
            )
        fused_experts = kernel.fused_experts
        gate_up_size = kernel.w1.shape[1]
        gate_up = self._workspace2[: num_rows * gate_up_size].view(
            num_rows, gate_up_size
        )
        activated = self._workspace13.view(FP8_DTYPE)[
            : num_rows * (gate_up_size // 2)
        ].view(num_rows, gate_up_size // 2)
        # DeepGEMM's BLOCK_M cap is process-wide; pin it to the agreed
        # alignment as DeepGemmExperts.apply does (a mismatch reads the wrong
        # expert id).
        with mk_alignment_scope(rows.expert_input_alignment):
            m_grouped_fp8_gemm_nt_contiguous(
                (x, x_scale),
                (kernel.w1, fused_experts.w1_scale),
                gate_up,
                rows.expert_ends,
                use_psum_layout=True,
            )
            activated, activated_scale = silu_mul_per_token_group_quant_fp8_colmajor(
                input=gate_up,
                output=activated,
                use_ue8m0=self._fp8_ue8m0,
                group_size=FP8_BLOCK_SIZE,
                expert_ends=rows.expert_ends,
                expert_alignment=rows.expert_input_alignment,
            )
            # out[r] = w[r] * (q[r] * s[r]) @ W2^T: the second GEMM is linear
            # in each row, so the routing weight scales the row's fp32 input
            # scales instead of a pass over the BF16 rows.
            activated_scale.mul_(rows.topk_weights)
            m_grouped_fp8_gemm_nt_contiguous(
                (activated, activated_scale),
                (kernel.w2, fused_experts.w2_scale),
                out,
                rows.expert_ends,
                use_psum_layout=True,
            )


__all__ = [
    "DecomposedRoutedExperts",
    "FFNRoutedExperts",
    "decomposed_routed_experts",
]
