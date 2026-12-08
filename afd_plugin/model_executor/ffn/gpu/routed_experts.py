# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""This FFN rank's routed experts, run on vLLM's modular experts kernels.

Attention routes the tokens; the connector delivers the rows routed to this
rank's experts. vLLM builds every MoE layer and processes its weights for the
kernel ``--moe-backend`` selects, and this module runs that kernel
(``FusedMoEExpertsModular.apply``) on the delivered rows, without vLLM's
router, prepare/finalize or all-to-all.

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
folded into the second GEMM's fp32 input scales. On SM100, where DeepGEMM
reads packed UE8M0 scales, the FFN hands the kernel contiguous fp32 scales
(the kernel packs live rows itself) and applies the routing weight to the
BF16 rows after the second GEMM instead (packed int32 scales cannot carry a
multiplier). FP8 token rows reach ``apply`` with row-major fp32 scales; on
SM100 its permute lays them out the same way for SiLU, so those layers take
the FP8 wire on the token-major receive too. Temporary: once the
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
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
    silu_mul_per_token_group_quant_fp8_colmajor,
    silu_mul_quant_fp8_packed_triton,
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

logger = logging.getLogger(__name__)

# Kernels whose permute takes per-expert device counts instead of counting.
_COUNT_CONSUMING_EXPERTS: Final = (TritonOrDeepGemmExperts, DeepGemmExperts)
# TritonOrDeepGemmExperts runs Triton, not DeepGEMM, when the expert
# intermediate size is at most this (vLLM v0.34.0 ``_valid_deep_gemm``,
# skipped with E8M0 scales). The grouped path follows the same choice.
_TRITON_MAX_INTERMEDIATE: Final = 512
# Activations vLLM v0.34.0's ``DeepGemmExperts.apply`` runs on the psum
# layout on SM100 with UE8M0 scales (its ``use_psum_layout``), where DeepGEMM
# packs contiguous fp32 activation scales to UE8M0 itself.
_PSUM_LAYOUT_ACTIVATIONS: Final = (
    MoEActivation.SILU,
    MoEActivation.SWIGLUOAI_UNINTERLEAVE,
)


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
    # [E_local + 1] int32: slot -> slot, and the extra slot E_local -> -1, so
    # inactive routes read as experts held by another rank.
    local_map: torch.Tensor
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
            self.num_local_experts + 1,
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
    weight dimensions aligned to DeepGEMM's M alignment, and scales the
    grouped GEMM reads on this device: fp32 on SM90, or UE8M0 on SM100 (the
    FFN passes contiguous fp32 and DeepGEMM packs them; the routing weight
    then goes on the BF16 rows, after the second GEMM).
    ``TritonOrDeepGemmExperts`` qualifies only for the shapes where vLLM
    itself would run DeepGEMM."""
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
    scale_format = DeepGemmQuantScaleFMT.from_oracle()
    # vLLM's DeepGemmExperts.apply keeps the psum layout (the one the
    # connector's rows already are) on SM90 and on SM100 with UE8M0 scales;
    # elsewhere it permutes into the contiguous layout instead.
    grouped_scale_format = (
        current_platform.is_device_capability_family(90)
        and scale_format != DeepGemmQuantScaleFMT.UE8M0
    ) or (
        current_platform.is_device_capability_family(100)
        and scale_format == DeepGemmQuantScaleFMT.UE8M0
    )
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
        and grouped_scale_format
    )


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
    if not kernel_cls.activation_format().is_superset(
        FusedMoEActivationFormat.Standard
    ):
        raise RuntimeError(f"{where}: {kernel_cls.__name__} takes no flat rows")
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
    local_map = torch.arange(num_local_experts + 1, dtype=torch.int32, device=device)
    local_map[num_local_experts] = -1
    w1 = triton_weight(routed_experts, "w13_weight")
    w2 = triton_weight(routed_experts, "w2_weight")
    return _LayerKernel(
        fused_experts=fused_experts,
        w1=w1,
        w2=w2,
        activation=routed_experts.activation,
        hidden_size=moe_config.hidden_dim,
        num_local_experts=num_local_experts,
        local_map=local_map,
        takes_fp8_input=_takes_fp8_block128_input(fused_experts),
        takes_expert_counts=isinstance(fused_experts, _COUNT_CONSUMING_EXPERTS),
        reduce=reduce,
        reads_grouped_rows=_reads_grouped_rows(
            fused_experts, w1, w2, routed_experts.activation
        ),
    )


def _fp8_input_needs_pow2_scales(kernel: _LayerKernel) -> bool | None:
    """Scale rounding the FP8 wire needs for ``kernel``; ``None`` if the
    wire's fp32 scales cannot feed it at all.

    SM90 DeepGEMM reads the wire's fp32 scales (rounded to powers of two when
    vLLM's E8M0 mode is on). SM100 DeepGEMM packs contiguous fp32 scales into
    UE8M0 itself on the psum layout: the grouped path hands it the wire's
    scales in place, and on token rows ``apply`` permutes them into that
    layout, as it does for vLLM's own FP8 dispatch. The other SM100
    activations and SM120 run another layout, not validated for the wire.
    """
    if not kernel.takes_expert_counts:
        return False
    scale_format = DeepGemmQuantScaleFMT.from_oracle()
    if scale_format == DeepGemmQuantScaleFMT.UE8M0:
        psum_layout = (
            current_platform.is_device_capability_family(100)
            and kernel.activation in _PSUM_LAYOUT_ACTIVATIONS
        )
        return True if psum_layout else None
    return scale_format == DeepGemmQuantScaleFMT.FLOAT32_CEIL_UE8M0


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
        "deep_gemm_scale_format": (
            DeepGemmQuantScaleFMT.from_oracle().name
            if kernel.reads_grouped_rows
            else None
        ),
    }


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
        payload_formats, fp8_scale_pow2 = self._input_formats()
        # Grouped rows run in place only if every layer can: the connector
        # pads the groups for all layers alike.
        self._grouped = bool(self._kernels) and all(
            kernel.reads_grouped_rows for kernel in self._kernels.values()
        )
        self._expert_alignment = (
            get_mk_alignment_for_contiguous_layout()[0] if self._grouped else 1
        )
        self._fp8_ue8m0 = self._grouped and is_deep_gemm_e8m0_used()
        # SM100's DeepGEMM reads packed int32 UE8M0 scales, not the SM90 fp32
        # ones (which vLLM's E8M0 mode only rounds to powers of two). The FFN
        # hands the kernel contiguous fp32 and lets it pack.
        self._packed_ue8m0 = (
            self._grouped
            and DeepGemmQuantScaleFMT.from_oracle() == DeepGemmQuantScaleFMT.UE8M0
        )
        if self._grouped:
            logger.info(
                "Routed experts read rows grouped per expert in place "
                "(vLLM grouped DeepGEMM, group alignment %d)",
                self._expert_alignment,
            )
        self.spec = ExpertsSpec(
            expert_ids=expert_ids,
            payload_formats=payload_formats,
            fp8_scale_pow2=fp8_scale_pow2,
            descriptor={
                str(layer_idx): _describe(kernel)
                for layer_idx, kernel in self._kernels.items()
            },
            expert_alignment=self._expert_alignment,
        )
        self._prepare = MoEPrepareAndFinalizeNoDPEPModular()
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

    def _input_formats(self) -> tuple[frozenset[str], bool]:
        """Wire formats every layer accepts, and the FP8 scale rounding.

        BF16 always works (quantized here as vLLM's prepare step would). FP8
        needs every layer to take FP8 block-128 input with the same scale
        rounding.
        """
        kernels = self._kernels.values()
        pow2 = {_fp8_input_needs_pow2_scales(kernel) for kernel in kernels}
        if (
            kernels
            and all(kernel.takes_fp8_input for kernel in kernels)
            and None not in pow2
            and len(pow2) == 1
        ):
            formats = frozenset({BF16_PAYLOAD_FORMAT, FP8_BLOCK128_PAYLOAD_FORMAT})
            return formats, bool(pow2.pop())
        return frozenset({BF16_PAYLOAD_FORMAT}), False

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
        # Inactive routes (-1) become the extra slot local_map sends to -1,
        # the "expert on another rank" case every EP-capable kernel skips.
        topk_ids = self._topk_ids[: num_rows * top_k].view(num_rows, top_k)
        if rows.topk_ids is not None:
            topk_ids.copy_(rows.topk_ids)
        else:
            # Grouped rows: derive the slot ids straight into the buffer.
            assert rows.expert_ends is not None
            grouped_topk_ids(
                rows.expert_ends, num_rows, topk_ids, alignment=rows.expert_alignment
            )
        topk_ids.masked_fill_(topk_ids < 0, kernel.num_local_experts)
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
            if self._packed_ue8m0:
                # The SM100 FP8 contract here is the expert-major grouped
                # receive: the FFN advertises the FP8 wire only then, and
                # every grouped call is validated into the in-place path.
                raise RuntimeError(
                    "FP8 rows on SM100 reach DeepGEMM only through the "
                    "expert-major grouped path (RoutedRows.expert_ends with "
                    "routing weights)"
                )
            # The transport may return the scales MN-major (DeepEP lays them out
            # for DeepGEMM's own GEMM), but vLLM's kernels take them as vLLM's
            # prepare step makes them, row-major: DeepGEMM's permute reads each
            # row's scales as contiguous and would otherwise mix up groups.
            x, x_scale = rows.x.contiguous(), rows.x_scale.contiguous()
        else:
            x, x_scale, _, _, _ = self._prepare.prepare(
                rows.x,
                topk_weights,
                topk_ids,
                kernel.num_local_experts + 1,
                kernel.local_map,
                False,
                fused_experts.quant_config,
                defer_input_quant=fused_experts.expects_unquantized_inputs,
            )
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
        counts = rows.slot_counts() if kernel.takes_expert_counts else None
        unfinalized = fused_experts.apply(
            output=fused_out,
            hidden_states=x,
            w1=kernel.w1,
            w2=kernel.w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=kernel.activation,
            global_num_experts=kernel.num_local_experts + 1,
            expert_map=kernel.local_map,
            a1q_scale=x_scale,
            a2_scale=fused_experts.a2_scale,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=(
                None
                if counts is None
                else ExpertTokensMetadata(
                    expert_num_tokens=counts, expert_num_tokens_cpu=None
                )
            ),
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

    def _takes_grouped(
        self, kernel: _LayerKernel, rows: RoutedRows, out: torch.Tensor
    ) -> bool:
        """Host-side shape checks only, so a captured graph keeps its path."""
        return (
            self._grouped
            and kernel.reads_grouped_rows
            and rows.expert_ends is not None
            and rows.expert_alignment == self._expert_alignment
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
        written, except that SM100 weights every row after the second GEMM
        (packed UE8M0 scales cannot carry the routing weight); those rows are
        undefined and never read."""
        assert rows.expert_ends is not None and rows.topk_weights is not None
        assert self._workspace13 is not None and self._workspace2 is not None
        num_rows = rows.num_rows
        x, x_scale = rows.x, rows.x_scale
        if x_scale is None:
            if self._packed_ue8m0:
                # BF16 wire on SM100: quantize as vLLM's prepare step does,
                # row-major; DeepGEMM's psum packer fills its UE8M0 SFA
                # layout and skips the alignment gaps.
                x, x_scale = per_token_group_quant_fp8(
                    x, FP8_BLOCK_SIZE, use_ue8m0=self._fp8_ue8m0
                )
            else:
                # BF16 wire on SM90: the scales are MN-major, the layout
                # DeepGEMM reads without a transpose.
                x, x_scale = per_token_group_quant_fp8(
                    x,
                    FP8_BLOCK_SIZE,
                    column_major_scales=True,
                    use_ue8m0=self._fp8_ue8m0,
                )
        elif self._packed_ue8m0:
            # FP8 wire on SM100: Attention rounded the scales to powers of
            # two, but the transport returns them MN-major. DeepGEMM's psum
            # packer needs a contiguous row-major fp32 matrix; it casts the
            # live rows to UE8M0 and skips the alignment gaps.
            x_scale = x_scale.contiguous()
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
        with mk_alignment_scope(rows.expert_alignment):
            m_grouped_fp8_gemm_nt_contiguous(
                (x, x_scale),
                (kernel.w1, fused_experts.w1_scale),
                gate_up,
                rows.expert_ends,
                use_psum_layout=True,
            )
            if self._packed_ue8m0:
                # vLLM's SM100 kernel writes DeepGEMM's packed UE8M0 layout;
                # packed int32 scales cannot carry the routing weight, so it
                # is applied to the BF16 rows after the second GEMM.
                activated, activated_scale = silu_mul_quant_fp8_packed_triton(
                    input=gate_up,
                    output_q=activated,
                    group_size=FP8_BLOCK_SIZE,
                    expert_ends=rows.expert_ends,
                    expert_alignment=rows.expert_alignment,
                )
            else:
                activated, activated_scale = (
                    silu_mul_per_token_group_quant_fp8_colmajor(
                        input=gate_up,
                        output=activated,
                        use_ue8m0=self._fp8_ue8m0,
                        group_size=FP8_BLOCK_SIZE,
                        expert_ends=rows.expert_ends,
                        expert_alignment=rows.expert_alignment,
                    )
                )
                # out[r] = w[r] * (q[r] * s[r]) @ W2^T: the second GEMM is
                # linear in each row, so the routing weight scales the row's
                # fp32 input scales instead of a pass over the BF16 rows.
                activated_scale.mul_(rows.topk_weights)
            m_grouped_fp8_gemm_nt_contiguous(
                (activated, activated_scale),
                (kernel.w2, fused_experts.w2_scale),
                out,
                rows.expert_ends,
                use_psum_layout=True,
            )
            if self._packed_ue8m0:
                # Packed UE8M0 input scales cannot carry the routing weight
                # (SM90 folds it in); weight the BF16 rows instead. Rows
                # outside the live groups are undefined and are not read.
                out.mul_(rows.topk_weights)


__all__ = [
    "DecomposedRoutedExperts",
    "FFNRoutedExperts",
    "decomposed_routed_experts",
]
