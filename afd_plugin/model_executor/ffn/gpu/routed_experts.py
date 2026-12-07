# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""This FFN rank's routed experts, run by vLLM's modular experts kernels.

On a routed-experts FFN, Attention routes the tokens and the connector
delivers the rows routed to this rank's experts. vLLM still builds every MoE
layer and loads and processes its experts for the kernel ``--moe-backend``
selects; this module runs that same kernel (``FusedMoEExpertsModular.apply``)
on the delivered rows, without vLLM's router, prepare/finalize or
all-to-all. The kernel that processed the weights at load is the kernel that
reads them, so a backend that reorders weights cannot be misread.

- ``select_ffn_moe_backend`` runs before the model loads: it resolves
  ``--moe-backend auto`` to a validated backend and rejects others.
- ``FFNRoutedExperts`` runs after the load: it binds and validates every MoE
  layer's kernel, describes the experts for the connector's handshake
  (``spec``), reserves the kernel workspaces once (``reserve``) and returns
  one ``LayerExperts`` callable per layer (``layer``).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, Any, Final

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
    DeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    HummingExpertsBase,
    HummingGroupedExperts,
    HummingIndexedExperts,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (
    TritonOrDeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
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
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceContiguous,
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    silu_mul_per_token_group_quant_fp8_colmajor,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    DeepGemmQuantScaleFMT,
    get_mk_alignment_for_contiguous_layout,
    is_deep_gemm_supported,
    m_grouped_fp8_gemm_nt_contiguous,
)

from afd_plugin.connectors.metadata import (
    BF16_PAYLOAD_FORMAT,
    FP8_BLOCK128_PAYLOAD_FORMAT,
    FP8_DTYPE,
    LEGACY_EXPERT_BACKENDS,
    ExpertsSpec,
    LayerExperts,
    RoutedRows,
)
from afd_plugin.model_executor.ffn.experts_shell import RoutedExpertsModel

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

logger = logging.getLogger(__name__)

AUTO_MOE_BACKEND: Final = "auto"
TRITON_MOE_BACKEND: Final = "triton"
DEEP_GEMM_MOE_BACKEND: Final = "deep_gemm"
MARLIN_MOE_BACKEND: Final = "marlin"
HUMMING_MOE_BACKEND: Final = "humming"
# vLLM experts classes each --moe-backend may build, run here after a GPU
# parity test. Exact classes: a subclass (e.g. TritonWNA16Experts) is a
# different kernel.
VALIDATED_EXPERTS: Final[Mapping[str, tuple[type[FusedMoEExpertsModular], ...]]] = {
    TRITON_MOE_BACKEND: (TritonExperts,),
    DEEP_GEMM_MOE_BACKEND: (TritonOrDeepGemmExperts, DeepGemmExperts, TritonExperts),
    MARLIN_MOE_BACKEND: (MarlinExperts,),
    HUMMING_MOE_BACKEND: (HummingGroupedExperts, HummingIndexedExperts),
}
# Kernels whose permute takes per-expert device counts instead of counting.
_COUNT_CONSUMING_EXPERTS: Final = (TritonOrDeepGemmExperts, DeepGemmExperts)
# Checkpoints whose experts vLLM serves with Marlin (weight-only 4-bit).
_MARLIN_QUANT_METHODS: Final = frozenset({"mxfp4", "gptq_marlin", "awq_marlin"})
FP8_BLOCK_SIZE: Final = 128
LEGACY_EXPERT_BACKEND_KEY: Final = "expert_backend"


def _auto_moe_backend(vllm_config: VllmConfig) -> str:
    quant_config = vllm_config.quant_config
    if quant_config is None:
        return TRITON_MOE_BACKEND
    if isinstance(quant_config, Fp8Config) and quant_config.weight_block_size == [
        FP8_BLOCK_SIZE,
        FP8_BLOCK_SIZE,
    ]:
        return DEEP_GEMM_MOE_BACKEND if is_deep_gemm_supported() else TRITON_MOE_BACKEND
    if quant_config.get_name() in _MARLIN_QUANT_METHODS:
        return MARLIN_MOE_BACKEND
    raise RuntimeError(
        f"routed-experts AFD FFN has no validated MoE backend for "
        f"{quant_config.get_name()!r} experts; set --moe-backend to one of "
        f"{sorted(VALIDATED_EXPERTS)} if one supports them"
    )


def select_ffn_moe_backend(
    vllm_config: VllmConfig, connector_extra_config: Mapping[str, Any] | None = None
) -> str:
    """Pre-load: set vLLM's MoE backend to one this module validated; return it.

    ``--moe-backend`` decides how vLLM processes the experts at load, so it
    is fixed before the load. ``auto`` resolves here rather than in vLLM's
    oracle, which may pick a kernel this module rejects (monolithic
    FlashInfer kernels) only after a full load: BF16 -> ``triton``, block
    FP8 -> ``deep_gemm`` (``triton`` without DeepGEMM), weight-only 4-bit ->
    ``marlin``. The connector's deprecated ``expert_backend`` key maps to a
    backend while ``--moe-backend`` is ``auto``.
    """
    kernel_config = vllm_config.kernel_config
    backend = str(kernel_config.moe_backend)
    legacy = (connector_extra_config or {}).get(LEGACY_EXPERT_BACKEND_KEY)
    if legacy is not None:
        if legacy not in LEGACY_EXPERT_BACKENDS:
            raise ValueError(
                f"{LEGACY_EXPERT_BACKEND_KEY} must be one of "
                f"{sorted(LEGACY_EXPERT_BACKENDS)}, got {legacy!r}"
            )
        if backend == AUTO_MOE_BACKEND:
            backend = LEGACY_EXPERT_BACKENDS[legacy]
            logger.warning(
                "connector_extra_config.%s is deprecated; use --moe-backend %s",
                LEGACY_EXPERT_BACKEND_KEY,
                backend,
            )
        else:
            logger.warning(
                "connector_extra_config.%s=%r is deprecated and ignored: "
                "--moe-backend %s selects the FFN experts",
                LEGACY_EXPERT_BACKEND_KEY,
                legacy,
                backend,
            )
    if backend == AUTO_MOE_BACKEND:
        backend = _auto_moe_backend(vllm_config)
    if backend not in VALIDATED_EXPERTS:
        raise RuntimeError(
            f"routed-experts AFD FFN runs --moe-backend {backend!r}, which is "
            f"not validated; use one of {sorted(VALIDATED_EXPERTS)} or auto"
        )
    if backend == DEEP_GEMM_MOE_BACKEND and not is_deep_gemm_supported():
        raise RuntimeError(
            "--moe-backend deep_gemm needs DeepGEMM, which vLLM reports as not "
            "supported on this device or install"
        )
    kernel_config.moe_backend = backend
    return backend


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
    # inactive routes read as experts held by another rank. None for Humming,
    # whose permute takes -1 ids as they are and requires the model's count.
    local_map: torch.Tensor | None
    global_num_experts: int
    takes_fp8_input: bool
    takes_expert_counts: bool
    reduce: TopKWeightAndReduce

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


def _bind_layer(layer_idx: int, routed_experts: RoutedExperts) -> _LayerKernel:
    """Validate one MoE layer's vLLM kernel (fails closed) and bind it."""
    where = f"MoE layer {layer_idx}"
    moe_kernel = routed_experts.quant_method.moe_kernel
    if moe_kernel is None or moe_kernel.is_monolithic:
        raise RuntimeError(
            f"{where}: vLLM built no modular experts kernel; the routed-experts "
            f"FFN runs one of {sorted(VALIDATED_EXPERTS)} (--moe-backend)"
        )
    fused_experts = moe_kernel.fused_experts
    assert isinstance(fused_experts, FusedMoEExpertsModular)
    kernel_cls = type(fused_experts)
    validated = {cls for classes in VALIDATED_EXPERTS.values() for cls in classes}
    if kernel_cls not in validated:
        raise RuntimeError(
            f"{where}: vLLM built {_qualified_name(kernel_cls)}, which the "
            f"routed-experts FFN has not validated; set --moe-backend to one of "
            f"{sorted(VALIDATED_EXPERTS)}"
        )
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
    if isinstance(fused_experts, HummingExpertsBase):
        local_map = None
        global_num_experts = moe_config.num_experts
    else:
        global_num_experts = num_local_experts + 1
        local_map = torch.arange(global_num_experts, dtype=torch.int32, device=device)
        local_map[num_local_experts:] = -1
    return _LayerKernel(
        fused_experts=fused_experts,
        w1=triton_weight(routed_experts, "w13_weight"),
        w2=triton_weight(routed_experts, "w2_weight"),
        activation=routed_experts.activation,
        hidden_size=moe_config.hidden_dim,
        num_local_experts=num_local_experts,
        local_map=local_map,
        global_num_experts=global_num_experts,
        takes_fp8_input=_takes_fp8_block128_input(fused_experts),
        takes_expert_counts=isinstance(fused_experts, _COUNT_CONSUMING_EXPERTS),
        reduce=reduce,
    )


def _fp8_input_needs_pow2_scales(kernel: _LayerKernel) -> bool | None:
    """Scale rounding a DeepGEMM kernel needs on FP8 input; ``None`` if the
    FP8 wire's fp32 scales cannot feed it at all (packed UE8M0)."""
    if not kernel.takes_expert_counts:
        return False
    scale_format = DeepGemmQuantScaleFMT.from_oracle()
    if scale_format == DeepGemmQuantScaleFMT.UE8M0:
        return None
    return scale_format == DeepGemmQuantScaleFMT.FLOAT32_CEIL_UE8M0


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
    }


class FFNRoutedExperts:
    """This FFN rank's routed experts for every MoE layer, on vLLM's kernels.

    Built after the model loads (and again after a weight reload). All
    layers share one set of kernel workspaces: an FFN runs its layers'
    experts one at a time on the caller's stream, also across micro-batches.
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
        payload_formats, fp8_scale_pow2 = self._input_formats()
        self.spec = ExpertsSpec(
            expert_ids=expert_ids,
            payload_formats=payload_formats,
            fp8_scale_pow2=fp8_scale_pow2,
            descriptor={
                str(layer_idx): _describe(kernel)
                for layer_idx, kernel in self._kernels.items()
            },
        )
        self._prepare = MoEPrepareAndFinalizeNoDPEPModular()
        self._max_rows = 0
        self._max_top_k = 0
        self._workspace13: torch.Tensor | None = None
        self._workspace2: torch.Tensor | None = None
        self._topk_ids: torch.Tensor | None = None
        self._ones: torch.Tensor | None = None

    def _input_formats(self) -> tuple[frozenset[str], bool]:
        """Wire formats every layer accepts, and the FP8 scale rounding.

        BF16 rows always work: a quantized kernel's input is quantized here
        as vLLM's own prepare step would. FP8 rows feed the kernels directly,
        so every layer must take FP8 block-128 input with the same scale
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
        """Allocate the kernels' workspaces for ``max_rows`` rows of ``top_k``.

        Call before warm-up and CUDA-graph capture with the connector's
        ``max_received_rows``. Every layer uses the largest set, so captured
        graphs never allocate kernel workspaces.
        """
        if not self._kernels or max_rows <= 0:
            return
        device = next(iter(self._kernels.values())).w1.device
        workspace13 = workspace2 = 0
        dtype = torch.bfloat16
        for kernel in self._kernels.values():
            shape13, shape2, out_shape = kernel.workspace_shapes(max_rows, top_k)
            workspace13 = max(workspace13, prod(shape13), prod(out_shape))
            workspace2 = max(workspace2, prod(shape2))
            dtype = kernel.fused_experts.workspace_dtype(torch.bfloat16)
        self._workspace13 = torch.empty(workspace13, dtype=dtype, device=device)
        self._workspace2 = torch.empty(workspace2, dtype=dtype, device=device)
        self._topk_ids = torch.empty(max_rows * top_k, dtype=torch.int32, device=device)
        self._ones = torch.ones(max_rows * top_k, dtype=torch.float32, device=device)
        self._max_rows, self._max_top_k = max_rows, top_k

    def layer(self, layer_idx: int) -> LayerExperts:
        """MoE layer ``layer_idx``'s experts as ``experts(rows, out)``."""
        kernel = self._kernels[layer_idx]

        def run(rows: RoutedRows, out: torch.Tensor) -> None:
            self._run(kernel, rows, out)

        return run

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
        if rows.expert_ends is not None:
            self._run_grouped(kernel, rows, out)
            return
        # Inactive routes (-1) become the extra slot local_map sends to -1,
        # the "expert on another rank" case every EP-capable kernel skips.
        topk_ids = self._topk_ids[: num_rows * top_k].view(num_rows, top_k)
        topk_ids.copy_(rows.topk_ids)
        if kernel.local_map is not None:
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
                kernel.global_num_experts,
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
        counts = rows.expert_counts if kernel.takes_expert_counts else None
        unfinalized = fused_experts.apply(
            output=fused_out,
            hidden_states=x,
            w1=kernel.w1,
            w2=kernel.w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=kernel.activation,
            global_num_experts=kernel.global_num_experts,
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

    def _run_grouped(
        self, kernel: _LayerKernel, rows: RoutedRows, out: torch.Tensor
    ) -> None:
        """Aligned grouped FP8 rows on DeepGEMM, read in the connector's layout.

        Temporary: this is what ``DeepGemmExperts.apply`` runs for
        ``ExpertTokensMetadata.expert_input_ends`` in vLLM PR 71667 (GEMM,
        SiLU-mul with FP8 requant, GEMM). Once the supported vLLM has it,
        ``_run`` passes ``rows.expert_ends`` there and this method goes away.
        Ceiling: plain SiLU with fp32 scales on SM90; padding rows of ``out``
        are left unwritten.
        """
        fused_experts = kernel.fused_experts
        quant_config = fused_experts.quant_config
        if not (
            kernel.takes_expert_counts
            and rows.x_scale is not None
            and rows.topk_weights is not None
            and kernel.activation == MoEActivation.SILU
            and quant_config.gemm1_clamp_limit is None
            and current_platform.is_device_capability_family(90)
            and rows.expert_alignment == get_mk_alignment_for_contiguous_layout()[0]
            and out.is_contiguous()
        ):
            raise ValueError(
                "aligned grouped rows need FP8 input on DeepGEMM experts with "
                "plain SiLU on SM90; use receive_layout=token"
            )
        assert self._workspace13 is not None and self._workspace2 is not None
        num_rows, gate_up_size = rows.num_rows, kernel.w1.shape[1]
        gate_up = self._workspace2[: num_rows * gate_up_size].view(
            num_rows, gate_up_size
        )
        m_grouped_fp8_gemm_nt_contiguous(
            (rows.x, rows.x_scale),
            (kernel.w1, fused_experts.w1_scale),
            gate_up,
            rows.expert_ends,
            use_psum_layout=True,
        )
        activated = self._workspace13.view(FP8_DTYPE)[
            : num_rows * (gate_up_size // 2)
        ].view(num_rows, gate_up_size // 2)
        activated, activated_scale = silu_mul_per_token_group_quant_fp8_colmajor(
            input=gate_up,
            output=activated,
            group_size=FP8_BLOCK_SIZE,
            expert_ends=rows.expert_ends,
            expert_alignment=rows.expert_alignment,
        )
        # The second GEMM is linear in each row, so the routing weight scales
        # the row's fp32 input scales instead of a pass over the BF16 rows.
        activated_scale.mul_(rows.topk_weights)
        m_grouped_fp8_gemm_nt_contiguous(
            (activated, activated_scale),
            (kernel.w2, fused_experts.w2_scale),
            out,
            rows.expert_ends,
            use_psum_layout=True,
        )


__all__ = [
    "FFNRoutedExperts",
    "VALIDATED_EXPERTS",
    "select_ffn_moe_backend",
]
