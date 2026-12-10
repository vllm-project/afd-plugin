# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""This FFN rank's routed experts, run as vLLM's modular MoE kernels.

Attention routes the tokens; the connector delivers the rows routed to this
rank's experts and sends the output back. vLLM builds every MoE layer and
processes its weights for the kernel ``--moe-backend`` selects; this module
runs each layer as vLLM's ``FusedMoEKernel`` of that kernel and the wire's
prepare/finalize (``wires``), the way vLLM runs a layer under DP+EP: the
prepare step turns the received rows into what vLLM's DeepEP V2 receive hands
the kernel, vLLM's workspace manager holds the workspaces, and the finalize
step weights and reduces into the output the connector sends.

- ``decomposed_routed_experts`` wraps the FFN model's construction so every
  ``RoutedExperts`` gets a modular kernel. With ``--moe-backend auto`` it takes
  padded rows: vLLM's oracle picks it as it would for native DeepEP V2. An
  explicit ``--moe-backend`` may also name a ``Standard`` kernel (Marlin,
  CUTLASS); such a layer reads the rows as the ``standard`` wire.
- ``FFNRoutedExperts`` binds each MoE layer after the load, describes the
  experts and the wire for the handshake (``spec``), sizes the workspaces
  (``reserve``) and returns one ``LayerExperts`` per layer (``layer``).

Every padded-row kernel gets what vLLM's DeepEP V2 receive hands it: global
ids (``-1`` for inactive routes), the model's expert count and the layer's
expert map. Humming (``HummingGroupedExperts``, ``HummingIndexedExperts``)
sizes its permute scratch by that count, so it needs no special case.

The connector keeps the transport: its lanes, bucket ladder, DBO order and
combine handoff are outside the kernel. So the FFN calls the kernel's three
steps itself (``FusedMoEKernelModularImpl._prepare``, ``_fused_experts``,
``_finalize``) to put the output in the lane's memory pool; the public
``FusedMoEKernel.apply`` allocates it on the caller's stream instead.

Grouped rows (``RoutedRows.expert_ends``) on a DeepGEMM FP8 layer run vLLM's
grouped GEMM on the connector's layout in place instead of ``apply``'s
permute and gather (``m_grouped_fp8_gemm_nt_contiguous``,
``silu_mul_per_token_group_quant_fp8_colmajor``), with the routing weight
folded into the second GEMM's fp32 input scales. vLLM v0.34.0's DeepGEMM
kernel cannot take grouped input; revise once the supported vLLM has
vllm#68224 (``ExpertTokensMetadata.expert_input_alignment``): pass the groups
to ``DeepGemmExperts`` through the kernel instead.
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
from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (
    TritonOrDeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEActivationFormat,
    FusedMoEExpertsModular,
    FusedMoEKernel,
    FusedMoEKernelModularImpl,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import triton_weight
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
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
from vllm.v1.worker.workspace import current_workspace_manager

from afd_plugin.connectors.metadata import (
    FP8_BLOCK128_PAYLOAD_FORMAT,
    FP8_BLOCK_SIZE,
    FP8_DTYPE,
    ExpertsSpec,
    LayerExperts,
    RoutedRows,
)
from afd_plugin.model_executor.ffn.experts_shell import RoutedExpertsModel
from afd_plugin.model_executor.ffn.gpu.wires.base import AFDWorkerPrepareAndFinalize
from afd_plugin.model_executor.ffn.gpu.wires.deep_v2 import (
    COUNT_CONSUMING_EXPERTS,
    DeepEPV2WorkerPrepareAndFinalize,
    ReceiveBuffers,
    payload_formats,
    takes_fp8_block128_input,
)
from afd_plugin.model_executor.ffn.gpu.wires.standard import (
    StandardWorkerPrepareAndFinalize,
)

logger = logging.getLogger(__name__)

# vLLM's experts kernels in the Standard format (not PaddedStandard) that the
# FFN runs on received rows, as the ``standard`` wire (every id a valid
# expert). vLLM's DeepEP V2 pairs only PaddedStandard kernels; any other
# Standard kernel fails at load. Qualified names, so the FFN imports no
# optional kernel package.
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
# TritonOrDeepGemmExperts runs Triton, not DeepGEMM, when the expert
# intermediate size is at most this (vLLM v0.34.0 ``_valid_deep_gemm``,
# skipped with E8M0 scales). The grouped path follows the same choice.
_TRITON_MAX_INTERMEDIATE: Final = 512


class _ReceivedRowsMoEConfig(FusedMoEConfig):
    """vLLM's ``FusedMoEConfig`` of a layer whose input is received rows.

    With ``--moe-backend auto`` its all2all activation format is
    ``PaddedStandard`` (vLLM's DeepEP V2 format) instead of ``Standard``, so
    vLLM's backend oracle only picks experts kernels that accept padded rows,
    as it does for native DeepEP V2. An explicit backend keeps ``Standard``,
    so the oracle also accepts a ``Standard`` kernel (Marlin, CUTLASS), which
    the FFN runs as the ``standard`` wire if it is on the allow-list.
    """

    __slots__ = ()

    @property
    def activation_format(self) -> FusedMoEActivationFormat:
        activation_format = super().activation_format
        if (
            activation_format == FusedMoEActivationFormat.Standard
            and self.moe_backend == "auto"
        ):
            return FusedMoEActivationFormat.PaddedStandard
        return activation_format


class DecomposedRoutedExperts(RoutedExperts):
    """vLLM's ``RoutedExperts`` that accepts only a modular experts kernel.

    Before the kernel is picked it sets ``FusedMoEConfig.require_decomposed_
    backend``, so vLLM's oracle skips monolithic kernels (router fused in) and
    an explicit monolithic ``--moe-backend`` fails before the weights load,
    and, with ``--moe-backend auto``, makes the layer's activation format
    ``PaddedStandard``, so the oracle skips ``Standard``-only kernels as it
    does for native DeepEP V2 (``_ReceivedRowsMoEConfig``).
    """

    # Patch reason: vLLM has no setting that makes the MoE oracle return a
    # modular kernel for every layer of a model, or prefer kernels that take
    # padded rows without an all2all.
    # Patch functionality: set require_decomposed_backend and the received-
    # rows activation format on the layer's FusedMoEConfig before
    # RoutedExperts.__init__ selects the kernel; the rest is vLLM's own
    # constructor.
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
        # ### PATCH START: modular experts kernels for received rows.
        moe_config.require_decomposed_backend = True
        if type(moe_config) is FusedMoEConfig:
            moe_config.__class__ = _ReceivedRowsMoEConfig
        elif not isinstance(moe_config, _ReceivedRowsMoEConfig):
            raise RuntimeError(
                f"{layer_name}: the routed-experts FFN needs vLLM's FusedMoEConfig, "
                f"got {type(moe_config).__qualname__}"
            )
        # ### PATCH END: modular experts kernels for received rows.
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


def _workspaces(
    *shapes_and_dtypes: tuple[tuple[int, ...], torch.dtype], device: torch.device
) -> list[torch.Tensor]:
    """Scratch tensors from vLLM's workspace manager, as the modular kernel
    takes its own (``FusedMoEKernelModularImpl._allocate_buffers``)."""
    if current_platform.is_cpu():
        return [
            torch.empty(shape, dtype=dtype, device=device)
            for shape, dtype in shapes_and_dtypes
        ]
    return current_workspace_manager().get_simultaneous(*shapes_and_dtypes)


@dataclass(frozen=True)
class _BoundLayer:
    """One MoE layer as vLLM's modular kernel, with its weights."""

    kernel: FusedMoEKernel
    # The layer's wire: DeepEP V2's, or the Standard contract's subclass.
    prepare_finalize: DeepEPV2WorkerPrepareAndFinalize
    fused_experts: FusedMoEExpertsModular
    w1: torch.Tensor
    w2: torch.Tensor
    activation: MoEActivation
    hidden_size: int
    # The layer's activation dtype: the output's, which sizes the workspaces.
    act_dtype: torch.dtype
    num_local_experts: int
    global_num_experts: int
    # The expert map the kernel is called with: the layer's (None without
    # EP), or on the standard wire that map with the sentinel's -1 entry.
    expert_map: torch.Tensor | None
    # Runs grouped rows with vLLM's grouped DeepGEMM in place (_run_grouped).
    reads_grouped_rows: bool = False

    @property
    def impl(self) -> FusedMoEKernelModularImpl:
        impl = self.kernel.impl
        assert isinstance(impl, FusedMoEKernelModularImpl)
        return impl

    def workspace_shapes(
        self, num_rows: int, top_k: int
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        """The kernel's workspace shapes for ``num_rows`` rows of ``top_k``,
        with ``(N, K)`` derived as the kernel derives them."""
        rows = torch.empty((num_rows, self.hidden_size), device="meta")
        ids = torch.empty((num_rows, top_k), dtype=torch.int32, device="meta")
        _, _, n, k, _ = self.fused_experts.moe_problem_size(rows, self.w1, self.w2, ids)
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
    if not isinstance(fused_experts, COUNT_CONSUMING_EXPERTS):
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
        takes_fp8_block128_input(fused_experts)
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


def _rank_expert_offset(where: str, routed_experts: RoutedExperts) -> int:
    """The rank's first global expert; its experts must be one contiguous
    range (linear placement), as the connector routes them."""
    local_ids = _local_expert_ids(routed_experts)
    num_local_experts = routed_experts.local_num_experts
    offset = local_ids[0] if local_ids else 0
    if local_ids != tuple(range(offset, offset + num_local_experts)):
        raise RuntimeError(
            f"{where}: this rank holds experts {list(local_ids)}; the routed-"
            "experts FFN needs one contiguous range (linear expert placement)"
        )
    return offset


def _is_standard_experts(kernel_cls: type[FusedMoEExpertsModular]) -> bool:
    """A ``Standard``-format kernel the FFN runs: on the allow-list, by exact
    class (a subclass may change what it reads)."""
    return (
        kernel_cls.activation_format() == FusedMoEActivationFormat.Standard
        and _qualified_name(kernel_cls) in _STANDARD_EXPERTS
    )


def _wire_for(
    where: str, kernel_cls: type[FusedMoEExpertsModular]
) -> type[DeepEPV2WorkerPrepareAndFinalize]:
    """The wire the layer reads the rows as: vLLM's DeepEP V2 receive for
    kernels that take padded rows, the Standard contract for the allowed
    ``Standard`` kernels; any other kernel fails closed."""
    activation_format = kernel_cls.activation_format()
    if activation_format.is_superset(DeepEPV2WorkerPrepareAndFinalize.FORMAT):
        return DeepEPV2WorkerPrepareAndFinalize
    if _is_standard_experts(kernel_cls):
        return StandardWorkerPrepareAndFinalize
    standard = sorted(name.rsplit(".", 1)[1] for name in _STANDARD_EXPERTS)
    raise RuntimeError(
        f"{where}: {kernel_cls.__name__} takes {activation_format.name} rows; "
        "the routed-experts FFN runs kernels that take PaddedStandard rows "
        "(Triton, DeepGEMM, Humming), as vLLM's DeepEP V2 pairs them, and the "
        f"Standard kernels {standard}: choose such a --moe-backend"
    )


def _bind_layer(
    layer_idx: int, routed_experts: RoutedExperts, buffers: ReceiveBuffers
) -> _BoundLayer:
    """Validate one MoE layer's vLLM kernel (fails closed) and bind it to
    the wire's prepare/finalize."""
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
    wire = _wire_for(where, kernel_cls)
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
    num_local_experts = routed_experts.local_num_experts
    prepare_finalize = wire(
        rank_expert_offset=_rank_expert_offset(where, routed_experts),
        num_local_experts=num_local_experts,
        num_experts=routed_experts.global_num_experts,
        buffers=buffers,
    )
    global_num_experts, expert_map = prepare_finalize.kernel_expert_space(
        routed_experts.expert_map_manager.expert_map
    )
    if expert_map is not None:
        expert_map = expert_map.to(
            device=routed_experts.w13_weight.device, dtype=torch.int32
        )
    w1 = triton_weight(routed_experts, "w13_weight")
    w2 = triton_weight(routed_experts, "w2_weight")
    return _BoundLayer(
        # Calls prepare_finalize.post_init_setup(fused_experts) and checks
        # the pairing.
        kernel=FusedMoEKernel(prepare_finalize, fused_experts),
        prepare_finalize=prepare_finalize,
        fused_experts=fused_experts,
        w1=w1,
        w2=w2,
        activation=routed_experts.activation,
        hidden_size=moe_config.hidden_dim,
        act_dtype=moe_config.in_dtype,
        num_local_experts=num_local_experts,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        reads_grouped_rows=_reads_grouped_rows(
            fused_experts, w1, w2, routed_experts.activation
        ),
    )


def _log_bound_kernels(layers: dict[int, _BoundLayer]) -> None:
    """Log the vLLM experts kernel and wire each MoE layer runs, once per
    pair."""
    layers_by_kernel: dict[tuple[str, str], list[int]] = {}
    for layer_idx, layer in layers.items():
        key = (
            _qualified_name(type(layer.fused_experts)),
            type(layer.prepare_finalize).__name__,
        )
        layers_by_kernel.setdefault(key, []).append(layer_idx)
    for (name, wire), layer_indices in layers_by_kernel.items():
        logger.info(
            "Routed experts: %d MoE layers (%d..%d) run %s with %s",
            len(layer_indices),
            layer_indices[0],
            layer_indices[-1],
            name,
            wire,
        )


def _describe(layer: _BoundLayer) -> dict[str, Any]:
    fused_experts = layer.fused_experts
    return {
        "experts": _qualified_name(type(fused_experts)),
        "wire": layer.prepare_finalize.wire,
        "quant_dtype": str(fused_experts.quant_dtype),
        "weight_quant_dtype": str(fused_experts.weight_quant_dtype),
        "block_shape": fused_experts.block_shape,
        "activation": str(layer.activation),
        "w1": [str(layer.w1.dtype), list(layer.w1.shape)],
        "w2": [str(layer.w2.dtype), list(layer.w2.shape)],
        "reads_grouped_rows": layer.reads_grouped_rows,
    }


class FFNRoutedExperts:
    """This FFN rank's routed experts for every MoE layer, as vLLM's modular
    kernels.

    Built after each (re)load. The layers share vLLM's workspaces and the
    wire's receive buffers: they run one at a time on the caller's stream,
    also across micro-batches.
    """

    def __init__(self, model: RoutedExpertsModel) -> None:
        """Bind and validate every MoE layer's kernel and build ``spec``."""
        self.moe_layer_indices: tuple[int, ...] = tuple(
            model.get_experts_layer_indices()
        )
        self._buffers = ReceiveBuffers()
        self._bound: dict[int, _BoundLayer] = {}
        expert_ids: dict[int, tuple[int, ...]] = {}
        for layer_idx in self.moe_layer_indices:
            routed_experts = model.get_routed_experts(layer_idx)
            self._bound[layer_idx] = _bind_layer(
                layer_idx, routed_experts, self._buffers
            )
            expert_ids[layer_idx] = _local_expert_ids(routed_experts)
        _log_bound_kernels(self._bound)
        accepted = payload_formats(
            [layer.fused_experts for layer in self._bound.values()]
        )
        # Grouped rows run in place only if every layer can: the connector
        # pads the groups for all layers alike.
        self._grouped = bool(self._bound) and all(
            layer.reads_grouped_rows for layer in self._bound.values()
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
            payload_formats=accepted,
            # vLLM's default for block-FP8 activation scales on this rank.
            fp8_use_ue8m0=(
                FP8_BLOCK128_PAYLOAD_FORMAT in accepted and is_deep_gemm_e8m0_used()
            ),
            descriptor={
                str(layer_idx): _describe(layer)
                for layer_idx, layer in self._bound.items()
            },
            expert_alignment=self._expert_alignment,
            wires=frozenset(
                layer.prepare_finalize.wire for layer in self._bound.values()
            ),
            weight_application=AFDWorkerPrepareAndFinalize.weight_application,
        )
        # Inputs the FFN does not route (the prepare step reads the rows).
        self._no_routes: tuple[torch.Tensor, torch.Tensor] | None = None
        # One callable per layer, built once: the runner asks for each layer
        # on every step.
        self._layers: dict[int, LayerExperts] = {
            layer_idx: partial(self._run, layer)
            for layer_idx, layer in self._bound.items()
        }

    def reserve(self, max_rows: int, top_k: int) -> None:
        """Size the receive buffers and vLLM's workspaces for ``max_rows``
        rows of ``top_k`` (the connector's ``max_received_rows``), before
        warm-up and graph capture, so captured graphs never allocate."""
        if not self._bound or max_rows <= 0:
            return
        device = next(iter(self._bound.values())).w1.device
        self._buffers.reserve(max_rows, top_k, device)
        self._no_routes = (
            torch.empty((0, top_k), dtype=torch.float32, device=device),
            torch.empty((0, top_k), dtype=torch.int32, device=device),
        )
        for layer in self._bound.values():
            # The kernel's request (FusedMoEKernelModularImpl._allocate_buffers):
            # workspace13 shares its bytes with the unreduced output.
            shape13, shape2, out_shape = layer.workspace_shapes(max_rows, top_k)
            dtype = layer.fused_experts.workspace_dtype(layer.act_dtype)
            _workspaces(
                ((max(prod(shape13), prod(out_shape)),), dtype),
                (shape2, dtype),
                device=device,
            )
            if layer.reads_grouped_rows and top_k == 1:
                _workspaces(
                    *self._grouped_workspace_specs(layer, max_rows), device=device
                )

    def layer(self, layer_idx: int) -> LayerExperts:
        """MoE layer ``layer_idx``'s experts as ``experts(rows, out)``."""
        return self._layers[layer_idx]

    def _run(self, layer: _BoundLayer, rows: RoutedRows, out: torch.Tensor) -> None:
        # A zero-row GEMM is invalid for some kernels. The row count is a
        # shape, so captured graphs never take this branch.
        if rows.num_rows == 0:
            return
        self._buffers.check(rows.num_rows, rows.top_k)
        if self._takes_grouped(layer, rows, out):
            self._run_grouped(layer, rows, out)
            return
        assert self._no_routes is not None
        no_weights, no_ids = self._no_routes
        impl = layer.impl
        # vLLM private API (v0.34.0 and main): FusedMoEKernelModularImpl's
        # _prepare, _fused_experts and _finalize are FusedMoEKernel.apply's
        # steps. Called one by one so the kernel's output is ``out``, which
        # the connector allocated in the lane's memory pool; apply would
        # allocate it on the caller's stream.
        with layer.prepare_finalize.receiving(rows):
            x, x_scale, expert_tokens_meta, topk_ids, topk_weights = impl._prepare(
                rows.x,
                no_weights,
                no_ids,
                layer.global_num_experts,
                layer.expert_map,
                False,
            )
        fused_out = impl._fused_experts(
            in_dtype=out.dtype,
            a1q=x,
            a1q_scale=x_scale,
            w1=layer.w1,
            w2=layer.w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            local_num_experts=layer.num_local_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=False,
            expert_tokens_meta=expert_tokens_meta,
            output_alias=out,
        )
        if isinstance(fused_out, UnfinalizedMoEOutput):
            raise RuntimeError(
                f"{type(layer.fused_experts).__name__} left its top-k reduction open"
            )
        impl._finalize(
            out,
            fused_out,
            rows.x,
            topk_weights,
            topk_ids,
            False,
            None,
            None,
        )

    def _takes_grouped(
        self, layer: _BoundLayer, rows: RoutedRows, out: torch.Tensor
    ) -> bool:
        """Host-side shape checks only, so a captured graph keeps its path."""
        return (
            self._grouped
            and layer.reads_grouped_rows
            and rows.expert_ends is not None
            and rows.expert_input_alignment == self._expert_alignment
            and rows.topk_weights is not None
            # vLLM's activation kernel takes whole 128-row blocks; the
            # transport rounds its receive rows up to the group alignment.
            and rows.num_rows % FP8_BLOCK_SIZE == 0
            and out.dtype == torch.bfloat16
            and out.is_contiguous()
            and tuple(out.shape) == (rows.num_rows, layer.hidden_size)
        )

    @staticmethod
    def _grouped_workspace_specs(
        layer: _BoundLayer, num_rows: int
    ) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        """BF16 gate/up rows, then their FP8 activation (half the width)."""
        gate_up = layer.w1.shape[1]
        return (
            ((num_rows, gate_up), torch.bfloat16),
            ((num_rows, gate_up // 2), FP8_DTYPE),
        )

    def _run_grouped(
        self, layer: _BoundLayer, rows: RoutedRows, out: torch.Tensor
    ) -> None:
        """Grouped rows on vLLM's grouped DeepGEMM, in the connector's layout:
        GEMM, SiLU-mul with FP8 requant, GEMM over the groups of
        ``rows.expert_ends``, as ``DeepGemmExperts.apply`` runs between its
        permute and gather. Alignment gaps and tail rows of ``out`` are not
        written."""
        assert rows.expert_ends is not None and rows.topk_weights is not None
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
        gate_up, activated = _workspaces(
            *self._grouped_workspace_specs(layer, rows.num_rows), device=out.device
        )
        fused_experts = layer.fused_experts
        # DeepGEMM's BLOCK_M cap is process-wide; pin it to the agreed
        # alignment as DeepGemmExperts.apply does (a mismatch reads the wrong
        # expert id).
        with mk_alignment_scope(rows.expert_input_alignment):
            m_grouped_fp8_gemm_nt_contiguous(
                (x, x_scale),
                (layer.w1, fused_experts.w1_scale),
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
                (layer.w2, fused_experts.w2_scale),
                out,
                rows.expert_ends,
                use_psum_layout=True,
            )


__all__ = [
    "DecomposedRoutedExperts",
    "FFNRoutedExperts",
    "decomposed_routed_experts",
]
