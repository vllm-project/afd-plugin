# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-constructible role components for GLM-5.4 AFD adapters.

The native GLM adapter supplies model-specific attention and MoE builders.  This
module owns the role-local FFN shell: one parameter owner per canonical module,
a logical-to-canonical call map, and the runner hooks consumed by the NPU
synchronous FFN runner.  It performs no device execution.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import torch
from torch import nn

from afd_plugin.compat.patches.npu.glm54_config import (
    validate_glm54_afd_common_config,
    validate_glm54_afd_ffn_effective_config,
)
from afd_plugin.config import CAMP2P_CONNECTOR, parse_afd_config
from afd_plugin.model_executor.ffn.execution import FfnExecutionCall
from afd_plugin.model_executor.models.npu.glm54_weights import (
    Glm54ExecutionPlan,
    Glm54FfnModule,
    build_glm54_execution_plan,
    filter_glm54_role_weights,
    flatten_glm54_runtime_quant_config,
    map_glm54_checkpoint_weight,
    validate_glm54_routed_expert_exclusions,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class _Glm54FfnLayer(nn.Module):
    """One canonical-layer holder with the native ``mlp`` attribute path."""

    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Module()


class _Glm54FfnStack(nn.Module):
    """The ``model`` submodule holding one canonical slot per layer index."""

    def __init__(self, max_canonical_slot: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            _Glm54FfnLayer() for _ in range(max_canonical_slot + 1)
        )


class Glm54FfnShell(nn.Module):
    """Deduplicated FFN role shell built from a GLM execution plan.

    ``build_moe`` receives the canonical module descriptor and must build the
    native MoE block with that descriptor's prefix.  Only canonical modules are
    built; dense layers and repeated logical slots allocate no extra weights.
    """

    afd_requires_input_ids = False
    afd_requires_attention_routing = False

    def __init__(
        self,
        *,
        plan: Glm54ExecutionPlan,
        build_moe: Callable[[Glm54FfnModule], nn.Module],
    ) -> None:
        super().__init__()
        descriptors = plan.ffn_modules
        if not descriptors:
            raise ValueError("GLM-5.4 FFN shell requires at least one MoE module")
        self.plan = plan
        self._canonical_for_logical = {
            call.logical_slot: call.canonical_module_slot for call in plan.calls
        }
        max_canonical_slot = max(
            descriptor.canonical_module_slot for descriptor in descriptors
        )
        self.model = _Glm54FfnStack(max_canonical_slot)
        for descriptor in descriptors:
            layer = self.model.layers[descriptor.canonical_module_slot]
            layer.mlp = build_moe(descriptor)

    def get_ffn_execution_plan(self) -> tuple[FfnExecutionCall, ...]:
        return self.plan.ffn_execution_calls()

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return self.plan.canonical_modules

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        *,
        layer_idx: int,
        **_: object,
    ) -> torch.Tensor:
        canonical = self._canonical_for_logical.get(layer_idx)
        if canonical is None:
            raise ValueError(
                f"GLM-5.4 logical slot {layer_idx} is not a remote FFN call"
            )
        block = cast(_Glm54FfnLayer, self.model.layers[canonical]).mlp
        return block(hidden_states)


def _load_glm54_native() -> SimpleNamespace:
    """Import the pinned 0.36 GLM implementation only when constructing an adapter."""
    from vllm.model_executor.models import deepseek_v2
    from vllm_ascend.models.glm54 import layout
    from vllm_ascend.models.glm54 import model as glm_model

    return SimpleNamespace(
        deepseek_v2=deepseek_v2,
        layout=layout,
        glm_model=glm_model,
    )


class _Glm54NativeFFN(Glm54FfnShell):
    """Build and load each native MoE once for both GLM FFN connectors."""

    connector: str
    routes_on_attention = False
    fall_back_to_pt_during_load = False
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        afd_config = parse_afd_config(vllm_config, validate=False)
        if afd_config.role != "ffn":
            raise ValueError(f"{type(self).__name__} requires the FFN role")
        if afd_config.connector != self.connector:
            raise ValueError(f"{type(self).__name__} requires {self.connector}")
        if self.routes_on_attention and not afd_config.compute_gate_on_attention:
            raise ValueError("AFDGlm54MegaFFN requires compute_gate_on_attention")
        validate_glm54_afd_common_config(vllm_config)
        validate_glm54_afd_ffn_effective_config(vllm_config)
        del prefix  # The F-only shell is a top-level model with canonical names.
        role_vllm_config = copy(vllm_config)
        role_vllm_config.quant_config = flatten_glm54_runtime_quant_config(
            vllm_config.quant_config
        )
        validate_glm54_routed_expert_exclusions(role_vllm_config.quant_config)
        if role_vllm_config.quant_config is not None:
            role_vllm_config.quant_config.packed_modules_mapping = (
                self.packed_modules_mapping
            )
        text_config = vllm_config.model_config.hf_text_config
        native = _load_glm54_native()
        layout = native.layout.Glm54Layout.from_config(text_config)
        plan = build_glm54_execution_plan(
            layout,
            first_k_dense_replace=int(text_config.first_k_dense_replace),
        )
        use_mha = text_config.model_type == "deepseek" or all(
            (
                getattr(text_config, "qk_nope_head_dim", 0) == 0,
                getattr(text_config, "qk_rope_head_dim", 0) == 0,
            )
        )
        # Match the 0.36 native DeepseekV2DecoderLayer. The A role keeps the
        # native decoder's FP16 compensation; this F-only shell selects the
        # same shared-MoE scale mode so both roles use the same convention.
        if native.deepseek_v2.rocm_aiter_ops.is_fused_moe_enabled():
            routed_scale_mode = native.deepseek_v2.RoutedScaleMode.ROUTER
        elif use_mha:
            routed_scale_mode = native.deepseek_v2.RoutedScaleMode.OUTPUT
        else:
            routed_scale_mode = native.deepseek_v2.RoutedScaleMode.OUTPUT_FP16_GUARD

        def build_moe(descriptor: Glm54FfnModule) -> nn.Module:
            moe_config = text_config
            if self.routes_on_attention:
                moe_config = copy(text_config)
                object.__setattr__(moe_config, "n_shared_experts", None)
            moe = native.deepseek_v2.DeepseekV2MoE(
                config=moe_config,
                parallel_config=role_vllm_config.parallel_config,
                quant_config=role_vllm_config.quant_config,
                prefix=descriptor.module_prefix,
                routed_scale_mode=routed_scale_mode,
            )

            if self.routes_on_attention:
                _drop_mega_f_router(moe)
            return moe

        super().__init__(plan=plan, build_moe=build_moe)
        self.vllm_config = role_vllm_config
        self.config = text_config
        self.quant_config = role_vllm_config.quant_config
        self.afd_config = afd_config
        self.use_mha = use_mha
        self.fused_shared_expert_layers: frozenset[int] = frozenset()
        self.num_redundant_experts = int(
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        native = _load_glm54_native()
        layout = native.layout.Glm54Layout.from_config(self.config)
        quant_config = self.quant_config

        def physical_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                name, tensor = map_glm54_checkpoint_weight(
                    name,
                    tensor,
                    quant_config,
                )
                name = native.layout.remap_glm54_weight_name(name, layout)
                if name is not None:
                    yield name, tensor

        filtered = filter_glm54_role_weights(
            physical_weights(),
            role="ffn",
            routes_on_attention=self.routes_on_attention,
        )
        return native.deepseek_v2.DeepseekV2Model.load_weights(self, filtered)


def _drop_mega_f_router(moe: nn.Module) -> None:
    """Remove F-unused router state after native MoE construction."""
    gate = getattr(moe, "gate", None)
    if gate is not None:
        moe.register_module("gate", None)
    experts = getattr(moe, "experts", None)
    if experts is not None:
        if getattr(experts, "gate", None) is not None:
            experts.gate = None
        if getattr(experts, "_gate", None) is not None:
            experts._gate = None
        if getattr(experts, "router", None) is not None:
            experts.router = None
        routed_experts = getattr(experts, "routed_experts", None)
        if routed_experts is not None:
            if getattr(routed_experts, "router", None) is not None:
                routed_experts.router = None
            if getattr(routed_experts, "e_score_correction_bias", None) is not None:
                routed_experts.e_score_correction_bias = None


class AFDGlm54SyncFFN(_Glm54NativeFFN):
    """Synchronous GLM FFN including router, shared and routed experts."""

    connector = CAMP2P_CONNECTOR


__all__ = [
    "AFDGlm54SyncFFN",
    "Glm54FfnShell",
]
