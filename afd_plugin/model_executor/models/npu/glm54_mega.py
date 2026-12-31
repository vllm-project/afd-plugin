# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GLM-5.4 W8A8/MXFP8 and W4A8/MXFP4 Mega admission and F shell."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import nn

from afd_plugin.config import MEGA_CONNECTOR
from afd_plugin.connectors.npu.async_mega.mega_layers import MegaModelSpec
from afd_plugin.connectors.npu.async_mega.mega_weights import (
    convert_expert_weights,
    convert_expert_weights_w8a8,
)
from afd_plugin.model_executor.models.npu.glm54 import _Glm54NativeFFN
from afd_plugin.model_executor.models.npu.glm54_weights import Glm54ExecutionPlan

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE

    from afd_plugin.connectors.npu.async_mega.mega_layers import LayerWeights

    class _ExpertWeights(Protocol):
        w13_weight: nn.Parameter
        w2_weight: nn.Parameter
        w13_weight_scale: nn.Parameter
        w2_weight_scale: nn.Parameter


_GLM54_MEGA_GEOMETRY = (6144, 2048, 256, 8)
_MAX_SWIGLU_LIMIT = 3.4028234663852886e38
_GLM54_MEGA_MODEL_TYPES = frozenset(("glm_loop", "glm_loop_text"))
_MEGA_W8A8_OWNED_WEIGHTS = "_afd_mega_w8a8_owned_weights"
_MEGA_W4A8_OWNED_WEIGHTS = "_afd_mega_w4a8_owned_weights"


def _glm54_text_config(config: VllmConfig):
    model_config = config.model_config
    return getattr(model_config, "hf_text_config", model_config.hf_config)


def is_glm54_mega_config(config: VllmConfig) -> bool:
    model_config = config.model_config
    hf = model_config.hf_config
    text = _glm54_text_config(config)
    architectures = getattr(hf, "architectures", None) or ()
    return (
        getattr(hf, "model_type", None) in _GLM54_MEGA_MODEL_TYPES
        or getattr(text, "model_type", None) in _GLM54_MEGA_MODEL_TYPES
        or any(
            str(architecture).startswith(("AFDGlm54", "AFDGlmLoop", "GlmLoop"))
            for architecture in architectures
        )
    )


def glm54_mega_model_spec(config: VllmConfig) -> MegaModelSpec:
    """Admit the W4A8/W8A8 GLM-5.4 Mega checkpoint geometry."""
    text = _glm54_text_config(config)
    if getattr(text, "model_type", None) not in _GLM54_MEGA_MODEL_TYPES:
        raise ValueError("Mega GLM-5.4 requires a glm_loop/glm_loop_text model")
    if getattr(text, "hidden_act", None) != "silu":
        raise ValueError("Mega GLM-5.4 requires standard SiLU/SwiGLU activation")
    geometry = (
        text.hidden_size,
        text.moe_intermediate_size,
        text.n_routed_experts,
        text.num_experts_per_tok,
    )
    if geometry != _GLM54_MEGA_GEOMETRY:
        raise ValueError(
            "Mega GLM-5.4 requires the validated W4A8/W8A8 checkpoint "
            f"geometry {_GLM54_MEGA_GEOMETRY}, got {geometry}"
        )
    if config.additional_config.get("enable_fused_mc2", 0) or (
        config.kernel_config.moe_backend
        in ("deep_gemm_mega_moe", "deep_gemm_mega_moe_opt")
    ):
        raise ValueError(
            "Mega GLM-5.4 requires enable_fused_mc2=0 and a non-DeepGEMM "
            "MegaMoE backend for packed layer weights"
        )
    swiglu_limit = getattr(text, "swiglu_limit", None)
    if swiglu_limit is None:
        swiglu_limit = _MAX_SWIGLU_LIMIT
    return MegaModelSpec(
        *geometry,
        activation_parameters=(float(swiglu_limit), 1.702, 1.0),
    )


def _take_owner_w8a8_weights(
    owner: _ExpertWeights,
    *,
    hidden: int,
    intermediate: int,
) -> LayerWeights:
    """Take sole ownership of one W8A8 bank's output-major weight views.

    Native W8A8 post-load storage is transposed and may still be retained by
    the native buffers. Convert once, replace the owner parameters, and release
    those buffers; repeated extraction returns the same storage.
    """
    owned = getattr(owner, _MEGA_W8A8_OWNED_WEIGHTS, None)
    if owned is not None:
        return owned
    weight1 = owner.w13_weight.detach().transpose(1, 2).contiguous()
    weight2 = owner.w2_weight.detach().transpose(1, 2).contiguous()
    scale1 = (
        owner.w13_weight_scale.detach().view(torch.uint8).transpose(1, 2).contiguous()
    )
    scale2 = (
        owner.w2_weight_scale.detach().view(torch.uint8).transpose(1, 2).contiguous()
    )
    weights = convert_expert_weights_w8a8(
        weight1,
        weight2,
        scale1,
        scale2,
        hidden=hidden,
        intermediate=intermediate,
    )
    owner.w13_weight.data = weight1
    owner.w2_weight.data = weight2
    owner.w13_weight_scale.data = scale1
    owner.w2_weight_scale.data = scale2
    for attribute in ("_mxfp8_moe_buffers", "_mxfp8_moe_parameters"):
        buffers = getattr(owner, attribute, None)
        if isinstance(buffers, dict):
            buffers.clear()
    setattr(owner, _MEGA_W8A8_OWNED_WEIGHTS, weights)
    return weights


def _take_owner_w4a8_weights(
    owner: _ExpertWeights,
    *,
    hidden: int,
    intermediate: int,
) -> LayerWeights:
    """Take sole ownership of one W4A8 packed-FP4 bank's output-major views.

    The target Mega endpoint consumes packed FP4 weights and group-32 E8M0
    scales. Convert once, replace the owner parameters, and return the same
    storage on repeated extraction.
    """
    owned = getattr(owner, _MEGA_W4A8_OWNED_WEIGHTS, None)
    if owned is not None:
        return owned
    weight1 = owner.w13_weight.detach().transpose(1, 2)
    weight2 = owner.w2_weight.detach().transpose(1, 2)
    scale1 = owner.w13_weight_scale.detach().view(torch.uint8).transpose(1, 2)
    scale2 = owner.w2_weight_scale.detach().view(torch.uint8).transpose(1, 2)
    weights = convert_expert_weights(
        weight1,
        weight2,
        scale1,
        scale2,
        hidden=hidden,
        intermediate=intermediate,
    )
    owner.w13_weight.data = weights[0][0].transpose(1, 2)
    owner.w2_weight.data = weights[1][0].transpose(1, 2)
    setattr(owner, _MEGA_W4A8_OWNED_WEIGHTS, weights)
    return weights


def extract_glm54_mega_expert_weights(
    layers: Iterable[nn.Module],
    plan: Glm54ExecutionPlan,
    *,
    rank: int,
    hidden: int,
    intermediate: int,
) -> dict[int, LayerWeights]:
    """Extract output-major W4A8/W8A8 routed-expert views keyed by physical bank."""
    from vllm_ascend.quantization.quant_type import QuantType

    layers = tuple(layers)
    pending: list[tuple[int, _ExpertWeights, object]] = []
    quant_types: set[object] = set()
    seen_banks: set[int] = set()
    for descriptor in plan.ffn_modules:
        layer = layers[descriptor.canonical_module_slot]
        moe = cast("DeepseekV2MoE", layer.mlp)
        experts = moe.experts
        owner = experts.routed_experts
        if owner.moe_config.moe_parallel_config.enable_eplb:
            raise ValueError("Mega GLM-5.4 routed experts require static weights")
        if experts.quant_type not in (QuantType.W8A8MXFP, QuantType.W4A8MXFP):
            raise ValueError(
                "Mega GLM-5.4 routed experts require W4A8/W8A8 MXFP weights"
            )
        parallel = owner.moe_config.moe_parallel_config
        if parallel.ep_rank != rank:
            raise ValueError("FFN EP rank must own contiguous experts")
        if descriptor.physical_bank in seen_banks:
            raise ValueError("GLM-5.4 Mega physical bank has multiple owners")
        seen_banks.add(descriptor.physical_bank)
        pending.append((descriptor.physical_bank, owner, experts.quant_type))
        quant_types.add(experts.quant_type)

    if not pending:
        raise ValueError("GLM-5.4 Mega FFN requires at least one routed expert bank")
    if len(quant_types) != 1:
        raise ValueError(
            "Mega GLM-5.4 requires the same routed-expert quantization format "
            "across all layers"
        )

    result: dict[int, LayerWeights] = {}
    for bank, owner, quant_type in pending:
        take_weights = (
            _take_owner_w8a8_weights
            if quant_type == QuantType.W8A8MXFP
            else _take_owner_w4a8_weights
        )
        result[bank] = take_weights(
            owner,
            hidden=hidden,
            intermediate=intermediate,
        )
    return result


class AFDGlm54MegaFFN(_Glm54NativeFFN):
    """Expose only routed experts to the single-source Mega FFN runner."""

    connector = MEGA_CONNECTOR
    routes_on_attention = True

    def get_mega_expert_weights(self, rank: int) -> dict[int, LayerWeights]:
        return extract_glm54_mega_expert_weights(
            self.model.layers,
            self.plan,
            rank=rank,
            hidden=int(self.config.hidden_size),
            intermediate=int(self.config.moe_intermediate_size),
        )


__all__ = [
    "AFDGlm54MegaFFN",
    "extract_glm54_mega_expert_weights",
    "glm54_mega_model_spec",
    "is_glm54_mega_config",
]
