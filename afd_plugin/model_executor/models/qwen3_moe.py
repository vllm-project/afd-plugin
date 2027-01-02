# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Qwen3 MoE AFD model wrapper for CUDA execution over DeepEP M2N.

Attention runs vLLM's Qwen3 MoE model, including the gate and the top-k, with
remote experts; FFN builds only the experts (``AFDQwen3MoeRoutedExperts``).
"""

from typing import TYPE_CHECKING, Any

import torch.nn as nn
from transformers import Qwen3MoeConfig
from vllm.config import VllmConfig
from vllm.model_executor.models import qwen3_moe as native
from vllm.model_executor.models.utils import WeightsMapper
from vllm.platforms import current_platform

from afd_plugin.config import AFDConfig, parse_afd_config
from afd_plugin.model_executor.ffn.experts_shell import (
    AFDFFNExpertsModel,
    FFNExpertsSpec,
    is_routed_block_weight,
)
from afd_plugin.model_executor.ffn.remote import (
    BUILD_EXPERT_FIXED_ARGS,
    build_expert,
    use_remote_experts_factory,
)
from afd_plugin.model_executor.models.model_utils import (
    AFDCausalLMHooks,
    reject_unsupported_features,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

ROUTED_STAGE = "mlp"


def _is_moe_layer(config: Qwen3MoeConfig, layer_idx: int) -> bool:
    """Return whether the native Qwen3 schedule selects MoE for one layer."""
    return (
        layer_idx not in config.mlp_only_layers
        and config.num_experts > 0
        and (layer_idx + 1) % config.decoder_sparse_step == 0
    )


def _validate_supported_config(
    vllm_config: VllmConfig,
    afd_config: AFDConfig,
) -> None:
    """Reject Qwen3 MoE modes not covered by the initial CUDA contract."""
    if not current_platform.is_cuda():
        raise RuntimeError("AFD Qwen3 MoE currently supports CUDA only")
    text_config = vllm_config.model_config.hf_text_config
    # The routed FFN runner serves MoE layers only; a dense layer would have no
    # owner.
    if not all(
        _is_moe_layer(text_config, layer_idx)
        for layer_idx in range(text_config.num_hidden_layers)
    ):
        raise RuntimeError(
            f"AFD Qwen3 MoE with {afd_config.connector} requires every "
            "layer to be MoE (no mlp_only_layers, decoder_sparse_step=1)",
        )
    # Neither the Attention MoE block nor the routed FFN runner computes a
    # shared expert, so its output would be dropped silently. The field is
    # optional on Qwen3 configs; native vLLM reads it the same way.
    if getattr(text_config, "shared_expert_intermediate_size", 0) > 0:
        raise RuntimeError(
            f"AFD Qwen3 MoE with {afd_config.connector} does not support "
            "shared experts (shared_expert_intermediate_size > 0)",
        )
    reject_unsupported_features(
        vllm_config, "Qwen3 MoE", "speculative decoding", "LoRA"
    )


def _build_qwen3_sparse_block(
    vllm_config: VllmConfig,
    _layer_idx: int,
    prefix: str,
) -> nn.Module:
    return native.Qwen3MoeSparseMoeBlock(vllm_config=vllm_config, prefix=prefix)


QWEN3_MOE_FFN_EXPERTS_SPEC = FFNExpertsSpec[Qwen3MoeConfig](
    ffn_submodule=ROUTED_STAGE,
    is_moe_layer=_is_moe_layer,
    build_sparse_block=_build_qwen3_sparse_block,
    is_routed_expert_weight=is_routed_block_weight,
    hf_to_vllm_mapper=native.Qwen3MoeModel.hf_to_vllm_mapper,
    validate=_validate_supported_config,
)


class AFDQwen3MoeRoutedExperts(AFDFFNExpertsModel):
    """FFN-only Qwen3 MoE model for routed-experts connectors."""

    experts_spec = QWEN3_MOE_FFN_EXPERTS_SPEC


class AFDQwen3MoeForCausalLM(AFDCausalLMHooks, native.Qwen3MoeForCausalLM):
    """vLLM's Qwen3 MoE causal LM whose routed experts run on the FFN role."""

    model: native.Qwen3MoeModel

    # Patch reason: native Qwen3 MoE builds and loads its routed experts locally.
    # Patch functionality: while vLLM's constructor runs,
    # use_remote_experts_factory() sends its experts factory calls to
    # build_expert(). vLLM's loader then skips the experts' weights, and
    # Attention TP peers, which hold the same tokens, each send only a slice.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.36.0, vllm/model_executor/models/qwen3_moe.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94
    # Delegation exception: Attention needs every module that vLLM's
    # constructor builds, so it is not copied.
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        afd_config = parse_afd_config(vllm_config, validate=False)
        _validate_supported_config(vllm_config, afd_config)

        def remote_experts(**kwargs: Any) -> "MoERunner":
            for name in BUILD_EXPERT_FIXED_ARGS:
                del kwargs[name]
            return build_expert(vllm_config, **kwargs)

        with use_remote_experts_factory(native, remote_experts):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.model.hf_to_vllm_mapper |= WeightsMapper(
            orig_to_new_substr={".mlp.experts.": None}
        )
        for layer in self.model.layers:
            layer.mlp.is_sequence_parallel = layer.mlp.tp_size > 1

    # The inner model is vLLM's own, without AFD hooks; the Attention runner
    # reads only this layer list.
    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(
            layer_idx
            for layer_idx in range(self.config.num_hidden_layers)
            if _is_moe_layer(self.config, layer_idx)
        )


__all__ = ["AFDQwen3MoeForCausalLM", "AFDQwen3MoeRoutedExperts"]
