# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Qwen3 MoE AFD model wrapper for CUDA execution over DeepEP M2N.

Attention runs vLLM's Qwen3 MoE model, including the gate and the top-k, with
remote experts; FFN builds only the experts (``AFDQwen3MoeRoutedExperts``).
"""

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from transformers import Qwen3MoeConfig
from vllm.config import VllmConfig
from vllm.model_executor.models import qwen3_moe as native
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
    AFDModelHooks,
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


class AFDQwen3MoeDecoderLayer(native.Qwen3MoeDecoderLayer):
    """vLLM's Qwen3 MoE decoder layer whose experts run on the FFN role."""

    # Patch reason: native Qwen3 MoE builds its experts locally.
    # Patch functionality: use_remote_experts_factory() sends the MoE block's
    # experts factory call to build_expert().
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.36.0, vllm/model_executor/models/qwen3_moe.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94
    # Delegation exception: Attention needs every module that vLLM's
    # constructor builds, so it is not copied.
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        is_fused_checkpoint_transposed: bool = False,
        mrope_positions_factor: int = 4,
    ) -> None:
        # ### PATCH START: build the MoE block with remote experts.
        def remote_experts(**kwargs: Any) -> "MoERunner":
            for name in BUILD_EXPERT_FIXED_ARGS:
                del kwargs[name]
            return build_expert(vllm_config, **kwargs)

        with use_remote_experts_factory(native, remote_experts):
            super().__init__(
                vllm_config,
                prefix,
                is_fused_checkpoint_transposed,
                mrope_positions_factor,
            )
        # TP peers hold the same tokens; each sends only its slice.
        if self.mlp.tp_size > 1:
            self.mlp.is_sequence_parallel = True
        # ### PATCH END: build the MoE block with remote experts.


class AFDQwen3MoeModel(AFDModelHooks, native.Qwen3MoeModel):
    """Native Qwen3 MoE model whose experts run on the FFN role."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        afd_config = parse_afd_config(vllm_config, validate=False)
        _validate_supported_config(vllm_config, afd_config)
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            decoder_layer_type=AFDQwen3MoeDecoderLayer,
        )

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(
            layer_idx
            for layer_idx in range(self.config.num_hidden_layers)
            if _is_moe_layer(self.config, layer_idx)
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
    """Qwen3 MoE causal LM wrapper for AFD CUDA execution."""

    # Patch reason: native Qwen3MoeForCausalLM has no model-class injection hook.
    # Patch functionality: construct AFDQwen3MoeModel and keep the native
    # lifecycle and MoE metadata.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.36.0, vllm/model_executor/models/qwen3_moe.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        # ### PATCH START: avoid constructing the full native model first.
        nn.Module.__init__(self)
        # ### PATCH END: avoid constructing the full native model first.
        config = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        # Only perform the following mapping when Qwen3MoeMLP exists
        # ### PATCH START: keep the inherited class mapping immutable.
        self.packed_modules_mapping: dict[str, list[str]] = dict(
            self.packed_modules_mapping
        )
        # ### PATCH END: keep the inherited class mapping immutable.
        if getattr(config, "mlp_only_layers", []):
            self.packed_modules_mapping["gate_up_proj"] = [
                "gate_proj",
                "up_proj",
            ]
        # ### PATCH START: inject the model with remote experts.
        self.model = AFDQwen3MoeModel(
            vllm_config=vllm_config,
            prefix=native.maybe_prefix(prefix, "model"),
        )
        # ### PATCH END: inject the model with remote experts.
        if native.get_pp_group().is_last_rank:
            self.lm_head = native.ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=native.maybe_prefix(prefix, "lm_head"),
            )
            if self.config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        else:
            self.lm_head = native.PPMissingLayer()
        self.logits_processor = native.LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        # Set MoE hyperparameters

        self.moe_layers = []
        example_layer = None
        for layer in self.model.layers:
            if isinstance(layer, native.PPMissingLayer):
                continue

            assert isinstance(layer, native.Qwen3MoeDecoderLayer)
            if isinstance(layer.mlp, native.Qwen3MoeSparseMoeBlock):
                example_layer = layer.mlp
                self.moe_layers.append(layer.mlp.experts)

        if example_layer is None:
            raise RuntimeError("No Qwen3MoE layer found in the model.layers.")

        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.num_logical_experts = example_layer.n_logical_experts
        self.num_physical_experts = example_layer.n_physical_experts
        self.num_local_physical_experts = example_layer.n_local_physical_experts
        self.num_routed_experts = example_layer.n_routed_experts
        self.num_redundant_experts = example_layer.n_redundant_experts

    # Patch reason: Attention builds no experts to load.
    # Patch functionality: skip their checkpoint tensors; the native loader
    # handles the rest unchanged.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.36.0, vllm/model_executor/models/qwen3_moe.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # ### PATCH START: leave the experts to the FFN role.
        weights = (item for item in weights if ".mlp.experts." not in item[0])
        # ### PATCH END: leave the experts to the FFN role.
        return super().load_weights(weights)


__all__ = ["AFDQwen3MoeForCausalLM", "AFDQwen3MoeRoutedExperts"]
