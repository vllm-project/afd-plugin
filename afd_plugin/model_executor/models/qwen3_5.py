# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Qwen3.5/3.6 MoE AFD wrapper for the native vLLM lifecycle."""

import copy
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from vllm.config import ParallelConfig, VllmConfig
from vllm.model_executor.layers import fused_moe
from vllm.model_executor.models import qwen3_5 as native
from vllm.model_executor.models import qwen3_next as next_native
from vllm.model_executor.models.utils import WeightsMapper

from afd_plugin.config import AFDConfig, parse_optional_afd_config
from afd_plugin.model_executor.ffn.experts_shell import (
    AFDFFNExpertsModel,
    FFNExpertsSpec,
)
from afd_plugin.model_executor.ffn.remote import (
    BUILD_EXPERT_FIXED_ARGS,
    build_expert,
    use_remote_experts_factory,
)
from afd_plugin.model_executor.models._weight_utils import (
    ATTENTION_ROLE,
    FFN_ROLE,
    filter_role_weights,
    layer_weight_path,
)
from afd_plugin.model_executor.models.model_utils import (
    AFDCausalLMHooks,
    AFDModelHooks,
    reject_unsupported_features,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

_NO_ROLES: frozenset[str] = frozenset()


def _validate_qwen_config(vllm_config: VllmConfig, afd_config: AFDConfig) -> None:
    """Reject unsupported configurations on both roles, before construction."""
    # Attention also loads the shared-expert weights.
    text_config = vllm_config.model_config.hf_text_config
    if text_config.shared_expert_intermediate_size <= 0:
        raise RuntimeError(
            f"AFD Qwen3.5/3.6 with {afd_config.connector} requires a "
            "shared expert (shared_expert_intermediate_size > 0)",
        )
    reject_unsupported_features(
        vllm_config, "Qwen3.5/3.6", "speculative decoding", "LoRA"
    )
    if vllm_config.model_config.multimodal_config.language_model_only is not True:
        raise RuntimeError(
            "AFD Qwen3.5/3.6 currently supports text-only execution only; "
            "pass --language-model-only",
        )


def _checkpoint_weight_roles(name: str) -> frozenset[str]:
    """Classify one native Qwen3.5/3.6 checkpoint path by AFD owner."""
    parts = name.split(".")
    if "visual" in parts or "mtp" in parts:
        return _NO_ROLES

    layer_path = layer_weight_path(name)
    if layer_path is None:
        # Embeddings, final norm, and lm_head are required only by Attention.
        return ATTENTION_ROLE

    _layer_idx, stage, remainder = layer_path
    if stage != "mlp":
        return ATTENTION_ROLE
    if remainder and remainder[0] in ("gate", "shared_expert", "shared_expert_gate"):
        return ATTENTION_ROLE
    if remainder and remainder[0] == "experts":
        return FFN_ROLE
    raise RuntimeError(f"unclassified Qwen MoE checkpoint weight: {name}")


# The shared-expert arguments vLLM's Qwen3-Next MoE block passes to its experts
# factory; build_expert() sets them itself.
_SHARED_EXPERT_FACTORY_ARGS = (
    "n_shared_experts",
    "fuse_shared_experts",
    "shared_expert_gate",
)


class _TokenSplitMoEParallelConfig:
    """vLLM's parallel config with the MoE token split on.

    The GPU validator rejects ``use_sequence_parallel_moe``, so vLLM never
    splits Attention's tokens itself. Under DeepEP M2N at Attention TP > 1,
    each TP rank sends only its slice of the tokens, so the block splits them
    and, as vLLM does then, builds the shared expert unsplit.
    """

    use_sequence_parallel_moe = True

    def __init__(self, parallel_config: ParallelConfig) -> None:
        self._parallel_config = parallel_config

    def __getattr__(self, name: str) -> Any:
        # Every other field is vLLM's.
        return getattr(self._parallel_config, name)


class AFDQwen3_5DecoderLayer(native.Qwen3_5DecoderLayer):  # noqa: N801
    """vLLM's Qwen3.5 decoder layer whose experts run on the FFN role."""

    # Patch reason: native Qwen3_5DecoderLayer builds its experts locally.
    # Patch functionality: build vLLM's MoE block with remote experts and, at
    # TP > 1, from a config view with the token split.
    # Signature: matches upstream.
    # Upstream: vLLM v0.36.0, vllm/model_executor/models/qwen3_5.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)

        config = vllm_config.model_config.hf_text_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        parallel_config = vllm_config.parallel_config
        quant_config = vllm_config.quant_config
        if config.model_type != "qwen3_5_moe_text":
            raise RuntimeError(
                f"AFD Qwen adapter requires qwen3_5_moe_text, got {config.model_type}",
            )

        self.layer_type = layer_type
        self.layer_idx = native.extract_layer_index(prefix)
        # Native vLLM derives the MoE reduce-scatter mode from the SP
        # configuration; the GPU validator rejects SP MoE, so this is False.
        is_moe_layer = config.model_type == "qwen3_5_moe_text"
        self.use_attn_reduce_scatter_for_moe = (
            parallel_config.use_sequence_parallel_moe and is_moe_layer
        )

        if self.layer_type == "linear_attention":
            self.linear_attn = native.QwenGatedDeltaNetAttention(
                config=config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
                reduce_results=not self.use_attn_reduce_scatter_for_moe,
            )
        elif self.layer_type == "full_attention":
            self.self_attn = native.Qwen3NextAttention(
                config,
                model_config=model_config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                reduce_results=not self.use_attn_reduce_scatter_for_moe,
                mrope_positions_factor=native.mrope_positions_factor(vllm_config),
            )
        else:
            raise ValueError(f"Invalid layer_type {self.layer_type}")

        # ### PATCH START: build the MoE block with remote experts.
        # vLLM's own MoE block; for this one constructor call,
        # use_remote_experts_factory() sends its FusedMoEFactory call to
        # build_expert() (RFC #630, option B). Attention keeps the gate and the
        # gated shared expert and sends the routes.
        block_config = vllm_config
        if next_native.get_tensor_model_parallel_world_size() > 1:
            block_config = copy.copy(vllm_config)
            block_config.parallel_config = _TokenSplitMoEParallelConfig(parallel_config)

        def remote_experts(**kwargs: Any) -> "MoERunner":
            # The runner runs the shared expert it is given; one fused into the
            # experts kernel would run nowhere.
            if kwargs["fuse_shared_experts"]:
                raise RuntimeError(
                    "AFD Qwen3.5/3.6 does not support a shared expert "
                    "fused into the experts kernel"
                )
            for name in (*BUILD_EXPERT_FIXED_ARGS, *_SHARED_EXPERT_FACTORY_ARGS):
                del kwargs[name]
            return build_expert(vllm_config, **kwargs)

        # The block's constructor lives in qwen3_next, so swap that name.
        with use_remote_experts_factory(next_native, remote_experts):
            self.mlp = native.Qwen3NextSparseMoeBlock(
                vllm_config=block_config,
                prefix=f"{prefix}.mlp",
            )
        # ### PATCH END: build the MoE block with remote experts.

        self.input_layernorm = native.Qwen3_5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = native.Qwen3_5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

        self.layer_scale = getattr(config, "layer_scale", False)
        if self.layer_scale:
            self.attn_layer_scale = nn.Parameter(
                torch.zeros(1, 1, config.hidden_size),
            )
            self.ffn_layer_scale = nn.Parameter(
                torch.zeros(1, 1, config.hidden_size),
            )


@native.support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class AFDQwen3_5Model(AFDModelHooks, native.Qwen3_5Model):  # noqa: N801
    """Native Qwen model lifecycle with AFD decoder layers."""

    fall_back_to_pt_during_load = False

    # Patch reason: native Qwen3_5Model always creates native decoder layers.
    # Patch functionality: use AFD's layers without replacing its forward or
    # load_weights implementation.
    # Signature: matches upstream.
    # Upstream: vLLM v0.36.0, vllm/model_executor/models/qwen3_5.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)

        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        # ### PATCH START: remote experts do not participate in EPLB.
        self.num_redundant_experts = 0
        # ### PATCH END
        self.vocab_size = config.vocab_size

        if native.get_pp_group().is_first_rank or (
            config.tie_word_embeddings and native.get_pp_group().is_last_rank
        ):
            self.embed_tokens = native.VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
            )
        else:
            self.embed_tokens = native.PPMissingLayer()

        # ### PATCH START: build decoder layers with remote experts.
        def get_layer(prefix: str) -> AFDQwen3_5DecoderLayer:
            return AFDQwen3_5DecoderLayer(
                vllm_config,
                layer_type=config.layer_types[native.extract_layer_index(prefix)],
                prefix=prefix,
            )

        # ### PATCH END

        self.start_layer, self.end_layer, self.layers = native.make_layers(
            config.num_hidden_layers,
            get_layer,
            prefix=f"{prefix}.layers",
        )
        # Needed by the inherited native loader's fused shared-expert routing.
        # vLLM keeps, instead of a model-level boolean, the per-layer set the
        # native loader consumes (qwen3_5.py:264, :287). AFD never builds the
        # native fused path, so the empty set is the former `False`.
        self.fused_shared_expert_layers: frozenset[int] = frozenset()
        self.make_empty_intermediate_tensors = (
            native.make_empty_intermediate_tensors_factory(
                ["hidden_states", "residual"],
                config.hidden_size,
                sequence_parallel=self.use_sequence_parallel,
            )
        )
        if native.get_pp_group().is_last_rank:
            self.norm = native.Qwen3_5RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
            )
        else:
            self.norm = native.PPMissingLayer()
        self.aux_hidden_state_layers: tuple[int, ...] = ()

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(range(self.start_layer, self.end_layer))


class AFDQwen3_5MoeForCausalLM(  # noqa: N801
    AFDCausalLMHooks,
    native.Qwen3_5MoeForCausalLM,
):
    """Text-generation shell that owns the AFD Qwen model."""

    # Patch reason: the native shell hard-codes Qwen3_5Model construction.
    # Patch functionality: construct AFDQwen3_5Model while preserving inherited
    # forward, logits, state, and loader methods.
    # Signature: matches upstream.
    # Upstream: vLLM v0.36.0, vllm/model_executor/models/qwen3_5.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config

        scheduler_config = vllm_config.scheduler_config
        self.quant_config = vllm_config.quant_config

        # ### PATCH START: initialize the shell without native allocation.
        nn.Module.__init__(self)
        # ### PATCH END
        self.config = config
        self.scheduler_config = scheduler_config

        # ### PATCH START: construct the AFD model.
        self.model = AFDQwen3_5Model(
            vllm_config=vllm_config,
            prefix=native.maybe_prefix(prefix, "model"),
        )
        # ### PATCH END

        if native.get_pp_group().is_last_rank:
            self.lm_head = native.ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=native.maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        else:
            self.lm_head = native.PPMissingLayer()
        self.logits_processor = native.LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters()


class AFDQwen3_5MoeForConditionalGeneration(  # noqa: N801
    AFDCausalLMHooks,
    native.Qwen3_5MoeForConditionalGeneration,
):
    """Qwen3.5/3.6 checkpoint wrapper for text-only AFD execution."""

    # Patch reason: the native multimodal shell hard-codes the native causal LM.
    # Patch functionality: retain native tower staging but construct the AFD
    # language model. Forward and multimodal interfaces stay native.
    # Signature: matches upstream.
    # Upstream: vLLM v0.36.0, vllm/model_executor/models/qwen3_5.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        # ### PATCH START: enforce AFD's supported Qwen GPU configuration.
        afd_config = parse_optional_afd_config(vllm_config, validate=False)
        if afd_config is None:
            raise RuntimeError("AFD Qwen conditional model requires AFD activation")
        _validate_qwen_config(vllm_config, afd_config)
        # ### PATCH END

        nn.Module.__init__(self)
        config: native.Qwen3_5MoeConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.get_multimodal_config()
        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = (
            multimodal_config.is_multimodal_pruning_enabled()
        )
        self.video_pruning_rate = self.multimodal_config.video_pruning_rate
        self._tokenizer = native.cached_tokenizer_from_config(vllm_config.model_config)

        # Attributes needed by EVS-related functions inherited from Qwen3-VL.
        self.use_deepstack = hasattr(config.vision_config, "deepstack_visual_indexes")
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = native.Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                input_norm=native.build_mm_input_norm(self.model_config),
                prefix=native.maybe_prefix(prefix, "visual"),
            )
        # ### PATCH START: replace only the native language-model child.
        with self._mark_language_model(vllm_config):
            self.language_model = AFDQwen3_5MoeForCausalLM(
                vllm_config=vllm_config,
                prefix=native.maybe_prefix(prefix, "language_model"),
            )
        # ### PATCH END
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters()

    def afd_inner_model(self) -> AFDModelHooks:
        return self.language_model.afd_inner_model()

    # Patch reason: Attention builds no experts to load.
    # Patch functionality: drop the checkpoint paths Attention does not own.
    # Signature: matches upstream.
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # ### PATCH START: load only the weights Attention owns.
        weights = filter_role_weights(
            weights, role="attention", classify=_checkpoint_weight_roles
        )
        # ### PATCH END
        return super().load_weights(weights)


def _build_routed_experts(
    vllm_config: VllmConfig, _layer_idx: int, prefix: str
) -> nn.Module:
    """vLLM's routed experts, without the block's gate and shared expert."""
    config = vllm_config.model_config.hf_text_config
    experts = fused_moe.FusedMoEFactory(
        num_experts=config.num_experts,
        top_k=config.num_experts_per_tok,
        hidden_size=config.hidden_size,
        intermediate_size=config.moe_intermediate_size,
        quant_config=vllm_config.quant_config,
        prefix=f"{prefix}.experts",
    )
    return nn.ModuleDict({"experts": experts})


class AFDQwen3_5MoeRoutedExperts(AFDFFNExpertsModel):  # noqa: N801
    """FFN-only Qwen3.5/3.6 MoE model for the DeepEP M2N connector."""

    experts_spec = FFNExpertsSpec[Any](
        ffn_submodule="mlp",
        is_moe_layer=lambda _config, _layer_idx: True,
        build_sparse_block=_build_routed_experts,
        is_routed_expert_weight=lambda name: _checkpoint_weight_roles(name) == FFN_ROLE,
        # vLLM's loader takes the checkpoint's prefix and vLLM's own.
        hf_to_vllm_mapper=native.Qwen3_5MoeForCausalLM.hf_to_vllm_mapper
        | WeightsMapper(orig_to_new_prefix={"language_model.model.": "model."}),
        validate=_validate_qwen_config,
    )


__all__ = ["AFDQwen3_5MoeForConditionalGeneration", "AFDQwen3_5MoeRoutedExperts"]
