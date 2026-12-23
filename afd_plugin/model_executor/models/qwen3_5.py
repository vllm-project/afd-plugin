# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Qwen3.5/3.6 MoE AFD wrapper for the native vLLM lifecycle.

Over DeepEP M2N the FFN role builds only the routed experts
(``AFDQwen3_5MoeRoutedExperts``); the role-aware model's FFN branch runs P2P.
"""

import copy
from collections.abc import Iterable
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from transformers import Qwen3_5MoeTextConfig
from vllm.config import ModelConfig, ParallelConfig, VllmConfig
from vllm.model_executor.layers import fused_moe
from vllm.model_executor.models import qwen3_5 as native
from vllm.model_executor.models import qwen3_next as next_native
from vllm.model_executor.models.utils import WeightsMapper
from vllm.platforms import current_platform

from afd_plugin.config import (
    DEEPEP_M2N_CONNECTORS,
    AFDConfig,
    parse_optional_afd_config,
)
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
from afd_plugin.model_executor.models._weight_utils import (
    ATTENTION_ROLE,
    BOTH_ROLES,
    FFN_ROLE,
    filter_role_weights,
    layer_weight_path,
)
from afd_plugin.model_executor.models.model_utils import (
    AFDModelHooks,
    AFDRoutedExpertsCausalLMHooks,
    AFDRoutedExpertsModelHooks,
    connector_requires_attention_topk_routing,
    reject_unsupported_features,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

_NO_ROLES: frozenset[str] = frozenset()


def _validate_qwen_text_only(model_config: ModelConfig) -> None:
    """Reject multimodal Qwen execution before constructing the visual path."""
    multimodal_config = model_config.multimodal_config
    if multimodal_config.language_model_only is not True:
        raise RuntimeError(
            "AFD Qwen3.5/3.6 currently supports text-only execution only; "
            "pass --language-model-only",
        )


def _validate_qwen_admission(vllm_config: VllmConfig, afd_config: AFDConfig) -> None:
    """Startup checks both roles run: if only Attention rejected a
    configuration, the FFN would load and wait for a peer that never joins."""
    routes_on_attention = connector_requires_attention_topk_routing(afd_config)
    if afd_config.compute_gate_on_attention != routes_on_attention:
        raise RuntimeError(
            "AFD Qwen3.5/3.6 CUDA requires compute_gate_on_attention=true "
            f"with {' or '.join(DEEPEP_M2N_CONNECTORS)} and false otherwise",
        )
    # Under M2N, Attention also loads the shared-expert weights.
    if routes_on_attention:
        text_config = vllm_config.model_config.hf_text_config
        if text_config.shared_expert_intermediate_size <= 0:
            raise RuntimeError(
                f"AFD Qwen3.5/3.6 with {afd_config.connector} requires a "
                "shared expert (shared_expert_intermediate_size > 0)",
            )
    reject_unsupported_features(
        vllm_config, "Qwen3.5/3.6", "speculative decoding", "LoRA"
    )
    _validate_qwen_text_only(vllm_config.model_config)


def _checkpoint_weight_roles(
    name: str,
    *,
    routes_on_attention: bool = False,
) -> frozenset[str]:
    """Classify one native Qwen3.5/3.6 checkpoint path by AFD owner.

    With ``routes_on_attention`` the gate and gated shared expert go to both
    roles: Attention runs them; the role-aware FFN block holds them but never
    runs them. The DeepEP M2N FFN role builds ``AFDQwen3_5MoeRoutedExperts``
    instead, which loads only the routed experts.
    """
    parts = name.split(".")
    if "visual" in parts or "mtp" in parts:
        return _NO_ROLES

    layer_path = layer_weight_path(name)
    if layer_path is None:
        # Embeddings, final norm, and lm_head are required only by Attention.
        return ATTENTION_ROLE

    _layer_idx, stage, remainder = layer_path
    if stage in ("linear_attn", "self_attn"):
        return ATTENTION_ROLE
    if stage != "mlp":
        return ATTENTION_ROLE
    if remainder and remainder[0] in ("gate", "shared_expert", "shared_expert_gate"):
        return BOTH_ROLES if routes_on_attention else FFN_ROLE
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


class MissingAttentionStage(nn.Module):
    """Parameter-free FFN-role placeholder for Attention/GDN modules."""

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("Attention is not constructed on the AFD FFN role")


class AFDQwen3_5DecoderLayer(native.Qwen3_5DecoderLayer):  # noqa: N801
    """Native Qwen decoder forward with role-aware construction."""

    # Patch reason: native Qwen3_5DecoderLayer constructs Attention/GDN and MoE.
    # Patch functionality: allocate only the modules owned by the active role.
    # Attention builds vLLM's MoE block with remote experts, from config views
    # without the shared expert (P2P) or with the token split (M2N, TP > 1).
    # Signature: matches upstream.
    # Upstream: vLLM v0.34.0, vllm/model_executor/models/qwen3_5.py
    # Commit: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        # ### PATCH START: require the experts-boundary Qwen AFD contract.
        afd_config = parse_optional_afd_config(vllm_config, validate=False)
        if afd_config is None:
            raise RuntimeError("AFD Qwen DecoderLayer requires AFD activation")
        # ### PATCH END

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
        # Native v0.34.0 derives the MoE reduce-scatter mode from the SP
        # configuration; the GPU validator rejects SP MoE, so this is False.
        is_moe_layer = config.model_type == "qwen3_5_moe_text"
        self.use_attn_reduce_scatter_for_moe = (
            parallel_config.use_sequence_parallel_moe
            and parallel_config.pipeline_parallel_size == 1
            and is_moe_layer
        )

        # ### PATCH START: record the role that owns this decoder's modules.
        self.afd_config = afd_config
        self.afd_role = afd_config.role
        self.uses_remote_experts = True
        # ### PATCH END

        # ### PATCH START: construct only the active execution stage.
        if self.afd_role == "attention":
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
            # vLLM's own MoE block; for this one constructor call,
            # use_remote_experts_factory() sends its FusedMoEFactory call to
            # build_expert() (RFC #630, option B). With DeepEP M2N, Attention
            # keeps the gate and the gated shared expert and sends the routes.
            routes_on_attention = connector_requires_attention_topk_routing(afd_config)
            block_config = copy.copy(vllm_config)
            if not routes_on_attention:
                # The FFN runs the shared expert, so the block is built from a
                # config view without one; at Attention TP > 1 it may not split.
                text_config = copy.copy(config)
                text_config.shared_expert_intermediate_size = 0
                block_config.model_config = copy.copy(model_config)
                block_config.model_config.hf_text_config = text_config
            elif next_native.get_tensor_model_parallel_world_size() > 1:
                block_config.parallel_config = _TokenSplitMoEParallelConfig(
                    parallel_config
                )

            # Drops the gate unless Attention computes it, and what
            # build_expert() sets itself.
            def remote_experts(**kwargs: Any) -> "MoERunner":
                # The runner runs the shared expert it is given (DeepEP M2N);
                # one fused into the experts kernel would run nowhere.
                if kwargs["fuse_shared_experts"]:
                    raise RuntimeError(
                        "AFD Qwen3.5/3.6 does not support a shared expert "
                        "fused into the experts kernel"
                    )
                for name in (*BUILD_EXPERT_FIXED_ARGS, *_SHARED_EXPERT_FACTORY_ARGS):
                    del kwargs[name]
                if not afd_config.compute_gate_on_attention:
                    kwargs["gate"] = None
                return build_expert(vllm_config, **kwargs)

            # The block's constructor lives in qwen3_next, so swap that name.
            with use_remote_experts_factory(next_native, remote_experts):
                self.mlp = native.Qwen3NextSparseMoeBlock(
                    vllm_config=block_config,
                    prefix=f"{prefix}.mlp",
                )
            if not afd_config.compute_gate_on_attention:
                self.mlp.gate = None
            if not routes_on_attention:
                self.mlp.shared_expert_gate = None
            self.input_layernorm = native.Qwen3_5RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
            )
            self.post_attention_layernorm = native.Qwen3_5RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
            )
        else:
            if self.layer_type == "linear_attention":
                self.linear_attn = MissingAttentionStage()
            elif self.layer_type == "full_attention":
                self.self_attn = MissingAttentionStage()
            else:
                raise ValueError(f"Invalid layer_type {self.layer_type}")
            self.mlp = native.Qwen3NextSparseMoeBlock(
                vllm_config=vllm_config,
                prefix=f"{prefix}.mlp",
            )
            self.input_layernorm = native.PPMissingLayer()
            self.post_attention_layernorm = native.PPMissingLayer()
        # ### PATCH END: construct only the active execution stage.

        self.layer_scale = getattr(config, "layer_scale", False)
        # ### PATCH START: Attention alone owns Qwen layer-scale parameters.
        if self.layer_scale and self.afd_role == "attention":
            self.attn_layer_scale = nn.Parameter(
                torch.zeros(1, 1, config.hidden_size),
            )
            self.ffn_layer_scale = nn.Parameter(
                torch.zeros(1, 1, config.hidden_size),
            )
        # ### PATCH END

    def compute_ffn_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the native internal-router MoE on the FFN role."""
        if self.afd_role != "ffn":
            raise RuntimeError("native Qwen MoE is owned by the FFN role")
        if not isinstance(self.mlp, native.Qwen3NextSparseMoeBlock):
            raise RuntimeError("FFN role does not own native Qwen MoE")
        # v0.34 runner contract: a held gate routes internally, consuming no
        # transported router logits.
        if self.mlp.experts.gate is None:
            raise RuntimeError("FFN native runner must use its local router")
        return self.mlp(hidden_states)


@native.support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class AFDQwen3_5Model(AFDRoutedExpertsModelHooks, native.Qwen3_5Model):  # noqa: N801
    """Native Qwen model lifecycle with AFD role-aware decoder layers."""

    fall_back_to_pt_during_load = False

    # Patch reason: native Qwen3_5Model always creates native decoder layers.
    # Patch functionality: use role-aware layers without replacing its forward
    # or load_weights implementation.
    # Signature: matches upstream.
    # Upstream: vLLM v0.34.0, vllm/model_executor/models/qwen3_5.py
    # Commit: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        # ### PATCH START: require AFD activation.
        afd_config = parse_optional_afd_config(vllm_config, validate=False)
        if afd_config is None:
            raise RuntimeError("AFD Qwen model requires AFD activation")
        self.afd_config = afd_config
        # ### PATCH END

        nn.Module.__init__(self)

        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        # ### PATCH START: remote experts do not participate in EPLB.
        self.num_redundant_experts = 0
        # ### PATCH END
        self.vocab_size = config.vocab_size

        # ### PATCH START: construct embeddings only on the Attention role.
        if afd_config.role == "attention":
            self.embed_tokens = native.VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
            )
        else:
            self.embed_tokens = native.PPMissingLayer()
        # ### PATCH END

        # ### PATCH START: build role-aware decoder layers.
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
        # Needed by the inherited native loader's fused shared-expert routing;
        # role-local shells never enable the fused path.
        # vLLM 0.34 replaced the model-level boolean with the per-layer set the
        # native loader consumes (qwen3_5.py:264, :287). AFD never builds the
        # native fused path, so the empty set is the former `False`.
        self.fused_shared_expert_layers: frozenset[int] = frozenset()
        self.make_empty_intermediate_tensors = (
            native.make_empty_intermediate_tensors_factory(
                ["hidden_states", "residual"],
                config.hidden_size,
            )
        )
        # ### PATCH START: construct the final norm only on the Attention role.
        if afd_config.role == "attention" and native.get_pp_group().is_last_rank:
            self.norm = native.Qwen3_5RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
            )
        else:
            self.norm = native.PPMissingLayer()
        # ### PATCH END
        self.aux_hidden_state_layers: tuple[int, ...] = ()

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(range(self.start_layer, self.end_layer))


class AFDQwen3_5MoeForCausalLM(  # noqa: N801
    AFDRoutedExpertsCausalLMHooks,
    native.Qwen3_5MoeForCausalLM,
):
    """Text-generation shell that owns the role-aware native Qwen model."""

    # Patch reason: the native shell hard-codes Qwen3_5Model construction.
    # Patch functionality: construct AFDQwen3_5Model while preserving inherited
    # forward, logits, state, and loader methods; retain AFD's aligned-cache scope.
    # Signature: matches upstream.
    # Upstream: vLLM v0.34.0, vllm/model_executor/models/qwen3_5.py
    # Commit: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        # ### PATCH START: require AFD activation for the replacement shell.
        afd_config = parse_optional_afd_config(vllm_config, validate=False)
        if afd_config is None:
            raise RuntimeError("AFD Qwen causal LM requires AFD activation")
        # ### PATCH END

        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config

        scheduler_config = vllm_config.scheduler_config
        # ### PATCH START: retain AFD's qualified aligned-cache scope.
        cache_config = vllm_config.cache_config
        if cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "AFD Qwen3.5/3.6 requires --mamba-cache-mode=align",
            )
        # ### PATCH END: retain AFD's qualified aligned-cache scope.
        self.quant_config = vllm_config.quant_config

        # ### PATCH START: initialize the role-aware shell without native allocation.
        nn.Module.__init__(self)
        # ### PATCH END
        self.config = config
        self.scheduler_config = scheduler_config
        # ### PATCH START: retain the active AFD role for weight ownership.
        self.afd_config = afd_config
        # ### PATCH END

        # ### PATCH START: replace the native model with role-aware construction.
        self.model = AFDQwen3_5Model(
            vllm_config=vllm_config,
            prefix=native.maybe_prefix(prefix, "model"),
        )
        # ### PATCH END

        # ### PATCH START: restrict LM-head ownership to the Attention role.
        if afd_config.role == "attention" and native.get_pp_group().is_last_rank:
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
        # ### PATCH END
        self.logits_processor = native.LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters()


class AFDQwen3_5MoeForConditionalGeneration(  # noqa: N801
    AFDRoutedExpertsCausalLMHooks,
    native.Qwen3_5MoeForConditionalGeneration,
):
    """Qwen3.5/3.6 checkpoint wrapper for text-only AFD execution."""

    # Patch reason: the native multimodal shell hard-codes the native causal LM.
    # Patch functionality: retain native tower staging but construct the AFD
    # language model. Forward and multimodal interfaces stay native.
    # Signature: matches upstream.
    # Upstream: vLLM v0.34.0, vllm/model_executor/models/qwen3_5.py
    # Commit: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        # ### PATCH START: enforce AFD's supported Qwen GPU configuration.
        afd_config = parse_optional_afd_config(vllm_config, validate=False)
        if afd_config is None:
            raise RuntimeError("AFD Qwen conditional model requires AFD activation")
        _validate_qwen_admission(vllm_config, afd_config)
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
        # ### PATCH START: retain AFD role metadata for filtered loading.
        self.afd_config = afd_config
        self.afd_role = afd_config.role
        # ### PATCH END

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

    # Patch reason: native loading allocates every Qwen checkpoint path locally.
    # Patch functionality: filter checkpoint paths to the owning AFD role.
    # Signature: matches upstream.
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # ### PATCH START: load each checkpoint path only on its owning role.
        loaded = super().load_weights(
            filter_role_weights(
                weights,
                role=self.afd_role,
                classify=partial(
                    _checkpoint_weight_roles,
                    routes_on_attention=connector_requires_attention_topk_routing(
                        self.afd_config
                    ),
                ),
            ),
        )
        # ### PATCH END
        return loaded


ROUTED_STAGE = "mlp"

# The checkpoint's routed experts, which only the FFN role loads: a fused
# ``gate_up_proj`` and ``down_proj`` per layer (Qwen/Qwen3.6-35B-A3B), or one
# tensor per expert. Like vLLM's Qwen3.5/3.6 loader, the shell takes the
# checkpoint's ``model.language_model.`` names and vLLM's own
# ``language_model.model.`` ones. The gate, the shared expert, ``mtp.*`` and
# the vision tower have other names or prefixes.
_is_routed_expert_weight = partial(
    is_routed_block_weight,
    ffn_submodule=ROUTED_STAGE,
    allowed_children=("experts",),
    layer_prefixes=("model.language_model.layers.", "language_model.model.layers."),
)


def _is_moe_layer(_config: Qwen3_5MoeTextConfig, _layer_idx: int) -> bool:
    """Native Qwen3.5/3.6 MoE builds a sparse block in every decoder layer."""
    return True


def _validate_routed_experts_config(
    vllm_config: VllmConfig,
    afd_config: AFDConfig,
) -> None:
    """Reject FFN modes outside the CUDA DeepEP M2N contract, then run the
    role-aware model's startup checks."""
    if not current_platform.is_cuda():
        raise RuntimeError("AFD Qwen3.5/3.6 supports CUDA execution only")
    # Attention routes and runs the gated shared expert, which a routed-experts
    # connector serves; the FFN role then runs only the routed experts.
    if afd_config.connector not in DEEPEP_M2N_CONNECTORS:
        raise RuntimeError(
            "AFD Qwen3.5/3.6's experts-only FFN requires "
            f"{' or '.join(DEEPEP_M2N_CONNECTORS)}",
        )
    text_config = vllm_config.model_config.hf_text_config
    if text_config.model_type != "qwen3_5_moe_text":
        raise RuntimeError(
            f"AFD Qwen3.5/3.6 requires qwen3_5_moe_text, got {text_config.model_type}",
        )
    _validate_qwen_admission(vllm_config, afd_config)


def _build_routed_experts(
    vllm_config: VllmConfig,
    _layer_idx: int,
    prefix: str,
) -> nn.Module:
    """vLLM's routed experts as ``Qwen3NextSparseMoeBlock`` builds them, without
    the gate and the gated shared expert: the FFN role runs the routes that
    Attention sends."""
    config = vllm_config.model_config.hf_text_config
    block = nn.Module()
    block.experts = fused_moe.FusedMoEFactory(
        num_experts=config.num_experts,
        top_k=config.num_experts_per_tok,
        hidden_size=config.hidden_size,
        intermediate_size=config.moe_intermediate_size,
        renormalize=getattr(config, "norm_topk_prob", True),
        quant_config=vllm_config.quant_config,
        prefix=f"{prefix}.experts",
    )
    return block


class AFDQwen3_5MoeRoutedExperts(AFDFFNExpertsModel):  # noqa: N801
    """FFN-only Qwen3.5/3.6 MoE model for the DeepEP M2N connector."""

    experts_spec = FFNExpertsSpec[Qwen3_5MoeTextConfig](
        ffn_submodule=ROUTED_STAGE,
        is_moe_layer=_is_moe_layer,
        build_sparse_block=_build_routed_experts,
        is_routed_expert_weight=_is_routed_expert_weight,
        # vLLM's text-model mapper drops the checkpoint's multimodal prefix;
        # vLLM's own multimodal names map to the same text-model names.
        hf_to_vllm_mapper=native.Qwen3_5MoeForCausalLM.hf_to_vllm_mapper
        | WeightsMapper(orig_to_new_prefix={"language_model.model.": "model."}),
        validate=_validate_routed_experts_config,
    )


__all__ = [
    "AFDQwen3_5MoeForConditionalGeneration",
    "AFDQwen3_5MoeRoutedExperts",
]
