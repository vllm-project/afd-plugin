# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Gemma 4 MoE AFD model wrapper for CUDA execution over DeepEP M2N.

Attention runs vLLM's Gemma 4 text model unchanged except for the routed
experts. Each native decoder layer computes its router logits and calls
``experts(pre_feedforward_layernorm_2(residual), router_logits)``; there the
remote experts that ``build_expert`` builds pick the top-k routes and send
them to the FFN role. The FFN role builds only the experts
(``AFDGemma4RoutedExperts``).
"""

from functools import partial
from operator import attrgetter
from typing import TYPE_CHECKING, Any

import torch.nn as nn
from transformers import Gemma4TextConfig
from vllm.config import VllmConfig
from vllm.model_executor.layers import fused_moe
from vllm.model_executor.models import gemma4 as native
from vllm.model_executor.models.utils import WeightsMapper
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from afd_plugin.config import DEEPEP_M2N_CONNECTORS, AFDConfig, parse_afd_config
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

EXPERTS_STAGE = "experts"

# The checkpoint's fused 3-D expert tensors, which only the FFN role loads.
_is_expert_weight = partial(
    is_routed_block_weight,
    ffn_submodule=EXPERTS_STAGE,
    allowed_children=("gate_up_proj", "down_proj"),
    layer_prefixes=("model.language_model.layers.",),
)


def _is_moe_layer(config: Gemma4TextConfig, _layer_idx: int) -> bool:
    """Native Gemma 4 builds the MoE block in every layer of a MoE checkpoint."""
    return config.num_experts is not None


def _validate_supported_config(
    vllm_config: VllmConfig,
    afd_config: AFDConfig,
) -> None:
    """Reject Gemma 4 modes outside the first CUDA contract."""
    if not current_platform.is_cuda():
        raise RuntimeError("AFD Gemma 4 currently supports CUDA only")
    # The native layer routes on Attention, which a routed-experts connector
    # serves; the FFN role then runs only the experts.
    if afd_config.connector not in DEEPEP_M2N_CONNECTORS:
        raise RuntimeError(
            f"AFD Gemma 4 requires {' or '.join(DEEPEP_M2N_CONNECTORS)}",
        )
    if not _is_moe_layer(vllm_config.model_config.hf_text_config, 0):
        raise RuntimeError("AFD Gemma 4 requires a MoE checkpoint (num_experts)")
    parallel_config = vllm_config.parallel_config
    # Gemma 4's MoE block has no sequence-parallel split: every Attention TP
    # rank would send all tokens, and the remote experts treat the rows of
    # rank > 0 as TP padding.
    if parallel_config.tensor_parallel_size > 1:
        raise RuntimeError("AFD Gemma 4 requires tensor_parallel_size=1")
    # Only --enable-dbo microbatching has E2E evidence.
    if parallel_config.use_ubatching and not parallel_config.enable_dbo:
        raise RuntimeError("AFD Gemma 4 runs microbatches only with --enable-dbo")
    if vllm_config.quant_config is not None:
        raise RuntimeError("AFD Gemma 4 supports unquantized checkpoints only")
    reject_unsupported_features(vllm_config, "Gemma 4", "LoRA")
    attention_config = vllm_config.attention_config
    backends = {attention_config.backend, *attention_config.backend_per_kind.values()}
    # Without a backend choice, vLLM 0.34 runs Gemma 4 with FA4 on Hopper, which
    # corrupts its output, also without AFD. The FFN role runs no attention.
    triton_only = backends == {AttentionBackendEnum.TRITON_ATTN}
    if afd_config.is_attention_server and not triton_only:
        raise RuntimeError(
            "AFD Gemma 4 requires --attention-backend TRITON_ATTN on Attention, "
            "with no other backend per kind: vLLM 0.34's default FA4 attention "
            "corrupts Gemma 4 output"
        )
    speculative_config = vllm_config.speculative_config
    if speculative_config is not None:
        # The MTP assistant has no experts. It reads Attention's KV cache,
        # embeddings and last hidden states, so Attention runs all of it.
        if not speculative_config.use_gemma4_mtp():
            raise RuntimeError(
                "AFD Gemma 4 supports speculative decoding with the Gemma 4 MTP "
                "assistant only"
            )
        if not afd_config.is_attention_server:
            raise RuntimeError(
                "AFD Gemma 4 runs the MTP assistant on Attention: pass "
                "--speculative-config to the Attention role only"
            )
        # No E2E case covers both, and in our check DBO made MTP slower.
        if parallel_config.enable_dbo:
            raise RuntimeError("AFD Gemma 4 does not run DBO with the MTP assistant")


def _build_experts(vllm_config: VllmConfig, _layer_idx: int, prefix: str) -> nn.Module:
    """vLLM's Gemma 4 experts as the native decoder layer builds them, without
    the router: the FFN role runs the routes Attention sends."""
    config = vllm_config.model_config.hf_text_config
    return fused_moe.FusedMoEFactory(
        num_experts=config.num_experts,
        top_k=config.top_k_experts,
        hidden_size=config.hidden_size,
        intermediate_size=config.moe_intermediate_size,
        renormalize=True,
        quant_config=vllm_config.quant_config,
        prefix=prefix,
        activation="gelu_tanh",
    )


class AFDGemma4RoutedExperts(AFDFFNExpertsModel):
    """FFN-only Gemma 4 model for the DeepEP M2N connector."""

    experts_spec = FFNExpertsSpec[Gemma4TextConfig](
        ffn_submodule=EXPERTS_STAGE,
        is_moe_layer=_is_moe_layer,
        build_sparse_block=_build_experts,
        is_routed_expert_weight=_is_expert_weight,
        # The layer's block is the experts runner itself.
        routed_experts=attrgetter("routed_experts"),
        hf_to_vllm_mapper=native.Gemma4ForCausalLM.hf_to_vllm_mapper,
        validate=_validate_supported_config,
    )


class AFDGemma4ForCausalLM(AFDCausalLMHooks, native.Gemma4ForCausalLM):
    """vLLM's Gemma 4 causal LM whose routed experts run on the FFN role."""

    # vLLM's loader skips the names this maps to None, so Attention leaves the
    # routed experts' tensors to the FFN role.
    hf_to_vllm_mapper = native.Gemma4ForCausalLM.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_substr={".experts.gate_up_proj": None, ".experts.down_proj": None}
    )

    # Patch reason: native Gemma 4 builds every layer's routed experts locally.
    # Patch functionality: while vLLM's constructor runs,
    # use_remote_experts_factory() sends this thread's gemma4.FusedMoEFactory
    # calls to build_expert(). The decoder layer passes its router logits to
    # the experts, so the remote runner takes no gate. The rest is vLLM's own
    # model.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.34.0, vllm/model_executor/models/gemma4.py
    # Commit: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        afd_config = parse_afd_config(vllm_config, validate=False)
        _validate_supported_config(vllm_config, afd_config)

        def remote_experts(**kwargs: Any) -> "MoERunner":
            for name in BUILD_EXPERT_FIXED_ARGS:
                kwargs.pop(name, None)
            return build_expert(
                vllm_config, gate=None, model_computes_router_logits=True, **kwargs
            )

        with use_remote_experts_factory(native, remote_experts):
            super().__init__(vllm_config=vllm_config, prefix=prefix)

    # The inner model is vLLM's Gemma4Model, without AFD hooks; the Attention
    # runner reads only this layer list.
    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(
            layer_idx
            for layer_idx in range(self.config.num_hidden_layers)
            if _is_moe_layer(self.config, layer_idx)
        )


__all__ = ["AFDGemma4ForCausalLM", "AFDGemma4RoutedExperts"]
