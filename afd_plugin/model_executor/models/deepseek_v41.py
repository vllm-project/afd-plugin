# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepSeek-V4.1 AFD model wrapper for CUDA execution over DeepEP M2N.

Attention runs vLLM's DeepSeek-V4.1 text model unchanged except for the routed
experts: vLLM's V4.1 MoE block builds them through DeepSeek V4's
``FusedMoEFactory`` name, which ``build_expert`` serves with remote experts
while the model is constructed. The gate, the shared experts, attention, mHC
and Engram stay vLLM's own on Attention, where DeepEP M2N routes. The FFN role
builds only the experts (``AFDDeepseekV41RoutedExperts``).

DSpark speculative decoding runs on Attention alone: vLLM's drafter (the
checkpoint's ``mtp.*`` stages) builds its own experts through the same name,
and ``use_local_drafter_experts`` keeps all of them on each Attention rank.
"""

import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.config.kernel import MEGA_MOE_BACKENDS
from vllm.model_executor.layers import fused_moe
from vllm.models.deepseek_v4.nvidia import model as v4_native
from vllm.models.deepseek_v41.nvidia import model as native
from vllm.models.deepseek_v41.nvidia import vl_model as native_vl
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

from afd_plugin.config import DEEPEP_M2N_CONNECTORS, AFDConfig, parse_afd_config
from afd_plugin.model_executor.ffn.experts_shell import (
    AFDFFNExpertsModel,
    FFNExpertsSpec,
    is_routed_block_weight,
)
from afd_plugin.model_executor.ffn.remote import BUILD_EXPERT_FIXED_ARGS, build_expert
from afd_plugin.model_executor.models.model_utils import (
    AFDCausalLMHooks,
    reject_unsupported_features,
)

FFN_STAGE = "ffn"
# vLLM's architecture for V4.1's own DSpark drafter, which the checkpoint ships.
DSPARK_DRAFT_ARCHITECTURE = "DSparkV41DraftModel"
# Serializes the FusedMoEFactory swap; reentrant, so a nested swap raises.
_FACTORY_SWAP_LOCK = threading.RLock()

# The checkpoint's routed-expert tensors (``layers.<i>.ffn.experts.<e>.w1.weight``
# and their scales), which only the FFN role loads.
_is_expert_weight = partial(
    is_routed_block_weight,
    ffn_submodule=FFN_STAGE,
    allowed_children=("experts",),
    layer_prefixes=("layers.",),
)


def _is_moe_layer(_config: DeepseekV41Config, _layer_idx: int) -> bool:
    """vLLM's V4.1 builds an MoE block in every decoder layer."""
    return True


def _validate_supported_config(
    vllm_config: VllmConfig,
    afd_config: AFDConfig,
) -> None:
    """Reject DeepSeek-V4.1 modes outside the first CUDA contract."""
    if not current_platform.is_cuda():
        raise RuntimeError("AFD DeepSeek-V4.1's GPU adapter requires CUDA")
    # The native block routes on Attention, which a routed-experts connector
    # serves; the FFN role then runs only the experts.
    if afd_config.connector not in DEEPEP_M2N_CONNECTORS:
        raise RuntimeError(
            f"AFD DeepSeek-V4.1 on CUDA requires {' or '.join(DEEPEP_M2N_CONNECTORS)}",
        )
    # MegaMoE builds its experts without the factory, so they would stay local.
    if vllm_config.kernel_config.moe_backend in MEGA_MOE_BACKENDS:
        raise RuntimeError("AFD DeepSeek-V4.1 does not support MegaMoE")
    # vLLM rejects these with Engram only under the native architecture name,
    # which AFD rewrites, so restate the rule where the model is built.
    parallel_config = vllm_config.parallel_config
    if parallel_config.enable_dbo or parallel_config.use_ubatching:
        raise RuntimeError("DeepSeek-V4.1 Engram does not support DBO or microbatching")
    reject_unsupported_features(vllm_config, "DeepSeek-V4.1", "LoRA")
    _validate_speculative_decoding(vllm_config, afd_config)
    if not afd_config.is_attention_server:
        return
    # In eager prefill steps, vLLM runs the layers after the last KV source on
    # a replay batch of fewer tokens; the FFN expects the same tokens in every
    # layer of a step.
    if vllm_config.cache_config.swa_bounded_replay:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 requires --no-swa-bounded-replay",
        )
    # The specialized decode runs its own MoE kernels, past the remote experts.
    if vllm_config.additional_config.get("decode_backend", "auto") != "auto":
        raise RuntimeError(
            "AFD DeepSeek-V4.1 supports only decode_backend=auto",
        )
    multimodal_config = vllm_config.model_config.multimodal_config
    if multimodal_config is not None and not multimodal_config.language_model_only:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 serves the text model: pass --language-model-only",
        )


def _validate_speculative_decoding(
    vllm_config: VllmConfig,
    afd_config: AFDConfig,
) -> None:
    """Accept only V4.1's own DSpark drafter, which Attention runs alone."""
    speculative_config = vllm_config.speculative_config
    if speculative_config is None:
        return
    # The drafter never reaches the FFN; its experts stay on Attention.
    if not afd_config.is_attention_server:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 speculative decoding runs on the Attention role only"
        )
    if not speculative_config.use_dspark():
        raise RuntimeError(
            "AFD DeepSeek-V4.1 supports only DSpark speculative decoding "
            "(method dspark)"
        )
    architectures = speculative_config.draft_model_config.hf_config.architectures
    if DSPARK_DRAFT_ARCHITECTURE not in (architectures or ()):
        raise RuntimeError(
            "AFD DeepSeek-V4.1 DSpark needs the checkpoint's own drafter "
            f"({DSPARK_DRAFT_ARCHITECTURE}), got {architectures}"
        )
    # vLLM profiles adaptive verification with a dummy target forward during
    # graph capture, where AFD sends no control data to the FFN.
    if speculative_config.enable_adaptive_verification:
        raise RuntimeError(
            "AFD DeepSeek-V4.1 does not support DSpark adaptive verification"
        )


@contextmanager
def _serve_v4_experts_factory(
    make: Callable[[Callable[..., nn.Module]], Callable[..., nn.Module]],
) -> Iterator[None]:
    """Serve DeepSeek V4's ``FusedMoEFactory`` name with ``make(vllm_factory)``
    for this thread while the block runs; other threads keep vLLM's factory.

    The block owns the swap from reading vLLM's factory until restoring it, so
    other swaps wait; the lock is reentrant, so a nested swap raises.
    """
    with _FACTORY_SWAP_LOCK:
        vllm_factory = v4_native.FusedMoEFactory
        if vllm_factory is not fused_moe.FusedMoEFactory:
            raise RuntimeError("deepseek_v4.FusedMoEFactory is already replaced")
        owner = threading.get_ident()
        factory = make(vllm_factory)

        def scoped_factory(**kwargs: Any) -> nn.Module:
            # Models built on other threads keep vLLM's experts.
            if threading.get_ident() != owner:
                return vllm_factory(**kwargs)
            return factory(**kwargs)

        v4_native.FusedMoEFactory = scoped_factory
        try:
            yield
        finally:
            v4_native.FusedMoEFactory = vllm_factory


@contextmanager
def use_local_drafter_experts() -> Iterator[None]:
    """Build the DSpark drafter's experts whole on this Attention rank.

    vLLM's V4.1 drafter stages are DeepSeek V4 decoder layers whose experts go
    through the same factory name, with the target's parallel settings: an
    Attention rank would shard them over the Attention DP group and exchange
    tokens with the other Attention ranks at every draft step. Built with
    tensor, data and context parallel sizes of 1, every Attention rank holds
    all the drafter's experts (3 stages of 128) and drafts on its own.
    """

    def local_experts(
        vllm_factory: Callable[..., nn.Module],
    ) -> Callable[..., nn.Module]:
        def build(**kwargs: Any) -> nn.Module:
            kwargs.update(tp_size=1, dp_size=1, pcp_size=1)
            return vllm_factory(**kwargs)

        return build

    with _serve_v4_experts_factory(local_experts):
        yield


def _build_experts(vllm_config: VllmConfig, _layer_idx: int, prefix: str) -> nn.Module:
    """vLLM's V4.1 routed experts as its MoE block builds them, without the
    gate and the shared experts: the FFN role runs the routes Attention sends,
    already scaled."""
    config = vllm_config.model_config.hf_text_config
    block = nn.Module()
    block.experts = fused_moe.FusedMoEFactory(
        num_experts=config.n_routed_experts,
        top_k=config.num_experts_per_tok,
        hidden_size=config.hidden_size,
        intermediate_size=config.moe_intermediate_size,
        renormalize=config.norm_topk_prob,
        quant_config=vllm_config.quant_config,
        prefix=f"{prefix}.experts",
        ckpt_names=("w1", "w2", "w3"),
        swiglu_limit=config.swiglu_limit,
    )
    return block


class AFDDeepseekV41RoutedExperts(AFDFFNExpertsModel):
    """FFN-only DeepSeek-V4.1 model for the DeepEP M2N connector."""

    experts_spec = FFNExpertsSpec[DeepseekV41Config](
        ffn_submodule=FFN_STAGE,
        is_moe_layer=_is_moe_layer,
        build_sparse_block=_build_experts,
        is_routed_expert_weight=_is_expert_weight,
        hf_to_vllm_mapper=native.DeepseekV41LLMForCausalLM.hf_to_vllm_mapper,
        validate=_validate_supported_config,
    )


class AFDDeepseekV41ForCausalLM(AFDCausalLMHooks, native_vl.DeepseekV41ForCausalLM):
    """vLLM's DeepSeek-V4.1 causal LM whose routed experts run on the FFN role."""

    # Patch reason: vLLM's V4.1 MoE block builds its routed experts locally,
    # through DeepSeek V4's FusedMoEFactory name.
    # Patch functionality: while vLLM's constructor runs, that name builds
    # remote experts with build_expert() for this thread only. vLLM's router
    # scales the top-k weights, so the runner does not scale the output.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.34.0, vllm/models/deepseek_v41/nvidia/vl_model.py
    # Commit: 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        afd_config = parse_afd_config(vllm_config, validate=False)
        _validate_supported_config(vllm_config, afd_config)

        def remote_experts(
            _vllm_factory: Callable[..., nn.Module],
        ) -> Callable[..., nn.Module]:
            def build(**kwargs: Any) -> nn.Module:
                for name in BUILD_EXPERT_FIXED_ARGS:
                    kwargs.pop(name, None)
                return build_expert(
                    vllm_config, apply_routed_scale_to_output=False, **kwargs
                )

            return build

        with _serve_v4_experts_factory(remote_experts):
            super().__init__(vllm_config=vllm_config, prefix=prefix)

    # The remote experts hold no parameters; the FFN role loads their tensors.
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(
            (name, tensor) for name, tensor in weights if not _is_expert_weight(name)
        )

    # The language model is vLLM's own, without AFD hooks; the Attention runner
    # reads only this layer list.
    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return tuple(
            layer_idx
            for layer_idx in range(self.config.num_hidden_layers)
            if _is_moe_layer(self.config, layer_idx)
        )


__all__ = [
    "AFDDeepseekV41ForCausalLM",
    "AFDDeepseekV41RoutedExperts",
    "use_local_drafter_experts",
]
