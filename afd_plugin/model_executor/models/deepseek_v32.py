# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CUDA AFD models for vLLM's NVIDIA DSA model (GLM-5.x).

vLLM v0.36.0 serves ``GlmMoeDsaForCausalLM`` on CUDA with
``vllm.models.deepseek_v32.nvidia.model.DeepseekV32ForCausalLM``: DeepSeek
V2/V3 orchestration with a DSA backbone (MLA + lightning indexer), fused
embedding/RMSNorm, and an MLP output that stays un-reduced until the next
layer's fused all-reduce + RMSNorm. Each AFD role gets its own model:

- Attention (``AFDGlmMoeDsaForCausalLM``) runs vLLM's DSA model unchanged
  except for the routed experts: each MoE layer's native ``DeepseekV2MoE``
  builds them through vLLM DeepSeek-V2's ``FusedMoEFactory`` name, which
  ``build_expert`` serves with remote experts while the model is constructed.
  The gate, the shared experts, attention, the indexer and the dense MLPs
  stay vLLM's own, where DeepEP M2N routes.
- FFN (``AFDGlmMoeDsaRoutedExperts``) is the experts-only shell
  (``AFDFFNExpertsModel``): per MoE layer, the native ``DeepseekV2MoE``
  without shared experts. It runs on the standalone FFN service only.

The models are limited to the DeepEP M2N connector with Attention TP = 1.
MTP runs natively on the Attention ranks (its draft is built after the swap,
so its experts are local there); DBO (eager or graph, decode steps only)
gives each micro-batch its own DSA top-k state (``gpu_deepseek_v32_dbo``)
and runs together with MTP through vLLM's native DBO with speculative
decoding (#61464, in vLLM 0.34). Other deployments fail at construction.
"""

import threading
from collections.abc import Iterable
from copy import copy
from functools import partial
from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers import fused_moe
from vllm.model_executor.models import deepseek_v2 as native_v2
from vllm.models.deepseek_v32.nvidia import model as native

from afd_plugin.compat.patches.gpu_deepseek_v32_dbo import (
    install_per_ubatch_topk_indices,
)
from afd_plugin.config import DEEPEP_M2N_CONNECTORS, AFDConfig, parse_afd_config
from afd_plugin.ffn_faas.platforms.launch import EXTERNAL_LAUNCHER
from afd_plugin.model_executor.ffn.experts_shell import (
    AFDFFNExpertsModel,
    FFNExpertsSpec,
    is_routed_block_weight,
)
from afd_plugin.model_executor.ffn.remote import BUILD_EXPERT_FIXED_ARGS, build_expert
from afd_plugin.model_executor.models._weight_utils import filter_role_weights
from afd_plugin.model_executor.models.deepseek_v2 import (
    _checkpoint_weight_roles,
    _is_moe_layer,
)

_ATTENTION_ROLE = "attention"
_FFN_ROLE = "ffn"
MTP_METHOD = "mtp"
# Serializes the FusedMoEFactory swap; reentrant, so a nested swap raises.
_FACTORY_SWAP_LOCK = threading.RLock()
# Native DeepseekV2MoE factory arguments that build_expert() reserves: it
# builds parameter-free remote experts and takes the shared experts unfused.
_RESERVED_FACTORY_ARGS = (
    *BUILD_EXPERT_FIXED_ARGS,
    "n_shared_experts",
    "fuse_shared_experts",
)


def _checkpoint_roles(config, name: str) -> frozenset[str]:
    """AFD owner of one checkpoint tensor on the Attention role.

    Attention routes and runs the shared experts, so the router is loaded on
    both roles and the routed experts on the FFN only.
    """
    return _checkpoint_weight_roles(
        name,
        config,
        compute_gate_on_attention=True,
        attention_shared_experts=True,
    )


def _moe_layer_indices(config) -> tuple[int, ...]:
    """Decoder MoE layers in order; both roles pair connector layers by it."""
    return tuple(
        layer_idx
        for layer_idx in range(config.num_hidden_layers)
        if _is_moe_layer(config, layer_idx)
    )


def _require_m2n_contract(vllm_config: VllmConfig, afd_config: AFDConfig) -> None:
    """Checks both roles share: DeepEP M2N, routing on Attention, TP 1."""
    if afd_config.connector not in DEEPEP_M2N_CONNECTORS:
        raise RuntimeError(
            f"AFD GLM-5.x on CUDA supports only {DEEPEP_M2N_CONNECTORS}, "
            f"got {afd_config.connector!r}"
        )
    if not afd_config.compute_gate_on_attention:
        raise RuntimeError("AFD GLM-5.x requires compute_gate_on_attention=true")
    parallel_config = vllm_config.parallel_config
    if parallel_config.tensor_parallel_size != 1:
        raise RuntimeError(
            "AFD GLM-5.x does not support tensor_parallel_size > 1: the native "
            "DSA layer all-reduces the MLP output in the next layer's RMSNorm"
        )
    if (
        parallel_config.pipeline_parallel_size != 1
        or parallel_config.use_sequence_parallel_moe
    ):
        raise RuntimeError("AFD GLM-5.x does not support PP or sequence-parallel MoE")


def require_supported_deployment(
    vllm_config: VllmConfig,
    afd_config: AFDConfig,
) -> None:
    """Fail closed outside the GLM-5.x CUDA contract of the Attention model.

    The FFN role loads ``AFDGlmMoeDsaRoutedExperts`` instead. MTP is accepted
    with the ``mtp`` method. DBO is accepted with decode-only micro-batching,
    eager or with CUDA graphs, with or without MTP. Attention TP > 1 is
    rejected because the native decoder layer leaves the MLP output un-reduced
    and all-reduces it in the next layer's RMSNorm, while the connector
    returns complete rows on every TP rank; the sum would count the FFN
    output TP times.
    """
    if afd_config.role != _ATTENTION_ROLE:
        raise RuntimeError(
            "AFD GLM-5.x builds AFDGlmMoeDsaForCausalLM on the Attention role "
            "only; the FFN role loads AFDGlmMoeDsaRoutedExperts"
        )
    _require_m2n_contract(vllm_config, afd_config)
    parallel_config = vllm_config.parallel_config
    if (
        parallel_config.use_ubatching
        and parallel_config.dbo_prefill_token_threshold
        <= vllm_config.scheduler_config.max_num_batched_tokens
    ):
        # Micro-batched prefill still corrupts a fraction of requests on
        # GLM-5.3 (GSM8K-200 0.90 vs 0.93) after the per-micro-batch top-k fix;
        # micro-batched decode matches the non-DBO result.
        raise RuntimeError(
            "AFD GLM-5.x DBO micro-batches decode steps only: set "
            "--dbo-prefill-token-threshold above --max-num-batched-tokens"
        )
    speculative_config = vllm_config.speculative_config
    if speculative_config is not None and speculative_config.method != MTP_METHOD:
        raise RuntimeError(
            f"AFD GLM-5.x supports only {MTP_METHOD!r} speculative decoding, "
            f"got {speculative_config.method!r}"
        )


def require_supported_ffn_deployment(
    vllm_config: VllmConfig,
    afd_config: AFDConfig,
) -> None:
    """Fail closed outside the GLM-5.x CUDA contract of the FFN-only model.

    The FFN runs on the standalone FFN service; the ``vllm serve`` FFN Worker
    is not supported. GPU preflight rejects the Worker before this model is
    built (only the service passes ``ffn_service=True``): a torchrun Worker
    also runs under ``external_launcher``, so the executor check below only
    rejects the other FFN executors. The MTP draft runs natively on the
    Attention ranks with its own experts, so the FFN serves the target model's
    routed experts only and takes no speculative config.
    """
    if afd_config.role != _FFN_ROLE:
        raise RuntimeError(
            "AFDGlmMoeDsaRoutedExperts is the FFN-only GLM-5.x model; the "
            "Attention role loads AFDGlmMoeDsaForCausalLM"
        )
    _require_m2n_contract(vllm_config, afd_config)
    if vllm_config.parallel_config.distributed_executor_backend != EXTERNAL_LAUNCHER:
        raise RuntimeError(
            "AFD GLM-5.x runs the FFN on the standalone FFN service "
            "(python -m afd_plugin.ffn_faas serve, FFN_LAUNCH=faas); the "
            "vllm serve FFN Worker is not supported"
        )
    if vllm_config.speculative_config is not None:
        raise RuntimeError(
            "AFD GLM-5.x takes the MTP speculative config on the Attention role "
            "only; the FFN role serves no draft model"
        )


class AFDGlmMoeDsaForCausalLM(native.DeepseekV32ForCausalLM):
    """GLM-5.x (``glm_moe_dsa``) causal LM on the AFD Attention role on CUDA."""

    # Patch reason: vLLM's DeepseekV2MoE builds its routed experts locally,
    # through DeepSeek-V2's FusedMoEFactory name.
    # Patch functionality: while vLLM's constructor runs, that name builds
    # remote experts with build_expert() for this thread only, with the
    # block's gate and shared experts. The DSA layer passes
    # RoutedScaleMode.ROUTER, as natively: its router scales the
    # top-k weights.
    # Signature: matches upstream; no added parameters.
    # Upstream: vLLM v0.36.0, vllm/models/deepseek_v32/nvidia/model.py
    # Commit: 770a0d5eab903ce8c34f7fd24334cb190dabae94
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        afd_config = parse_afd_config(vllm_config, validate=False)
        require_supported_deployment(vllm_config, afd_config)
        # This constructor owns the swap from reading vLLM's factory until
        # restoring it; other constructors wait.
        with _FACTORY_SWAP_LOCK:
            native_factory = native_v2.FusedMoEFactory
            if native_factory is not fused_moe.FusedMoEFactory:
                raise RuntimeError("deepseek_v2.FusedMoEFactory is already replaced")
            owner = threading.get_ident()

            def remote_experts(**kwargs: Any) -> nn.Module:
                # Models built on other threads keep vLLM's experts.
                if threading.get_ident() != owner:
                    return native_factory(**kwargs)
                # Fused shared experts would live in the routed experts, which
                # run on the FFN; the remote runner needs them as a module.
                if kwargs.get("fuse_shared_experts"):
                    raise RuntimeError(
                        "AFD GLM-5.x does not support fused shared experts"
                    )
                for name in _RESERVED_FACTORY_ARGS:
                    kwargs.pop(name, None)
                return build_expert(vllm_config, **kwargs)

            native_v2.FusedMoEFactory = remote_experts
            try:
                super().__init__(vllm_config=vllm_config, prefix=prefix)
            finally:
                native_v2.FusedMoEFactory = native_factory
        self.afd_config = afd_config
        # The native model shares one indexer top-k buffer across DBO
        # micro-batches; give each micro-batch its own DSA top-k state.
        parallel_config = vllm_config.parallel_config
        if parallel_config.use_ubatching:
            install_per_ubatch_topk_indices(self.model, parallel_config.num_ubatches)

    # The language model is vLLM's own, without AFD hooks; the Attention runner
    # reads only this layer list.
    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return _moe_layer_indices(self.config)

    # The remote experts hold no parameters; the FFN role loads their tensors.
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(
            filter_role_weights(
                weights,
                role=self.afd_config.role,
                classify=partial(_checkpoint_roles, self.config),
            )
        )


def _build_routed_experts(
    vllm_config: VllmConfig, _layer_idx: int, prefix: str
) -> nn.Module:
    """vLLM's ``DeepseekV2MoE`` without the shared experts, which Attention
    runs. The FFN runs the routes Attention sends; its runner binds the
    block's modular experts kernel and never runs the block's forward."""
    moe_config = copy(vllm_config.model_config.hf_text_config)
    # HF validates this public field as int, but native MoE omits shared
    # construction only for None; apply it to a private copy of the config.
    object.__setattr__(moe_config, "n_shared_experts", None)
    return native_v2.DeepseekV2MoE(
        config=moe_config,
        parallel_config=vllm_config.parallel_config,
        quant_config=vllm_config.quant_config,
        reduce_results=False,
        prefix=prefix,
        # As the native DSA layer: Attention's router scales the top-k weights.
        routed_scale_mode=native_v2.RoutedScaleMode.ROUTER,
    )


class AFDGlmMoeDsaRoutedExperts(AFDFFNExpertsModel):
    """FFN-only GLM-5.x model for the DeepEP M2N connector on CUDA.

    Builds each MoE layer's routed experts and router at
    ``model.layers.<i>.mlp``; no attention, indexer, dense MLP, shared
    experts, norm, embedding or LM head. The MTP layer (index
    ``num_hidden_layers``) is not a decoder layer, so its tensors are skipped.
    """

    experts_spec = FFNExpertsSpec[Any](
        ffn_submodule="mlp",
        is_moe_layer=_is_moe_layer,
        build_sparse_block=_build_routed_experts,
        is_routed_expert_weight=is_routed_block_weight,
        validate=require_supported_ffn_deployment,
    )


__all__ = [
    "AFDGlmMoeDsaForCausalLM",
    "AFDGlmMoeDsaRoutedExperts",
    "require_supported_deployment",
    "require_supported_ffn_deployment",
]
