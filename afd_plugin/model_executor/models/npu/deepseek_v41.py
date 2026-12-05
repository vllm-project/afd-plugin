# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Role-local DeepSeek V4.1 Flash models for A5 async Mega."""

from __future__ import annotations

from collections.abc import Iterable
from copy import copy
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers import fused_moe
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm_ascend.models.deepseek_v41 import model as native

from afd_plugin.compat.npu.runtime_config import v41_single_batch_config
from afd_plugin.config import MEGA_CONNECTOR, parse_afd_config
from afd_plugin.model_executor.ffn.remote import build_expert
from afd_plugin.model_executor.models.npu.deepseek_v41_weights import (
    AFDRole,
    iter_role_weights,
)

if TYPE_CHECKING:
    from afd_plugin.connectors.npu.async_mega.mega_layers import LayerWeights


class AFDDeepseekV41AttentionGateRemoteMoE(nn.Module):
    """Own the V4.1 gate and shared experts and send routed work through Mega."""

    def __init__(
        self, *, config, layer_idx: int, prefix: str, vllm_config: VllmConfig
    ) -> None:
        super().__init__()
        self.has_pcp_padding = (
            vllm_config.parallel_config.prefill_context_parallel_size > 1
        )
        self.shared_experts = (
            native.DeepseekV41MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size
                * config.n_shared_experts,
                hidden_act=config.hidden_act,
                swiglu_limit=getattr(config, "swiglu_limit", None),
                quant_config=vllm_config.quant_config,
                reduce_results=False,
                is_sequence_parallel=False,
                prefix=f"{prefix}.shared_experts",
            )
            if config.n_shared_experts
            else None
        )
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.n_routed_experts,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        self.gate.precast_fp32_weight = True
        self.gate.bias_vl = None
        # Keep the native checkpoint schema even for text-only requests.
        # Disabling image inputs does not remove this checkpoint parameter.
        if getattr(config, "vision_n_layers", 0) > 0:
            self.gate.bias_vl = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32),
                requires_grad=False,
            )
        if layer_idx < config.num_hash_layers:
            self.gate.tid2eid = nn.Parameter(
                torch.zeros(
                    config.vocab_size, config.num_experts_per_tok, dtype=torch.int32
                ),
                requires_grad=False,
            )
            self.gate.e_score_correction_bias = None
        else:
            self.gate.tid2eid = None
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.empty(config.n_routed_experts, dtype=torch.float32)
            )

        self.experts = build_expert(
            vllm_config,
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            routed_scaling_factor=config.routed_scaling_factor,
            scoring_func=getattr(config, "scoring_func", "softmax"),
            num_expert_group=getattr(config, "n_group", 1),
            topk_group=getattr(config, "topk_group", 1),
            prefix=f"{prefix}.experts",
        )
        self.experts.layer_idx = layer_idx

    # Native V4.1 adds already_sequence_parallel to the V4 MoE call contract.
    # TP1 is the first implementation slice, so native model sharding is off.
    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        hidden_states_fp32: torch.Tensor | None = None,
        already_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        physical = hidden_states.shape[0]
        valid = physical
        if self.has_pcp_padding:
            valid = min(
                physical,
                native.get_forward_context().additional_kwargs.get(
                    "afd_valid_rows", physical
                ),
            )
            hidden_states = hidden_states[:valid]
            if hidden_states_fp32 is not None:
                hidden_states_fp32 = hidden_states_fp32[:valid]
            if input_ids is not None:
                input_ids = input_ids[:valid]
        output = self.experts(
            hidden_states,
            router_logits=hidden_states
            if hidden_states_fp32 is None
            else hidden_states_fp32,
            input_ids=input_ids,
            attention_gate=self.gate,
            shared_experts=self.shared_experts,
        )
        if valid < physical:
            output = torch.nn.functional.pad(output, (0, 0, 0, physical - valid))
        return output


class AFDDeepseekV41DecoderLayer(native.DeepseekV41DecoderLayer):
    """Inherit native forward and its (hidden_states, pre_mix) contract."""

    # Upstream source: vllm-ascend 7dcdb690caf879a17ab07382880d5773f5202e20,
    # models/deepseek_v41/model.py::DeepseekV41DecoderLayer.__init__.
    # Patch reason: the native layer has no MoE factory hook and always allocates
    # Attention and routed experts. Construct only the selected AFD role.
    # Patch functionality: replace the Attention MoE with a CAM proxy; FFN builds
    # native routed MoE without Attention, Engram, shared experts or HC weights.
    # Signature: matches upstream; no added parameters.
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        config=None,
        topk_indices_buffer: torch.Tensor | None = None,
        is_draft_layer: bool = False,
    ) -> None:
        # ### PATCH START: role-local construction
        nn.Module.__init__(self)
        afd = parse_afd_config(vllm_config, validate=False)
        if config is None:
            config = native.normalize_deepseek_v41_config(
                vllm_config.model_config.hf_config
            )
        self.vllm_config = vllm_config
        self.config = config
        self.afd_role = afd.role
        self.layer_idx = int(prefix.split(".")[-1])
        self.prefill_context_parallel_size = (
            vllm_config.parallel_config.prefill_context_parallel_size
        )
        self.is_moe_layer = True
        self.engram = None
        if afd.role == "ffn":
            self.self_attn = native.PPMissingLayer()
            moe_config = copy(config)
            # The native constructor omits shared experts only for None.
            object.__setattr__(moe_config, "n_shared_experts", None)
            # Only the Attention router loads the optional vision bias.
            object.__setattr__(moe_config, "vision_n_layers", 0)
            # Match the V4 adapter: Ascend replaces the factory during platform
            # setup, after the native model imported its own factory binding.
            native.FusedMoEFactory = fused_moe.FusedMoEFactory
            self.mlp = native.DeepseekV41MoE(
                config=moe_config,
                parallel_config=vllm_config.parallel_config,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
                is_draft_layer=is_draft_layer,
            )
            return
        # ### PATCH END: role-local construction

        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config
        self.hidden_size = config.hidden_size
        max_position_embeddings = config.rope_parameters[
            "original_max_position_embeddings"
        ]
        self.norm_eps = config.rms_norm_eps
        self.use_sequence_parallel_moe = parallel_config.use_sequence_parallel_moe
        self.self_attn = self.attention_cls(
            vllm_config=vllm_config,
            config=config,
            max_position_embeddings=max_position_embeddings,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
            reduce_results=not self.use_sequence_parallel_moe,
        )
        # ### PATCH START: remote routed MoE
        self.mlp = AFDDeepseekV41AttentionGateRemoteMoE(
            config=config,
            layer_idx=self.layer_idx,
            prefix=f"{prefix}.mlp",
            vllm_config=vllm_config,
        )
        # ### PATCH END: remote routed MoE
        self.input_layernorm = native.RMSNorm(config.hidden_size, eps=self.norm_eps)
        self.post_attention_layernorm = native.RMSNorm(
            config.hidden_size, eps=self.norm_eps
        )
        self.routed_scaling_factor = config.routed_scaling_factor
        self.hc_mult = hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * config.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.use_sequence_parallel = parallel_config.use_sequence_parallel_moe
        if self.use_sequence_parallel:
            self.self_attn.wo_b.reduce_results = False
        if (
            native._engram_enabled_for_runtime(config, vllm_config)
            and not is_draft_layer
            and self.layer_idx in config.engram_layer_ids
        ):
            self.engram = native.AscendEngram(config, quant_config, f"{prefix}.engram")


class AFDDeepseekV41Model(native.DeepseekV41Model):
    """Use the native Attention backbone and a separate lightweight FFN shell."""

    decoder_layer_cls = AFDDeepseekV41DecoderLayer

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        afd = parse_afd_config(vllm_config, validate=False)
        self.afd_role = afd.role
        if afd.role == "attention":
            # Native construction binds shared KV/index state, Engram tables,
            # OProj pools and bounded replay to our injected decoder layers.
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            if (
                vllm_config.parallel_config.use_ubatching
                and vllm_config.cache_config.swa_bounded_replay
            ):
                self.decoder_replay_layers = native.make_decoder_replay(
                    self, v41_single_batch_config(vllm_config)
                )
                if self.decoder_replay_layers is not None:
                    self.decoder_replay_layer_name = (
                        f"{prefix}.decoder_replay" if prefix else "decoder_replay"
                    )
                    vllm_config.compilation_config.static_forward_context[
                        self.decoder_replay_layer_name
                    ] = self.decoder_replay_layers
            return
        # No native Attention constructor or temporary full-model allocation.
        nn.Module.__init__(self)
        config = native.normalize_deepseek_v41_config(
            vllm_config.model_config.hf_config
        )
        self.config = config
        self.device = native.current_platform.device_type
        self.vocab_size = config.vocab_size
        self.has_engram = False
        self.engram_hash = None
        self.use_sequence_parallel_moe = False
        self.use_sequence_parallel = False
        self.topk_indices_buffer = None
        self._mtp_hidden_buffer = None
        self.decoder_replay_layers = None
        self.decoder_replay_start = config.num_hidden_layers
        self.hc_mult = config.hc_mult
        self.embed_tokens = native.VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.embed_tokens",
        )
        self.start_layer, self.end_layer, self.layers = native.make_layers(
            config.num_hidden_layers,
            lambda prefix: self.decoder_layer_cls(vllm_config, prefix),
            prefix=f"{prefix}.layers",
        )
        self.norm = native.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.register_buffer("engram_rotation", torch.eye(32), persistent=False)
        self.make_empty_intermediate_tensors = self._make_empty_intermediate_tensors

    # Native ALLGATHER caches routing IDs on local expert routers. Mega routes
    # from the Attention batch's token IDs and owns no such local router.
    def _init_routing_input_ids_cache(self, vllm_config: VllmConfig) -> None:
        return


class AFDDeepseekV41ForCausalLM(native.AscendDeepseekV41LLMForCausalLM):
    """Keep native V4.1 loading, sampling and Attention-side model state."""

    model_cls = AFDDeepseekV41Model
    afd_requires_input_ids = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        afd = parse_afd_config(vllm_config, validate=False)
        parallel = vllm_config.parallel_config
        if afd.connector != MEGA_CONNECTOR or not afd.compute_gate_on_attention:
            raise ValueError(
                "DSV4.1 uses CAMAsyncMegaAFDConnector with Attention-side routing"
            )
        if (
            parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.use_sequence_parallel_moe
            or (
                afd.role == "ffn"
                and (
                    parallel.prefill_context_parallel_size != 1
                    or parallel.use_ubatching
                    or parallel.enable_dbo
                )
            )
        ):
            raise ValueError(
                "DSV4.1 Mega requires TP1, PP1 and DCP1; FFN requires PCP1 and no DBO"
            )
        if vllm_config.speculative_config is not None:
            raise ValueError(
                "DSV4.1 initial AFD path uses ordinary generation without a draft model"
            )
        if not vllm_config.model_config.enforce_eager:
            raise ValueError(
                "DSV4.1 initial AFD path uses eager execution on both roles"
            )
        config = native.normalize_deepseek_v41_config(
            vllm_config.model_config.hf_config
        )
        if (
            afd.role == "attention"
            and native._engram_enabled_for_runtime(config, vllm_config)
            and native.get_engram_dp_size() > 1
            and not vllm_config.engram_config.dp_shared_memory
        ):
            raise ValueError(
                "Async DSV4.1 Attention requires Engram dp_shared_memory or EDP1"
            )
        self.afd_config = afd
        self.afd_role = cast(AFDRole, afd.role)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # One-pass filtering keeps exact names/tensors and all native packed,
        # quantization, expert sharding and loaded-parameter bookkeeping.
        return super().load_weights(iter_role_weights(weights, role=self.afd_role))

    def get_model_state_cls(self):
        from afd_plugin.model_executor.models.npu.deepseek_v41_state import (
            AFDDeepseekV41ModelState,
        )

        return AFDDeepseekV41ModelState

    def get_mega_expert_weights(self, rank: int) -> dict[int, LayerWeights]:
        from afd_plugin.model_executor.models.npu.deepseek_v4_mega import (
            extract_mega_expert_weights,
        )

        return extract_mega_expert_weights(
            self.model.layers,
            rank,
            self.config.hidden_size,
            self.config.moe_intermediate_size,
        )


__all__ = ["AFDDeepseekV41ForCausalLM"]
