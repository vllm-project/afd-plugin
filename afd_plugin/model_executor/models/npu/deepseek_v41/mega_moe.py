# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek V4.1 router and shared experts for Async Mega Attention."""

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm_ascend.models.deepseek_v41 import model as native

from afd_plugin.model_executor.ffn.remote import build_expert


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
        # The remote runner projects the gate in FP32 itself. Ascend
        # publishes weight_fp32 on ReplicatedLinear during quant finalize.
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
            # Match the native dummy checkpoint layout: distinct experts
            # per token are required even before a real table is loaded.
            token_ids = torch.arange(config.vocab_size, dtype=torch.int32).unsqueeze(1)
            expert_offsets = torch.arange(
                config.num_experts_per_tok, dtype=torch.int32
            ).unsqueeze(0)
            self.gate.tid2eid = nn.Parameter(
                (token_ids + expert_offsets) % config.n_routed_experts,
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
