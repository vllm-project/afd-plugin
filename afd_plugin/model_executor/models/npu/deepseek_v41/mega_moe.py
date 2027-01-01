# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek V4.1 router and shared experts for Async Mega Attention."""

from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm_ascend.models.deepseek_v41 import model as native
from vllm_ascend.models.deepseek_v41.mega_mhc import mega_mhc_into
from vllm_ascend.third_party.deepgemm import load_deepgemm

from afd_plugin.model_executor.ffn.remote import _current_afd_metadata, build_expert
from afd_plugin.v1.worker.dbo import maybe_apply_dbo_yield

if TYPE_CHECKING:
    from afd_plugin.connectors.npu.async_mega.connector import CAMAsyncMegaAFDConnector


class AFDDeepseekV41AttentionGateRemoteMoE(nn.Module):
    """Own the V4.1 gate and shared experts and send routed work through Mega."""

    def __init__(
        self, *, config, layer_idx: int, prefix: str, vllm_config: VllmConfig
    ) -> None:
        super().__init__()
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scale = float(config.routed_scaling_factor)
        self.use_mega_gate = (
            config.scoring_func == "sqrtsoftplus" and config.norm_topk_prob
        )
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
        # Retain the FP32 gate for the unfused and hash-routing paths.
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

    def forward_after_mega_mhc(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        pre: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        projection: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        gamma: torch.Tensor,
        norm_eps: float,
        hc_eps: float,
        iterations: int,
        *,
        input_ids: torch.Tensor | None,
        image_token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...] | None:
        """Use VA's fused mHC producer for the unchanged, local Flash rows."""
        if (
            self.tp_size != 1
            or self.has_pcp_padding
            or not self.use_mega_gate
            or self.gate.tid2eid is not None
            or self.shared_experts is not None
            or not x.shape[0]
        ):
            return None
        metadata = _current_afd_metadata()
        connector = cast("CAMAsyncMegaAFDConnector", metadata.connector)
        stage = metadata.stage_idx
        with connector.direct_send(stage, self.experts.layer_idx, x.shape[0]) as slot:
            residual, hidden, post, comb, pre = mega_mhc_into(
                x,
                residual,
                pre,
                post,
                comb,
                projection,
                scale,
                base,
                gamma,
                norm_eps,
                hc_eps,
                iterations,
                out_fp8=slot.x,
                out_scale=slot.x_sf,
            )
            # VA may omit the mask for a language-only remote MoE.
            image_bias = self.gate.bias_vl if image_token_mask is not None else None
            load_deepgemm().bf16_mega_gate(
                hidden,
                self.gate.weight,
                self.top_k,
                False,
                0,
                self.routed_scale,
                0,
                bias=self.gate.e_score_correction_bias,
                image_bias=image_bias,
                image_token_mask=image_token_mask if image_bias is not None else None,
                out=(slot.topk_idx, slot.topk_weights),
            )
            torch.ops.vllm.afd_balance_routing_ids_(
                slot.topk_idx, self.num_experts, False
            )
        # The fused Recv also executes this layer's shared expert.
        maybe_apply_dbo_yield(hidden, role="attention")
        output = connector.recv_ffn_output(ref_tensor=hidden, ubatch_idx=stage)
        return residual, output, post, comb, pre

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
