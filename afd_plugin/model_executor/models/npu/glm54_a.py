# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GLM-5.4 Attention-role AFD adapter for the 0.36 stack.

This module targets vLLM 0.36 plus the Ascend GLM-5.4 support.  It keeps the
native loop, attention, KV and SFA implementation.  Synchronous CAMP2P uses
one parameter-free remote proxy per logical slot; async Mega keeps the gate
and shared experts locally, shares them across a physical bank, and sends only
routed experts to the FFN role.
"""

from __future__ import annotations

from collections.abc import Iterable
from copy import copy
from dataclasses import dataclass, field

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models import deepseek_v2 as native_v2
from vllm_ascend.models.glm54 import model as native_glm

from afd_plugin.compat.patches.npu.glm54_config import (
    validate_glm54_afd_common_config,
)
from afd_plugin.config import CAMP2P_CONNECTOR, MEGA_CONNECTOR, parse_afd_config
from afd_plugin.model_executor.ffn.remote import RemoteFFNProxy, build_expert
from afd_plugin.model_executor.models.model_utils import (
    AFDCausalLMHooks,
    AFDModelHooks,
)
from afd_plugin.model_executor.models.npu.glm54_weights import (
    build_glm54_execution_plan,
    filter_glm54_role_weights,
    flatten_glm54_runtime_quant_config,
    glm54_kv_b_proj_weight_name,
    map_glm54_checkpoint_weight,
)


@dataclass
class _PendingKv:
    weight: torch.Tensor | None = None
    scales: set[str] = field(default_factory=set)


class AFDGlm54MegaMoE(nn.Module):
    """GLM-5.4 gate and shared experts local to Attention for Async Mega.

    Routed experts are remote and parameter-free.  The gate routes once on
    Attention; the Async Mega runner sends already-scaled top-k weights to the
    FFN role, which must not apply the routed scale again.
    """

    def __init__(
        self,
        *,
        config,
        layer_idx: int,
        prefix: str,
        vllm_config: VllmConfig,
    ) -> None:
        super().__init__()
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.shared_experts = (
            native_v2.DeepseekV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size
                * config.n_shared_experts,
                hidden_act=config.hidden_act,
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
        # Ascend's unquantized linear method materializes this FP32 view after
        # loading; the Mega attention-gate route consumes it directly.
        self.gate.precast_fp32_weight = True
        self.gate.tid2eid = None
        self.gate.e_score_correction_bias = (
            nn.Parameter(torch.empty(config.n_routed_experts, dtype=torch.float32))
            if getattr(config, "topk_method", None) == "noaux_tc"
            else None
        )
        self.experts = build_expert(
            vllm_config,
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_scale_mode=native_v2.RoutedScaleMode.ROUTER,
            scoring_func=getattr(config, "scoring_func", "softmax"),
            num_expert_group=getattr(config, "n_group", 1),
            topk_group=getattr(config, "topk_group", 1),
            prefix=f"{prefix}.experts",
        )
        # The F role keys Mega weights by physical bank, not logical loop slot.
        self.experts.layer_idx = layer_idx

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.experts(
            hidden_states,
            router_logits=hidden_states,
            attention_gate=self.gate,
            shared_experts=self.shared_experts,
        )


class AFDGlm54DecoderLayer(native_v2.DeepseekV2DecoderLayer):
    """Native GLM decoder layer with a remote MoE and local Attention path."""

    # Upstream: vLLM 0.36 DeepseekV2DecoderLayer.__init__.
    # Patch reason: the native constructor always creates a local MoE.
    # Patch functionality: allocate the native Attention/norm/dense path and a
    # parameter-free remote proxy for a MoE logical slot.
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        config=None,
        topk_indices_buffer: torch.Tensor | None = None,
        index_group_builder=None,
    ) -> None:
        # ### PATCH START: role-local MoE allocation
        nn.Module.__init__(self)
        if config is None:
            config = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.hidden_size = config.hidden_size
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        moe_layer_freq = getattr(config, "moe_layer_freq", 1)
        layer_idx = native_v2.extract_layer_index(prefix)
        self.layer_idx = layer_idx

        qk_nope_head_dim = getattr(config, "qk_nope_head_dim", 0)
        qk_rope_head_dim = getattr(config, "qk_rope_head_dim", 0)
        v_head_dim = getattr(config, "v_head_dim", 0)
        kv_lora_rank = getattr(config, "kv_lora_rank", 0)
        use_mha = config.model_type == "deepseek" or all(
            (
                qk_nope_head_dim == 0,
                qk_rope_head_dim == 0,
            )
        )
        self.use_mha = use_mha

        attn_cls = (
            native_v2.DeepseekAttention
            if use_mha
            else (
                native_v2.DeepseekV2MLAAttention
                if model_config.use_mla
                else native_v2.DeepseekV2Attention
            )
        )
        is_moe_layer = (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % moe_layer_freq == 0
        )
        self.is_moe_layer = is_moe_layer
        afd_config = parse_afd_config(vllm_config, validate=False)
        self.use_sequence_parallel_moe = (
            parallel_config.use_sequence_parallel_moe and is_moe_layer
        )
        attn_kwargs = (
            {"index_group_builder": index_group_builder}
            if attn_cls is native_v2.DeepseekV2MLAAttention
            else {}
        )
        self.self_attn = attn_cls(
            vllm_config=vllm_config,
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=getattr(config, "q_lora_rank", None),
            kv_lora_rank=kv_lora_rank,
            max_position_embeddings=max_position_embeddings,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
            reduce_results=not self.use_sequence_parallel_moe,
            **attn_kwargs,
        )
        self.mlp: nn.Module
        if is_moe_layer:
            if afd_config.connector == MEGA_CONNECTOR:
                layout = native_glm.expand_glm54_config(config)
                self.mlp = AFDGlm54MegaMoE(
                    config=config,
                    layer_idx=int(layout.physical_layer(layer_idx)),
                    prefix=f"{prefix}.mlp",
                    vllm_config=vllm_config,
                )
            else:
                self.mlp = RemoteFFNProxy(layer_idx=layer_idx)
        else:
            self.mlp = native_v2.DeepseekV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        self.input_layernorm = native_v2.RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = native_v2.RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        # ### PATCH END: role-local MoE allocation


class AFDGlm54LaterCycleLayer(native_glm.Glm54LaterCycleLayer):
    """Later loop pass with its own parameter-free remote call object."""

    # Upstream: vllm_ascend.models.glm54.model.Glm54LaterCycleLayer.
    # Patch reason: native later cycles share source.mlp, fixing the call site
    # to the source layer index.
    # Patch functionality: retain LoopAttention/norm sharing; synchronous
    # CAMP2P allocates a fresh proxy for this logical slot, while Async Mega
    # shares the source physical-bank MoE with its local gate and shared
    # experts.
    def __init__(self, source, prefix, window, vllm_config) -> None:
        nn.Module.__init__(self)
        self.hidden_size = source.hidden_size
        self.layer_idx = native_v2.extract_layer_index(prefix)
        self.use_mha = source.use_mha
        self.use_sequence_parallel_moe = source.use_sequence_parallel_moe
        self.routed_scaling_factor = source.routed_scaling_factor
        self.self_attn = native_glm.LoopAttention(
            source.self_attn.mla_attn,
            f"{prefix}.self_attn",
            window,
            vllm_config,
        )
        afd_config = parse_afd_config(vllm_config, validate=False)
        if afd_config.connector == MEGA_CONNECTOR:
            self.mlp = source.mlp
        else:
            self.mlp = RemoteFFNProxy(layer_idx=self.layer_idx)
        self.input_layernorm = source.input_layernorm
        self.post_attention_layernorm = source.post_attention_layernorm


class AFDGlm54Model(AFDModelHooks, native_glm.Glm54Model):
    """GLM-5.4 Attention model preserving native loop/KV/indexer/SFA paths."""

    # Upstream: vllm_ascend.models.glm54.model.Glm54Model.__init__.
    # Patch reason: the native build_slot constructs full decoder layers.
    # Patch functionality: use role-local decoders and keep the shared loop
    # buffer/indexer and SFA checks unchanged.
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # ### PATCH START: role-local GLM construction
        nn.Module.__init__(self)
        self.vllm_config = vllm_config
        self.afd_config = parse_afd_config(vllm_config, validate=False)
        self.compilation_config = vllm_config.compilation_config
        self._allow_aot_compile = False
        self.do_not_compile = True
        self.loop_layout = layout = native_glm.validate_glm54_config(vllm_config)
        self.config = vllm_config.model_config.hf_config
        native_glm.expand_glm54_config(self.config, layout)
        self.hidden_size = self.config.hidden_size
        self.vocab_size = self.config.vocab_size
        self.device = native_v2.current_platform.device_type
        self.is_v32 = True
        self.use_mha = False
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        self.embed_tokens = native_v2.VocabParallelEmbedding(
            self.vocab_size,
            self.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )
        buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            self.config.index_topk,
            dtype=torch.int32,
            device=self.device,
        )
        pattern = self.config.index_topk_pattern
        # Match the 0.36 native decoder's logical-slot indexer selection.
        decoder_config = copy(self.config)
        decoder_config.indexer_types = [
            "full" if kind == "F" else "shared" for kind in pattern
        ]
        first_anchor = pattern.rfind("F", 0, layout.start + 1)
        if first_anchor < 0:
            raise ValueError("GLM-5.4 loop layers require a preceding full indexer")
        sources: dict[int, AFDGlm54DecoderLayer] = {}
        current_buffer = buffer

        def build_slot(prefix):
            nonlocal current_buffer
            slot = native_v2.extract_layer_index(prefix)
            physical = layout.physical_layer(slot)
            if layout.first_loop_end <= slot < layout.coda_start:
                return AFDGlm54LaterCycleLayer(
                    sources[physical],
                    prefix,
                    self.config.loop_swa_window,
                    vllm_config,
                )
            is_anchor = pattern[slot] == "F"
            retained = is_anchor and first_anchor <= slot < layout.first_loop_end
            if is_anchor:
                current_buffer = torch.empty_like(buffer) if retained else buffer
            layer = AFDGlm54DecoderLayer(
                vllm_config=vllm_config,
                prefix=prefix,
                config=decoder_config,
                topk_indices_buffer=current_buffer,
                index_group_builder=None,
            )
            if retained:
                layer.self_attn.mla_attn.impl.retain_loop_topk()
            sources[physical] = layer
            return layer

        context = self.compilation_config.static_forward_context
        previous_layers = set(context)
        self.start_layer, self.end_layer, self.layers = native_v2.make_layers(
            layout.effective_layers,
            build_slot,
            prefix=f"{prefix}.layers",
        )
        self.rope_layer_names = tuple(
            name for name in context if name not in previous_layers
        )
        # A owns no local MoE/experts; the FFN role owns their parameters.
        self.fused_shared_expert_layers: frozenset[int] = frozenset()
        self.norm = native_v2.RMSNorm(
            self.hidden_size,
            eps=self.config.rms_norm_eps,
        )
        self.make_empty_intermediate_tensors = (
            native_v2.make_empty_intermediate_tensors_factory(
                ["hidden_states", "residual"],
                self.hidden_size,
            )
        )
        self.aux_hidden_state_layers = ()
        self._afd_plan = build_glm54_execution_plan(
            layout,
            first_k_dense_replace=int(self.config.first_k_dense_replace),
        )
        self.damp_gates = nn.ModuleList(
            native_glm.DampGate(self.hidden_size) for _ in range(layout.cycles)
        )
        native_glm.register_mrope(self, self.config, self.device)
        # ### PATCH END: role-local GLM construction

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        """Return the logical slots for CAMP2P or physical banks for Mega."""
        if self.afd_config.connector == MEGA_CONNECTOR:
            return self._afd_plan.physical_banks
        return tuple(call.logical_slot for call in self._afd_plan.calls)


class AFDGlm54ForCausalLM(AFDCausalLMHooks, native_glm.Glm54ForCausalLM):
    """Attention-role GLM-5.4 causal LM for CAMP2P and Async Mega."""

    model_cls = AFDGlm54Model
    model: AFDGlm54Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        afd_config = parse_afd_config(vllm_config, validate=False)
        if afd_config.role != "attention":
            raise ValueError("AFDGlm54ForCausalLM requires the Attention role")
        if afd_config.connector not in (CAMP2P_CONNECTOR, MEGA_CONNECTOR):
            raise ValueError(
                "AFDGlm54ForCausalLM requires CAMP2pAFDConnector or "
                "CAMAsyncMegaAFDConnector"
            )
        if (
            afd_config.connector == MEGA_CONNECTOR
            and not afd_config.compute_gate_on_attention
        ):
            raise ValueError(
                "AFDGlm54ForCausalLM Mega requires compute_gate_on_attention; "
                "the router and shared experts must stay on Attention"
            )
        if (
            afd_config.connector == MEGA_CONNECTOR
            and vllm_config.parallel_config.tensor_parallel_size != 1
        ):
            raise ValueError(
                "AFDGlm54ForCausalLM Mega currently requires "
                "tensor_parallel_size=1; shared-expert TP reduction is not implemented"
            )
        validate_glm54_afd_common_config(vllm_config)
        self.afd_config = afd_config
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._loaded_cycle_gates: set[str] | None = None

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        layout = self.model.loop_layout
        quant_config = getattr(self, "quant_config", None)
        pending_kv: dict[str, _PendingKv] = {}

        def canonical_name(raw_name: str, tensor: torch.Tensor) -> str | None:
            mapped, _ = map_glm54_checkpoint_weight(
                raw_name,
                tensor,
                quant_config,
            )
            return native_glm.remap_glm54_weight_name(mapped, layout)

        def kv_scale_suffix(name: str) -> str | None:
            for suffix in (
                ".self_attn.kv_b_proj.weight_scale_inv",
                ".self_attn.kv_b_proj.weight_scale",
            ):
                if name.endswith(suffix):
                    return suffix
            return None

        def record_kv_tensor(
            name: str, tensor: torch.Tensor, scale_suffix: str | None
        ) -> None:
            raw_weight = glm54_kv_b_proj_weight_name(name)
            if raw_weight is None:
                return
            canonical = canonical_name(raw_weight, tensor)
            if canonical is None:
                return
            entry = pending_kv.setdefault(canonical, _PendingKv())
            if scale_suffix is None:
                entry.weight = tensor
                return
            entry.scales.add(scale_suffix)

        def physical_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                scale_suffix = kv_scale_suffix(name)
                record_kv_tensor(name, tensor, scale_suffix)
                name, tensor = map_glm54_checkpoint_weight(
                    name,
                    tensor,
                    quant_config,
                )
                name = native_glm.remap_glm54_weight_name(name, layout)
                if name is None:
                    continue
                if name.startswith("loop_region_gate_1_"):
                    gate, parameter = name.split(".", 1)
                    cycle = int(gate.rsplit("_", 1)[1])
                    name = f"model.damp_gates.{cycle}.proj.{parameter}"
                yield name, tensor

            for canonical, entry in pending_kv.items():
                weight = entry.weight
                scales = entry.scales
                if weight is None:
                    if scales:
                        raise ValueError(
                            "Unpaired GLM-5.4 kv_b_proj scale tensors for "
                            f"{canonical}: {sorted(scales)}"
                        )
                    continue
                if weight.dtype == torch.bfloat16:
                    if scales:
                        raise ValueError(
                            "Dense GLM-5.4 kv_b_proj weight "
                            f"{canonical} must not carry a scale"
                        )
                    continue
                if not scales:
                    raise ValueError(
                        "GLM-5.4 kv_b_proj weight "
                        f"{canonical} is {weight.dtype} but its weight_scale is missing"
                    )
                if len(scales) > 1:
                    raise ValueError(
                        "GLM-5.4 kv_b_proj weight "
                        f"{canonical} has multiple scale layouts: {sorted(scales)}"
                    )

        filtered = filter_glm54_role_weights(
            physical_weights(),
            role="attention",
            routes_on_attention=self.afd_config.connector == MEGA_CONNECTOR,
        )
        loaded = native_glm.AscendGlmMoeDsaForCausalLM.load_weights(
            self,
            filtered,
        )
        if self._loaded_cycle_gates is None:
            self._loaded_cycle_gates = set()
        self._loaded_cycle_gates.update(
            name for name in loaded if name.startswith("model.damp_gates.")
        )
        return loaded


class AFDGlm54TextOnlyConditionalGeneration(AFDGlm54ForCausalLM):
    """Attention-role text-only wrapper for ConditionalGeneration checkpoints.

    The multimodal checkpoint has a separate text config.  Build the native
    GLM CausalLM view from that config and skip the vision tower; checkpoint
    weights keep their outer names and are mapped/filtered by the inherited
    A-role loader.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        text_config = vllm_config.model_config.hf_text_config
        text_vllm_config = copy(vllm_config.with_hf_config(text_config))
        text_vllm_config.quant_config = flatten_glm54_runtime_quant_config(
            text_vllm_config.quant_config
        )
        super().__init__(
            vllm_config=text_vllm_config,
            prefix=prefix,
        )


__all__ = [
    "AFDGlm54DecoderLayer",
    "AFDGlm54ForCausalLM",
    "AFDGlm54LaterCycleLayer",
    "AFDGlm54MegaMoE",
    "AFDGlm54Model",
    "AFDGlm54TextOnlyConditionalGeneration",
]
