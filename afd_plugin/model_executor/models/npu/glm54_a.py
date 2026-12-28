# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GLM-5.4 Attention-role AFD adapter for the community 0.34 stack.

This module targets vLLM 0.34 plus the backported Ascend GLM-5.4 support.  It
keeps the native loop, attention, KV and SFA implementation and replaces only
the MoE allocation with one parameter-free remote proxy per logical slot.
"""

from __future__ import annotations

from collections.abc import Iterable
from copy import copy

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.models import deepseek_v2 as native_v2
from vllm_ascend.models.glm54 import model as native_glm

from afd_plugin.compat.patches.npu.glm54_config import (
    validate_glm54_afd_common_config,
)
from afd_plugin.config import CAMP2P_CONNECTOR, parse_afd_config
from afd_plugin.model_executor.ffn.remote import RemoteFFNProxy
from afd_plugin.model_executor.models.model_utils import (
    AFDCausalLMHooks,
    AFDModelHooks,
)
from afd_plugin.model_executor.models.npu.glm54_weights import (
    build_glm54_execution_plan,
    dequantize_glm54_mxfp8_kv_b_proj,
    filter_glm54_role_weights,
    flatten_glm54_runtime_quant_config,
    map_glm54_checkpoint_weight,
)


def _kv_b_proj_bf16_quant_config(quant_config):
    """Keep the SFA-absorbed kv_b_proj unquantized for the A role.

    GLM-5.4's SFA absorbs ``kv_b_proj`` into W_UK/W_UV and requires its
    checkpoint weight to remain dense BF16.  The vLLM 0.34 MLA attention
    forwards the parent quant config to that projection, unlike the native
    GLM5Next attention.  Use a role-private config view so only ``kv_b_proj``
    takes the unquantized path; every other linear keeps its checkpoint
    quant method and the shared quant config is not mutated.
    """
    if quant_config is None:
        return None
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    attention_quant_config = copy(quant_config)
    get_quant_method = quant_config.get_quant_method

    def get_attention_quant_method(layer, prefix):
        if prefix.rsplit(".", 1)[-1] == "kv_b_proj":
            return UnquantizedLinearMethod()
        return get_quant_method(layer, prefix)

    attention_quant_config.get_quant_method = get_attention_quant_method
    return attention_quant_config


class AFDGlm54DecoderLayer(native_v2.DeepseekV2DecoderLayer):
    """Native GLM decoder layer with a remote MoE and local Attention path."""

    # Upstream: vLLM 0.34 DeepseekV2DecoderLayer.__init__.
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
        self.use_sequence_parallel_moe = (
            parallel_config.use_sequence_parallel_moe and is_moe_layer
        )
        attn_kwargs = (
            {"index_group_builder": index_group_builder}
            if attn_cls is native_v2.DeepseekV2MLAAttention
            else {}
        )
        attention_quant_config = (
            _kv_b_proj_bf16_quant_config(quant_config)
            if attn_cls is native_v2.DeepseekV2MLAAttention
            else quant_config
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
            quant_config=attention_quant_config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
            reduce_results=not self.use_sequence_parallel_moe,
            **attn_kwargs,
        )
        if is_moe_layer:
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
    # Patch functionality: retain LoopAttention/norm sharing but allocate a
    # fresh parameter-free proxy for this logical slot.
    def __init__(self, source, prefix, window, vllm_config) -> None:
        nn.Module.__init__(self)
        self.hidden_size = source.hidden_size
        self.layer_idx = native_v2.extract_layer_index(prefix)
        self.use_mha = source.use_mha
        self.use_sequence_parallel_moe = source.use_sequence_parallel_moe
        self.routed_scaling_factor = source.routed_scaling_factor
        self.self_attn = native_glm.LoopAttention(
            source.self_attn,
            f"{prefix}.self_attn",
            window,
            vllm_config,
        )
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
        self.compilation_config = vllm_config.compilation_config
        self._allow_aot_compile = False
        self.do_not_compile = True
        self.loop_config = native_glm.validate_glm54_config(vllm_config)
        self.config = vllm_config.model_config.hf_config
        self.loop_layout = layout = native_glm.expand_glm54_config(self.config)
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
        anchors = {
            slot: pattern.rfind("F", 0, slot + 1)
            for slot in range(layout.first_loop_end)
        }
        retained = {
            anchors[slot] for slot in range(layout.start, layout.first_loop_end)
        }
        if -1 in retained:
            raise ValueError("GLM-5.4 loop layers require a preceding full indexer")
        sources: dict[int, AFDGlm54DecoderLayer] = {}
        buffers: dict[int, torch.Tensor] = {}
        current_buffer = buffer
        attention_config = getattr(vllm_config, "attention_config", None)
        hisparse = getattr(attention_config, "hisparse_config", None) is not None
        index_group_builder = None

        def build_slot(prefix):
            nonlocal current_buffer, index_group_builder
            slot = native_v2.extract_layer_index(prefix)
            physical = layout.physical_layer(slot)
            if layout.first_loop_end <= slot < layout.coda_start:
                return AFDGlm54LaterCycleLayer(
                    sources[physical],
                    prefix,
                    self.loop_config.window,
                    vllm_config,
                )
            if slot == layout.coda_start:
                current_buffer = buffers[layout.first_loop_end - 1]
            if pattern[slot] == "F":
                current_buffer = (
                    torch.empty_like(buffer) if slot in retained else buffer
                )
                if hisparse:
                    index_group_builder = native_glm.SparseMLAIndexGroupBuilder(
                        current_buffer,
                        native_glm.get_sparse_mla_index_group_max_rows(vllm_config),
                    )
            layer = AFDGlm54DecoderLayer(
                vllm_config=vllm_config,
                prefix=prefix,
                topk_indices_buffer=current_buffer,
                index_group_builder=index_group_builder,
            )
            buffers[slot] = current_buffer
            sources[physical] = layer
            return layer

        self.start_layer, self.end_layer, self.layers = native_v2.make_layers(
            layout.effective_layers,
            build_slot,
            prefix=f"{prefix}.layers",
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
        self.attention_impls = [
            layer.self_attn.mla_attn.mla_attn.impl for layer in self.layers
        ]
        native_glm.register_mrope(self, self.config, self.device)
        if any(
            not isinstance(
                layer.self_attn.mla_attn.mla_attn.impl,
                native_glm.AscendSFAImpl,
            )
            for layer in sources.values()
        ):
            raise ValueError("GLM-5.4 requires the Ascend SFA backend")
        # ### PATCH END: role-local GLM construction

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        """Return the logical MoE call slots for this A-role manifest."""
        return tuple(call.logical_slot for call in self._afd_plan.calls)


class AFDGlm54ForCausalLM(AFDCausalLMHooks, native_glm.Glm54ForCausalLM):
    """Attention-role GLM-5.4 causal LM for synchronous CAMP2P."""

    model_cls = AFDGlm54Model
    model: AFDGlm54Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        afd_config = parse_afd_config(vllm_config, validate=False)
        if afd_config.role != "attention":
            raise ValueError("AFDGlm54ForCausalLM requires the Attention role")
        if afd_config.connector != CAMP2P_CONNECTOR:
            raise ValueError(
                "AFDGlm54ForCausalLM requires CAMP2pAFDConnector; "
                "the Mega A runner is a separate adapter"
            )
        validate_glm54_afd_common_config(vllm_config)
        self.afd_config = afd_config
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        layout = self.model.loop_layout
        quant_config = getattr(self, "quant_config", None)
        pending_kv: dict[str, dict[str, torch.Tensor]] = {}

        def canonical_name(raw_name: str, tensor: torch.Tensor) -> str | None:
            mapped, _ = map_glm54_checkpoint_weight(
                raw_name,
                tensor,
                quant_config,
            )
            mapped = native_glm.remap_glm54_weight_name(mapped, layout)
            if mapped is None:
                return None
            if mapped.startswith("loop_region_gate_1_"):
                gate, parameter = mapped.split(".", 1)
                cycle = int(gate.rsplit("_", 1)[1])
                return f"model.damp_gates.{cycle}.proj.{parameter}"
            return mapped

        def physical_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                is_kv_weight = name.endswith(".self_attn.kv_b_proj.weight")
                is_kv_scale = name.endswith(".self_attn.kv_b_proj.weight_scale_inv")
                if is_kv_weight or is_kv_scale:
                    raw_weight_name = (
                        name.removesuffix("_scale_inv") if is_kv_scale else name
                    )
                    canonical = canonical_name(raw_weight_name, tensor)
                    if canonical is None:
                        continue
                    entry = pending_kv.setdefault(canonical, {})
                    entry["weight" if is_kv_weight else "scale"] = tensor
                    if "weight" in entry and "scale" in entry:
                        yield (
                            canonical,
                            dequantize_glm54_mxfp8_kv_b_proj(
                                entry["weight"],
                                entry["scale"],
                            ),
                        )
                        del pending_kv[canonical]
                    continue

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
                if "weight" in entry and "scale" not in entry:
                    weight = entry["weight"]
                    if weight.dtype != torch.bfloat16:
                        raise ValueError(
                            "GLM-5.4 kv_b_proj weight "
                            f"{canonical} is {weight.dtype} but its weight_scale is "
                            "missing; only dense torch.bfloat16 may omit the "
                            "MXFP8 scale"
                        )
                    yield canonical, weight
                    continue
                raise ValueError(
                    "Unpaired GLM-5.4 kv_b_proj checkpoint tensors for "
                    f"{canonical}: {sorted(entry)}"
                )

        filtered = filter_glm54_role_weights(
            physical_weights(),
            role="attention",
            routes_on_attention=False,
        )
        loaded = native_glm.AscendGlmMoeDsaForCausalLM.load_weights(
            self,
            filtered,
        )
        native_glm.check_cycle_gate_weights(loaded)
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
    "AFDGlm54Model",
    "AFDGlm54TextOnlyConditionalGeneration",
]
