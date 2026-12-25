# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Experimental role-local V4.1 DSpark adapter."""

import re
from collections.abc import Iterable, Iterator
from copy import copy
from typing import Any, cast

from torch import Tensor, nn
from vllm_ascend.models.deepseek_v41 import dspark as native

from afd_plugin.model_executor.ffn.npu.expert_weights import (
    expert_weight_bundle,
    release_routed_expert_weights,
)

# Match checkpoint names before the Ascend loader maps ffn -> mlp. Fused
# parameter names alone cannot prove that every expert shard was supplied.
_DRAFT_EXPERT = re.compile(
    r"mtp\.(\d+)\.(?:ffn|mlp)\.experts\.(\d+)\."
    r"(w1|w2|w3|gate_proj|down_proj|up_proj)\.(weight|scale|weight_scale)"
)
_PROJECTION = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}


def _draft_weights(
    weights: Iterable[tuple[str, Tensor]], layers: int, experts: int
) -> Iterator[tuple[str, Tensor]]:
    missing = {
        (layer, expert, proj, kind)
        for layer in range(layers)
        for expert in range(experts)
        for proj in ("w1", "w2", "w3")
        for kind in ("weight", "scale")
    }
    for name, value in weights:
        match = _DRAFT_EXPERT.fullmatch(name)
        if match is None:
            continue
        layer, expert, proj, kind = match.groups()
        key = (
            int(layer),
            int(expert),
            _PROJECTION.get(proj, proj),
            kind.removeprefix("weight_"),
        )
        if key not in missing:
            raise ValueError(f"Duplicate or unexpected V4.1 draft expert shard: {name}")
        missing.remove(key)
        yield name, value
    if missing:
        raise ValueError(
            f"incomplete V4.1 draft expert weights: {len(missing)} missing, "
            f"first (layer, expert, projection, kind)={min(missing)}"
        )


def _group_draft_cache_specs(specs):
    """Keep all MTP SWA layers even when the backbone has fewer KV sources."""
    from vllm_ascend.models.deepseek_v41 import cache_config

    groups = cache_config.group_cache_specs(specs)
    included = {name for group in groups for name in group.kv_cache_specs}
    missing = {
        name: spec
        for name, spec in specs.items()
        if name not in included
        and ".mtp." in f".{name}"
        and isinstance(spec, cache_config.AscendSlidingWindowMLASpec)
    }
    if missing:
        # A single scheduler column makes the native worker allocate distinct
        # physical slots for simultaneous MTP writes at the same block ID.
        draft = groups[-1].kv_cache_specs
        if not all(".mtp." in f".{name}" for name in draft):
            raise ValueError("Expected a dedicated V4.1 DSpark SWA group")
        groups[-1] = cache_config.UniformTypeKVCacheSpecs.from_specs(
            {**draft, **missing}
        )
    return groups


def install_draft_cache_grouping() -> None:
    # Ascend 7dcdb690 binds group_cache_specs by name in each process.
    # ### PATCH START: remove when the upstream grouping covers all MTP.
    from vllm_ascend.core import kv_cache_config_builder as builder
    from vllm_ascend.models.deepseek_v41 import cache_config

    if builder.group_cache_specs is cache_config.group_cache_specs:
        builder.group_cache_specs = _group_draft_cache_specs
    # ### PATCH END: only this AFD draft process changes its builder.


class AFDDeepseekV41DSparkModel(native.DSparkDeepseekV41ForCausalLM):
    """A owns the native SWA, heads and gate. CAM runs the routed experts."""

    # Ascend 7dcdb690 hard-codes its decoder in a large draft constructor.
    # Limit replacement to this worker's synchronous model construction. Remove
    # the override when the native drafter exposes a decoder class attribute.
    def __init__(self, *, vllm_config, prefix="") -> None:
        # ### PATCH START: use the AFD decoder only while building this draft.
        from afd_plugin.model_executor.models.npu.deepseek_v41 import (
            AFDDeepseekV41DecoderLayer,
        )

        class DraftDecoder(AFDDeepseekV41DecoderLayer):
            attention_cls = native.DeepseekV41DSparkAttention

        original = native.DeepseekV41DSparkDecoderLayer
        try:
            native.DeepseekV41DSparkDecoderLayer = DraftDecoder
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        finally:
            native.DeepseekV41DSparkDecoderLayer = original
        # ### PATCH END: restore native construction even on allocation failure.

        install_draft_cache_grouping()

    # Keep the native remapper for attention, gate, shared experts and heads.
    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        return super().load_weights(
            (name, value)
            for name, value in weights
            if not _DRAFT_EXPERT.fullmatch(name)
        )


class _DraftExperts(native.DeepseekV41DSparkModel):
    def __init__(self, vllm_config, config):
        nn.Module.__init__(self)
        self.config = config
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_dspark_layers = native._get_dspark_num_mtp_layers(config)
        self.layers = nn.ModuleDict()
        moe_config = copy(config)
        object.__setattr__(moe_config, "n_shared_experts", None)
        for i in range(self.num_dspark_layers):
            layer = nn.Module()
            layer.mlp = native.DeepseekV41MoE(
                config=moe_config,
                parallel_config=vllm_config.parallel_config,
                quant_config=vllm_config.quant_config,
                prefix=f"mtp.{i}.mlp",
                is_draft_layer=True,
            )
            self.layers[str(self.mtp_start_layer_idx + i)] = layer


class AFDV41DraftExperts(native.DSparkDeepseekV41ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        self.config = native.normalize_deepseek_v41_config(
            vllm_config.speculative_config.draft_model_config.hf_text_config
        )
        self.rotation_path = None
        self.model = _DraftExperts(vllm_config, self.config)
        self.set_moe_parameters()

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        loaded = super().load_weights(
            _draft_weights(
                weights, self.model.num_dspark_layers, self.config.n_routed_experts
            )
        )
        if not loaded:
            raise ValueError("Native loader accepted no V4.1 draft expert parameters")
        return loaded

    def get_experts_layer_indices(self):
        return tuple(map(int, self.model.layers))

    def get_ffn_layer_id_limit(self):
        return self.model.mtp_start_layer_idx + self.model.num_dspark_layers

    def get_mxfp_expert_layers(self):
        return {int(i): layer.mlp for i, layer in self.model.layers.items()}

    def get_expert_weight_bundles(self):
        return {
            int(i): expert_weight_bundle(
                int(i),
                layer.mlp,
                routed_scaling_factor=self.config.routed_scaling_factor,
            )
            for i, layer in self.model.layers.items()
        }

    def release_expert_weight_layers(self, layers: tuple[int, ...]) -> None:
        release_routed_expert_weights(
            layers,
            {
                # ``layers`` iterates as Tensor | Module in vLLM's loose typing;
                # every entry is a DeepSeek V4.1 decoder layer with a MoE mlp.
                int(i): cast(Any, layer.mlp).experts.routed_experts
                for i, layer in self.model.layers.items()
            },
        )
