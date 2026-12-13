"""Experimental role-local V4.1 DSpark adapter."""
import re
from copy import copy

from torch import nn
from vllm_ascend.models.deepseek_v41 import dspark as native

from afd_plugin.model_executor.ffn.npu.expert_weights import expert_weight_bundle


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
                config=moe_config, parallel_config=vllm_config.parallel_config,
                quant_config=vllm_config.quant_config, prefix=f"mtp.{i}.mlp",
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

    def load_weights(self, weights):
        return super().load_weights(
            (name, value) for name, value in weights
            if re.match(r"mtp\.\d+\.mlp\.experts\.", name)
        )

    def get_experts_layer_indices(self):
        return tuple(map(int, self.model.layers))

    def get_ffn_layer_id_limit(self):
        return self.model.mtp_start_layer_idx + self.model.num_dspark_layers

    def get_expert_weight_bundles(self):
        return {int(i): expert_weight_bundle(
            int(i), layer.mlp, routed_scaling_factor=self.config.routed_scaling_factor
        ) for i, layer in self.model.layers.items()}
