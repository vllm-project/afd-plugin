# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Standalone V4 uses native checkpoint names and Attention-scaled routing."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("vllm_ascend")

from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode  # noqa: E402

from afd_plugin.ffn_faas.platforms.ffn_model.deepseek_v4.npu.v4_weights import (  # noqa: E402
    RoutedParameterContainer,
    V4RoutedWeightOwner,
)


@pytest.fixture
def routed_parameters():
    def build(mode):
        return RoutedParameterContainer(
            layer_name="model.layers.0.mlp.experts",
            moe_config=None,
            routed_experts=torch.nn.Linear(2, 2, bias=False),
            router=None,
            enable_dbo=False,
            gate=None,
            shared_expert_gate=None,
            shared_experts=None,
            routed_input_transform=None,
            routed_output_transform=None,
            routed_scaling_factor=1.0,
            routed_scale_mode=mode,
        )

    return build


def test_attention_scaled_routing_only_registers_expert_weights(routed_parameters):
    owner = routed_parameters(RoutedScaleMode.ROUTER)
    assert list(owner.state_dict()) == ["routed_experts.weight"]


@pytest.mark.parametrize(
    "mode", [RoutedScaleMode.OUTPUT, RoutedScaleMode.OUTPUT_FP16_GUARD]
)
def test_standalone_ffn_rejects_runner_scaled_outputs(routed_parameters, mode):
    with pytest.raises(ValueError, match="routed-only"):
        routed_parameters(mode)


def test_standalone_loader_maps_native_expert_checkpoint_names():
    names = [
        "layers.0.ffn.experts.1.w1.weight_scale",
        "layers.0.ffn.experts.1.w2.weight",
        "layers.0.ffn.experts.1.w3.scale_bias",
    ]
    assert V4RoutedWeightOwner.hf_to_vllm_mapper.apply_list(names) == [
        "model.layers.0.mlp.experts.1.gate_proj.weight_scale",
        "model.layers.0.mlp.experts.1.down_proj.weight",
        "model.layers.0.mlp.experts.1.up_proj.scale_bias",
    ]
