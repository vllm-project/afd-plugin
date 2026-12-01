# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Role ownership at the strict native DSpark checkpoint-loader seam."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("vllm_ascend")

import torch  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from vllm.config.compilation import CompilationMode  # noqa: E402

from afd_plugin.model_executor.models.npu import deepseek_v4_dspark  # noqa: E402
from tests.unit.fakes.vllm_config import npu_dspark_config  # noqa: E402


@pytest.fixture
def eager_role_model(monkeypatch):
    class Inner(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.layers = torch.nn.ModuleDict()

        def forward(self, input_ids, positions):
            return input_ids + positions

    config = npu_dspark_config()
    config.quant_config = None
    config.compilation_config.mode = CompilationMode.NONE
    monkeypatch.setattr(deepseek_v4_dspark, "AFDDeepseekV4DSparkModel", Inner)
    monkeypatch.setattr(deepseek_v4_dspark, "ParallelLMHead", torch.nn.Identity)
    monkeypatch.setattr(deepseek_v4_dspark, "LogitsProcessor", torch.nn.Identity)
    return deepseek_v4_dspark.AFDDSparkDeepseekV4ForCausalLM(vllm_config=config)


def test_role_constructor_preserves_native_eager_call(eager_role_model):
    ids, positions = torch.arange(3), torch.arange(3)
    assert torch.equal(
        eager_role_model(input_ids=ids, positions=positions), ids + positions
    )


@pytest.mark.parametrize(
    "name,roles",
    [
        ("mtp.0.ffn.experts.17.w1.weight", {"ffn"}),
        ("mtp.2.ffn.experts.255.w2.weight_scale", {"ffn"}),
        ("mtp.1.mlp.experts.0.w3.scale_bias", {"ffn"}),
        ("mtp.0.ffn.gate.weight", {"attention", "ffn"}),
        ("mtp.0.ffn.gate.e_score_correction_bias", {"attention", "ffn"}),
        ("mtp.0.ffn.shared_experts.w1.weight", {"attention"}),
        ("mtp.0.attn.wq_a.weight", {"attention"}),
        ("mtp.0.main_proj.weight", {"attention"}),
        ("mtp.2.markov_head.embed.weight", {"attention"}),
        ("mtp.2.confidence_head.weight", {"attention"}),
        ("embed.weight", {"attention"}),
        ("head.weight", {"attention"}),
    ],
)
def test_dspark_loader_streams_only_role_owned_weights(
    name, roles, eager_role_model, monkeypatch
):
    weight = torch.ones(1)
    loaded: list[tuple[str, object]] = []

    def load_weights(_model, weights):
        loaded[:] = weights
        return {key for key, _ in loaded}

    monkeypatch.setattr(
        deepseek_v4_dspark.native.DSparkDeepseekV4ForCausalLM,
        "load_weights",
        load_weights,
    )
    roles_to_check: tuple[object, ...] = ("attention", "ffn", None, "invalid", [])
    for role in roles_to_check:
        eager_role_model.afd_role = role
        should_load = role in ("attention", "ffn") and role in roles
        assert eager_role_model.load_weights(iter([(name, weight)])) == (
            {name} if should_load else set()
        )
        assert [key for key, _ in loaded] == ([name] if should_load else [])
        if loaded:
            assert loaded[0][1] is weight


def test_dspark_expert_bundle_export_uses_loaded_layer_ids(
    eager_role_model, monkeypatch
):
    E, H, I = 2, 8, 4

    class MoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = SimpleNamespace(
                routed_experts=SimpleNamespace(
                    w13_weight=torch.zeros(E, H, 2 * I, dtype=torch.bfloat16),
                    w2_weight=torch.zeros(E, I, H, dtype=torch.bfloat16),
                    dynamic_eplb=False,
                    activation=SimpleNamespace(value="silu"),
                ),
                _shared_experts=None,
                moe_config=SimpleNamespace(
                    swiglu_limit=None,
                    swiglu_alpha=1,
                    swiglu_beta=0,
                    activation_situ_beta=None,
                    activation_situ_linear_beta=None,
                ),
            )

    class Decoder(torch.nn.Module):
        def __init__(self, index, scaling):
            super().__init__()
            self.layer_idx = index
            self.routed_scaling_factor = scaling
            self.mlp = MoE()

    monkeypatch.setattr(deepseek_v4_dspark, "AFDDeepseekV4DecoderLayer", Decoder)
    monkeypatch.setattr(deepseek_v4_dspark.native, "DeepseekV4MoE", MoE)
    eager_role_model.model.layers = torch.nn.ModuleDict(
        {str(i): Decoder(i, 2.5) for i in (43, 44, 45)}
    )
    bundles = eager_role_model.get_expert_weight_bundles()
    assert tuple(bundles) == eager_role_model.get_experts_layer_indices()
    for layer, bundle in bundles.items():
        assert bundle.layer_idx == layer
        assert bundle.quant_format == "BF16"
        assert bundle.geometry() == (E, H, I)
        assert bundle.activation == "silu"
        assert bundle.routed_scaling_factor == 2.5
        assert not bundle.shared_experts and not bundle.dynamic_eplb
    # The exported directory stays backend-consumable as one homogeneous set.
    from afd_plugin.model_executor.ffn.npu.expert_weights import (
        validate_expert_weight_bundles,
    )

    assert tuple(validate_expert_weight_bundles(bundles)) == tuple(bundles)
