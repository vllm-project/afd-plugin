# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host construction of the GLM-5.4 deduplicated FFN role shell."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Protocol

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from afd_plugin.config import CAMP2P_CONNECTOR  # noqa: E402
from afd_plugin.model_executor.ffn.execution import FfnExecutionCall  # noqa: E402
from afd_plugin.model_executor.models.npu import glm54  # noqa: E402
from afd_plugin.model_executor.models.npu.glm54 import (  # noqa: E402
    AFDGlm54SyncFFN,
    Glm54FfnShell,
)
from afd_plugin.model_executor.models.npu.glm54_weights import (  # noqa: E402
    Glm54ExecutionPlan,
    Glm54FfnCall,
)
from tests.unit.fakes.glm54 import Glm54TestLayout  # noqa: E402


def _plan() -> Glm54ExecutionPlan:
    return Glm54ExecutionPlan(
        calls=(
            Glm54FfnCall(0, 26, 26, 26, 0, 0),
            Glm54FfnCall(1, 54, 26, 26, 0, 0),
            Glm54FfnCall(2, 82, 54, 82, 1, 1),
        ),
        physical_banks=(26, 54),
        canonical_modules=(26, 82),
    )


def _shell() -> tuple[Glm54FfnShell, list[str]]:
    built: list[str] = []

    def build_moe(descriptor):
        built.append(descriptor.module_prefix)
        return torch.nn.Linear(1, 1, bias=False)

    return Glm54FfnShell(plan=_plan(), build_moe=build_moe), built


def test_shell_builds_only_canonical_moe_modules_and_preserves_prefixes():
    shell, built = _shell()

    assert built == [
        "model.layers.26.mlp",
        "model.layers.82.mlp",
    ]
    assert shell.get_experts_layer_indices() == (26, 82)
    parameter_names = set(dict(shell.named_parameters()))
    assert parameter_names == {
        "model.layers.26.mlp.weight",
        "model.layers.82.mlp.weight",
    }


def test_shell_maps_logical_calls_to_the_same_canonical_module():
    shell, _ = _shell()
    parameters = dict(shell.named_parameters())
    parameters["model.layers.26.mlp.weight"].data.fill_(2.0)
    parameters["model.layers.82.mlp.weight"].data.fill_(3.0)
    hidden = torch.tensor([[1.0]])

    loop1 = shell.compute_ffn_output(hidden, layer_idx=26)
    loop2 = shell.compute_ffn_output(hidden, layer_idx=54)
    coda = shell.compute_ffn_output(hidden, layer_idx=82)

    torch.testing.assert_close(loop1, loop2)
    torch.testing.assert_close(coda, torch.tensor([[3.0]]))
    assert shell.get_ffn_execution_plan() == (
        FfnExecutionCall(26, 26),
        FfnExecutionCall(54, 26),
        FfnExecutionCall(82, 82),
    )


def test_shell_rejects_dense_or_unknown_logical_slots():
    shell, _ = _shell()
    with pytest.raises(ValueError, match="not a remote FFN call"):
        shell.compute_ffn_output(torch.tensor([[1.0]]), layer_idx=0)


class _QuantConfig(Protocol):
    exclude_modules: list[str]
    packed_modules_mapping: dict[str, list[str]]


class _BuiltMoE(Protocol):
    prefix: str
    routed_scale_mode: str
    quant_config: _QuantConfig


def _fake_native(built: list[_BuiltMoE]) -> SimpleNamespace:
    class _Layout:
        @staticmethod
        def from_config(_config):
            return Glm54TestLayout(
                start=26, loop_layers=28, cycles=2, physical_layers=78
            )

    class _MoE(nn.Module):
        def __init__(
            self,
            *,
            config,
            parallel_config,
            quant_config,
            prefix,
            routed_scale_mode,
        ):
            super().__init__()
            self.prefix = prefix
            self.routed_scale_mode = routed_scale_mode
            self.quant_config = quant_config
            built.append(self)

        def forward(self, hidden_states):
            return hidden_states

    class _DeepseekModel:
        @staticmethod
        def load_weights(_model, weights):
            return {name for name, _ in weights}

    deepseek_v2 = SimpleNamespace(
        DeepseekV2MoE=_MoE,
        DeepseekV2Model=_DeepseekModel,
        RoutedScaleMode=SimpleNamespace(
            ROUTER="router",
            OUTPUT="output",
            OUTPUT_FP16_GUARD="output_fp16_guard",
        ),
        rocm_aiter_ops=SimpleNamespace(is_fused_moe_enabled=lambda: False),
    )
    return SimpleNamespace(
        layout=SimpleNamespace(
            Glm54Layout=_Layout,
            remap_glm54_weight_name=lambda name, _layout: name,
        ),
        deepseek_v2=deepseek_v2,
    )


def _sync_ffn_config(*, role: str = "ffn", connector: str = CAMP2P_CONNECTOR):
    text_config = SimpleNamespace(
        model_type="glm_loop_text",
        first_k_dense_replace=3,
        moe_layer_freq=1,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
    )
    return SimpleNamespace(
        additional_config={"afd": {"role": role, "connector": connector}},
        model_config=SimpleNamespace(hf_text_config=text_config),
        parallel_config=SimpleNamespace(
            eplb_config=SimpleNamespace(num_redundant_experts=0),
            use_sequence_parallel_moe=False,
        ),
        quant_config=None,
    )


def test_sync_ffn_builds_only_canonical_native_moe_modules(monkeypatch):
    built: list[_BuiltMoE] = []
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native(built))

    model = AFDGlm54SyncFFN(vllm_config=_sync_ffn_config())

    assert len(built) == 75
    assert built[0].prefix == "model.layers.3.mlp"
    assert built[-1].prefix == "model.layers.105.mlp"
    assert {module.prefix for module in built} == {
        f"model.layers.{slot}.mlp" for slot in model.get_experts_layer_indices()
    }
    assert all(module.routed_scale_mode == "output_fp16_guard" for module in built)
    assert len(model.get_ffn_execution_plan()) == 103
    hidden = torch.tensor([[1.0]])
    assert model.compute_ffn_output(hidden, layer_idx=54) is hidden


def test_sync_ffn_rejects_quantization_only_after_effective_resolution(monkeypatch):
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native([]))
    config = _sync_ffn_config()
    config.quant_config = SimpleNamespace(get_name=lambda: "unsupported")

    with pytest.raises(ValueError, match="FP8/MXFP8 or Ascend"):
        AFDGlm54SyncFFN(vllm_config=config)


def test_sync_ffn_exposes_native_fused_projection_mapping():
    assert AFDGlm54SyncFFN.packed_modules_mapping == {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }


def test_sync_ffn_projects_quant_exclusions_to_flat_module_prefixes(monkeypatch):
    built: list[_BuiltMoE] = []
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native(built))
    config = _sync_ffn_config()
    quant_config = SimpleNamespace(
        get_name=lambda: "modelopt_mxfp8",
        exclude_modules=[
            "language_model.model.layers.3.mlp.experts",
            "language_model.model.layers.3.mlp.shared_experts.gate_proj",
            "language_model.model.layers.3.mlp.shared_experts.up_proj",
            "language_model.model.layers.104.self_attn.kv_b_proj",
            "language_model.lm_head.weight",
        ],
    )
    config.quant_config = quant_config

    AFDGlm54SyncFFN(vllm_config=config)

    assert all(
        module.quant_config.exclude_modules
        == [
            "model.layers.3.mlp.experts",
            "model.layers.3.mlp.shared_experts.gate_proj",
            "model.layers.3.mlp.shared_experts.up_proj",
            "model.layers.104.self_attn.kv_b_proj",
            "lm_head.weight",
        ]
        for module in built
    )
    assert all(
        module.quant_config.packed_modules_mapping
        == AFDGlm54SyncFFN.packed_modules_mapping
        for module in built
    )
    assert config.quant_config is quant_config
    assert not hasattr(quant_config, "packed_modules_mapping")
    assert quant_config.exclude_modules == [
        "language_model.model.layers.3.mlp.experts",
        "language_model.model.layers.3.mlp.shared_experts.gate_proj",
        "language_model.model.layers.3.mlp.shared_experts.up_proj",
        "language_model.model.layers.104.self_attn.kv_b_proj",
        "language_model.lm_head.weight",
    ]


@pytest.mark.parametrize(
    ("rocm_aiter_enabled", "use_mha", "expected"),
    [
        (False, False, "output_fp16_guard"),
        (False, True, "output"),
        (True, False, "router"),
        (True, True, "router"),
    ],
)
def test_sync_ffn_matches_036_moe_routed_scale_mode(
    monkeypatch,
    rocm_aiter_enabled,
    use_mha,
    expected,
):
    built: list[_BuiltMoE] = []
    native = _fake_native(built)
    native.deepseek_v2.rocm_aiter_ops = SimpleNamespace(
        is_fused_moe_enabled=lambda: rocm_aiter_enabled
    )
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: native)
    config = _sync_ffn_config()
    if use_mha:
        config.model_config.hf_text_config.model_type = "deepseek"

    AFDGlm54SyncFFN(vllm_config=config)
    assert built
    assert all(module.routed_scale_mode == expected for module in built)


def test_sync_ffn_filters_checkpoint_to_ffn_owned_tensors(monkeypatch):
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native([]))
    model = AFDGlm54SyncFFN(vllm_config=_sync_ffn_config())
    placeholder = torch.tensor(0.0)
    weights = [
        ("model.layers.3.self_attn.q_proj.weight", placeholder),
        ("model.layers.3.mlp.gate.weight", placeholder),
        ("model.layers.3.mlp.shared_experts.down_proj.weight", placeholder),
        ("model.layers.3.mlp.experts.0.w13_weight", placeholder),
        ("model.visual.blocks.0.weight", placeholder),
    ]

    loaded = model.load_weights(iter(weights))

    assert loaded == {
        "model.layers.3.mlp.gate.weight",
        "model.layers.3.mlp.shared_experts.down_proj.weight",
        "model.layers.3.mlp.experts.0.w13_weight",
    }


def test_sync_ffn_rejects_other_roles_and_connectors(monkeypatch):
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native([]))
    with pytest.raises(ValueError, match="requires the FFN role"):
        AFDGlm54SyncFFN(vllm_config=_sync_ffn_config(role="attention"))
    with pytest.raises(ValueError, match="requires CAMP2pAFDConnector"):
        AFDGlm54SyncFFN(
            vllm_config=_sync_ffn_config(connector="CAMAsyncMegaAFDConnector")
        )


def test_sync_ffn_rejects_unsupported_common_topologies():
    config = _sync_ffn_config()
    config.model_config.hf_text_config.moe_layer_freq = 2
    with pytest.raises(ValueError, match="moe_layer_freq=1"):
        AFDGlm54SyncFFN(vllm_config=config)

    config = _sync_ffn_config()
    config.parallel_config.use_sequence_parallel_moe = True
    with pytest.raises(ValueError, match="sequence-parallel MoE"):
        AFDGlm54SyncFFN(vllm_config=config)


def test_attention_quant_config_keeps_kv_b_proj_bf16():
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_ascend")
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from afd_plugin.model_executor.models.npu.glm54_a import (
        _kv_b_proj_bf16_quant_config,
    )

    class _QuantConfig:
        def get_quant_method(self, layer, prefix):
            return ("quantized", prefix)

    original = _QuantConfig()
    scoped = _kv_b_proj_bf16_quant_config(original)
    kv_prefix = "model.layers.3.self_attn.kv_b_proj"
    q_prefix = "model.layers.3.self_attn.q_b_proj"

    assert scoped is not original
    assert type(scoped) is _QuantConfig
    assert isinstance(
        scoped.get_quant_method(object(), kv_prefix), UnquantizedLinearMethod
    )
    assert scoped.get_quant_method(object(), q_prefix) == ("quantized", q_prefix)
    assert original.get_quant_method(object(), kv_prefix) == (
        "quantized",
        kv_prefix,
    )


def test_sync_ffn_rejects_partial_routed_expert_exclusion(monkeypatch):
    built: list[_BuiltMoE] = []
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native(built))
    config = _sync_ffn_config()
    config.quant_config = SimpleNamespace(
        get_name=lambda: "modelopt_mxfp8",
        exclude_modules=["model.layers.3.mlp.experts.0.w2_weight"],
    )

    with pytest.raises(
        ValueError,
        match=r"partial routed-expert.*experts\.0\.w2_weight",
    ):
        AFDGlm54SyncFFN(vllm_config=config)

    assert built == []


@pytest.mark.parametrize(
    "exclude_modules",
    [
        [],
        ["model.layers.3.mlp.experts"],
    ],
)
def test_sync_ffn_allows_whole_bank_or_no_expert_exclusions(
    monkeypatch,
    exclude_modules,
):
    built: list[_BuiltMoE] = []
    monkeypatch.setattr(glm54, "_load_glm54_native", lambda: _fake_native(built))
    config = _sync_ffn_config()
    config.quant_config = SimpleNamespace(
        get_name=lambda: "modelopt_mxfp8",
        exclude_modules=list(exclude_modules),
    )

    AFDGlm54SyncFFN(vllm_config=config)

    assert len(built) == 75


def _load_glm54_a_weights(monkeypatch, weights):
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_ascend")
    from afd_plugin.model_executor.models.npu import glm54_a

    seen: list[tuple[str, torch.Tensor]] = []

    def fake_load_weights(_self, stream):
        seen.extend(stream)
        return {name for name, _ in seen}

    monkeypatch.setattr(
        glm54_a.native_glm,
        "remap_glm54_weight_name",
        lambda name, _layout: name,
    )
    monkeypatch.setattr(
        glm54_a.native_glm.AscendGlmMoeDsaForCausalLM,
        "load_weights",
        fake_load_weights,
    )
    monkeypatch.setattr(
        glm54_a.native_glm,
        "check_cycle_gate_weights",
        lambda loaded: None,
    )
    fake_self = SimpleNamespace(
        model=SimpleNamespace(loop_layout=object()),
        quant_config=None,
    )
    loaded = glm54_a.AFDGlm54ForCausalLM.load_weights(fake_self, weights)
    return seen, loaded


@pytest.mark.parametrize("scale_first", [False, True])
def test_glm54_a_load_weights_dequantizes_kv_b_proj(monkeypatch, scale_first):
    weight = torch.ones(2, 64, dtype=torch.float8_e4m3fn)
    scale = torch.tensor([[127, 128], [127, 127]], dtype=torch.uint8)
    weight_item = ("model.layers.0.self_attn.kv_b_proj.weight", weight)
    scale_item = ("model.layers.0.self_attn.kv_b_proj.weight_scale_inv", scale)
    weights = [scale_item, weight_item] if scale_first else [weight_item, scale_item]

    seen, _ = _load_glm54_a_weights(monkeypatch, weights)

    assert [name for name, _ in seen] == [weight_item[0]]
    expected = torch.ones(2, 64, dtype=torch.bfloat16)
    expected[0, 32:] = 2
    assert seen[0][1].dtype == torch.bfloat16
    torch.testing.assert_close(seen[0][1], expected, rtol=0, atol=0)


def test_glm54_a_load_weights_rejects_unpaired_quantized_kv_b_proj(monkeypatch):
    weight = torch.ones(2, 64, dtype=torch.float8_e4m3fn)
    weights = [("language_model.model.layers.0.self_attn.kv_b_proj.weight", weight)]

    with pytest.raises(
        ValueError,
        match=(
            r"model\.layers\.0\.self_attn\.kv_b_proj\.weight.*"
            r"weight_scale is missing"
        ),
    ):
        _load_glm54_a_weights(monkeypatch, weights)


def test_glm54_a_load_weights_accepts_unpaired_dense_bf16_kv_b_proj(monkeypatch):
    weight = torch.ones(2, 64, dtype=torch.bfloat16)
    weights = [("model.layers.0.self_attn.kv_b_proj.weight", weight)]

    seen, _ = _load_glm54_a_weights(monkeypatch, weights)

    assert [name for name, _ in seen] == [weights[0][0]]
    assert seen[0][1].dtype == torch.bfloat16
    torch.testing.assert_close(seen[0][1], weight, rtol=0, atol=0)
