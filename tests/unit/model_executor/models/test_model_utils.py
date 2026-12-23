# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD architecture selection preserves native configs and DSpark contracts."""

from types import SimpleNamespace

import pytest

from tests.unit.fakes.async_ffn import load_host_module
from tests.unit.fakes.vllm_config import npu_dspark_config


@pytest.fixture
def configure_dspark(model_utils):
    return model_utils.configure_afd_dspark


@pytest.fixture
def dspark_config():
    return npu_dspark_config()


def test_dspark_registration_preserves_native_text_config_alias(
    configure_dspark, dspark_config
):
    original = dspark_config.speculative_config.draft_model_config
    configure_dspark(dspark_config)
    draft = dspark_config.speculative_config.draft_model_config
    assert draft.hf_config.architectures == ["AFDDSparkDraftModel"]
    assert draft.hf_text_config is draft.hf_config
    assert original.hf_config.architectures == ["DSparkDraftModel"]


def test_dspark_rejects_connector_without_draft_ffn_loader(
    configure_dspark, dspark_config
):
    dspark_config.additional_config["afd"]["connector"] = "CAMP2pAFDConnector"
    dspark_config.additional_config["afd"]["async"] = False
    dspark_config.additional_config["afd"]["compute_gate_on_attention"] = False
    with pytest.raises(ValueError, match="requires CAMAsyncAFDConnector"):
        configure_dspark(dspark_config)


@pytest.mark.parametrize(
    "field", ["hidden_size", "num_experts_per_tok", "n_routed_experts"]
)
def test_dspark_rejects_incompatible_remote_transport(
    configure_dspark, dspark_config, field
):
    draft = dspark_config.speculative_config.draft_model_config.hf_text_config
    setattr(draft, field, getattr(draft, field) + 1)
    with pytest.raises(ValueError, match=f"transport {field} mismatch"):
        configure_dspark(dspark_config)


@pytest.fixture
def model_utils(monkeypatch):
    return load_host_module(monkeypatch, "afd_plugin.model_executor.models.model_utils")


class _RecordingLayer:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def compute_ffn_output(self, hidden_states, **ffn_inputs):
        self.calls.append((hidden_states, ffn_inputs))
        return self.output


def test_causal_lm_hooks_route_ffn_compute_to_target_layer(model_utils):
    """Transport inputs reach the target layer unchanged; other layers stay idle."""
    layers = [_RecordingLayer("layer-0"), _RecordingLayer("layer-1")]
    inner = model_utils.AFDModelHooks()
    inner.layers = layers
    outer = model_utils.AFDCausalLMHooks()
    outer.model = inner

    hidden_states = object()
    ffn_inputs = {"input_ids": object()}
    output = outer.compute_ffn_output(hidden_states, 1, **ffn_inputs)

    assert output == "layer-1"
    assert layers[0].calls == []
    assert layers[1].calls == [(hidden_states, ffn_inputs)]


def test_routed_experts_accessor_is_opt_in(model_utils):
    """Only the routed-experts mixins expose ``get_routed_experts``.

    Why: CUDA DeepSeek V4 keeps its MoE under ``layer.ffn``, so a shared
    accessor reading ``layer.mlp.experts.routed_experts`` would fail there.
    """
    assert not hasattr(model_utils.AFDModelHooks, "get_routed_experts")
    assert not hasattr(model_utils.AFDCausalLMHooks, "get_routed_experts")

    routed = [object(), object()]
    inner = model_utils.AFDRoutedExpertsModelHooks()
    inner.layers = [
        SimpleNamespace(
            mlp=SimpleNamespace(experts=SimpleNamespace(routed_experts=experts))
        )
        for experts in routed
    ]
    outer = model_utils.AFDRoutedExpertsCausalLMHooks()
    outer.model = inner

    assert outer.get_routed_experts(1) is routed[1]


def test_router_logits_hooks_are_opt_in(model_utils):
    """Only the router-logits mixins expose the Attention-side logits hooks.

    Why: only the GPU FFN runner with a non-routed connector and the gate on
    Attention calls them, and only the DeepSeek V2 family serves that path.
    """
    for hook in ("compute_experts_output", "get_experts_routing_spec"):
        assert not hasattr(model_utils.AFDModelHooks, hook)
        assert not hasattr(model_utils.AFDCausalLMHooks, hook)

    class _ExpertsLayer:
        def __init__(self, tag):
            self.tag = tag

        def compute_experts_output(self, hidden_states, router_logits):
            return (self.tag, hidden_states, router_logits)

    spec = object()
    inner = model_utils.AFDRouterLogitsModelHooks()
    # The opting-in model supplies its native router contract.
    inner.get_experts_routing_spec = lambda layer_idx: (spec, layer_idx)
    inner.layers = [_ExpertsLayer("layer-0"), _ExpertsLayer("layer-1")]
    outer = model_utils.AFDRouterLogitsCausalLMHooks()
    outer.model = inner
    hidden_states, router_logits = object(), object()

    assert outer.compute_experts_output(hidden_states, 1, router_logits) == (
        "layer-1",
        hidden_states,
        router_logits,
    )
    assert outer.get_experts_routing_spec(1) == (spec, 1)


@pytest.mark.parametrize(
    "architecture,device_type",
    [
        ("DeepseekV2ForCausalLM", "cuda"),
        ("DeepseekV2ForCausalLM", "npu"),
        ("DeepseekV4ForCausalLM", "cuda"),
        ("DeepseekV41ForCausalLM", "cuda"),
        ("DeepseekV41ForCausalLM", "npu"),
        ("Mistral5ForCausalLM", "cuda"),
        ("Mistral5ForConditionalGeneration", "cuda"),
        ("Qwen3MoeForCausalLM", "cuda"),
        ("Qwen3MoeForCausalLM", "npu"),
        ("Qwen3_5MoeForConditionalGeneration", "cuda"),
    ],
)
def test_model_config_rewrites_architecture_in_private_copy(
    model_utils, architecture, device_type
):
    hf_config = SimpleNamespace(architectures=[architecture])
    original = SimpleNamespace(hf_config=hf_config, hf_text_config=hf_config)
    mapped = model_utils.get_afd_model_config(original, device_type=device_type)

    assert mapped is not original
    assert mapped.hf_config is not hf_config
    assert mapped.hf_text_config is mapped.hf_config
    assert mapped.hf_config.architectures == [f"AFD{architecture}"]
    assert hf_config.architectures == [architecture]


@pytest.mark.parametrize(
    ("architecture", "full_architecture", "routed_architecture"),
    [
        (
            "Qwen3MoeForCausalLM",
            "AFDQwen3MoeForCausalLM",
            "AFDQwen3MoeRoutedExperts",
        ),
        (
            "DeepseekV2ForCausalLM",
            "AFDDeepseekV2ForCausalLM",
            "AFDDeepseekV2RoutedExperts",
        ),
        (
            "DeepseekV41ForCausalLM",
            "AFDDeepseekV41ForCausalLM",
            "AFDDeepseekV41RoutedExperts",
        ),
        (
            "Gemma4ForCausalLM",
            "AFDGemma4ForCausalLM",
            "AFDGemma4RoutedExperts",
        ),
        (
            "Qwen3_5MoeForConditionalGeneration",
            "AFDQwen3_5MoeForConditionalGeneration",
            "AFDQwen3_5MoeRoutedExperts",
        ),
        (
            "Mistral5ForCausalLM",
            "AFDMistral5ForCausalLM",
            "AFDMistral5RoutedExperts",
        ),
        (
            "Mistral5ForConditionalGeneration",
            "AFDMistral5ForConditionalGeneration",
            "AFDMistral5RoutedExperts",
        ),
    ],
    ids=[
        "qwen3-moe",
        "deepseek-v2",
        "deepseek-v41",
        "gemma4",
        "qwen3-5-moe",
        "mistral5-causal",
        "mistral5-mm",
    ],
)
@pytest.mark.parametrize(
    "routed_experts_connector",
    [False, True],
    ids=["full-model", "routed-experts-shell"],
)
@pytest.mark.parametrize("alias_prefix", ["", "AFD"], ids=["native", "afd-alias"])
def test_routed_connector_selects_the_ffn_only_shell(
    model_utils,
    alias_prefix,
    architecture,
    full_architecture,
    routed_architecture,
    routed_experts_connector,
):
    configured = alias_prefix + architecture
    hf_config = SimpleNamespace(architectures=[configured])
    original = SimpleNamespace(hf_config=hf_config, hf_text_config=hf_config)

    mapped = model_utils.get_afd_model_config(
        original,
        device_type="cuda",
        routed_experts_connector=routed_experts_connector,
    )

    expected = routed_architecture if routed_experts_connector else full_architecture
    assert mapped.hf_config.architectures == [expected]
    assert hf_config.architectures == [configured]


@pytest.mark.parametrize(
    "architecture",
    ["DeepseekV41ForCausalLM", "AFDDeepseekV41ForCausalLM"],
    ids=["native", "afd-alias"],
)
def test_npu_keeps_the_role_aware_model_for_routed_experts(model_utils, architecture):
    hf_config = SimpleNamespace(architectures=[architecture])
    original = SimpleNamespace(hf_config=hf_config, hf_text_config=hf_config)

    mapped = model_utils.get_afd_model_config(
        original, device_type="npu", routed_experts_connector=True
    )

    assert mapped.hf_config.architectures == ["AFDDeepseekV41ForCausalLM"]
    assert hf_config.architectures == [architecture]


@pytest.mark.parametrize(
    "device_type,routed_experts_connector,expected_architecture",
    [
        ("cuda", False, "AFDGlmMoeDsaForCausalLM"),
        ("cuda", True, "AFDGlmMoeDsaRoutedExperts"),
        # NPU keeps its DeepSeek V2-derived wrapper for both roles.
        ("npu", True, "AFDGlmMoeDsaForCausalLM"),
    ],
    ids=["cuda-full-model", "cuda-ffn-only-model", "npu-full-model"],
)
@pytest.mark.parametrize(
    "architecture",
    ["GlmMoeDsaForCausalLM", "AFDGlmMoeDsaForCausalLM"],
    ids=["native", "afd-alias"],
)
def test_glm_routed_connector_selects_the_ffn_only_model_on_cuda(
    model_utils,
    architecture,
    device_type,
    routed_experts_connector,
    expected_architecture,
):
    hf_config = SimpleNamespace(architectures=[architecture])
    original = SimpleNamespace(hf_config=hf_config, hf_text_config=hf_config)

    mapped = model_utils.get_afd_model_config(
        original,
        device_type=device_type,
        routed_experts_connector=routed_experts_connector,
    )

    assert mapped.hf_config.architectures == [expected_architecture]
    assert hf_config.architectures == [architecture]


def test_routed_experts_alias_maps_to_itself(model_utils):
    hf_config = SimpleNamespace(architectures=["AFDGlmMoeDsaRoutedExperts"])
    original = SimpleNamespace(hf_config=hf_config, hf_text_config=hf_config)

    mapped = model_utils.get_afd_model_config(
        original, device_type="cuda", routed_experts_connector=True
    )

    assert mapped.hf_config.architectures == ["AFDGlmMoeDsaRoutedExperts"]


def test_model_config_preserves_distinct_nested_text_config(model_utils):
    text = SimpleNamespace(model_type="qwen3_5_moe_text")
    original = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Qwen3_5MoeForConditionalGeneration"]),
        hf_text_config=text,
    )
    mapped = model_utils.get_afd_model_config(original, device_type="cuda")

    assert mapped.hf_text_config is not text
    assert mapped.hf_text_config is not mapped.hf_config
    assert mapped.hf_config.architectures == ["AFDQwen3_5MoeForConditionalGeneration"]
    assert original.hf_config.architectures == ["Qwen3_5MoeForConditionalGeneration"]


def test_model_config_preserves_unregistered_architecture(model_utils):
    original = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["UnknownForCausalLM"])
    )
    assert model_utils.get_afd_model_config(original, device_type="cuda") is original


@pytest.mark.parametrize(
    "architecture",
    [
        "Mistral5ForCausalLM",
        "AFDMistral5ForCausalLM",
        "Mistral5ForConditionalGeneration",
        "AFDMistral5ForConditionalGeneration",
        "Mistral5RoutedExperts",
        "AFDMistral5RoutedExperts",
    ],
)
def test_model_config_rejects_mistral5_on_npu_without_mutation(
    model_utils, architecture
):
    hf_config = SimpleNamespace(architectures=[architecture])
    with pytest.raises(ValueError, match="Mistral 5 supports CUDA execution only"):
        model_utils.get_afd_model_config(
            SimpleNamespace(hf_config=hf_config), device_type="npu"
        )
    assert hf_config.architectures == [architecture]


@pytest.mark.parametrize(
    "architecture",
    [
        "Qwen3_5MoeForConditionalGeneration",
        "AFDQwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeRoutedExperts",
        "AFDQwen3_5MoeRoutedExperts",
    ],
)
def test_model_config_rejects_qwen_on_npu_without_mutation(model_utils, architecture):
    hf_config = SimpleNamespace(architectures=[architecture])
    with pytest.raises(ValueError, match="Qwen3.5/3.6 supports CUDA execution only"):
        model_utils.get_afd_model_config(
            SimpleNamespace(hf_config=hf_config), device_type="npu"
        )
    assert hf_config.architectures == [architecture]


@pytest.mark.parametrize(
    "feature,config_field",
    [
        ("speculative decoding", "speculative_config"),
        ("LoRA", "lora_config"),
    ],
)
def test_declared_unsupported_feature_fails_with_the_shared_message(
    model_utils, feature, config_field
):
    vllm_config = SimpleNamespace(speculative_config=None, lora_config=None)
    setattr(vllm_config, config_field, SimpleNamespace())

    with pytest.raises(RuntimeError, match=f"^AFD Example does not support {feature}$"):
        model_utils.reject_unsupported_features(vllm_config, "Example", feature)


def test_feature_a_model_does_not_declare_stays_allowed(model_utils):
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(),
        lora_config=SimpleNamespace(),
    )

    model_utils.reject_unsupported_features(vllm_config, "Example")
