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


def _v41_config(role):
    config = npu_dspark_config(role=role)
    afd = config.additional_config["afd"]
    afd["ffn_compute_backend"] = "mega_ffn"
    afd["connector_extra_config"]["dynamicQuant"] = 0
    target = config.model_config.hf_text_config
    target.model_type = "deepseek_v41_text"
    target.num_experts_per_tok, target.n_routed_experts = 6, 384
    original = config.speculative_config.draft_model_config.hf_config
    original.architectures = ["DeepseekV41DSparkModel"]
    original.num_experts_per_tok, original.n_routed_experts = 3, 128
    return config


@pytest.mark.parametrize(
    ("role", "architecture"),
    [("attention", "AFDDeepseekV41DSparkModel"), ("ffn", "AFDV41DraftExperts")],
)
@pytest.mark.parametrize(
    "attention,ffn,extra",
    [
        (1, 1, {"dynamicQuant": 0}),
        (2, 2, {"dynamicQuant": 0}),
        (2, 2, {}),
        (2, 2, {"dynamicQuant": "0"}),
        (1, 2, {"dynamicQuant": 0}),
        (2, 4, {"dynamicQuant": 0}),
        (4, 2, {"dynamicQuant": 0}),
    ],
)
def test_v41_dspark_role_owns_its_draft_only(
    configure_dspark, role, architecture, attention, ffn, extra
):
    config = _v41_config(role)
    config.additional_config["afd"].update(
        num_attention_ranks=attention, num_ffn_ranks=ffn, connector_extra_config=extra
    )
    original = config.speculative_config.draft_model_config.hf_config
    configure_dspark(config)
    assert config.speculative_config.draft_model_config.hf_config.architectures == [
        architecture
    ]
    assert original.architectures == ["DeepseekV41DSparkModel"]


def test_v41_rejects_insufficient_experts_for_cam_padding(configure_dspark):
    config = _v41_config("ffn")
    config.speculative_config.draft_model_config.hf_text_config.n_routed_experts = 5
    with pytest.raises(ValueError, match="distinct draft experts"):
        configure_dspark(config)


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


@pytest.mark.parametrize(
    "architecture,device_type",
    [
        ("DeepseekV2ForCausalLM", "cuda"),
        ("DeepseekV2ForCausalLM", "npu"),
        ("DeepseekV4ForCausalLM", "cuda"),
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
    ],
    ids=["qwen3-moe", "deepseek-v2"],
)
@pytest.mark.parametrize(
    "routed_experts_connector",
    [False, True],
    ids=["full-model", "routed-experts-shell"],
)
def test_routed_connector_selects_the_ffn_only_shell(
    model_utils,
    architecture,
    full_architecture,
    routed_architecture,
    routed_experts_connector,
):
    hf_config = SimpleNamespace(architectures=[architecture])
    original = SimpleNamespace(hf_config=hf_config, hf_text_config=hf_config)

    mapped = model_utils.get_afd_model_config(
        original,
        device_type="cuda",
        routed_experts_connector=routed_experts_connector,
    )

    expected = routed_architecture if routed_experts_connector else full_architecture
    assert mapped.hf_config.architectures == [expected]
    assert hf_config.architectures == [architecture]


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
    ["Qwen3_5MoeForConditionalGeneration", "AFDQwen3_5MoeForConditionalGeneration"],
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


def test_v41_registration_preserves_nested_native_config(monkeypatch):
    utils = load_host_module(
        monkeypatch, "afd_plugin.model_executor.models.model_utils"
    )
    text = SimpleNamespace(model_type="deepseek_v41_text", engram_layer_ids=[1, 14])
    config = SimpleNamespace(
        hf_config=SimpleNamespace(
            architectures=["DeepseekV41ForCausalLM"], text_config=text
        ),
        hf_text_config=text,
    )
    assert utils.has_afd_model_registration(config)
    mapped = utils.get_afd_model_config(config, device_type="npu")
    assert mapped.hf_config.architectures == ["AFDDeepseekV41ForCausalLM"]
    assert mapped.hf_config.text_config is mapped.hf_text_config
    assert mapped.hf_text_config.engram_layer_ids == [1, 14]
    assert config.hf_config.architectures == ["DeepseekV41ForCausalLM"]


@pytest.mark.parametrize(
    "arch", ["DeepseekV41ForCausalLM", "AFDDeepseekV41ForCausalLM"]
)
def test_v41_registration_rejects_cuda(monkeypatch, arch):
    utils = load_host_module(
        monkeypatch, "afd_plugin.model_executor.models.model_utils"
    )
    config = SimpleNamespace(hf_config=SimpleNamespace(architectures=[arch]))
    with pytest.raises(ValueError, match="V4.1.*NPU"):
        utils.get_afd_model_config(config, device_type="cuda")
