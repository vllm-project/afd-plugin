# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host config ordering and role alias selection for GLM-5.4 AFD."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from afd_plugin.compat.patches.npu import glm54_config
from afd_plugin.compat.patches.npu.glm54_config import (
    GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
    GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
    GLM54_CAUSAL_LM_ARCHITECTURE,
    GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
    GLM54_MEGA_FFN_ARCHITECTURE,
    GLM54_SYNC_FFN_ARCHITECTURE,
    AFDGlm54ModelConfig,
    native_glm54_architecture,
    normalize_glm54_model_config,
    register_glm54_model_configs,
    select_glm54_architecture,
    validate_glm54_afd_common_config,
    validate_glm54_afd_effective_config,
)
from afd_plugin.config import (
    AFD_ASYNC_CONNECTOR,
    CAMP2P_CONNECTOR,
    MEGA_CONNECTOR,
)
from afd_plugin.model_executor.models.model_utils import (
    get_afd_model_config,
    has_afd_model_registration,
)
from afd_plugin.validation import validate_npu_model_runner_v2_config
from tests.unit.fakes.vllm_config import npu_vllm_config


def _model_config(
    architecture: str,
    *,
    separate_text_config: bool = False,
) -> SimpleNamespace:
    hf_config = SimpleNamespace(
        architectures=[architecture],
        num_hidden_layers=78,
        moe_layer_freq=1,
    )
    if separate_text_config:
        text_config = SimpleNamespace(
            architectures=[GLM54_CAUSAL_LM_ARCHITECTURE],
            num_hidden_layers=78,
        )
    else:
        text_config = hf_config
    return SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=text_config,
    )


@pytest.mark.parametrize(
    ("alias", "native"),
    [
        (GLM54_CAUSAL_LM_ARCHITECTURE, GLM54_CAUSAL_LM_ARCHITECTURE),
        (
            GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
            GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
        ),
        (GLM54_AFD_CAUSAL_LM_ARCHITECTURE, GLM54_CAUSAL_LM_ARCHITECTURE),
        (
            GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
            GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
        ),
        ("UnknownForCausalLM", None),
    ],
)
def test_native_glm_architecture_resolves_afd_aliases(alias, native):
    assert native_glm54_architecture(alias) == native


@pytest.mark.parametrize(
    ("architecture", "role", "connector", "available", "expected"),
    [
        (
            GLM54_CAUSAL_LM_ARCHITECTURE,
            "attention",
            CAMP2P_CONNECTOR,
            False,
            GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
        ),
        (
            GLM54_CAUSAL_LM_ARCHITECTURE,
            "attention",
            MEGA_CONNECTOR,
            False,
            GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
        ),
        (
            GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
            "attention",
            CAMP2P_CONNECTOR,
            True,
            GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
        ),
        (
            GLM54_CAUSAL_LM_ARCHITECTURE,
            "ffn",
            CAMP2P_CONNECTOR,
            False,
            GLM54_SYNC_FFN_ARCHITECTURE,
        ),
        (
            GLM54_CAUSAL_LM_ARCHITECTURE,
            "ffn",
            MEGA_CONNECTOR,
            False,
            GLM54_MEGA_FFN_ARCHITECTURE,
        ),
        (
            GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
            "ffn",
            CAMP2P_CONNECTOR,
            False,
            GLM54_SYNC_FFN_ARCHITECTURE,
        ),
    ],
)
def test_select_role_local_architecture(
    architecture, role, connector, available, expected
):
    assert (
        select_glm54_architecture(
            architecture,
            role=role,
            connector=connector,
            text_only_conditional_generation_available=available,
        )
        == expected
    )


def test_conditional_generation_requires_an_implemented_text_only_wrapper():
    with pytest.raises(ValueError, match="not implemented"):
        select_glm54_architecture(
            GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
            role="attention",
            connector=CAMP2P_CONNECTOR,
        )
    with pytest.raises(ValueError, match="not implemented"):
        select_glm54_architecture(
            GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
            role="attention",
            connector=CAMP2P_CONNECTOR,
        )
    assert (
        select_glm54_architecture(
            GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
            role="attention",
            connector=CAMP2P_CONNECTOR,
            text_only_conditional_generation_available=True,
        )
        == GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE
    )


def test_ffn_aliases_are_backend_and_role_specific():
    assert (
        select_glm54_architecture(
            GLM54_SYNC_FFN_ARCHITECTURE,
            role="ffn",
            connector=CAMP2P_CONNECTOR,
        )
        == GLM54_SYNC_FFN_ARCHITECTURE
    )
    with pytest.raises(ValueError, match="requires"):
        select_glm54_architecture(
            GLM54_SYNC_FFN_ARCHITECTURE,
            role="ffn",
            connector=MEGA_CONNECTOR,
        )
    with pytest.raises(ValueError, match="requires role=ffn"):
        select_glm54_architecture(
            GLM54_MEGA_FFN_ARCHITECTURE,
            role="attention",
            connector=MEGA_CONNECTOR,
        )


@pytest.mark.parametrize(
    ("role", "connector"),
    [("attention", AFD_ASYNC_CONNECTOR), ("router", CAMP2P_CONNECTOR)],
)
def test_unsupported_glm_role_or_connector_is_rejected(role, connector):
    with pytest.raises(ValueError):
        select_glm54_architecture(
            GLM54_CAUSAL_LM_ARCHITECTURE,
            role=role,
            connector=connector,
        )


def test_normalize_runs_native_verifier_before_alias_on_private_copy():
    original = _model_config(GLM54_CAUSAL_LM_ARCHITECTURE)
    seen: list[str] = []

    def verify_and_update(config):
        seen.append(config.hf_config.architectures[0])
        config.hf_config.num_hidden_layers = 106
        config.hf_config.loop_physical_num_hidden_layers = 78

    mapped = normalize_glm54_model_config(
        original,
        role="attention",
        connector=CAMP2P_CONNECTOR,
        verify_and_update=verify_and_update,
    )

    assert seen == [GLM54_CAUSAL_LM_ARCHITECTURE]
    assert mapped.hf_config.architectures == [GLM54_AFD_CAUSAL_LM_ARCHITECTURE]
    assert mapped.hf_config.num_hidden_layers == 106
    assert mapped.hf_text_config is mapped.hf_config
    assert original.hf_config.architectures == [GLM54_CAUSAL_LM_ARCHITECTURE]
    assert original.hf_config.num_hidden_layers == 78


def test_normalize_preserves_distinct_text_config_and_conditional_alias():
    original = _model_config(
        GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
        separate_text_config=True,
    )

    def verify_and_update(config):
        config.hf_config.num_hidden_layers = 106
        config.hf_text_config.num_hidden_layers = 106

    mapped = normalize_glm54_model_config(
        original,
        role="attention",
        connector=CAMP2P_CONNECTOR,
        verify_and_update=verify_and_update,
        text_only_conditional_generation_available=True,
    )

    assert mapped.hf_config.architectures == [
        GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE
    ]
    assert mapped.hf_text_config is not mapped.hf_config
    assert mapped.hf_text_config.architectures == [GLM54_CAUSAL_LM_ARCHITECTURE]
    assert mapped.hf_text_config.num_hidden_layers == 106


def test_normalize_rejects_unimplemented_conditional_wrapper_without_mutation():
    original = _model_config(
        GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
        separate_text_config=True,
    )
    with pytest.raises(ValueError, match="text-only"):
        normalize_glm54_model_config(
            original,
            role="attention",
            connector=CAMP2P_CONNECTOR,
            verify_and_update=lambda _config: None,
        )
    assert original.hf_config.architectures == [
        GLM54_CONDITIONAL_GENERATION_ARCHITECTURE
    ]


@pytest.mark.parametrize(
    ("source_arch", "separate_text", "role", "connector", "available", "expected"),
    [
        (
            GLM54_CAUSAL_LM_ARCHITECTURE,
            False,
            "attention",
            CAMP2P_CONNECTOR,
            False,
            GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
        ),
        (
            GLM54_CAUSAL_LM_ARCHITECTURE,
            False,
            "ffn",
            CAMP2P_CONNECTOR,
            False,
            GLM54_SYNC_FFN_ARCHITECTURE,
        ),
        (
            GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
            True,
            "attention",
            CAMP2P_CONNECTOR,
            True,
            GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
        ),
        (
            GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
            True,
            "ffn",
            MEGA_CONNECTOR,
            False,
            GLM54_MEGA_FFN_ARCHITECTURE,
        ),
    ],
)
def test_repeated_normalization_restores_native_identity(
    source_arch,
    separate_text,
    role,
    connector,
    available,
    expected,
):
    original = _model_config(source_arch, separate_text_config=separate_text)
    seen: list[str] = []

    def verify_and_update(config):
        seen.append(config.hf_config.architectures[0])
        config.hf_config.num_hidden_layers = 106
        config.hf_config.loop_physical_num_hidden_layers = 78
        config.hf_config.index_topk_pattern = "FS"
        config.hf_config.quantization_config = {
            "modules_to_not_convert": [
                "model.layers.82.self_attn.q_b_proj",
            ]
        }
        if config.hf_text_config is not config.hf_config:
            config.hf_text_config.num_hidden_layers = 106

    first = normalize_glm54_model_config(
        original,
        role=role,
        connector=connector,
        verify_and_update=verify_and_update,
        text_only_conditional_generation_available=available,
    )
    second = normalize_glm54_model_config(
        first,
        role=role,
        connector=connector,
        verify_and_update=verify_and_update,
        text_only_conditional_generation_available=available,
    )

    assert seen == [source_arch, source_arch]
    assert first.hf_config.architectures == [expected]
    assert second.hf_config.architectures == [expected]
    assert original.hf_config.architectures == [source_arch]
    assert second.hf_config.num_hidden_layers == 106
    assert second.hf_config.loop_physical_num_hidden_layers == 78
    assert second.hf_config.index_topk_pattern == "FS"
    assert second.hf_config.quantization_config == {
        "modules_to_not_convert": ["model.layers.82.self_attn.q_b_proj"]
    }
    assert first.hf_config.index_topk_pattern == "FS"
    if separate_text:
        assert second.hf_text_config is not second.hf_config
        assert second.hf_text_config.architectures == [GLM54_CAUSAL_LM_ARCHITECTURE]
        assert original.hf_text_config.architectures == [GLM54_CAUSAL_LM_ARCHITECTURE]


def test_already_aliased_attention_restores_native_identity_without_marker():
    original = _model_config(GLM54_AFD_CAUSAL_LM_ARCHITECTURE)
    seen: list[str] = []

    def verify_and_update(config):
        seen.append(config.hf_config.architectures[0])

    mapped = normalize_glm54_model_config(
        original,
        role="attention",
        connector=CAMP2P_CONNECTOR,
        verify_and_update=verify_and_update,
    )

    assert seen == [GLM54_CAUSAL_LM_ARCHITECTURE]
    assert mapped.hf_config.architectures == [GLM54_AFD_CAUSAL_LM_ARCHITECTURE]


def test_already_aliased_conditional_requires_availability_and_source_identity():
    original = _model_config(
        GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
        separate_text_config=True,
    )
    with pytest.raises(ValueError, match="not implemented"):
        normalize_glm54_model_config(
            original,
            role="attention",
            connector=CAMP2P_CONNECTOR,
            verify_and_update=lambda _config: None,
        )

    seen: list[str] = []

    def verify_and_update(config):
        seen.append(config.hf_config.architectures[0])
        config.hf_config.num_hidden_layers = 106

    mapped = normalize_glm54_model_config(
        original,
        role="attention",
        connector=CAMP2P_CONNECTOR,
        verify_and_update=verify_and_update,
        text_only_conditional_generation_available=True,
    )
    assert seen == [GLM54_CONDITIONAL_GENERATION_ARCHITECTURE]
    assert mapped.hf_config.architectures == [
        GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE
    ]
    assert mapped.hf_text_config is not mapped.hf_config


def test_ffn_alias_without_source_identity_is_rejected():
    original = _model_config(GLM54_SYNC_FFN_ARCHITECTURE)
    with pytest.raises(ValueError, match="native_architecture"):
        normalize_glm54_model_config(
            original,
            role="ffn",
            connector=CAMP2P_CONNECTOR,
            verify_and_update=lambda _config: None,
        )


def test_ffn_alias_accepts_explicit_native_identity():
    original = _model_config(GLM54_SYNC_FFN_ARCHITECTURE)
    seen: list[str] = []

    def verify_and_update(config):
        seen.append(config.hf_config.architectures[0])

    mapped = normalize_glm54_model_config(
        original,
        role="ffn",
        connector=CAMP2P_CONNECTOR,
        verify_and_update=verify_and_update,
        native_architecture=GLM54_CAUSAL_LM_ARCHITECTURE,
    )

    assert seen == [GLM54_CAUSAL_LM_ARCHITECTURE]
    assert mapped.hf_config.architectures == [GLM54_SYNC_FFN_ARCHITECTURE]


def test_normalize_leaves_non_glm_config_untouched():
    original = _model_config("DeepseekV2ForCausalLM")

    def reject_verifier(_config):
        raise AssertionError("non-GLM config must not run the GLM verifier")

    mapped = normalize_glm54_model_config(
        original,
        role="attention",
        connector=CAMP2P_CONNECTOR,
        verify_and_update=reject_verifier,
    )

    assert mapped is original


def _install_fake_native(monkeypatch):
    calls: list[tuple[str, object]] = []

    class _Glm54ModelConfig:
        @staticmethod
        def verify_and_update_model_config(model_config):
            calls.append(("model", list(model_config.hf_config.architectures)))
            model_config.hf_config.num_hidden_layers = 106

        @staticmethod
        def verify_and_update_config(vllm_config):
            calls.append(
                ("config", vllm_config.model_config.hf_config.architectures[0])
            )

    class _Glm54Layout:
        @staticmethod
        def from_config(config):
            calls.append(("layout", config.num_hidden_layers))

    native = SimpleNamespace(
        Glm54ModelConfig=_Glm54ModelConfig,
        Glm54Layout=_Glm54Layout,
    )
    monkeypatch.setattr(glm54_config, "_native_glm54_config_module", lambda: native)
    return calls


def _vllm_config(
    architecture: str,
    *,
    role: str = "attention",
    connector: str = CAMP2P_CONNECTOR,
    afd: bool = True,
    pipeline_parallel_size: int = 1,
    enable_dbo: bool = False,
    use_ubatching: bool = False,
    speculative_config=None,
    hisparse_config=None,
    separate_text_config: bool = False,
    multimodal_config=None,
):
    model_config = _model_config(
        architecture,
        separate_text_config=separate_text_config,
    )
    model_config.multimodal_config = multimodal_config
    additional_config = {"afd": {"role": role, "connector": connector}} if afd else {}
    return SimpleNamespace(
        model_config=model_config,
        additional_config=additional_config,
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pipeline_parallel_size,
            enable_dbo=enable_dbo,
            use_ubatching=use_ubatching,
            use_sequence_parallel_moe=False,
        ),
        attention_config=SimpleNamespace(hisparse_config=hisparse_config),
        speculative_config=speculative_config,
        quant_config=None,
    )


def test_model_config_hook_delegates_to_native_verifier(monkeypatch):
    calls = _install_fake_native(monkeypatch)
    model_config = _model_config(GLM54_CAUSAL_LM_ARCHITECTURE)

    AFDGlm54ModelConfig.verify_and_update_model_config(model_config)

    assert calls == [("model", [GLM54_CAUSAL_LM_ARCHITECTURE])]
    assert model_config.hf_config.num_hidden_layers == 106


def test_config_lifecycle_delegates_non_afd_config(monkeypatch):
    calls = _install_fake_native(monkeypatch)
    vllm_config = _vllm_config(GLM54_CAUSAL_LM_ARCHITECTURE, afd=False)

    AFDGlm54ModelConfig.verify_and_update_config(vllm_config)

    assert calls == [("config", GLM54_CAUSAL_LM_ARCHITECTURE)]
    assert vllm_config.model_config.hf_config.architectures == [
        GLM54_CAUSAL_LM_ARCHITECTURE
    ]


def test_config_lifecycle_selects_ffn_alias_without_a_validation(monkeypatch):
    calls = _install_fake_native(monkeypatch)
    vllm_config = _vllm_config(
        GLM54_CAUSAL_LM_ARCHITECTURE,
        role="ffn",
    )

    AFDGlm54ModelConfig.verify_and_update_config(vllm_config)

    assert vllm_config.model_config.hf_config.architectures == [
        GLM54_SYNC_FFN_ARCHITECTURE
    ]
    assert calls == [
        ("model", [GLM54_CAUSAL_LM_ARCHITECTURE]),
        ("layout", 106),
    ]


def test_config_lifecycle_selects_attention_alias_and_validates(monkeypatch):
    calls = _install_fake_native(monkeypatch)
    vllm_config = _vllm_config(GLM54_CAUSAL_LM_ARCHITECTURE)

    AFDGlm54ModelConfig.verify_and_update_config(vllm_config)

    assert vllm_config.model_config.hf_config.architectures == [
        GLM54_AFD_CAUSAL_LM_ARCHITECTURE
    ]
    assert has_afd_model_registration(vllm_config.model_config, device_type="npu")
    assert calls == [
        ("model", [GLM54_CAUSAL_LM_ARCHITECTURE]),
        ("config", GLM54_AFD_CAUSAL_LM_ARCHITECTURE),
    ]


def test_config_lifecycle_selects_text_only_conditional_alias(monkeypatch):
    calls = _install_fake_native(monkeypatch)
    vllm_config = _vllm_config(
        GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
        separate_text_config=True,
    )

    AFDGlm54ModelConfig.verify_and_update_config(vllm_config)

    assert vllm_config.model_config.hf_config.architectures == [
        GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE
    ]
    assert has_afd_model_registration(vllm_config.model_config, device_type="npu")
    assert calls == [
        ("model", [GLM54_CONDITIONAL_GENERATION_ARCHITECTURE]),
        ("config", GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE),
    ]


@pytest.mark.parametrize("role", ["attention", "ffn"])
def test_afd_glm_roles_clear_multimodal_inputs(monkeypatch, role):
    _install_fake_native(monkeypatch)
    vllm_config = _vllm_config(
        GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
        role=role,
        separate_text_config=True,
        multimodal_config=object(),
    )

    AFDGlm54ModelConfig.verify_and_update_config(vllm_config)

    assert vllm_config.model_config.multimodal_config is None


@pytest.mark.parametrize(
    ("pipeline_parallel_size", "enable_dbo", "message"),
    [
        (2, False, "PP=1"),
        (1, True, "does not support DBO"),
    ],
    ids=["pp", "dbo"],
)
def test_ffn_lifecycle_rejects_common_unsupported_configurations(
    pipeline_parallel_size, enable_dbo, message
):
    vllm_config = _vllm_config(
        GLM54_CAUSAL_LM_ARCHITECTURE,
        role="ffn",
        pipeline_parallel_size=pipeline_parallel_size,
        enable_dbo=enable_dbo,
    )

    with pytest.raises(ValueError, match=message):
        validate_glm54_afd_effective_config(vllm_config)


@pytest.mark.parametrize("role", ["attention", "ffn"])
def test_npu_admission_rejects_effective_sequence_parallel(monkeypatch, role):
    _install_fake_native(monkeypatch)
    vllm_config = npu_vllm_config(role=role)
    hf_config = vllm_config.model_config.hf_config
    hf_config.architectures = [GLM54_AFD_CAUSAL_LM_ARCHITECTURE]
    vllm_config.model_config.hf_text_config = hf_config
    vllm_config.parallel_config.use_sequence_parallel_moe = True

    with pytest.raises(ValueError, match="sequence-parallel MoE"):
        validate_npu_model_runner_v2_config(
            vllm_config,
            expected_role=role,
            device_type="npu",
        )


@pytest.mark.parametrize("role", ["attention", "ffn"])
def test_npu_admission_rejects_effective_unsupported_quantization(
    monkeypatch,
    role,
):
    _install_fake_native(monkeypatch)
    vllm_config = npu_vllm_config(role=role)
    hf_config = vllm_config.model_config.hf_config
    hf_config.architectures = [GLM54_AFD_CAUSAL_LM_ARCHITECTURE]
    vllm_config.model_config.hf_text_config = hf_config
    vllm_config.quant_config = SimpleNamespace(get_name=lambda: "unsupported")

    with pytest.raises(ValueError, match="FP8/MXFP8 or Ascend"):
        validate_npu_model_runner_v2_config(
            vllm_config,
            expected_role=role,
            device_type="npu",
        )


@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("ubatching", "does not support DBO or micro-batching"),
        ("mtp", "does not support MTP/speculative decoding"),
        ("hisparse", "does not support HiSparse"),
    ],
    ids=["ubatching", "mtp", "hisparse"],
)
def test_common_lifecycle_rejects_stage1_excluded_modes(
    monkeypatch, role, mode, message
):
    _install_fake_native(monkeypatch)
    vllm_config = _vllm_config(
        GLM54_CAUSAL_LM_ARCHITECTURE,
        role=role,
        use_ubatching=mode == "ubatching",
        speculative_config=SimpleNamespace(method="mtp") if mode == "mtp" else None,
        hisparse_config=object() if mode == "hisparse" else None,
    )

    with pytest.raises(ValueError, match=message):
        AFDGlm54ModelConfig.verify_and_update_config(vllm_config)


def test_register_glm54_model_configs_installs_native_and_aliases():
    model_config_map: dict[str, type] = {}

    register_glm54_model_configs(model_config_map)

    assert set(model_config_map) == {
        GLM54_CAUSAL_LM_ARCHITECTURE,
        GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
        GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
        GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
        GLM54_SYNC_FFN_ARCHITECTURE,
        GLM54_MEGA_FFN_ARCHITECTURE,
    }
    assert set(model_config_map.values()) == {AFDGlm54ModelConfig}


def test_ffn_alias_reaches_worker_admission_and_is_preserved(monkeypatch):
    """The real config hook, admission check, and selector agree on the F alias."""
    _install_fake_native(monkeypatch)
    vllm_config = npu_vllm_config(role="ffn")
    vllm_config.quant_config = None
    hf_config = vllm_config.model_config.hf_config
    hf_config.architectures = [GLM54_CAUSAL_LM_ARCHITECTURE]
    vllm_config.model_config.hf_text_config = hf_config

    AFDGlm54ModelConfig.verify_and_update_config(vllm_config)

    assert vllm_config.model_config.hf_config.architectures == [
        GLM54_SYNC_FFN_ARCHITECTURE
    ]
    assert has_afd_model_registration(vllm_config.model_config, device_type="npu")
    validate_npu_model_runner_v2_config(
        vllm_config,
        expected_role="ffn",
        device_type="npu",
    )
    selected = get_afd_model_config(
        vllm_config.model_config,
        device_type="npu",
    )
    assert selected.hf_config.architectures == [GLM54_SYNC_FFN_ARCHITECTURE]

    from afd_plugin import _GLM54_MODEL_REGISTRATIONS

    assert _GLM54_MODEL_REGISTRATIONS[GLM54_SYNC_FFN_ARCHITECTURE].endswith(
        ":AFDGlm54SyncFFN"
    )


@pytest.mark.parametrize(
    "architecture",
    [
        GLM54_MEGA_FFN_ARCHITECTURE,
    ],
)
def test_unregistered_glm_aliases_are_not_admitted(architecture):
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[architecture])
    )

    assert not has_afd_model_registration(model_config, device_type="npu")


def test_registered_text_only_conditional_alias_is_admitted():
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            architectures=[GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE]
        )
    )

    assert has_afd_model_registration(model_config, device_type="npu")

    from afd_plugin import _GLM54_MODEL_REGISTRATIONS

    assert _GLM54_MODEL_REGISTRATIONS[
        GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE
    ].endswith(":AFDGlm54TextOnlyConditionalGeneration")


def test_registered_attention_alias_is_admitted():
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[GLM54_AFD_CAUSAL_LM_ARCHITECTURE])
    )

    assert has_afd_model_registration(model_config, device_type="npu")


@pytest.mark.parametrize(
    "architecture",
    [
        GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
        GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
        GLM54_SYNC_FFN_ARCHITECTURE,
    ],
)
def test_glm54_aliases_are_rejected_on_cuda(architecture):
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[architecture])
    )

    assert has_afd_model_registration(model_config, device_type="npu")
    assert not has_afd_model_registration(model_config, device_type="cuda")
    with pytest.raises(ValueError, match="Ascend NPU"):
        get_afd_model_config(model_config, device_type="cuda")


def test_attention_alias_reaches_worker_admission_and_is_preserved(monkeypatch):
    _install_fake_native(monkeypatch)
    vllm_config = npu_vllm_config(role="attention")
    vllm_config.quant_config = None
    hf_config = vllm_config.model_config.hf_config
    hf_config.architectures = [GLM54_CAUSAL_LM_ARCHITECTURE]
    vllm_config.model_config.hf_text_config = hf_config

    AFDGlm54ModelConfig.verify_and_update_config(vllm_config)

    assert vllm_config.model_config.hf_config.architectures == [
        GLM54_AFD_CAUSAL_LM_ARCHITECTURE
    ]
    assert has_afd_model_registration(vllm_config.model_config, device_type="npu")
    validate_npu_model_runner_v2_config(
        vllm_config,
        expected_role="attention",
        device_type="npu",
    )
    selected = get_afd_model_config(
        vllm_config.model_config,
        device_type="npu",
    )
    assert selected.hf_config.architectures == [GLM54_AFD_CAUSAL_LM_ARCHITECTURE]


@pytest.mark.parametrize("role", ["attention", "ffn"])
def test_afd_glm_rejects_unsupported_moe_frequency(monkeypatch, role):
    _install_fake_native(monkeypatch)
    vllm_config = _vllm_config(GLM54_CAUSAL_LM_ARCHITECTURE, role=role)
    vllm_config.model_config.hf_config.moe_layer_freq = 2

    with pytest.raises(ValueError, match="moe_layer_freq=1"):
        AFDGlm54ModelConfig.verify_and_update_config(vllm_config)


@pytest.mark.parametrize("role", ["attention", "ffn"])
def test_config_lifecycle_defers_sequence_parallel_until_effective_config(
    monkeypatch,
    role,
):
    _install_fake_native(monkeypatch)
    vllm_config = _vllm_config(GLM54_CAUSAL_LM_ARCHITECTURE, role=role)
    vllm_config.parallel_config.use_sequence_parallel_moe = True

    AFDGlm54ModelConfig.verify_and_update_config(vllm_config)

    with pytest.raises(ValueError, match="sequence-parallel MoE"):
        validate_glm54_afd_common_config(vllm_config)


@pytest.mark.parametrize("role", ["attention", "ffn"])
def test_config_lifecycle_admits_after_platform_disables_sequence_parallel(
    monkeypatch,
    role,
):
    _install_fake_native(monkeypatch)
    vllm_config = npu_vllm_config(role=role)
    hf_config = vllm_config.model_config.hf_config
    hf_config.architectures = [GLM54_CAUSAL_LM_ARCHITECTURE]
    vllm_config.model_config.hf_text_config = hf_config
    vllm_config.quant_config = None
    vllm_config.parallel_config.use_sequence_parallel_moe = True

    AFDGlm54ModelConfig.verify_and_update_config(vllm_config)
    vllm_config.parallel_config.use_sequence_parallel_moe = False
    validate_npu_model_runner_v2_config(
        vllm_config,
        expected_role=role,
        device_type="npu",
    )


def test_config_lifecycle_defers_quantization_until_effective_config(monkeypatch):
    _install_fake_native(monkeypatch)
    vllm_config = _vllm_config(GLM54_CAUSAL_LM_ARCHITECTURE, role="ffn")
    vllm_config.quant_config = SimpleNamespace(get_name=lambda: "unsupported")

    AFDGlm54ModelConfig.verify_and_update_config(vllm_config)

    with pytest.raises(ValueError, match="FP8/MXFP8 or Ascend"):
        validate_glm54_afd_effective_config(vllm_config, role="ffn")
