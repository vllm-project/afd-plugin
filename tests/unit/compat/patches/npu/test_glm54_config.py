# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host config ordering and role alias selection for GLM-5.4 AFD."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from afd_plugin.compat.patches.npu.glm54_config import (
    GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
    GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
    GLM54_CAUSAL_LM_ARCHITECTURE,
    GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
    GLM54_MEGA_FFN_ARCHITECTURE,
    GLM54_SYNC_FFN_ARCHITECTURE,
    native_glm54_architecture,
    normalize_glm54_model_config,
    select_glm54_architecture,
)
from afd_plugin.config import (
    AFD_ASYNC_CONNECTOR,
    CAMP2P_CONNECTOR,
    MEGA_CONNECTOR,
)


def _model_config(
    architecture: str,
    *,
    separate_text_config: bool = False,
) -> SimpleNamespace:
    hf_config = SimpleNamespace(
        architectures=[architecture],
        num_hidden_layers=78,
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


def test_normalize_is_idempotent_after_alias_selection():
    original = _model_config(GLM54_CAUSAL_LM_ARCHITECTURE)

    def verify_and_update(config):
        config.hf_config.num_hidden_layers = 106

    first = normalize_glm54_model_config(
        original,
        role="ffn",
        connector=MEGA_CONNECTOR,
        verify_and_update=verify_and_update,
    )
    second = normalize_glm54_model_config(
        first,
        role="ffn",
        connector=MEGA_CONNECTOR,
        verify_and_update=verify_and_update,
    )

    assert first.hf_config.architectures == [GLM54_MEGA_FFN_ARCHITECTURE]
    assert second.hf_config.architectures == [GLM54_MEGA_FFN_ARCHITECTURE]
    assert second.hf_config.num_hidden_layers == 106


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
