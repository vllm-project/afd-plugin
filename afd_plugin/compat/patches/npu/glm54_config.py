# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-side GLM-5.4 config normalization and AFD architecture selection.

The native GLM verifier is installed by vLLM-Ascend and must run before AFD
rewrites an architecture alias.  This module keeps that ordering, the role
split, and the alias table testable without importing vLLM or vLLM-Ascend.
Registration of the aliases is wired when the model adapter lands.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Final, Protocol, TypeVar

from afd_plugin.config import CAMP2P_CONNECTOR, MEGA_CONNECTOR

GLM54_CAUSAL_LM_ARCHITECTURE: Final[str] = "GlmLoopForCausalLM"
GLM54_CONDITIONAL_GENERATION_ARCHITECTURE: Final[str] = (
    "GlmLoopForConditionalGeneration"
)
GLM54_AFD_CAUSAL_LM_ARCHITECTURE: Final[str] = "AFDGlmLoopForCausalLM"
GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE: Final[str] = (
    "AFDGlm54TextOnlyConditionalGeneration"
)
GLM54_SYNC_FFN_ARCHITECTURE: Final[str] = "AFDGlm54SyncFFN"
GLM54_MEGA_FFN_ARCHITECTURE: Final[str] = "AFDGlm54MegaFFN"

_GLM54_NATIVE_ARCHITECTURES: Final[frozenset[str]] = frozenset(
    (
        GLM54_CAUSAL_LM_ARCHITECTURE,
        GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
    )
)
_GLM54_F_ALIASES: Final[dict[str, str]] = {
    GLM54_SYNC_FFN_ARCHITECTURE: CAMP2P_CONNECTOR,
    GLM54_MEGA_FFN_ARCHITECTURE: MEGA_CONNECTOR,
}
_NATIVE_ARCHITECTURE_MARKER: Final[str] = "_afd_glm54_native_architecture"
_GLM54_KNOWN_ARCHITECTURES: Final[frozenset[str]] = frozenset(
    (
        *_GLM54_NATIVE_ARCHITECTURES,
        GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
        GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
        *_GLM54_F_ALIASES,
    )
)


class _HfConfig(Protocol):
    architectures: list[str]


class _ModelConfig(Protocol):
    hf_config: _HfConfig
    hf_text_config: _HfConfig


_ModelConfigT = TypeVar("_ModelConfigT", bound=_ModelConfig)


def native_glm54_architecture(architecture: str) -> str | None:
    """Return the native GLM architecture name for an AFD or native alias."""
    if architecture in _GLM54_NATIVE_ARCHITECTURES:
        return architecture
    if architecture == GLM54_AFD_CAUSAL_LM_ARCHITECTURE:
        return GLM54_CAUSAL_LM_ARCHITECTURE
    if architecture == GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE:
        return GLM54_CONDITIONAL_GENERATION_ARCHITECTURE
    return None


def select_glm54_architecture(
    architecture: str,
    *,
    role: str,
    connector: str,
    text_only_conditional_generation_available: bool = False,
) -> str:
    """Select the role-local AFD architecture for a GLM-5.4 checkpoint.

    Attention keeps the A-side full model; FFN selects a dedicated experts-only
    shell for the active connector.  A ConditionalGeneration checkpoint keeps
    its outer architecture and maps to the explicit text-only A wrapper because
    the native multimodal wrapper constructs a vision tower.
    """
    if role not in ("attention", "ffn"):
        raise ValueError(f"Unsupported AFD role for GLM-5.4: {role!r}")
    if connector not in (CAMP2P_CONNECTOR, MEGA_CONNECTOR):
        raise ValueError(
            "GLM-5.4 AFD supports CAMP2pAFDConnector or "
            f"CAMAsyncMegaAFDConnector, got {connector!r}"
        )
    if architecture not in _GLM54_KNOWN_ARCHITECTURES:
        raise ValueError(
            f"Unsupported GLM-5.4 architecture alias: {architecture!r}"
        )

    if architecture in _GLM54_F_ALIASES:
        if role != "ffn":
            raise ValueError("GLM-5.4 FFN-only architecture requires role=ffn")
        expected_connector = _GLM54_F_ALIASES[architecture]
        if connector != expected_connector:
            raise ValueError(
                f"GLM-5.4 {architecture} requires {expected_connector}, "
                f"got {connector!r}"
            )
        return architecture

    if role == "ffn":
        return (
            GLM54_SYNC_FFN_ARCHITECTURE
            if connector == CAMP2P_CONNECTOR
            else GLM54_MEGA_FFN_ARCHITECTURE
        )

    if architecture == GLM54_CAUSAL_LM_ARCHITECTURE:
        return GLM54_AFD_CAUSAL_LM_ARCHITECTURE
    if architecture == GLM54_AFD_CAUSAL_LM_ARCHITECTURE:
        return architecture
    if architecture in (
        GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
        GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
    ):
        if not text_only_conditional_generation_available:
            raise ValueError(
                "GLM-5.4 ConditionalGeneration requires an explicit text-only "
                "AFD wrapper; it is not implemented"
            )
        return GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE
    raise ValueError(f"Unsupported GLM-5.4 architecture: {architecture!r}")


def _glm54_architecture_of(model_config: _ModelConfig) -> str | None:
    for architecture in model_config.hf_config.architectures:
        if architecture in _GLM54_KNOWN_ARCHITECTURES:
            return architecture
    return None


def _resolve_native_architecture(
    architecture: str,
    model_config: _ModelConfig,
    native_architecture: str | None,
) -> str:
    marker = getattr(model_config.hf_config, _NATIVE_ARCHITECTURE_MARKER, None)
    if marker is not None and marker not in _GLM54_NATIVE_ARCHITECTURES:
        raise ValueError(f"Invalid stored GLM-5.4 native architecture: {marker!r}")

    if architecture in _GLM54_NATIVE_ARCHITECTURES:
        if native_architecture is not None and native_architecture != architecture:
            raise ValueError(
                "GLM-5.4 native_architecture conflicts with the input "
                f"architecture {architecture!r}"
            )
        if marker is not None and marker != architecture:
            raise ValueError(
                "GLM-5.4 stored native architecture conflicts with the input "
                f"architecture {architecture!r}"
            )
        return architecture

    if native_architecture is not None:
        if native_architecture not in _GLM54_NATIVE_ARCHITECTURES:
            raise ValueError(
                f"Invalid GLM-5.4 native_architecture: {native_architecture!r}"
            )
        if marker is not None and marker != native_architecture:
            raise ValueError(
                "GLM-5.4 native_architecture conflicts with the stored marker"
            )
        return native_architecture

    if marker is not None:
        return marker

    inferred = native_glm54_architecture(architecture)
    if inferred is not None:
        return inferred

    raise ValueError(
        "GLM-5.4 FFN-only alias requires the source native_architecture "
        "or a stored native marker"
    )


def normalize_glm54_model_config(
    model_config: _ModelConfigT,
    *,
    role: str,
    connector: str,
    verify_and_update: Callable[[_ModelConfigT], None],
    text_only_conditional_generation_available: bool = False,
    native_architecture: str | None = None,
) -> _ModelConfigT:
    """Normalize native GLM config before applying the role-local AFD alias.

    Non-GLM configurations are returned untouched.  For GLM, the native
    verifier runs on a private copy with the native architecture restored,
    even when the input is already an AFD alias; the alias is written only
    after normalization.  The native source identity is stored on the private
    copy because an F-only alias cannot recover whether its checkpoint was a
    CausalLM or ConditionalGeneration.  The copy preserves the outer/text
    config identity relationship of the source.
    """
    architecture = _glm54_architecture_of(model_config)
    if architecture is None:
        return model_config

    target = select_glm54_architecture(
        architecture,
        role=role,
        connector=connector,
        text_only_conditional_generation_available=(
            text_only_conditional_generation_available
        ),
    )
    native_source = _resolve_native_architecture(
        architecture, model_config, native_architecture
    )
    mapped = deepcopy(model_config)
    mapped.hf_config.architectures = [native_source]
    verify_and_update(mapped)
    mapped.hf_config.architectures = [target]
    setattr(mapped.hf_config, _NATIVE_ARCHITECTURE_MARKER, native_source)
    return mapped


__all__ = [
    "GLM54_AFD_CAUSAL_LM_ARCHITECTURE",
    "GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE",
    "GLM54_CAUSAL_LM_ARCHITECTURE",
    "GLM54_CONDITIONAL_GENERATION_ARCHITECTURE",
    "GLM54_MEGA_FFN_ARCHITECTURE",
    "GLM54_SYNC_FFN_ARCHITECTURE",
    "native_glm54_architecture",
    "normalize_glm54_model_config",
    "select_glm54_architecture",
]
