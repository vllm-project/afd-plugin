# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-side GLM-5.4 config normalization and AFD architecture selection.

The native GLM verifier is installed by vLLM-Ascend and must run before AFD
rewrites an architecture alias.  This module keeps that ordering, the role
split, and the alias table testable without importing vLLM or vLLM-Ascend.
Registration of the aliases is wired when the model adapter lands.
"""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from copy import deepcopy
from types import ModuleType
from typing import TYPE_CHECKING, Final, Protocol, TypeVar

from afd_plugin.config import (
    CAMP2P_CONNECTOR,
    MEGA_CONNECTOR,
    parse_optional_afd_config,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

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
def is_glm54_afd_architecture(architecture: str) -> bool:
    return architecture in _GLM54_KNOWN_ARCHITECTURES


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
_GLM54_CONFIG_ARCHITECTURES: Final[tuple[str, ...]] = (
    GLM54_CAUSAL_LM_ARCHITECTURE,
    GLM54_CONDITIONAL_GENERATION_ARCHITECTURE,
    GLM54_AFD_CAUSAL_LM_ARCHITECTURE,
    GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE,
    GLM54_SYNC_FFN_ARCHITECTURE,
    GLM54_MEGA_FFN_ARCHITECTURE,
)
_GLM54_SUPPORTED_QUANTIZATION: Final[tuple[str, ...]] = (
    "fp8",
    "mxfp8",
    "modelopt_mxfp8",
    "ascend",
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
        raise ValueError(f"Unsupported GLM-5.4 architecture alias: {architecture!r}")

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


def _native_glm54_config_module() -> ModuleType:
    """Load vLLM-Ascend's GLM config module only on the target stack."""
    from vllm_ascend.models.glm54 import config

    return config


def validate_glm54_afd_common_config(
    vllm_config: VllmConfig,
    *,
    check_sequence_parallel: bool = True,
) -> None:
    """Reject AFD GLM topologies that need a different invocation contract."""
    text_config = vllm_config.model_config.hf_text_config
    if getattr(text_config, "moe_layer_freq", 1) != 1:
        raise ValueError(
            "GLM-5.4 AFD requires moe_layer_freq=1; "
            "non-contiguous MoE layers need a shared A/F layer-kind plan"
        )
    parallel_config = vllm_config.parallel_config
    if (
        check_sequence_parallel
        and parallel_config.use_sequence_parallel_moe
    ):
        raise ValueError("GLM-5.4 AFD does not support sequence-parallel MoE")
    if getattr(parallel_config, "enable_dbo", False) or getattr(
        parallel_config, "use_ubatching", False
    ):
        raise ValueError("GLM-5.4 AFD does not support DBO or micro-batching")
    if getattr(vllm_config, "speculative_config", None) is not None:
        raise ValueError(
            "GLM-5.4 AFD does not support MTP/speculative decoding in stage 1"
        )
    attention_config = getattr(vllm_config, "attention_config", None)
    if getattr(attention_config, "hisparse_config", None) is not None:
        raise ValueError("GLM-5.4 AFD does not support HiSparse in stage 1")


def validate_glm54_afd_effective_config(
    vllm_config: VllmConfig,
    *,
    role: str = "ffn",
) -> None:
    """Check constraints that are only final after platform config resolves."""
    parallel_config = vllm_config.parallel_config
    if getattr(parallel_config, "pipeline_parallel_size", 1) != 1:
        raise ValueError("GLM-5.4 currently requires PP=1")
    if getattr(parallel_config, "enable_dbo", False):
        raise ValueError("GLM-5.4 does not support DBO")

    quant_config = vllm_config.quant_config
    if (
        quant_config is not None
        and getattr(quant_config, "get_name", lambda: "")()
        not in _GLM54_SUPPORTED_QUANTIZATION
    ):
        raise ValueError("GLM-5.4 supports native FP8/MXFP8 or Ascend quantization")

    model_config = vllm_config.model_config
    dtype = getattr(model_config, "dtype", None)
    if dtype is not None:
        import torch

        if dtype != torch.bfloat16:
            raise ValueError(f"GLM-5.4 {role} requires BF16")


def validate_glm54_afd_ffn_effective_config(vllm_config: VllmConfig) -> None:
    """Compatibility wrapper for the F-side effective config check."""
    validate_glm54_afd_effective_config(vllm_config, role="ffn")


class AFDGlm54ModelConfig:
    """Config hooks registered for GLM-5.4 native and AFD architectures."""

    @staticmethod
    def verify_and_update_model_config(model_config) -> None:
        native_config = _native_glm54_config_module()
        native_config.Glm54ModelConfig.verify_and_update_model_config(model_config)

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        afd_config = parse_optional_afd_config(vllm_config, validate=False)
        native_config = _native_glm54_config_module()
        if afd_config is None:
            native_config.Glm54ModelConfig.verify_and_update_config(vllm_config)
            return

        model_config = normalize_glm54_model_config(
            vllm_config.model_config,
            role=afd_config.role,
            connector=afd_config.connector,
            verify_and_update=(
                native_config.Glm54ModelConfig.verify_and_update_model_config
            ),
            text_only_conditional_generation_available=True,
        )
        if afd_config.role in ("attention", "ffn"):
            model_config.multimodal_config = None
        vllm_config.model_config = model_config
        validate_glm54_afd_common_config(
            vllm_config,
            check_sequence_parallel=False,
        )
        if afd_config.role == "ffn":
            native_config.LoopConfig.from_hf_config(
                vllm_config.model_config.hf_text_config
            )
        else:
            native_config.Glm54ModelConfig.verify_and_update_config(vllm_config)


def register_glm54_model_configs(
    model_config_map: MutableMapping[str, type] | None = None,
) -> None:
    """Install the GLM-5.4 config hooks in the target model-config map."""
    if model_config_map is None:
        from vllm.model_executor.models.config import MODELS_CONFIG_MAP

        model_config_map = MODELS_CONFIG_MAP
    for architecture in _GLM54_CONFIG_ARCHITECTURES:
        model_config_map[architecture] = AFDGlm54ModelConfig


__all__ = [
    "AFDGlm54ModelConfig",
    "GLM54_AFD_CAUSAL_LM_ARCHITECTURE",
    "GLM54_AFD_TEXT_ONLY_CONDITIONAL_ARCHITECTURE",
    "GLM54_CAUSAL_LM_ARCHITECTURE",
    "GLM54_CONDITIONAL_GENERATION_ARCHITECTURE",
    "GLM54_MEGA_FFN_ARCHITECTURE",
    "GLM54_SYNC_FFN_ARCHITECTURE",
    "is_glm54_afd_architecture",
    "native_glm54_architecture",
    "normalize_glm54_model_config",
    "register_glm54_model_configs",
    "select_glm54_architecture",
    "validate_glm54_afd_common_config",
    "validate_glm54_afd_effective_config",
    "validate_glm54_afd_ffn_effective_config",
]
