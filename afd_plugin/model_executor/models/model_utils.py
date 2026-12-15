# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Utilities for AFD model configuration."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Final, Literal

from afd_plugin import _MODEL_REGISTRATIONS, _QWEN3_5_MODEL_REGISTRATIONS
from afd_plugin.config import AFD_ASYNC_CONNECTOR, parse_afd_config

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig


_ROUTED_EXPERTS_MODEL_ARCHITECTURES: Final[dict[str, str]] = {
    "DeepseekV2ForCausalLM": "AFDDeepseekV2RoutedExperts",
    "Qwen3MoeForCausalLM": "AFDQwen3MoeRoutedExperts",
}

# No PP, EPLB or SP MoE here: the GPU validator rejects them for every model.
UnsupportedFeature = Literal["speculative decoding", "LoRA"]


def reject_unsupported_features(
    vllm_config: VllmConfig, model_name: str, *unsupported: UnsupportedFeature
) -> None:
    """Reject the vLLM features a model declares unsupported, before construction."""
    if (
        "speculative decoding" in unsupported
        and vllm_config.speculative_config is not None
    ):
        raise RuntimeError(f"AFD {model_name} does not support speculative decoding")
    if "LoRA" in unsupported and vllm_config.lora_config is not None:
        raise RuntimeError(f"AFD {model_name} does not support LoRA")


def has_afd_model_registration(model_config: ModelConfig) -> bool:
    """Return whether the architecture has an AFD registration mapping."""

    return any(
        model_arch.removeprefix("AFD") in _MODEL_REGISTRATIONS
        for model_arch in model_config.hf_config.architectures
    )


def get_afd_model_config(
    model_config: ModelConfig,
    *,
    device_type: Literal["cuda", "npu"],
    routed_experts_connector: bool = False,
) -> ModelConfig:
    """Return a model config that resolves to an AFD model implementation."""

    for model_arch in model_config.hf_config.architectures:
        # Check the AFD alias too; it skips the registration lookup below.
        if (
            model_arch.removeprefix("AFD") in _QWEN3_5_MODEL_REGISTRATIONS
            and device_type != "cuda"
        ):
            raise ValueError(
                "AFD Qwen3.5/3.6 supports CUDA execution only; "
                f"got device_type={device_type!r}",
            )
        if (
            model_arch.removeprefix("AFD") == "DeepseekV41ForCausalLM"
            and device_type != "npu"
        ):
            raise ValueError("AFD DeepSeek V4.1 supports only the NPU backend")
        if model_arch in _MODEL_REGISTRATIONS:
            if model_arch == "DSparkDraftModel" and device_type != "npu":
                raise ValueError("AFD DSpark currently supports only the NPU backend")
            # deepcopy preserves aliasing within the copied object graph, so
            # the pure-text identity hf_text_config is hf_config is retained
            # automatically. vLLM Ascend uses that identity to distinguish
            # text models from multimodal models.
            afd_model_config = deepcopy(model_config)
            routed_architecture = (
                _ROUTED_EXPERTS_MODEL_ARCHITECTURES.get(model_arch)
                if routed_experts_connector and device_type == "cuda"
                else None
            )
            afd_model_config.hf_config.architectures = [
                routed_architecture or f"AFD{model_arch}"
            ]
            return afd_model_config
    return model_config


def configure_afd_dspark(vllm_config: VllmConfig) -> None:
    """Resolve the native DSpark config through the role-local AFD model."""
    speculative = vllm_config.speculative_config
    if speculative is not None and speculative.method == "dspark":
        afd = parse_afd_config(vllm_config)
        if afd.connector != AFD_ASYNC_CONNECTOR:
            raise ValueError("AFD DSpark requires CAMAsyncAFDConnector")
        target = vllm_config.model_config.hf_text_config
        draft = speculative.draft_model_config.hf_text_config
        schemas = (
            ("hidden_size", target.hidden_size, draft.hidden_size),
            (
                "num_experts_per_tok",
                target.num_experts_per_tok,
                draft.num_experts_per_tok,
            ),
            ("n_routed_experts", target.n_routed_experts, draft.n_routed_experts),
        )
        variable_layout = (
            target.model_type in ("deepseek_v41", "deepseek_v41_text")
            and (afd.num_attention_ranks, afd.num_ffn_ranks) in ((1, 1), (2, 2))
            and afd.ffn_compute_backend == "mega_ffn"
            and afd.connector_extra_config.get("dynamicQuant") == 0
            and vllm_config.model_config.enforce_eager
            and speculative.enforce_eager
        )
        for field, target_value, draft_value in schemas:
            if (
                variable_layout
                and field != "hidden_size"
                and 0 < draft_value <= target_value
            ):
                continue
            if target_value != draft_value:
                raise ValueError(
                    f"DSpark CAM transport {field} mismatch: "
                    f"target={target_value}, draft={draft_value}"
                )
        if variable_layout:
            if draft.n_routed_experts < target.num_experts_per_tok:
                raise ValueError("DSpark needs distinct draft experts for CAM padding")
            draft_config = deepcopy(speculative.draft_model_config)
            draft_config.hf_config.architectures = [
                "AFDV41DraftExperts"
                if afd.is_ffn_server
                else "AFDDeepseekV41DSparkModel"
            ]
            speculative.draft_model_config = draft_config
            return
        speculative.draft_model_config = get_afd_model_config(
            speculative.draft_model_config, device_type="npu"
        )
