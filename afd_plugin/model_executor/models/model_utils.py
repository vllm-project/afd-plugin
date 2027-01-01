# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Shared AFD model configuration helpers and the AFD runner hook contract."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Final, Literal

from afd_plugin import (
    _MODEL_REGISTRATIONS,
    _QWEN3_5_MODEL_REGISTRATIONS,
)
from afd_plugin.config import AFD_ASYNC_CONNECTOR, parse_afd_config

if TYPE_CHECKING:
    import torch
    from torch import nn
    from vllm.config import ModelConfig, SpeculativeConfig, VllmConfig


_ROUTED_EXPERTS_MODEL_ARCHITECTURES: Final[dict[str, str]] = {
    "DeepseekV2ForCausalLM": "AFDDeepseekV2RoutedExperts",
    "DeepseekV41ForCausalLM": "AFDDeepseekV41RoutedExperts",
    "Gemma4ForCausalLM": "AFDGemma4RoutedExperts",
    "Qwen3MoeForCausalLM": "AFDQwen3MoeRoutedExperts",
    "Qwen3_5MoeForConditionalGeneration": "AFDQwen3_5MoeRoutedExperts",
    "GlmMoeDsaForCausalLM": "AFDGlmMoeDsaRoutedExperts",
}

# vLLM's architecture for DeepSeek-V4.1's own DSpark drafter, which the
# checkpoint ships.
V41_DSPARK_DRAFT_ARCHITECTURE: Final = "DSparkV41DraftModel"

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


def has_v41_dspark_drafter(speculative_config: SpeculativeConfig | None) -> bool:
    """Whether DSpark runs with the drafter of the DeepSeek-V4.1 target checkpoint."""
    if speculative_config is None or not speculative_config.use_dspark():
        return False
    draft = speculative_config.draft_model_config
    target = speculative_config.target_model_config
    # vLLM names this architecture after the target's model type, also for a
    # draft that the speculative config loads from another model or revision.
    return (
        V41_DSPARK_DRAFT_ARCHITECTURE in (draft.hf_config.architectures or ())
        and draft.model == target.model
        and draft.revision == target.revision
    )


def has_gemma4_mtp_drafter(speculative_config: SpeculativeConfig | None) -> bool:
    """Whether speculative decoding runs with the Gemma 4 MTP assistant."""
    from vllm.v1.worker.gpu.spec_decode.gemma4.config import Gemma4MTPSpeculatorConfig

    return speculative_config is not None and isinstance(
        speculative_config.speculator_config, Gemma4MTPSpeculatorConfig
    )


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
        # Preflight accepts the AFD alias too, so resolve both spellings alike.
        native_arch = model_arch.removeprefix("AFD")
        if native_arch in _QWEN3_5_MODEL_REGISTRATIONS and device_type != "cuda":
            raise ValueError(
                "AFD Qwen3.5/3.6 supports CUDA execution only; "
                f"got device_type={device_type!r}",
            )
        if native_arch in _MODEL_REGISTRATIONS:
            if native_arch == "DSparkDraftModel" and device_type != "npu":
                raise ValueError("AFD DSpark currently supports only the NPU backend")
            # deepcopy preserves aliasing within the copied object graph, so
            # the pure-text identity hf_text_config is hf_config is retained
            # automatically. vLLM Ascend uses that identity to distinguish
            # text models from multimodal models.
            afd_model_config = deepcopy(model_config)
            routed_architecture = (
                _ROUTED_EXPERTS_MODEL_ARCHITECTURES.get(native_arch)
                if routed_experts_connector and device_type == "cuda"
                else None
            )
            afd_model_config.hf_config.architectures = [
                routed_architecture or f"AFD{native_arch}"
            ]
            return afd_model_config
    return model_config


def configure_afd_dspark(vllm_config: VllmConfig) -> None:
    """Resolve the native DSpark config through the role-local AFD model."""
    speculative = vllm_config.speculative_config
    if speculative is not None and speculative.method == "dspark":
        if parse_afd_config(vllm_config).connector != AFD_ASYNC_CONNECTOR:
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
        for field, target_value, draft_value in schemas:
            if target_value != draft_value:
                raise ValueError(
                    f"DSpark CAM transport {field} mismatch: "
                    f"target={target_value}, draft={draft_value}"
                )
        speculative.draft_model_config = get_afd_model_config(
            speculative.draft_model_config, device_type="npu"
        )


class AFDModelHooks:
    """Inner-model half of the AFD runner contract.

    Mixed into the AFD inner model, the class that owns ``self.layers`` and is
    reached through ``AFDCausalLMHooks.afd_inner_model()``. It holds the hooks
    every AFD adapter serves on ``ModelRunner.get_model()``:

    * ``compute_ffn_output`` runs one layer's FFN stage on the Ascend FFN role.
    * ``get_experts_layer_indices`` lists the MoE layers.

    Models keep only the hooks whose logic is model specific, plus the optional
    class flags the Ascend FFN runner reads (``afd_requires_input_ids`` and
    ``afd_requires_attention_routing`` on the outer mixin).
    """

    layers: nn.ModuleList

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        **ffn_inputs: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run one layer's FFN stage, forwarding transport tensors unchanged.

        The runner adds ``topk_ids``/``topk_weights`` (Attention-side routing,
        plus ``activation_scale`` for MXFP8 payloads) only when the model asks
        for them; the layer validates its own payload.
        """
        return self.layers[layer_idx].compute_ffn_output(hidden_states, **ffn_inputs)

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        """Return the MoE layer indices; every AFD model overrides this."""
        raise NotImplementedError("AFD model must declare its MoE layer inventory")


class AFDCausalLMHooks:
    """Outer-model half of the AFD runner contract.

    Mixed into the class returned by ``ModelRunner.get_model()``. Every hook
    forwards to the inner AFD model from ``afd_inner_model()``, so subclasses
    override only ``afd_inner_model`` (multimodal wrappers) and the two
    transport flags.
    """

    # Runners read these directly; a model that needs the transport to carry a
    # tensor overrides them.
    afd_requires_input_ids: bool = False
    afd_requires_attention_routing: bool = False

    model: AFDModelHooks

    def afd_inner_model(self) -> AFDModelHooks:
        """Return the inner AFD model; multimodal wrappers return the text one."""
        return self.model

    def compute_ffn_output(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        **ffn_inputs: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.afd_inner_model().compute_ffn_output(
            hidden_states,
            layer_idx,
            **ffn_inputs,
        )

    def get_experts_layer_indices(self) -> tuple[int, ...]:
        return self.afd_inner_model().get_experts_layer_indices()
