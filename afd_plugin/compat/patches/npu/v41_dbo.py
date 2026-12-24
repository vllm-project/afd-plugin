# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Admission and API teardown for eager V4.1 AFD on vLLM 0.34.0."""

from __future__ import annotations

import os
from collections.abc import Mapping
from copy import copy
from typing import TYPE_CHECKING

from afd_plugin.compat.vllm import is_target_vllm_compatible, is_vllm_version_supported
from afd_plugin.config import (
    AFD_ASYNC_CONNECTOR,
    AFDConfig,
    afd_config_from_mapping,
    parse_afd_config,
)
from afd_plugin.config_utils import cam_dynamic_quant, cam_version
from afd_plugin.distributed.cam_v2_pd import (
    CAM_V2_PD_ROLE_KEY,
    cam_v2_pd_placement,
    uses_shared_pa_engram,
)

if TYPE_CHECKING:
    from asyncio import Task

    from vllm.config import VllmConfig
    from vllm.v1.engine.output_processor import OutputProcessor

_V41_ARCHITECTURES = ("DeepseekV41ForCausalLM", "AFDDeepseekV41ForCausalLM")
_UBATCHES = 2
_DRAIN_CHECK_SECONDS = 0.01


def is_v41_attention(config: VllmConfig | None) -> bool:
    if config is None or not isinstance(config.additional_config, dict):
        return False
    afd = config.additional_config.get("afd")
    return (
        isinstance(afd, dict)
        and afd.get("role") == "attention"
        and afd.get("connector") == AFD_ASYNC_CONNECTOR
        and config.model_config is not None
        and config.model_config.architecture in _V41_ARCHITECTURES
    )


def _cam_v2_service_config(config: VllmConfig) -> AFDConfig | None:
    """All native V4.1 peers must drain before closing the PA transport."""
    if not isinstance(config.additional_config, Mapping):
        return None
    raw = config.additional_config.get("afd")
    if not isinstance(raw, Mapping):
        return None
    extra = raw.get("connector_extra_config")
    if not isinstance(extra, Mapping):
        return None
    role = extra.get(CAM_V2_PD_ROLE_KEY)
    topology = extra.get("attention_topology", "mixed")
    if (
        role not in ("pa", "da", "shared_ffn")
        or extra.get("cam_version", "v2") != "v2"
        or topology not in ("pa", "mixed")
        or (role == "da" and topology != "mixed")
    ):
        return None
    afd = afd_config_from_mapping(raw, validate=False)
    if (
        afd.connector == AFD_ASYNC_CONNECTOR
        and (afd.role, role)
        in (("attention", "pa"), ("attention", "da"), ("ffn", "shared_ffn"))
        and afd.ffn_compute_backend == "native"
        and cam_dynamic_quant(extra) == 0
        and config.model_config is not None
        and config.model_config.architecture in _V41_ARCHITECTURES
        and afd.compute_gate_on_attention
        and afd.async_dp
        and config.speculative_config is None
        and config.parallel_config.tensor_parallel_size == 1
    ):
        return afd
    return None


def is_cam_v2_pa(config: VllmConfig) -> bool:
    """PA-only always owns replay. Mixed PA opts in with DBO."""
    afd = _cam_v2_service_config(config)
    if afd is None or not afd.is_attention_server:
        return False
    extra = afd.connector_extra_config
    return extra.get(CAM_V2_PD_ROLE_KEY) == "pa" and (
        extra.get("attention_topology") == "pa" or config.parallel_config.enable_dbo
    )


def is_cam_v2_mixed_attention(config: VllmConfig) -> bool:
    """Both eager Attention roles use the same gate across the KV boundary."""
    afd = _cam_v2_service_config(config)
    return (
        afd is not None
        and afd.is_attention_server
        and config.model_config.enforce_eager
        and afd.connector_extra_config.get("attention_topology", "mixed") == "mixed"
    )


def drain_before_engram_shutdown(config: VllmConfig) -> bool:
    """Eager peers can retire CAM before unregistering large host tables."""
    afd = _cam_v2_service_config(config)
    return (
        afd is not None
        and afd.is_attention_server
        and config.model_config.enforce_eager
        and config.engram_config is not None
        and config.engram_config.cpu_offload
    )


def allows_pa_dbo(config: VllmConfig) -> bool:
    """Narrow opt-in via --enable-dbo on the text-only CAM V2 PA path."""
    afd = _cam_v2_service_config(config)
    if afd is None or not afd.is_attention_server:
        return False
    parallel = config.parallel_config
    model = config.model_config
    mm = model.multimodal_config
    # The connector counts PA and DA together. Placement validates the
    # local DP, TP and PCP dimensions against the PA source mask.
    try:
        placement = cam_v2_pd_placement(config, afd)
    except (TypeError, ValueError):
        return False
    return (
        placement is not None
        and placement.role == "pa"
        and parallel.enable_dbo
        and parallel.num_ubatches == _UBATCHES
        and model.enforce_eager
        and not model.is_encoder_decoder
        and not model.enable_prompt_embeds
        and (
            mm is None
            or (mm.get_limit_per_prompt("image") == 0 and not mm.enable_mm_embeds)
        )
        and not config.cache_config.enable_prefix_caching
        and uses_shared_pa_engram(config)
    )


def uses_private_da_engram(config: VllmConfig) -> bool:
    """Keep rank-local Engram only for an admitted CAM V2 DA."""
    if not is_v41_attention(config):
        return False
    extra = config.additional_config["afd"].get("connector_extra_config") or {}
    return (
        isinstance(extra, dict)
        and extra.get(CAM_V2_PD_ROLE_KEY) == "da"
        and allows_v41_dbo(config)
    )


def allows_v41_dbo(config: VllmConfig) -> bool:
    """Same opt-in for both vLLM guards, worker validation and model selection."""
    if os.getenv("P2_V41_DBO") != "1" or not is_v41_attention(config):
        return False
    from vllm.platforms import current_platform

    if current_platform.device_type != "npu" or "afd" not in os.getenv(
        "VLLM_PLUGINS", ""
    ).split(","):
        return False
    afd = config.additional_config["afd"]
    parallel = config.parallel_config
    model = config.model_config
    text = model.hf_text_config
    engram = config.engram_config
    spec = config.speculative_config
    extra = afd.get("connector_extra_config") or {}
    local_ranks = afd.get("num_attention_ranks")
    try:
        if cam_version(extra, role="attention") == "v2":
            placement = cam_v2_pd_placement(config, parse_afd_config(config))
            if placement is None or placement.role != "da" or spec is not None:
                return False
            local_ranks = placement.local_ranks
    except (TypeError, ValueError):
        return False
    if spec is None:
        if extra.get("dynamicQuant") != 0:
            return False
    elif not (
        getattr(spec, "method", None) == "dspark"
        and getattr(spec, "enforce_eager", False)
        and getattr(spec, "draft_model_config", None) is not None
        and text.model_type in ("deepseek_v41", "deepseek_v41_text")
        and cam_dynamic_quant(extra) == 0
        and (
            parallel.data_parallel_size == 1
            or (engram is not None and not engram.cpu_offload)
        )
    ):
        return False
    return (
        model.enforce_eager
        and not model.supports_multimodal_inputs
        and not model.is_encoder_decoder
        and not model.enable_prompt_embeds
        and not config.cache_config.enable_prefix_caching
        and bool(text.engram_layer_ids)
        and engram is not None
        and not getattr(engram, "disk_offload", False)
        and not engram.dp_shared_memory
        and not engram.embedding_across_dp
        and parallel.enable_dbo
        and parallel.num_ubatches == _UBATCHES
        and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size
        == parallel.decode_context_parallel_size
        == 1
        and local_ranks == parallel.data_parallel_size * parallel.tensor_parallel_size
        and afd.get("async_dp") is True
        and afd.get("compute_gate_on_attention") is True
        and afd.get("ffn_compute_backend") == "mega_ffn"
        and afd.get("mega_ffn_execution_mode") == "persistent"
    )


# Upstream: vllm/config/vllm.py (62d4bc3c). The guarded case already has
# explicit Engram settings. Keep all three native checks until
# upstream accepts plugin-owned Engram preparation. Signature unchanged.
def _resolve_and_verify_engram_config(self) -> None:
    from vllm.config import VllmConfig
    from vllm.config.vllm import logger

    # ### PATCH START: only the AFD runner owns this two-way partition.
    # A derived draft inherits the target's Engram settings. Validate those
    # against the target without enabling microbatching on the draft itself.
    target = self
    if allows_pa_dbo(target):
        from afd_plugin.compat.npu.runtime_config import v41_single_batch_config

        # Each child uses native Engram validation and its own replay state.
        child = v41_single_batch_config(target)
        VllmConfig._afd_original_engram(child)
        target.engram_config = child.engram_config
        return
    spec = self.speculative_config
    if (
        getattr(spec, "method", None) == "dspark"
        and self.model_config is not None
        and self.model_config is spec.draft_model_config
    ):
        target = copy(self)
        target.model_config = spec.target_model_config
    if not allows_v41_dbo(target):
        return VllmConfig._afd_original_engram(self)
    # ### PATCH END
    self.engram_config.verify_model_config(target.model_config)
    self.engram_config.resolve_dp_shared_memory(self.parallel_config)
    self.engram_config.verify_parallel_config(self.parallel_config)
    logger.info_once("Resolved Engram configuration: %s", str(self.engram_config))


# Upstream: vllm/config/vllm.py (62d4bc3c). Delegate to preserve all unrelated
# conflicts. Remove when the native check recognizes text-only V4.1 wrappers.
def _get_dbo_unsupported_features(self) -> list[str]:
    from vllm.config import VllmConfig

    unsupported = VllmConfig._afd_original_dbo_features(self)
    # ### PATCH START: the registered multimodal wrapper accepts text only here.
    if allows_pa_dbo(self):
        return [
            reason
            for reason in unsupported
            if reason
            not in (
                "dual batch overlap with multimodal models",
                "dual batch overlap with prefill context parallelism",
            )
        ]
    if allows_v41_dbo(self):
        unsupported = [
            reason
            for reason in unsupported
            if reason != "dual batch overlap with multimodal models"
        ]
    # ### PATCH END
    return unsupported


def _retire_after_drain(handler: Task, processor: OutputProcessor) -> None:
    """Retire the CAM PA reader between the last response and IPC teardown."""
    # vLLM runs shutdown in an executor. The API event loop continues to
    # process outputs while the engine manager waits for remote workers.
    loop = handler.get_loop()

    def check_drain() -> None:
        if handler.done():
            return
        if processor.has_unfinished_requests():
            loop.call_later(_DRAIN_CHECK_SECONDS, check_drain)
        else:
            handler.cancel()

    if loop.is_running():
        loop.call_soon_threadsafe(check_drain)


# Upstream: vllm/v1/engine/async_llm.py (62d4bc3c). Preserve active drains.
# Delegate other instances to preserve the installed shutdown implementation.
# Remove once native shutdown retires the idle MP reader before socket close.
def shutdown(self, timeout: float | None = None) -> None:
    from vllm.v1.engine.async_llm import (
        AsyncLLM,
        cancel_task_threadsafe,
        shutdown_prometheus,
    )

    # ### PATCH START: registration is class-wide, but DBO is per engine.
    config = getattr(self, "vllm_config", None)
    if config is None or not (
        allows_v41_dbo(config) or _cam_v2_service_config(config) is not None
    ):
        return AsyncLLM._afd_original_shutdown(self, timeout=timeout)
    # ### PATCH END
    shutdown_prometheus()
    if renderer := getattr(self, "renderer", None):
        renderer.shutdown()
    # ### PATCH START: idle clients must not interpret socket close as engine death.
    handler = getattr(self, "output_handler", None)
    processor = getattr(self, "output_processor", None)
    if handler is not None and processor is not None:
        if not processor.has_unfinished_requests():
            cancel_task_threadsafe(handler)
            handler = None
        elif timeout and _cam_v2_service_config(config) is not None:
            # A pending request still needs the reader. Cancel on the API
            # loop once its last output is published, with the original
            # post-shutdown cancellation as a fallback on abort or timeout.
            _retire_after_drain(handler, processor)
    # ### PATCH END
    if engine_core := getattr(self, "engine_core", None):
        engine_core.shutdown(timeout=timeout)
    if handler is not None:
        cancel_task_threadsafe(handler)


def _compatible_runtime() -> bool:
    # A clean checkout without the generated _version.py reports "dev".
    # The existing MXFP stack validator also verifies both pinned commits.
    import vllm

    if vllm.__version__ == "dev":
        return is_vllm_version_supported()
    return is_target_vllm_compatible(allow_missing=False)


def install_config_checks() -> None:
    if not _compatible_runtime():
        return
    from vllm.config import VllmConfig

    if not hasattr(VllmConfig, "_afd_original_engram"):
        original = VllmConfig._resolve_and_verify_engram_config
        features = VllmConfig._get_dbo_unsupported_features
        VllmConfig._afd_original_engram = original
        VllmConfig._afd_original_dbo_features = features
        VllmConfig._resolve_and_verify_engram_config = _resolve_and_verify_engram_config
        VllmConfig._get_dbo_unsupported_features = _get_dbo_unsupported_features


def install_shutdown(config: VllmConfig) -> None:
    if (
        not (allows_v41_dbo(config) or _cam_v2_service_config(config) is not None)
        or not _compatible_runtime()
    ):
        return
    from vllm.v1.engine.async_llm import AsyncLLM

    if not hasattr(AsyncLLM, "_afd_original_shutdown"):
        AsyncLLM._afd_original_shutdown = AsyncLLM.shutdown
        AsyncLLM.shutdown = shutdown
