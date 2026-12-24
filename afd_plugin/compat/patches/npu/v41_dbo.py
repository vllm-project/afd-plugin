# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Admission and API teardown for eager V4.1 AFD on vLLM 0.34.0."""

from __future__ import annotations

import os
from copy import copy
from typing import TYPE_CHECKING

from afd_plugin.compat.vllm import is_target_vllm_compatible, is_vllm_version_supported
from afd_plugin.config import (
    AFD_ASYNC_CONNECTOR,
    AFDConfig,
    parse_afd_config,
    parse_optional_afd_config,
)
from afd_plugin.config_utils import (
    cam_dynamic_quant,
    cam_version,
)
from afd_plugin.distributed.cam_v2_pd import (
    cam_v2_pd_placement,
    uses_shared_engram,
)

if TYPE_CHECKING:
    from asyncio import Task

    from vllm.config import VllmConfig
    from vllm.v1.engine.output_processor import OutputProcessor

_V41_ARCHITECTURES = ("DeepseekV41ForCausalLM", "AFDDeepseekV41ForCausalLM")
_UBATCHES = 2
_DRAIN_CHECK_SECONDS = 0.01


def is_v41_attention(config: VllmConfig | None) -> bool:
    if (
        config is None
        or getattr(getattr(config, "model_config", None), "architecture", None)
        not in _V41_ARCHITECTURES
    ):
        return False
    afd = parse_optional_afd_config(config, validate=False)
    return (
        afd is not None
        and afd.is_attention_server
        and afd.connector == AFD_ASYNC_CONNECTOR
    )


def uses_stable_v41_routing(config: VllmConfig) -> bool:
    """Use one local routing policy for eager V2 sources sharing an FFN."""
    if not is_v41_attention(config) or not config.model_config.enforce_eager:
        return False
    afd = parse_afd_config(config, validate=False)
    extra = afd.connector_extra_config
    return (
        afd.async_dp
        and afd.compute_gate_on_attention
        and config.speculative_config is None
        and config.parallel_config.tensor_parallel_size == 1
        and cam_version(extra, role="attention") == "v2"
        and cam_dynamic_quant(extra) == 0
        and extra.get("attention_topology", "mixed") == "mixed"
    )


def drain_before_engram_shutdown(config: VllmConfig) -> bool:
    """Keep the registered tables alive through the eager CAM V2 quiet barrier."""
    if not is_v41_attention(config) or not config.model_config.enforce_eager:
        return False
    afd = parse_afd_config(config, validate=False)
    return (
        afd.async_dp
        and config.engram_config is not None
        and config.engram_config.cpu_offload
        and cam_version(afd.connector_extra_config, role="attention") == "v2"
    )


def uses_private_engram(config: VllmConfig) -> bool:
    """Preserve an explicit rank-local table through Ascend config derivation."""
    return (
        is_v41_attention(config)
        and config.engram_config is not None
        and config.engram_config.dp_shared_memory is False
        and not config.engram_config.embedding_across_dp
        and config.parallel_config.enable_dbo
        and os.getenv("P2_V41_DBO") == "1"
    )


def uses_v41_local_replay(config: VllmConfig) -> bool:
    """V2 shared tables need no per-step DP gather, even with DBO disabled."""
    if not is_v41_attention(config):
        return False
    afd = parse_afd_config(config, validate=False)
    return (
        afd.async_dp
        and afd.compute_gate_on_attention
        and config.speculative_config is None
        and config.parallel_config.tensor_parallel_size == 1
        and cam_version(afd.connector_extra_config, role="attention") == "v2"
        and cam_dynamic_quant(afd.connector_extra_config) == 0
        and (
            uses_shared_engram(config)
            or (
                afd.ffn_compute_backend == "native"
                and config.parallel_config.data_parallel_size == 1
            )
        )
    )


def _engram_error(config: VllmConfig, afd: AFDConfig, version: str) -> str | None:
    engram = config.engram_config
    if (
        not config.model_config.hf_text_config.engram_layer_ids
        or engram is None
        or getattr(engram, "disk_offload", False)
        or engram.embedding_across_dp
    ):
        return "requires local Engram lookup without disk offload or DP gathers"
    if engram.dp_shared_memory:
        if (
            version != "v2"
            or not uses_shared_engram(config)
            or config.parallel_config.data_parallel_size <= 1
        ):
            return "shared Engram requires CAM V2 and CPU offload across local DPs"
    elif not uses_private_engram(config) or afd.ffn_compute_backend != "mega_ffn":
        return "rank-local Engram requires the opt-in persistent MegaFFN path"
    return None


def _transport_error(config: VllmConfig, afd: AFDConfig) -> str | None:
    extra = afd.connector_extra_config
    parallel = config.parallel_config
    spec = config.speculative_config
    version = cam_version(extra, role="attention")
    placement = cam_v2_pd_placement(config, afd)
    ranks = placement.local_ranks if placement else afd.num_attention_ranks
    if (
        not afd.async_dp
        or not afd.compute_gate_on_attention
        or ranks != parallel.data_parallel_size * parallel.prefill_context_parallel_size
        or (placement is None and parallel.prefill_context_parallel_size != 1)
        or (
            afd.ffn_compute_backend == "mega_ffn"
            and afd.mega_ffn_execution_mode != "persistent"
        )
    ):
        return "incompatible local Attention ranks, gating or FFN execution mode"
    if error := _engram_error(config, afd, version):
        return error
    if cam_dynamic_quant(extra) != 0:
        return "requires BF16 dispatch"
    if spec is None:
        if not config.engram_config.dp_shared_memory and extra.get("dynamicQuant") != 0:
            return "rank-local execution requires explicit dynamicQuant=0"
    elif not (
        version == "v1"
        and getattr(spec, "method", None) == "dspark"
        and getattr(spec, "enforce_eager", False)
        and getattr(spec, "draft_model_config", None) is not None
        and config.model_config.hf_text_config.model_type
        in ("deepseek_v41", "deepseek_v41_text")
        and (parallel.data_parallel_size == 1 or not config.engram_config.cpu_offload)
    ):
        return "unsupported speculative layout for V4.1 microbatches"
    return None


def v41_ubatch_error(config: VllmConfig) -> str | None:
    """Explain a configuration conflict. Execution and teardown own their policy."""
    if not is_v41_attention(config):
        return "requires V4.1 Attention with Async CAM"
    parallel = config.parallel_config
    if not parallel.enable_dbo or parallel.num_ubatches != _UBATCHES:
        return "requires two DBO stages"
    if not (
        parallel.tensor_parallel_size
        == parallel.pipeline_parallel_size
        == parallel.decode_context_parallel_size
        == 1
    ):
        return "requires TP1, PP1 and DCP1"
    model = config.model_config
    mm = getattr(model, "multimodal_config", None)
    if (
        not model.enforce_eager
        or model.is_encoder_decoder
        or model.enable_prompt_embeds
        or (mm is None and model.supports_multimodal_inputs)
        or (
            mm is not None and (mm.get_limit_per_prompt("image") or mm.enable_mm_embeds)
        )
        or config.cache_config.enable_prefix_caching
    ):
        return "requires text-only eager execution without prefix caching"
    from vllm.platforms import current_platform

    if current_platform.device_type != "npu" or "afd" not in os.getenv(
        "VLLM_PLUGINS", ""
    ).split(","):
        return "requires the Ascend and AFD plugins"
    try:
        return _transport_error(config, parse_afd_config(config, validate=False))
    except (TypeError, ValueError) as exc:
        return str(exc)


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
    if uses_v41_local_replay(target) and v41_ubatch_error(target) is None:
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
    if v41_ubatch_error(target) is not None:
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
    if v41_ubatch_error(self) is None:
        handled = {"dual batch overlap with multimodal models"}
        if self.parallel_config.prefill_context_parallel_size > 1:
            handled.add("dual batch overlap with prefill context parallelism")
        unsupported = [reason for reason in unsupported if reason not in handled]
    # ### PATCH END
    return unsupported


def _owns_output_reader(config: VllmConfig) -> bool:
    """An async CAM client can be idle when its worker closes the IPC socket."""
    afd = parse_optional_afd_config(config, validate=False)
    return (
        afd is not None
        and afd.connector == AFD_ASYNC_CONNECTOR
        and afd.async_dp
        and config.model_config is not None
        and config.model_config.architecture in _V41_ARCHITECTURES
    )


def _retire_after_drain(handler: Task, processor: OutputProcessor) -> None:
    """Retire the async CAM reader between the last response and IPC teardown."""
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

    # ### PATCH START: registration is class-wide, reader ownership is per engine.
    config = getattr(self, "vllm_config", None)
    if config is None or not _owns_output_reader(config):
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
        elif timeout:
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
    if not _owns_output_reader(config) or not _compatible_runtime():
        return
    from vllm.v1.engine.async_llm import AsyncLLM

    if not hasattr(AsyncLLM, "_afd_original_shutdown"):
        AsyncLLM._afd_original_shutdown = AsyncLLM.shutdown
        AsyncLLM.shutdown = shutdown
