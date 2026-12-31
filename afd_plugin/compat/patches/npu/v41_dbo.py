# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Admission for eager V4.1 AFD on vLLM 0.34.0."""

from __future__ import annotations

import os
from copy import copy
from typing import TYPE_CHECKING

from afd_plugin.compat.vllm import is_pinned_vllm_runtime
from afd_plugin.config import (
    AFDConfig,
    parse_afd_config,
    uses_private_engram,
    uses_shared_engram,
)
from afd_plugin.config import is_v41_attention as is_v41_attention
from afd_plugin.config_utils import (
    cam_dynamic_quant,
    cam_version,
)
from afd_plugin.distributed.cam_v2_pd import (
    cam_v2_pd_placement,
)
from afd_plugin.execution_plan import resolve_execution_plan

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_UBATCHES = 2


def uses_private_engram_dbo(config: VllmConfig) -> bool:
    """The legacy opt-in enables stage state, never selects table storage."""
    return uses_private_engram(config) and (
        config.parallel_config.enable_dbo
        or resolve_execution_plan(config).uses_microbatch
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
    elif not uses_private_engram_dbo(config) or afd.ffn_compute_backend != "mega_ffn":
        return "rank-local Engram requires the opt-in persistent MegaFFN path"
    return None


def _transport_error(config: VllmConfig, afd: AFDConfig) -> str | None:
    # The runtime facade imports this module when registering the plugin.
    from afd_plugin.compat.npu.runtime_config import uses_shared_dspark_dbo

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
        (
            version == "v1"
            or (
                placement is not None
                and (
                    placement.role == "da"
                    or (placement.role == "pa" and uses_shared_dspark_dbo(config))
                )
                and parallel.prefill_context_parallel_size == 1
            )
        )
        and getattr(spec, "method", None) == "dspark"
        and getattr(spec, "enforce_eager", False)
        and getattr(spec, "draft_model_config", None) is not None
        and config.model_config.hf_text_config.model_type
        in ("deepseek_v41", "deepseek_v41_text")
        and (
            parallel.data_parallel_size == 1
            or not config.engram_config.cpu_offload
            or uses_shared_dspark_dbo(config)
        )
    ):
        return "unsupported speculative layout for V4.1 microbatches"
    return None


def v41_ubatch_error(config: VllmConfig) -> str | None:
    """Explain a configuration conflict. Execution and teardown own their policy."""
    if not is_v41_attention(config):
        return "requires V4.1 Attention with Async CAM"
    parallel = config.parallel_config
    try:
        plan = resolve_execution_plan(config)
    except (TypeError, ValueError) as exc:
        return str(exc)
    if plan.uses_serial_microbatch and uses_private_engram(config):
        # Serial microbatch parks two eager stages on the upstream threaded
        # NPUUBatchRunner; a rank-local Engram table has no per-stage view and
        # must not leak into that path. DBO owns its own two-way partition.
        return "rank-local Engram requires DBO, not serial microbatch"
    if not (
        plan.uses_microbatch
        and plan.num_ubatches == _UBATCHES
        and parallel.num_ubatches == _UBATCHES
    ):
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
        or (
            not bool(getattr(config.model_config, "enforce_eager", False))
            and str(
                getattr(
                    config.compilation_config.cudagraph_mode,
                    "name",
                    config.compilation_config.cudagraph_mode,
                )
                or "NONE"
            ).upper()
            not in ("NONE", "0")
        )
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
    # The NPU runtime facade imports admission during plugin registration.
    from afd_plugin.compat.npu.runtime_config import (
        uses_v41_local_replay,
        v41_single_batch_config,
    )

    if uses_v41_local_replay(target):
        # Each child uses native Engram validation and its own replay state.
        child = v41_single_batch_config(target)
        VllmConfig._afd_original_engram(child)
        target.engram_config = child.engram_config
        return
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


def install_config_checks() -> None:
    if not is_pinned_vllm_runtime():
        return
    from vllm.config import VllmConfig

    if not hasattr(VllmConfig, "_afd_original_engram"):
        original = VllmConfig._resolve_and_verify_engram_config
        features = VllmConfig._get_dbo_unsupported_features
        VllmConfig._afd_original_engram = original
        VllmConfig._afd_original_dbo_features = features
        VllmConfig._resolve_and_verify_engram_config = _resolve_and_verify_engram_config
        VllmConfig._get_dbo_unsupported_features = _get_dbo_unsupported_features
