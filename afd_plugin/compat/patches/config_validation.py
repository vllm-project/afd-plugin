# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Config normalization shim for AFD-owned runtime behavior.

vLLM validates dispatch/combine microbatching against a supported all2all
backend. AFD ubatching uses plugin connectors instead, so this patch only
relaxes that assertion for configs with active ``additional_config["afd"]``.
It also replaces the platform's default worker with the role-specific AFD
worker when ``worker_cls`` was left as ``"auto"``.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

import vllm.config.vllm as config_module
import vllm.engine.arg_utils as arg_utils_module
from vllm.platforms import current_platform

from afd_plugin.compat.vllm import (
    is_target_vllm_compatible as _is_target_vllm_compatible,
)
from afd_plugin.config import parse_optional_afd_config
from afd_plugin.validation import (
    MRV2_NUM_UBATCHES,
    afd_worker_qualname_for_platform_default,
    is_v41_mega_attention,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.usage.usage_lib import UsageContext

_ORIGINAL_CREATE_ENGINE_CONFIG_ATTR = "_afd_plugin_original_create_engine_config"
_ORIGINAL_VLLM_CONFIG_POST_INIT_ATTR = "_afd_plugin_original_vllm_config_post_init"
_AFD_TEMP_BACKEND = "deepep_low_latency"
_AFD_CUDA_DEFAULT_BACKEND = "allgather_reducescatter"
_original_create_engine_config: Callable[..., Any] | None = None
_original_vllm_config_post_init: Callable[..., Any] | None = None


# Upstream source: CUDA c846675a62fa5ea0a946650bfbf9dedd47b24882 and
# Ascend v0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca,
# vllm/engine/arg_utils.py::EngineArgs.create_engine_config.
# Patch reason: CUDA auto can select an NVLink all2all incompatible with
# connector-owned expert dispatch. The platform also selects a generic worker.
# Patch functionality: preserve the AFD CUDA default before ParallelConfig
# resolves auto, select the role worker, and install Ascend lifecycle hooks.
# Removal plan: remove when vLLM supports connector-owned ubatching and
# role-aware worker and child-process setup.
# Expansion exception: upstream create_engine_config is a large config builder;
# keep original-function delegation scoped to AFD config lifecycle changes.
# Signature: matches upstream; no added parameters.
def create_engine_config(
    self,
    usage_context: UsageContext | None = None,
    headless: bool = False,
) -> VllmConfig:
    """Create the VllmConfig."""

    assert _original_create_engine_config is not None
    # ### PATCH START: AFD config preflight
    worker_cls_was_auto = _uses_auto_worker_value(self.worker_cls)
    is_afd_npu = _apply_afd_npu_config_patches(self)
    resolve_afd_backend = (
        current_platform.device_type == "cuda"
        and self.all2all_backend == "auto"
        and parse_optional_afd_config(self.additional_config) is not None
    )
    # ### PATCH END: AFD config preflight
    if resolve_afd_backend:
        # ### PATCH START: AFD CUDA default all2all backend
        # Resolve the default even without DBO. The M2N FFN handshake checks
        # the concrete backend. VllmConfig validates it for DBO.
        self.all2all_backend = _AFD_CUDA_DEFAULT_BACKEND
        try:
            config = _original_create_engine_config(self, usage_context, headless)
        finally:
            self.all2all_backend = "auto"
        # ### PATCH END: AFD CUDA default all2all backend
    else:
        config = _original_create_engine_config(self, usage_context, headless)

    # ### PATCH START: AFD post-config setup
    if worker_cls_was_auto:
        _select_afd_worker_for_auto(config)
    # Preserve the actual backend before serializing the child config.
    if is_afd_npu:
        from afd_plugin.compat.npu import fix_all2all_backend_for_afd

        fix_all2all_backend_for_afd(config)
    # Ascend platform initialization wraps EngineCoreProc.run_engine_core after
    # general plugins load. Finalize AFD Attention scheduling and the early
    # child config binding before vLLM captures the subprocess target.
    if current_platform.device_type == "npu":
        from afd_plugin.compat.npu import (
            apply_afd_ascend_engine_core_config_patch_if_needed,
            apply_afd_async_dp_engine_patch_if_needed,
        )

        apply_afd_async_dp_engine_patch_if_needed(config)
        apply_afd_ascend_engine_core_config_patch_if_needed(config)
    # ### PATCH END: AFD post-config setup
    return config


# Upstream source: CUDA c846675a62fa5ea0a946650bfbf9dedd47b24882 and
# Ascend v0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca,
# vllm/config/vllm.py::VllmConfig.__post_init__.
# Patch reason: native dispatch/combine DBO validation runs both during config
# construction and during the EngineCore handshake. AFD owns expert dispatch.
# Patch functionality: select two CUDA workspaces for AFD microbatches,
# reject all-reduce overlap, and expose a supported backend during validation.
# Remove the workspace normalization when Worker also uses use_ubatching.
# NPU platform normalization sees the real backend, including cached Ascend
# config revalidation, so SP graph filtering cannot observe temporary DeepEP.
# Install Ascend patches before fresh child-process validation, even in eager mode.
# V4.1 Mega Attention validates Engram against a single-batch config. For eager
# text-only DBO it filters the native PCP and multimodal DBO rejection reasons.
# Expansion exception: upstream VllmConfig.__post_init__ is a large validation
# pipeline; delegate to it with the overrides scoped to this validation call.
# Removal plan: remove the backend bypass when vLLM accepts connector-owned
# ubatching, and the V4.1 overrides when upstream validates Engram and text-only
# PCP with DBO natively.
# Signature: matches upstream; no added parameters.
def __post_init__(self):
    """Verify configs are valid & consistent with each other."""

    assert _original_vllm_config_post_init is not None
    # ### PATCH START: native CUDA workspace ownership for both AFD stages
    # Worker allocates per-stage scratch only for enable_dbo. The graph
    # manager also splits batches when only --ubatch-size 2 was requested.
    if (
        current_platform.device_type == "cuda"
        and self.parallel_config.ubatch_size == MRV2_NUM_UBATCHES
        and parse_optional_afd_config(self) is not None
    ):
        self.parallel_config.enable_dbo = True
    # ### PATCH END: native CUDA workspace ownership for both AFD stages

    # ### PATCH START: AFD child-process Ascend config ordering
    is_afd_npu = _apply_afd_npu_config_patches(self)
    # ### PATCH END: AFD child-process Ascend config ordering

    # ### PATCH START: V4.1 Mega Engram and text-only DBO revalidation
    with ExitStack() as stack:
        if (
            is_afd_npu
            and self.parallel_config.use_ubatching
            and is_v41_mega_attention(self, parse_optional_afd_config(self))
        ):
            from afd_plugin.compat.npu.runtime_config import v41_single_batch_config

            def resolve_engram():
                from vllm.config import EngramConfig

                child = v41_single_batch_config(self)
                # Ascend supplies this default later via a class-level call.
                if child.engram_config is None and getattr(
                    child.model_config.hf_text_config, "engram_layer_ids", None
                ):
                    child.engram_config = EngramConfig()
                type(self)._resolve_and_verify_engram_config(child)
                self.engram_config = child.engram_config

            self._resolve_and_verify_engram_config = resolve_engram
            stack.callback(delattr, self, "_resolve_and_verify_engram_config")

            # AFD partitions each microbatch across PCP ranks. Upstream also
            # checks for the vision tower even when all image inputs are disabled.
            model = self.model_config
            mm = model.multimodal_config
            text_only = mm is None or (
                mm.get_limit_per_prompt("image") == 0 and not mm.enable_mm_embeds
            )
            if model.enforce_eager and text_only and not model.is_encoder_decoder:
                native_dbo_checks = self._get_dbo_unsupported_features

                def get_dbo_unsupported_features() -> list[str]:
                    supported = (
                        "dual batch overlap with prefill context parallelism",
                        "dual batch overlap with multimodal models",
                    )
                    return [
                        reason
                        for reason in native_dbo_checks()
                        if reason not in supported
                    ]

                self._get_dbo_unsupported_features = get_dbo_unsupported_features
                stack.callback(delattr, self, "_get_dbo_unsupported_features")
        return _validate_backend(self, is_afd_npu)
    # ### PATCH END: V4.1 Mega Engram and text-only DBO revalidation


def _validate_backend(self, is_afd_npu):
    if not _should_relax_vllm_config_backend(self):
        return _original_vllm_config_post_init(self)

    # ### PATCH START: AFD ubatching backend validation
    parallel_config = self.parallel_config
    original_backend = parallel_config.all2all_backend
    if is_afd_npu:
        from afd_plugin.compat.patches.npu.ascend_platform import (
            AFDAll2AllValidation,
        )

        self._afd_all2all_validation = AFDAll2AllValidation(original_backend)
    parallel_config.all2all_backend = _AFD_TEMP_BACKEND
    try:
        result = _original_vllm_config_post_init(self)
        if is_afd_npu:
            original_backend = self._afd_all2all_validation.backend
    finally:
        parallel_config.all2all_backend = original_backend
        if is_afd_npu:
            del self._afd_all2all_validation
        elif current_platform.device_type == "cuda":
            # The native validation copies the temporary backend to the EP
            # draft. Both configs share one communicator, including on retry.
            self._sync_draft_all2all_backend()
    # ### PATCH END: AFD ubatching backend validation
    return result


def _apply_afd_npu_config_patches(config: EngineArgs | VllmConfig) -> bool:
    if parse_optional_afd_config(config.additional_config) is None:
        return False

    if current_platform.device_type != "npu":
        return False

    from afd_plugin.compat.npu import apply_afd_ascend_config_patch_if_needed

    apply_afd_ascend_config_patch_if_needed()
    return True


def _uses_auto_worker_value(worker_cls: str | type[Any]) -> bool:
    return isinstance(worker_cls, str) and worker_cls.strip() == "auto"


def _select_afd_worker_for_auto(vllm_config: VllmConfig) -> None:
    afd_config = parse_optional_afd_config(vllm_config)
    if afd_config is None:
        return

    platform_worker_qualname = vllm_config.parallel_config.worker_cls
    if not isinstance(platform_worker_qualname, str):
        raise ValueError(
            "platform worker_cls must be a qualname string before AFD automatic "
            f"selection, got {type(platform_worker_qualname).__name__}",
        )
    vllm_config.parallel_config.worker_cls = afd_worker_qualname_for_platform_default(
        afd_config.role,
        platform_worker_qualname,
        is_cuda=current_platform.is_cuda(),
        device_type=current_platform.device_type,
    )


def _should_relax_vllm_config_backend(vllm_config: VllmConfig) -> bool:
    if not _is_target_vllm_compatible():
        return False
    if parse_optional_afd_config(vllm_config) is None:
        return False

    parallel_config = vllm_config.parallel_config
    if not parallel_config.use_ubatching:
        return False

    backend = parallel_config.all2all_backend
    if current_platform.device_type == "cuda":
        # AFD hands off at expert dispatch and combine. All-reduce overlap
        # instead shares one workspace and runs split batches eagerly.
        if parallel_config.dbo_schedule == "all-reduce-overlap":
            raise ValueError(
                "AFD CUDA DBO requires --dbo-schedule dispatch-combine-overlap"
            )
        if backend == "mooncake_ep":
            return False
    return backend not in {
        "deepep_low_latency",
        "deepep_high_throughput",
        "nixl_ep",
    }


if _is_target_vllm_compatible():
    if not hasattr(arg_utils_module, _ORIGINAL_CREATE_ENGINE_CONFIG_ATTR):
        setattr(
            arg_utils_module,
            _ORIGINAL_CREATE_ENGINE_CONFIG_ATTR,
            arg_utils_module.EngineArgs.create_engine_config,
        )

    if not hasattr(config_module, _ORIGINAL_VLLM_CONFIG_POST_INIT_ATTR):
        setattr(
            config_module,
            _ORIGINAL_VLLM_CONFIG_POST_INIT_ATTR,
            config_module.VllmConfig.__post_init__,
        )

    _original_create_engine_config = getattr(
        arg_utils_module,
        _ORIGINAL_CREATE_ENGINE_CONFIG_ATTR,
    )
    _original_vllm_config_post_init = getattr(
        config_module,
        _ORIGINAL_VLLM_CONFIG_POST_INIT_ATTR,
    )

    arg_utils_module.EngineArgs.create_engine_config = create_engine_config
    config_module.VllmConfig.__post_init__ = __post_init__
    arg_utils_module.logger.debug("AFD config validation patch applied")


__all__: list[str] = []
