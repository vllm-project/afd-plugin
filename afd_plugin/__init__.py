# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: vLLM AFD plugin: Attention-FFN Disaggregation support.
# Create: 2026-05-15
# Note: Plugin registration installs the AFD model aliases.
# History: 2026-05-15 create
"""vLLM AFD plugin: Attention-FFN Disaggregation support."""

from __future__ import annotations

import importlib.util
import logging
import multiprocessing
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from afd_plugin.compat.npu.ops import (
    prepare_afd_a3_vendor,
    prepare_afd_ascend950_vendor,
)
from afd_plugin.config import AFDConfig, parse_afd_config, parse_optional_afd_config


def __getattr__(name: str):
    if name in {
        "AFDAttentionModelRunnerV2",
        "AFDAttentionWorker",
        "AFDFFNWorker",
        "GPUFFNModelRunner",
        "GPUFFNRoutedExpertsModelRunner",
    }:
        from afd_plugin.v1 import worker

        return getattr(worker, name)
    if name == "assert_compatible_afd_stack":
        from afd_plugin.validation import assert_compatible_afd_stack

        return assert_compatible_afd_stack
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


try:
    __version__ = version("vllm-afd-plugin")
except PackageNotFoundError:
    try:
        from setuptools_scm import get_version

        __version__ = get_version(root=str(Path(__file__).resolve().parents[1]))
    except (ImportError, LookupError):
        __version__ = "0.0.0+unknown"


_logger = logging.getLogger(__name__)
_registered = False


def _force_spawn_multiprocessing_if_requested() -> None:
    """Pin Python's default context for the A3 Python 3.12 runtime.

    ``VLLM_WORKER_MULTIPROC_METHOD`` controls vLLM's explicit context only.
    Some NPU runtime helpers use Python's default context and otherwise retain
    the task's inherited ``forkserver`` setting, which cannot restore the
    signal-handler state in this environment.  Keep the override opt-in so it
    remains isolated to the affected CAM async recipe.
    """
    if os.environ.get("AFD_FORCE_SPAWN_MULTIPROCESSING") != "1":
        return
    multiprocessing.set_start_method("spawn", force=True)

    # A few optional runtime helpers request ``forkserver`` explicitly instead
    # of consulting the default start method.  On the A3 Python 3.12 image the
    # forkserver cannot restore its inherited signal-handler state, so every
    # child it starts exits before running user code.  Keep this narrowly
    # opt-in with the recipe environment variable above: callers requesting a
    # forkserver receive the equivalent spawn context instead.
    contexts = cast(Any, multiprocessing.context)._concrete_contexts
    contexts["forkserver"] = contexts["spawn"]

    # TE Fusion keeps a module reference to ``multiprocessing`` and calls its
    # public ``get_context("forkserver")`` API directly inside each model
    # worker.  Replacing the registry alone is not sufficient for all Python
    # 3.12 context instances, so redirect that explicit request as well.
    multiprocessing_module = cast(Any, multiprocessing)
    if not getattr(multiprocessing_module, "_afd_spawn_context_redirect", False):
        original_get_context = multiprocessing.get_context

        def get_spawn_context(method: str | None = None):
            if method == "forkserver":
                method = "spawn"
            return original_get_context(method)

        multiprocessing.get_context = get_spawn_context
        multiprocessing_module._afd_spawn_context_redirect = True


# vLLM model workers import the configured worker class directly in spawned
# child interpreters; they do not invoke the general-plugin entry point below.
# Apply the opt-in setting at package import time so it is also in effect before
# Ascend TE Fusion initializes its compilation workers.
_force_spawn_multiprocessing_if_requested()

_DEEPSEEK_MODEL_REGISTRATIONS = {
    "DeepseekForCausalLM": (
        "afd_plugin.model_executor.models.deepseek_v2:AFDDeepseekForCausalLM"
    ),
    "DeepseekV2ForCausalLM": (
        "afd_plugin.model_executor.models.deepseek_v2:AFDDeepseekV2ForCausalLM"
    ),
    "DeepseekV2RoutedExperts": (
        "afd_plugin.model_executor.models.deepseek_v2:AFDDeepseekV2RoutedExperts"
    ),
    "DeepseekV3ForCausalLM": (
        "afd_plugin.model_executor.models.deepseek_v2:AFDDeepseekV3ForCausalLM"
    ),
    "DeepseekV32ForCausalLM": (
        "afd_plugin.model_executor.models.deepseek_v2:AFDDeepseekV3ForCausalLM"
    ),
    "DeepseekV4ForCausalLM": (
        "afd_plugin.model_executor.models.npu.deepseek_v4:AFDDeepseekV4ForCausalLM"
        if importlib.util.find_spec("torch_npu") is not None
        else "afd_plugin.model_executor.models.deepseek_v4:AFDDeepseekV4ForCausalLM"
    ),
    # As for DeepSeek-V4, Ascend hosts get the NPU adapter and the others the
    # CUDA DeepEP M2N adapter.
    "DeepseekV41ForCausalLM": (
        "afd_plugin.model_executor.models.npu.deepseek_v41:AFDDeepseekV41ForCausalLM"
        if importlib.util.find_spec("torch_npu") is not None
        else "afd_plugin.model_executor.models.deepseek_v41:AFDDeepseekV41ForCausalLM"
    ),
    "DeepseekV41RoutedExperts": (
        "afd_plugin.model_executor.models.deepseek_v41:AFDDeepseekV41RoutedExperts"
    ),
    "DSparkDraftModel": (
        "afd_plugin.model_executor.models.npu.deepseek_v4_dspark:"
        "AFDDSparkDeepseekV4ForCausalLM"
    ),
    # CUDA follows native vLLM, which serves GLM-5.x with the NVIDIA DSA model;
    # NPU keeps the DeepSeek V2-derived wrapper.
    "GlmMoeDsaForCausalLM": (
        "afd_plugin.model_executor.models.deepseek_v2:AFDGlmMoeDsaForCausalLM"
        if importlib.util.find_spec("torch_npu") is not None
        else "afd_plugin.model_executor.models.deepseek_v32:AFDGlmMoeDsaForCausalLM"
    ),
    # FFN-only GLM-5.x model for routed-experts connectors (CUDA only; the
    # routed-experts architecture map applies to CUDA).
    "GlmMoeDsaRoutedExperts": (
        "afd_plugin.model_executor.models.deepseek_v32:AFDGlmMoeDsaRoutedExperts"
    ),
}

_QWEN_MODEL_REGISTRATIONS = {
    "Qwen3MoeForCausalLM": (
        "afd_plugin.model_executor.models.qwen3_moe:AFDQwen3MoeForCausalLM"
    ),
    "Qwen3MoeRoutedExperts": (
        "afd_plugin.model_executor.models.qwen3_moe:AFDQwen3MoeRoutedExperts"
    ),
}

_GEMMA4_MODEL_REGISTRATIONS = {
    "Gemma4ForCausalLM": (
        "afd_plugin.model_executor.models.gemma4:AFDGemma4ForCausalLM"
    ),
    "Gemma4RoutedExperts": (
        "afd_plugin.model_executor.models.gemma4:AFDGemma4RoutedExperts"
    ),
}

_QWEN3_5_MODEL_REGISTRATIONS = MappingProxyType(
    {
        "Qwen3_5MoeForConditionalGeneration": (
            "afd_plugin.model_executor.models.qwen3_5:AFDQwen3_5MoeForConditionalGeneration"
        ),
        "Qwen3_5MoeRoutedExperts": (
            "afd_plugin.model_executor.models.qwen3_5:AFDQwen3_5MoeRoutedExperts"
        ),
    }
)

_MODEL_REGISTRATIONS = MappingProxyType(
    {
        **_DEEPSEEK_MODEL_REGISTRATIONS,
        **_GEMMA4_MODEL_REGISTRATIONS,
        **_QWEN_MODEL_REGISTRATIONS,
        **_QWEN3_5_MODEL_REGISTRATIONS,
    }
)

_GLM54_MODEL_REGISTRATIONS = MappingProxyType(
    {
        "AFDGlmLoopForCausalLM": (
            "afd_plugin.model_executor.models.npu.glm54_a:AFDGlm54ForCausalLM"
        ),
        "AFDGlm54SyncFFN": (
            "afd_plugin.model_executor.models.npu.glm54:AFDGlm54SyncFFN"
        ),
        "AFDGlm54MegaFFN": (
            "afd_plugin.model_executor.models.npu.glm54_mega:AFDGlm54MegaFFN"
        ),
        "AFDGlm54TextOnlyConditionalGeneration": (
            "afd_plugin.model_executor.models.npu.glm54_a:"
            "AFDGlm54TextOnlyConditionalGeneration"
        ),
    }
)


def register_afd_ascend_ops() -> None:
    """Order A3 vendors for native Prefill without registering AFD models."""
    plugins = os.environ.get("VLLM_PLUGINS", "").split(",")
    if "afd_ascend_ops" in plugins and "afd" not in plugins:
        prepare_afd_a3_vendor()


def register_afd() -> None:
    """Entry point for ``vllm.general_plugins``.

    Perform plugin runtime registration when vLLM is available. Importing this
    package or calling this function remains safe without vLLM installed, which
    keeps local CPU smoke tests useful on non-CUDA machines.
    """

    global _registered
    if _registered:
        _logger.debug("AFD plugin: register_afd() already completed")
        return

    _force_spawn_multiprocessing_if_requested()
    _logger.debug("AFD plugin: register_afd() called")
    if importlib.util.find_spec("vllm") is None:
        _logger.debug("AFD plugin: vLLM not found, skipping runtime registration")
        _registered = True
        return

    # CANN can resolve native operators during platform initialization. Make
    # the private A5 vendor visible before any of the runtime patch imports.
    prepare_afd_ascend950_vendor()

    from vllm.platforms import current_platform

    device_type = current_platform.device_type
    if device_type == "npu" and multiprocessing.parent_process() is not None:
        # Spawned workers register platform kernels before resolving worker_cls.
        prepare_afd_a3_vendor(inherited=True)

    try:
        from afd_plugin.compat.vllm import assert_vllm_version_supported

        assert_vllm_version_supported(strict=False)
    except Exception:
        _logger.debug(
            "AFD plugin: vLLM version check could not be completed",
            exc_info=True,
        )

    try:
        if device_type == "npu":
            import afd_plugin.compat.patches.async_dp_engine  # noqa: F401
            import afd_plugin.compat.patches.async_dp_forward_context  # noqa: F401

        import afd_plugin.compat.patches.config_validation  # noqa: F401
        import afd_plugin.compat.patches.engine_core  # noqa: F401
    except Exception:
        _logger.debug(
            "AFD plugin: compatibility patches could not be applied",
            exc_info=True,
        )

    from afd_plugin.model_executor.routing_simulator import (
        register_afd_balanced_routing_strategy,
    )

    register_afd_balanced_routing_strategy()

    try:
        from afd_plugin.v1.worker.dbo import register_dbo_yield_custom_op

        register_dbo_yield_custom_op()
    except Exception:
        _logger.debug(
            "AFD plugin: DBO yield custom op could not be registered",
            exc_info=True,
        )

    # EngineCore constructs Ascend schedulers before handshake revalidation or
    # AFD worker startup. Install the namespace factory at plugin registration
    # so direct scheduler calls and already imported aliases accept AFD settings.
    if device_type == "npu":
        from afd_plugin.compat.patches.npu.ascend_config import (
            apply_afd_ascend_config_patch,
        )

        apply_afd_ascend_config_patch()
        try:
            from afd_plugin.compat.patches.npu.glm54_config import (
                register_glm54_model_configs,
            )
        except ImportError:
            _logger.debug(
                "AFD plugin: GLM-5.4 config registration skipped",
                exc_info=True,
            )
        else:
            register_glm54_model_configs()

    from vllm.model_executor.models import ModelRegistry

    for model_arch, model_cls in _MODEL_REGISTRATIONS.items():
        ModelRegistry.register_model(f"AFD{model_arch}", model_cls)
    if device_type == "npu":
        for model_alias, model_cls in _GLM54_MODEL_REGISTRATIONS.items():
            ModelRegistry.register_model(model_alias, model_cls)

    _registered = True


__all__ = [
    "AFDConfig",
    "AFDAttentionModelRunnerV2",
    "AFDAttentionWorker",
    "AFDFFNWorker",
    "GPUFFNModelRunner",
    "GPUFFNRoutedExpertsModelRunner",
    "assert_compatible_afd_stack",
    "parse_afd_config",
    "parse_optional_afd_config",
    "__version__",
    "_DEEPSEEK_MODEL_REGISTRATIONS",
    "_GEMMA4_MODEL_REGISTRATIONS",
    "_GLM54_MODEL_REGISTRATIONS",
    "_MODEL_REGISTRATIONS",
    "_QWEN_MODEL_REGISTRATIONS",
    "_QWEN3_5_MODEL_REGISTRATIONS",
    "register_afd",
    "register_afd_ascend_ops",
]
