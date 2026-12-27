# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Ascend patches for AFD async-DP engine scheduling.

This module patches:
1. ``vllm.v1.engine.core.EngineCoreProc.run_engine_core``
2. ``vllm.v1.engine.utils.launch_core_engines``

Why:
    vLLM 0.36.0's native MoE DP path uses ``DPEngineCoreProc`` and DP wave
    notifications. AFD async-DP Attention ranks are connector-driven and must
    step independently while keeping the original DP/EP topology for expert
    placement and weight loading.

How:
    For Async CAM Attention, AFD selects async-DP through
    ``additional_config["afd"]["async_dp"]``. Its MoE DP engine processes
    instantiate ``EngineCoreProc`` instead of ``DPEngineCoreProc``. The DP
    coordinator keeps publishing request counts for load balancing with wave
    coordination disabled for these ranks.
    vLLM 0.36 starts waves in ``DPEngineCoreProc.add_request``. The request
    client uses the native implementation.

Future plan:
    Remove the remaining patches when vLLM exposes an external async-DP
    scheduling hook selectable by plugin config. The copied DP-coordinator
    patches that existed for vLLM 0.26.0 were removed because vLLM absorbed
    the non-lockstep stats handling upstream (#49204, present since 0.28.0):
    the coordinator now gates lockstep timeouts and step/wave ordering on
    ``enable_wave_coordination`` itself.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Generator, Iterator
from contextlib import ExitStack, contextmanager
from types import ModuleType
from typing import TYPE_CHECKING, Any

import vllm.v1.engine.core as engine_core_module
import vllm.v1.engine.core_client as core_client_module
import vllm.v1.engine.utils as engine_utils_module
from vllm.v1.engine.core import EngineCoreProc

from afd_plugin.compat.vllm import (
    is_target_vllm_compatible as _is_target_vllm_compatible,
)
from afd_plugin.config import is_afd_async_dp, parse_optional_afd_config

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.engine.coordinator import DPCoordinator
    from vllm.v1.engine.utils import CoreEngineLaunch, EngineZmqAddresses
    from vllm.v1.executor import Executor


def _capture_native(owner: object, name: str) -> Callable[..., Any]:
    """Return vLLM's own function, also when this module is reloaded."""
    current = getattr(owner, name)
    if current.__module__ == __name__:
        return current._afd_native
    return current


_native_run_engine_core = _capture_native(EngineCoreProc, "run_engine_core")
_native_launch_core_engines = _capture_native(
    engine_utils_module, "launch_core_engines"
)


# Upstream source: vLLM v0.36.0 (770a0d5eab903ce8c34f7fd24334cb190dabae94),
# vllm/v1/engine/core.py::EngineCoreProc.run_engine_core.
# Patch reason: vLLM's MoE DP engine process uses DPEngineCoreProc, but AFD
# async Attention ranks are connector-driven and must not run DP wave logic.
# Patch functionality: for AFD async Attention configs, the native function
# builds EngineCoreProc where it names DPEngineCoreProc. Restore the DP class
# before construction so late Ascend imports can subclass it during handshakes.
# Expansion exception: only that class choice differs, so the native startup,
# signal and shutdown flow is delegated to, not copied.
# Removal plan: remove when vLLM lets a config select the engine class.
# Signature: matches upstream; no added parameters.
def run_engine_core(*args, dp_rank: int = 0, local_dp_rank: int = 0, **kwargs):
    """Launch EngineCore busy loop in background process."""
    # ### PATCH START: AFD async-DP Attention engine selection
    vllm_config = kwargs["vllm_config"]
    with ExitStack() as selection:
        if (
            _is_afd_async_attention_config(vllm_config)
            and (vllm_config.parallel_config.data_parallel_size > 1 or dp_rank > 0)
            and vllm_config.model_config.is_moe
        ):

            def start_independent_engine(*args, **kwargs) -> EngineCoreProc:
                selection.close()
                return EngineCoreProc(*args, engine_index=dp_rank, **kwargs)

            selection.enter_context(
                _scoped_attribute(
                    engine_core_module, "DPEngineCoreProc", start_independent_engine
                )
            )
        _native_run_engine_core(
            *args, dp_rank=dp_rank, local_dp_rank=local_dp_rank, **kwargs
        )
    # ### PATCH END: AFD async-DP Attention engine selection


# Upstream source: vLLM v0.36.0 (770a0d5eab903ce8c34f7fd24334cb190dabae94),
# vllm/v1/engine/utils.py::launch_core_engines.
# Patch reason: vLLM enables MoE DP wave coordination when launching DP cores,
# while AFD async-DP only needs coordinator stats.
# Patch functionality: for AFD async Attention configs, the native function
# starts its DP coordinator with wave coordination disabled. The override ends
# when native startup returns and ignores the coordinators of other launches.
# Expansion exception: only that argument differs, so the native launch flow is
# delegated to, not copied.
# Removal plan: remove when vLLM makes wave coordination configurable.
# Signature: matches upstream; no added parameters.
@contextmanager
def launch_core_engines(
    vllm_config: VllmConfig,
    executor_class: type[Executor],
    collect_stats: bool,
    addresses: EngineZmqAddresses,
) -> Generator[CoreEngineLaunch]:
    """Launch engine and DP coordinator processes as needed."""
    # ### PATCH START: AFD async-DP coordinator wave mode
    native_launch = _native_launch_core_engines(
        vllm_config, executor_class, collect_stats, addresses
    )
    with ExitStack() as stack:
        if _is_afd_async_attention_config(vllm_config):
            with _without_waves(vllm_config):
                launch = stack.enter_context(native_launch)
        else:
            launch = stack.enter_context(native_launch)
        yield launch
    # ### PATCH END: AFD async-DP coordinator wave mode


run_engine_core._afd_native = _native_run_engine_core
launch_core_engines._afd_native = _native_launch_core_engines


_coordinator_override_lock = threading.Lock()


@contextmanager
def _without_waves(vllm_config: VllmConfig) -> Iterator[None]:
    """Start this config's DP coordinator without wave coordination."""
    # Overlapping AFD launches would restore each other's override.
    with _coordinator_override_lock:
        native_coordinator = engine_utils_module.DPCoordinator

        def start(parallel_config: Any, *args: Any, **kwargs: Any) -> DPCoordinator:
            if parallel_config is vllm_config.parallel_config:
                kwargs["enable_wave_coordination"] = False
            return native_coordinator(parallel_config, *args, **kwargs)

        with _scoped_attribute(engine_utils_module, "DPCoordinator", start):
            yield


@contextmanager
def _scoped_attribute(module: ModuleType, name: str, value: object) -> Iterator[None]:
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


def _is_afd_async_attention_config(vllm_config: VllmConfig) -> bool:
    afd_config = parse_optional_afd_config(vllm_config, validate=False)
    return (
        afd_config is not None
        and is_afd_async_dp(vllm_config)
        and afd_config.role == "attention"
    )


def apply_async_dp_engine_patch() -> bool:
    """Install the async-DP patches against the current vLLM bindings.

    vLLM-Ascend installs platform patches after general plugins and also wraps
    ``EngineCoreProc.run_engine_core``. Re-applying this installer after the
    final AFD Attention config is built ensures the process target captured by
    vLLM uses AFD's async-DP entry point. The caller scopes that late install to
    AFD async Attention, so non-AFD and FFN Ascend scheduling remain untouched.
    """

    if not _is_target_vllm_compatible(allow_missing=False):
        return False

    EngineCoreProc.run_engine_core = staticmethod(run_engine_core)
    engine_utils_module.launch_core_engines = launch_core_engines
    core_client_module.launch_core_engines = launch_core_engines
    # The CLI can bind the launch function before general plugins are loaded.
    if (serve_module := sys.modules.get("vllm.entrypoints.cli.serve")) is not None:
        serve_module.launch_core_engines = launch_core_engines
    engine_core_module.logger.debug("AFD async-DP engine patch applied")
    return True


apply_async_dp_engine_patch()


__all__ = ["apply_async_dp_engine_patch"]
