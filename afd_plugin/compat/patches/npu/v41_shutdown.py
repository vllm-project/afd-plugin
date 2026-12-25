# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""V4.1 client reader and worker teardown eligibility for async CAM."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from afd_plugin.compat.vllm import is_pinned_vllm_runtime
from afd_plugin.config import (
    AFD_ASYNC_CONNECTOR,
    V41_ARCHITECTURES,
    is_v41_attention,
    parse_afd_config,
    parse_optional_afd_config,
)
from afd_plugin.config_utils import cam_version

if TYPE_CHECKING:
    from asyncio import Task

    from vllm.config import VllmConfig
    from vllm.v1.engine.output_processor import OutputProcessor

_DRAIN_CHECK_SECONDS = 0.01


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


def _owns_output_reader(config: VllmConfig) -> bool:
    """An async CAM client can be idle when its worker closes the IPC socket."""
    afd = parse_optional_afd_config(config, validate=False)
    return (
        afd is not None
        and afd.connector == AFD_ASYNC_CONNECTOR
        and afd.async_dp
        and config.model_config is not None
        and config.model_config.architecture in V41_ARCHITECTURES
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


def _cancel_output_reader(handler: Task, cancel_task_threadsafe) -> None:
    """Cancel a reader on a live loop without scheduling onto a stopped loop."""
    if handler.done():
        return
    loop = handler.get_loop()
    if loop.is_closed():
        return
    if loop.is_running():
        cancel_task_threadsafe(handler)
    else:
        # No loop code can race this synchronous cancellation. Scheduling with
        # call_soon_threadsafe would leave a pending reader behind if the loop
        # never runs again.
        handler.cancel()


# Upstream: vllm/v1/engine/async_llm.py (62d4bc3c). Preserve active drains.
# Delegate other instances to preserve the installed shutdown implementation.
# Remove once native shutdown retires the idle MP reader before socket close.
def shutdown(self, timeout: float | None = None) -> None:
    # ### PATCH START: __del__ can run after Python has disabled imports.
    runtime = self._afd_shutdown_runtime
    cancel_task_threadsafe = runtime.cancel_task_threadsafe
    shutdown_prometheus = runtime.shutdown_prometheus
    # Registration is class-wide, reader ownership is per engine.
    config = getattr(self, "vllm_config", None)
    if config is None or not _owns_output_reader(config):
        return self._afd_original_shutdown(timeout=timeout)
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
    engine_failed = False
    try:
        if engine_core := getattr(self, "engine_core", None):
            engine_core.shutdown(timeout=timeout)
    except BaseException:
        engine_failed = True
        raise
    finally:
        if handler is not None:
            try:
                _cancel_output_reader(handler, cancel_task_threadsafe)
            except BaseException:
                # EngineCore's failure is the first fault. A secondary reader
                # cancellation failure must not replace it.
                if not engine_failed:
                    raise


def install_shutdown(config: VllmConfig) -> None:
    if not _owns_output_reader(config) or not is_pinned_vllm_runtime():
        return
    runtime = import_module("vllm.v1.engine.async_llm")
    AsyncLLM = runtime.AsyncLLM

    if not hasattr(AsyncLLM, "_afd_original_shutdown"):
        AsyncLLM._afd_shutdown_runtime = runtime
        AsyncLLM._afd_original_shutdown = AsyncLLM.shutdown
        AsyncLLM.shutdown = shutdown
