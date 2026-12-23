# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""EngineCore compatibility patches for AFD runtime modes.

The AFD FFN side runs as a connector daemon, not as a normal request-scheduling
EngineCore. After constructing the model executor, FFN EngineCore
initialization returns before KV cache and scheduler setup. This keeps FFN
startup out of HybridKVCacheCoordinator.

AFD async-DP Attention uses the regular ``EngineCoreProc`` to avoid vLLM's
synchronous DP-wave loop; see the async-DP engine patch for the constructor
selection. The native busy loop publishes DP load-balancer request counts.
"""

from __future__ import annotations

import gc
import queue
import time
from collections.abc import Callable
from contextlib import suppress
from functools import wraps
from typing import TYPE_CHECKING, Any

import vllm.v1.engine.core as core_module
from vllm.platforms import current_platform

from afd_plugin.compat.vllm import ASCEND_VLLM_VERSION, TARGET_VLLM_VERSION
from afd_plugin.compat.vllm import (
    is_target_vllm_compatible as _is_target_vllm_compatible,
)
from afd_plugin.config import AFDConfig, parse_optional_afd_config

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.executor import Executor
    from vllm.v1.kv_cache_interface import KVCacheConfig


# Upstream source: vllm/v1/engine/core.py::EngineCore.shutdown.
# CUDA fc6955592016cc3ab267446c9613936ef35e7823, Ascend v0.34.0
# 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca have the same implementation.
# Patch reason: AFD FFN daemon engines skip scheduler/KV setup, so upstream
# shutdown can touch attributes that were intentionally not initialized.
# Patch functionality: stops the connector worker loop and shuts down the model
# executor for AFD FFN engines while preserving upstream shutdown for non-AFD
# engines.
# Signature: matches upstream; no added parameters.
def shutdown(self):
    # ### PATCH START: AFD FFN EngineCore shutdown
    # Stop the connector-driven worker loop before shutting down the executor;
    # scheduler/KV state may not exist for FFN daemon engines.
    if _is_afd_ffn_engine(self):
        _stop_ffn_worker_loop(self)
        model_executor = getattr(self, "model_executor", None)
        if model_executor is not None:
            model_executor.shutdown()
        with suppress(Exception):
            gc.unfreeze()
        core_module.cleanup_dist_env_and_memory()
        return
    # ### PATCH END: AFD FFN EngineCore shutdown

    core_module.logger.debug_once("[shutdown] EngineCore: tearing down local resources")
    self.structured_output_manager.clear_backend()
    if self.model_executor:
        self.model_executor.shutdown()
    if self.scheduler:
        self.scheduler.shutdown()

    # Undo the gc.freeze() from __init__ so that the objects allocated
    # during engine startup (model weights, KV caches, etc.) become
    # visible to the garbage collector again. Without this, deleting
    # the engine in-process (e.g. unit tests) leaks GPU memory.
    gc.unfreeze()
    # Tear down distributed state initialized in this EngineCore process
    # before it exits and release cached memory.
    core_module.cleanup_dist_env_and_memory()
    core_module.logger.debug_once(
        "[shutdown] EngineCore: local resource teardown complete"
    )


def _with_ffn_kv_init(
    native_init: Callable[[core_module.EngineCore, VllmConfig], KVCacheConfig],
) -> Callable[[core_module.EngineCore, VllmConfig], KVCacheConfig]:
    # Upstream source: vllm/v1/engine/core.py::EngineCore._initialize_kv_caches.
    # CUDA fc6955592016cc3ab267446c9613936ef35e7823 and Ascend v0.34.0
    # 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca share this signature.
    # Patch reason: plugins can load inside the native constructor, after the
    # FFN-only branch was missed. FFN has no KV blocks or request scheduler.
    # Patch functionality: bypass KV setup only for late-loaded FFN engines.
    # Expansion exception: the two long native planners diverge. Delegate to the
    # instrumented method once so vLLM owns planning, warmup, cache extension
    # and (on CUDA) notify_kv_cache_ready after the final capacity is known.
    # Removal plan: use a native per-engine pre-KV-init hook when available.
    def _initialize_kv_caches(self, vllm_config: VllmConfig) -> KVCacheConfig:
        # ### PATCH START: AFD FFN late-loaded KV cache bypass
        if _is_afd_ffn_config(vllm_config):
            _prepare_late_loaded_ffn_engine_core(self, vllm_config)
            return core_module.KVCacheConfig(
                num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
            )
        # ### PATCH END: AFD FFN late-loaded KV cache bypass
        return native_init(self, vllm_config)

    return _initialize_kv_caches


class _AFDFFNNoopScheduler:
    # A cold FFN engine loads the patches mid-native-init and then runs on
    # with this noop, so it must mirror every scheduler member upstream
    # touches after KV-cache setup.
    connector = None
    ec_connector = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # check_health_generate queries is_sleeping before probing the worker.
        self.pause_state = core_module.PauseState.UNPAUSED

    def make_stats(self) -> None:
        # The CUDA engine publishes initial scheduler gauges before READY.
        # A connector daemon schedules no requests.
        return None

    def get_kv_connector(self) -> None:
        return None

    def get_kv_event_publisher_config(self) -> None:
        return None

    def get_ec_connector(self) -> None:
        return None

    def shutdown(self) -> None:
        return None

    def has_requests(self) -> bool:
        return False

    def has_unfinished_requests(self) -> bool:
        return False

    def get_num_unfinished_requests(self) -> int:
        return 0

    def finish_requests(self, *args: Any, **kwargs: Any) -> list[Any]:
        return []


def _initialize_ffn_engine_core(
    self,
    vllm_config: VllmConfig,
    executor_class: type[Executor],
    collect_stats: bool,
    executor_fail_callback: Callable | None,
) -> None:
    try:
        from vllm.plugins import load_general_plugins

        load_general_plugins()
    except Exception:
        core_module.logger.debug(
            "AFD FFN EngineCore could not reload vLLM plugins",
            exc_info=True,
        )

    afd_config = _get_afd_config(vllm_config)
    self.vllm_config = vllm_config
    self.afd_config = afd_config
    if current_platform.device_type == "npu":
        self.log_stats = collect_stats
    else:
        # ### PATCH START: CUDA FFN utility RPC defaults before READY
        self.collect_stats = collect_stats
        self._checkpoint_state = core_module.CheckpointState.RUNNING
        self._checkpoint_error = None
        self._checkpoint_release_weights = False
        self._kv_cache_reclaimable = False
        self._weight_version = "default"
        # ### PATCH END: CUDA FFN utility RPC defaults before READY

    with suppress(Exception):
        vllm_config.afd_config = afd_config

    if not vllm_config.parallel_config.data_parallel_rank_local:
        core_module.logger.info(
            "Initializing an AFD FFN V1 engine (v%s) with config: %s",
            core_module.VLLM_VERSION,
            vllm_config,
        )

    self.model_executor = executor_class(vllm_config)
    if executor_fail_callback is not None:
        self.model_executor.register_failure_callback(executor_fail_callback)

    cache_config = vllm_config.cache_config
    cache_config.num_gpu_blocks = 0
    cache_config.num_cpu_blocks = 0

    # These attributes let common shutdown/debug utility paths tolerate the
    # intentionally skipped KV/scheduler initialization. The noop scheduler
    # (not None) is required: the native ready handshake calls
    # scheduler.get_kv_event_publisher_config() unconditionally.
    self.available_gpu_memory_for_kv_cache = -1
    self.structured_output_manager = None
    self.scheduler = _AFDFFNNoopScheduler()
    self.mm_receiver_cache = None
    self.batch_queue_size = 0
    self.batch_queue = None
    self.request_block_hasher = None
    self.aborts_queue = queue.Queue()
    self._idle_state_callbacks = []
    self.use_spec_decode = False
    self.is_pooling_model = False
    # Neither ready handshake can advertise prefix hashes for an FFN daemon.
    self.prefix_hash_config = None
    # CUDA queries tasks before READY. Ascend uses a startup utility RPC.
    # Both read this flag even when the FFN worker reports no supported tasks.
    self._pooler_config_logged = False


def _prepare_late_loaded_ffn_engine_core(
    self,
    vllm_config: VllmConfig,
) -> None:
    afd_config = _get_afd_config(vllm_config)
    self.afd_config = afd_config
    with suppress(Exception):
        vllm_config.afd_config = afd_config

    cache_config = vllm_config.cache_config
    cache_config.num_gpu_blocks = 0
    cache_config.num_cpu_blocks = 0
    cache_config.enable_prefix_caching = False

    scheduler_config = vllm_config.scheduler_config
    # CUDA revalidates the prompt budget after the EngineCore handshake.
    # Preserve the caller's chunking policy even with a no-op FFN scheduler.
    if current_platform.device_type == "npu":
        scheduler_config.enable_chunked_prefill = False
    scheduler_config.scheduler_cls = _AFDFFNNoopScheduler


# Serve frontend utilities from the connector loop. The pinned Ascend frontend
# waits for get_supported_tasks before it starts the HTTP health endpoint.
def _drain_frontend_requests(engine_core: Any) -> None:
    while True:
        try:
            req = engine_core.input_queue.get_nowait()
        except Exception:
            return
        engine_core._handle_client_request(*req)


def _run_ffn_busy_loop(self, core_module: Any) -> None:
    # A signal during construction may already have stopped the peer.
    if self.shutdown_state != core_module.EngineShutdownState.RUNNING:
        raise SystemExit
    started = False
    try:
        self.model_executor.collective_rpc("start_ffn_server_loop")
        started = True
        # Emit readiness only after the collective start RPC succeeded; the
        # worker connector loop may not be ready to receive before this point.
        core_module.logger.info(
            "AFD FFN EngineCore started; workers run connector loop."
        )
        while self.shutdown_state == core_module.EngineShutdownState.RUNNING:
            core_module.get_watch_dog().feed()
            _drain_frontend_requests(self)
            self.model_executor.collective_rpc("raise_ffn_loop_error_if_any")
            time.sleep(0.5)
    except KeyboardInterrupt:
        core_module.logger.info(
            "AFD FFN EngineCore shutting down after KeyboardInterrupt"
        )
    except Exception:
        core_module.logger.exception("AFD FFN EngineCore encountered a fatal error")
        raise
    finally:
        if started:
            _stop_ffn_worker_loop(self)

    raise SystemExit


def _stop_ffn_worker_loop(self) -> None:
    model_executor = getattr(self, "model_executor", None)
    if model_executor is None:
        return
    try:
        model_executor.collective_rpc("stop_ffn_server_loop")
    except Exception:
        core_module.logger.debug(
            "AFD FFN worker loop stop failed or was already stopped",
            exc_info=True,
        )


def _is_afd_ffn_engine(self) -> bool:
    return _is_afd_ffn_config(getattr(self, "vllm_config", None))


def _is_afd_ffn_config(vllm_config: VllmConfig | None) -> bool:
    config = _get_afd_config(vllm_config)
    return config is not None and config.role == "ffn"


def _get_afd_config(vllm_config: VllmConfig | None) -> AFDConfig | None:
    existing = getattr(vllm_config, "afd_config", None)
    if isinstance(existing, AFDConfig):
        return existing
    try:
        return parse_optional_afd_config(vllm_config, validate=False)
    except Exception:
        core_module.logger.debug(
            "Unable to parse AFD config from vLLM config",
            exc_info=True,
        )
        return None


def _with_ffn_engine_init(native_init: Callable[..., None]) -> Callable[..., None]:
    # Upstream source: vllm/v1/engine/core.py::EngineCore.__init__,
    # CUDA fc6955592016cc3ab267446c9613936ef35e7823.
    # Patch reason: FFN engines own only the connector worker, not request KV
    # cache and scheduler state.
    # Patch functionality: use the FFN initialization branch for that role.
    # Expansion exception: the native constructor is large and owns prefix
    # hashing and the KV transfer handshake. The FFN decision precedes native
    # initialization, so delegate to vLLM for all other configs.
    # Removal plan: use an upstream connector-daemon engine mode when available.
    # Signature: matches upstream; no added parameters.
    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        collect_stats: bool,
        executor_fail_callback: Callable | None = None,
        include_finished_set: bool = False,
    ):
        # ### PATCH START: AFD FFN EngineCore daemon initialization
        if _is_afd_ffn_config(vllm_config):
            _initialize_ffn_engine_core(
                self,
                vllm_config,
                executor_class,
                collect_stats,
                executor_fail_callback,
            )
            return
        # ### PATCH END: AFD FFN EngineCore daemon initialization
        native_init(
            self,
            vllm_config,
            executor_class,
            collect_stats,
            executor_fail_callback,
            include_finished_set,
        )

    if current_platform.device_type != "npu":
        return __init__

    # Upstream source: vllm/v1/engine/core.py::EngineCore.__init__, Ascend
    # v0.34.0 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.
    # Patch reason: the pinned Ascend constructor still takes log_stats.
    # Patch functionality: keep the exact Ascend keyword and pass its value
    # positionally through the same FFN branch and native constructor above.
    # Remove this adapter when both backends use collect_stats.
    def init_ascend(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
        executor_fail_callback: Callable | None = None,
        include_finished_set: bool = False,
    ):
        # ### PATCH START: Ascend FFN constructor
        __init__(
            self,
            vllm_config,
            executor_class,
            log_stats,
            executor_fail_callback,
            include_finished_set,
        )
        # ### PATCH END: Ascend FFN constructor

    return init_ascend


def _with_ffn_busy_loop(
    native_busy_loop: Callable[[core_module.EngineCoreProc], None],
) -> Callable[[core_module.EngineCoreProc], None]:
    @core_module.fault_tolerant_wrapper
    def ffn_busy_loop(self):
        _run_ffn_busy_loop(self, core_module)

    # Upstream source: vllm/v1/engine/core.py::EngineCoreProc/DPEngineCoreProc.run_busy_loop.
    # CUDA fc6955592016cc3ab267446c9613936ef35e7823 and Ascend v0.34.0
    # 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca.
    # Patch reason: FFN engines use a connector loop in place of the scheduler.
    # Patch functionality: select the fault-tolerant FFN loop for that role.
    # Expansion exception: delegate the long native DP loop and the base loop
    # to their corresponding already-decorated methods. Each path enters
    # fault tolerance once and vLLM retains elastic-EP scheduling.
    # Removal plan: use an upstream connector-daemon engine mode when available.
    # Signature: matches upstream; no added parameters.
    @wraps(native_busy_loop, assigned=("__doc__",))
    def run_busy_loop(self):
        # ### PATCH START: AFD FFN connector busy loop
        if _is_afd_ffn_engine(self):
            return ffn_busy_loop(self)
        # ### PATCH END: AFD FFN connector busy loop
        return native_busy_loop(self)

    return run_busy_loop


if _is_target_vllm_compatible():
    # The installed closures already retain the original methods on reload.
    if core_module.EngineCore.__init__.__module__ != __name__:
        core_module.EngineCore.__init__ = _with_ffn_engine_init(
            core_module.EngineCore.__init__
        )
        core_module.EngineCore._initialize_kv_caches = _with_ffn_kv_init(
            core_module.EngineCore._initialize_kv_caches
        )
        core_module.DPEngineCoreProc.run_busy_loop = _with_ffn_busy_loop(
            core_module.DPEngineCoreProc.run_busy_loop
        )
        core_module.EngineCoreProc.run_busy_loop = _with_ffn_busy_loop(
            core_module.EngineCoreProc.run_busy_loop
        )
    core_module.EngineCore.shutdown = shutdown
    core_module.logger.debug("AFD EngineCore patch applied")
else:
    core_module.logger.warning(
        "Skipping AFD EngineCore patch: vLLM %s does not match target %s",
        core_module.VLLM_VERSION,
        ASCEND_VLLM_VERSION
        if current_platform.device_type == "npu"
        else TARGET_VLLM_VERSION,
    )


__all__: list[str] = []
