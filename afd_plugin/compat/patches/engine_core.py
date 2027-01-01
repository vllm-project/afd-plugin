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

from afd_plugin.compat.vllm import TARGET_VLLM_VERSION
from afd_plugin.compat.vllm import (
    is_target_vllm_compatible as _is_target_vllm_compatible,
)
from afd_plugin.config import AFDConfig, parse_optional_afd_config

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.executor import Executor
    from vllm.v1.kv_cache_interface import KVCacheConfig


# Upstream source: vLLM v0.36.0 (770a0d5eab903ce8c34f7fd24334cb190dabae94),
# vllm/v1/engine/core.py::EngineCore.shutdown.
# Patch reason: FFN daemon engines skip scheduler/KV setup, so the native
# shutdown can touch attributes that were intentionally not initialized.
# Patch functionality: for that role, stop the connector worker loop, then shut
# down the model executor; keep the upstream shutdown for every other engine.
# Removal plan: use an upstream connector-daemon engine mode when available.
# Signature: matches upstream; no added parameters.
def shutdown(self):
    # ### PATCH START: AFD FFN EngineCore shutdown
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


class _AFDFFNKVCacheConfig:
    kv_cache_groups: list[Any] = []


class _AFDFFNNoopScheduler:
    # A cold FFN engine loads the patches mid-native-init and then runs on
    # with this noop, so it must mirror every scheduler member upstream
    # touches after KV-cache setup.
    connector = None
    ec_connector = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def get_kv_connector(self) -> None:
        return None

    def make_stats(self, *args: Any, **kwargs: Any) -> None:
        # vLLM 0.36 publishes initial scheduler stats while EngineCoreProc
        # starts; None is the native "no stats" result.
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
    core_module: Any,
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
    self.collect_stats = collect_stats
    # Native state that utility RPCs and the pause/checkpoint paths read.
    self._checkpoint_state = core_module.CheckpointState.RUNNING
    self._checkpoint_error = None
    self._checkpoint_release_weights = False
    self._kv_cache_reclaimable = False
    self._weight_version = "default"

    with suppress(Exception):
        vllm_config.afd_config = afd_config

    parallel_config = getattr(vllm_config, "parallel_config", None)
    local_dp_rank = getattr(parallel_config, "data_parallel_rank_local", 0)
    if not local_dp_rank:
        version = getattr(core_module, "VLLM_VERSION", "unknown")
        core_module.logger.info(
            "Initializing an AFD FFN V1 engine (v%s) with config: %s",
            version,
            vllm_config,
        )

    self.model_executor = executor_class(vllm_config)
    if executor_fail_callback is not None:
        self.model_executor.register_failure_callback(executor_fail_callback)

    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is not None:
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
    self.deferred_step = None
    self.request_block_hasher = None
    self.aborts_queue = queue.Queue()
    self._idle_state_callbacks = []
    self.use_spec_decode = False
    self.is_pooling_model = False
    # The ready handshake reads this when it builds EngineCoreReadyResponse.
    # The native __init__ sets it to None first; an FFN daemon never publishes
    # prefix hashes, so None is also the correct value here.
    self.prefix_hash_config = None
    # The native startup utility RPC reads this even when the worker reports no
    # supported tasks. Early-loaded FFN engines bypass the standard EngineCore
    # constructor, so initialize it explicitly for the frontend handshake.
    self._pooler_config_logged = False


def _prepare_late_loaded_ffn_engine_core(
    self,
    vllm_config: VllmConfig,
) -> None:
    afd_config = _get_afd_config(vllm_config)
    self.afd_config = afd_config
    with suppress(Exception):
        vllm_config.afd_config = afd_config

    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is not None:
        cache_config.num_gpu_blocks = 0
        cache_config.num_cpu_blocks = 0
        with suppress(Exception):
            cache_config.enable_prefix_caching = False

    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    if scheduler_config is not None:
        # Leave chunked prefill as configured. vLLM validates the config again
        # after the handshake and, with it off, rejects a step budget below
        # max_model_len, which an FFN engine never schedules against.
        with suppress(Exception):
            scheduler_config.get_scheduler_cls = lambda: _AFDFFNNoopScheduler


# FFN replaces the normal busy loop, so service the frontend startup RPCs from
# the connector loop. Otherwise the frontend waits for get_supported_tasks and
# never starts its HTTP health endpoint.
def _drain_frontend_requests(engine_core: Any) -> None:
    while True:
        try:
            req = engine_core.input_queue.get_nowait()
        except Exception:
            return
        engine_core._handle_client_request(*req)


def _use_mp_ffn_health_wait(vllm_config: Any) -> bool:
    parallel = getattr(vllm_config, "parallel_config", None)
    if (
        getattr(parallel, "distributed_executor_backend", None) != "mp"
        or getattr(parallel, "tensor_parallel_size", None) != 1
    ):
        return False

    from afd_plugin.validation import (
        NPU_FFN_WORKER_FQCN,
        is_v2_lite_bf16,
        normalize_qualname,
    )

    worker_cls = getattr(parallel, "worker_cls", None)
    if (
        not isinstance(worker_cls, str)
        or normalize_qualname(worker_cls.strip()) != NPU_FFN_WORKER_FQCN
        or not is_v2_lite_bf16(vllm_config)
    ):
        return False

    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    return get_ascend_device_type() == AscendDeviceType.A2


def _run_ffn_busy_loop(self, core_module: Any) -> None:
    started = False
    try:
        self.model_executor.collective_rpc("start_ffn_server_loop")
        started = True
        # Emit readiness only after the collective start RPC succeeded; the
        # worker connector loop may not be ready to receive before this point.
        core_module.logger.info(
            "AFD FFN EngineCore started; workers run connector loop."
        )
        wait_on_worker = _use_mp_ffn_health_wait(getattr(self, "vllm_config", None))
        if wait_on_worker:
            core_module.logger.info("AFD FFN MP health wait enabled")
        interval_s = 0.5
        while _is_running(self, core_module):
            core_module.get_watch_dog().feed()
            _drain_frontend_requests(self)
            if wait_on_worker:
                # Wait on both ends concurrently. A blocking RPC would leave
                # EngineCore spinning on its response queue for the interval.
                check = self.model_executor.collective_rpc(
                    "wait_for_ffn_loop_error",
                    args=(interval_s,),
                    non_block=True,
                    timeout=5.0,
                )
                time.sleep(interval_s)
                check.result()
            else:
                self.model_executor.collective_rpc("raise_ffn_loop_error_if_any")
                time.sleep(interval_s)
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
        if _use_mp_ffn_health_wait(getattr(self, "vllm_config", None)):
            # Allow the async worker its full 60-second drain interval.
            model_executor.collective_rpc("stop_ffn_server_loop", timeout=70.0)
        else:
            model_executor.collective_rpc("stop_ffn_server_loop")
    except Exception:
        core_module.logger.debug(
            "AFD FFN worker loop stop failed or was already stopped",
            exc_info=True,
        )


def _is_running(self, core_module: Any) -> bool:
    shutdown_state = getattr(self, "shutdown_state", None)
    engine_shutdown_state = getattr(core_module, "EngineShutdownState", None)
    running_state = getattr(engine_shutdown_state, "RUNNING", None)
    if shutdown_state is None or running_state is None:
        return True
    return shutdown_state == running_state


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
    # Upstream source: vLLM v0.36.0 (770a0d5eab903ce8c34f7fd24334cb190dabae94),
    # vllm/v1/engine/core.py::EngineCore.__init__.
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
                core_module,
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

    return __init__


def _with_ffn_kv_cache_bypass(
    native_initialize: Callable[..., KVCacheConfig],
) -> Callable[..., KVCacheConfig]:
    # Upstream source: vLLM v0.36.0 (770a0d5eab903ce8c34f7fd24334cb190dabae94),
    # vllm/v1/engine/core.py::EngineCore._initialize_kv_caches.
    # Patch reason: an FFN engine whose patches load during the native
    # constructor (a cold child process) must not set up a KV cache.
    # Patch functionality: return an empty KV cache config for that role.
    # Expansion exception: the native method is large (about 150 lines of KV
    # cache planning and warmup) and AFD changes none of it. The FFN decision
    # returns before the first native line, so a copy would hold no AFD
    # difference to review. Delegate to vLLM for every other config.
    # Removal plan: delete once vLLM exposes a pre-KV-init hook per engine.
    # Signature: matches upstream; no added parameters.
    @wraps(native_initialize, assigned=("__doc__",))
    def _initialize_kv_caches(self, vllm_config: VllmConfig) -> KVCacheConfig:
        # ### PATCH START: AFD FFN late-loaded KV cache bypass
        if _is_afd_ffn_config(vllm_config):
            _prepare_late_loaded_ffn_engine_core(self, vllm_config)
            return _AFDFFNKVCacheConfig()
        # ### PATCH END: AFD FFN late-loaded KV cache bypass
        return native_initialize(self, vllm_config)

    return _initialize_kv_caches


def _with_ffn_busy_loop(
    native_busy_loop: Callable[[core_module.EngineCoreProc], None],
) -> Callable[[core_module.EngineCoreProc], None]:
    @core_module.fault_tolerant_wrapper
    def ffn_busy_loop(self):
        _run_ffn_busy_loop(self, core_module)

    # Upstream source: vLLM v0.36.0 (770a0d5eab903ce8c34f7fd24334cb190dabae94),
    # vllm/v1/engine/core.py::EngineCoreProc/DPEngineCoreProc.run_busy_loop.
    # Patch reason: FFN engines use a connector loop in place of the scheduler.
    # Patch functionality: select the fault-tolerant FFN loop for that role.
    # Expansion exception: this one wrapper serves two different native loops,
    # and the DP loop is large (about 90 lines of wave and elastic-EP
    # scheduling). AFD changes neither: the FFN decision returns before the
    # first native line. Both native methods are already decorated, so
    # delegating also enters fault tolerance only once.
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
        core_module.DPEngineCoreProc.run_busy_loop = _with_ffn_busy_loop(
            core_module.DPEngineCoreProc.run_busy_loop
        )
        core_module.EngineCoreProc.run_busy_loop = _with_ffn_busy_loop(
            core_module.EngineCoreProc.run_busy_loop
        )
        core_module.EngineCore._initialize_kv_caches = _with_ffn_kv_cache_bypass(
            core_module.EngineCore._initialize_kv_caches
        )
    core_module.EngineCore.shutdown = shutdown
    core_module.logger.debug("AFD EngineCore patch applied")
else:
    core_module.logger.warning(
        "Skipping AFD EngineCore patch: vLLM %s does not match target %s",
        getattr(core_module, "VLLM_VERSION", "unknown"),
        TARGET_VLLM_VERSION,
    )


__all__: list[str] = []
