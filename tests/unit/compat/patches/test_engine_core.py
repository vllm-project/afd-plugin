# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# mypy: disable-error-code="attr-defined"

from __future__ import annotations

import importlib
import json
import logging
import queue
import socket
import sys
import types
from collections import deque
from dataclasses import replace
from enum import Enum, IntEnum
from types import SimpleNamespace
from typing import TypeVar

import pytest

from afd_plugin.compat.npu.profiler_control import FfnProfilerControlError
from afd_plugin.config import (
    AFD_ASYNC_CONNECTOR,
    CAMP2P_CONNECTOR,
    HCCL_P2P_CONNECTOR,
    WINDOW_CONNECTOR,
)
from tests.unit.fakes.executor import (
    MultiprocProfilerSubclass,
    NonMultiprocProfilerExecutor,
    ProfilerRpcExecutor,
    make_profiler_rpc_engine_case,
)
from tests.unit.fakes.profiler_control import (
    ProfilerControlExecutor,
    make_control_socket_path,
)


class _EngineShutdownState(IntEnum):
    RUNNING = 0
    REQUESTED = 1
    SHUTTING_DOWN = 2


class _EngineCoreRequestType(Enum):
    ADD = b"\x00"
    UTILITY = b"\x03"
    EXECUTOR_FAILED = b"\x04"
    WAKEUP = b"\x05"


def _engine_core_outputs(**kwargs):
    return SimpleNamespace(**kwargs)


def _install_fake_vllm_core(monkeypatch: pytest.MonkeyPatch):
    vllm_module = types.ModuleType("vllm")
    vllm_v1_module = types.ModuleType("vllm.v1")
    vllm_engine_module = types.ModuleType("vllm.v1.engine")
    core_module = types.ModuleType("vllm.v1.engine.core")
    plugins_module = types.ModuleType("vllm.plugins")

    def load_general_plugins():
        return None

    plugins_module.load_general_plugins = load_general_plugins

    class EngineCore:
        def __init__(
            self,
            vllm_config,
            executor_class,
            log_stats,
            executor_fail_callback=None,
            include_finished_set=False,
        ):
            self.vllm_config = vllm_config
            self.original_init_called = True

        def shutdown(self):
            self.original_shutdown_called = True

        def _initialize_kv_caches(self, vllm_config):
            del vllm_config
            self.original_initialize_kv_caches_called = True

        def step(self):
            return None

        def step_with_batch_queue(self):
            return None

        def get_supported_tasks(self):
            return self.model_executor.supported_tasks

        def profile(self, is_start: bool = True, profile_prefix: str | None = None):
            self.model_executor.profile(is_start, profile_prefix)

        def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
            return self.model_executor.collective_rpc(method, timeout, args, kwargs)

    class EngineCoreProc(EngineCore):
        last_counts: tuple[int, int]

        def run_busy_loop(self):
            self.original_run_busy_loop_called = True

        def has_work(self):
            return (
                self.engines_running
                or self.scheduler.has_requests()
                or bool(self.batch_queue)
            )

        def _handle_shutdown(self):
            if self.shutdown_state == _EngineShutdownState.RUNNING:
                return True
            if self.shutdown_state == _EngineShutdownState.REQUESTED:
                self.shutdown_state = _EngineShutdownState.SHUTTING_DOWN
            return self.has_work()

        def _process_input_queue(self):
            # The fake exposes the management request/response seam only.
            # Device requests and native socket/serialization paths stay out.
            while not self.input_queue.empty():
                self._handle_client_request(*self.input_queue.get_nowait())

        def _handle_client_request(self, request_type, payload):
            if request_type is _EngineCoreRequestType.EXECUTOR_FAILED:
                raise RuntimeError("Executor failed.")
            if request_type is _EngineCoreRequestType.UTILITY:
                call_id, method, *args = payload
                result = getattr(self, method)(*args)
                self.output_queue.put_nowait((call_id, result))
            if request_type is _EngineCoreRequestType.ADD:
                pytest.fail("The connector-driven FFN core received an inference job")

        def _maybe_publish_request_counts(self):
            if not getattr(self, "publish_dp_lb_stats", False):
                return
            counts: tuple[int, int] = self.scheduler.get_request_counts()
            if counts != self.last_counts:
                self.last_counts = counts
                stats = _SchedulerStats(
                    *counts,
                    kv_cache_usage=self.scheduler.get_kv_cache_usage(),
                )
                self.output_queue.put_nowait(
                    (-1, _engine_core_outputs(scheduler_stats=stats))
                )

    class DPEngineCoreProc(EngineCoreProc):
        pass

    class _StructuredOutputManager:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config

        def clear_backend(self):
            self.backend_cleared = True

    class _MMRegistry:
        def engine_receiver_cache_from_config(self, vllm_config):
            return ("mm-cache", vllm_config)

    class _SchedulerStats:
        def __init__(
            self,
            num_running_reqs=0,
            num_waiting_reqs=0,
            kv_cache_usage=0.0,
            step_counter=0,
            current_wave=0,
        ):
            self.num_running_reqs = num_running_reqs
            self.num_waiting_reqs = num_waiting_reqs
            self.kv_cache_usage = kv_cache_usage
            self.step_counter = step_counter
            self.current_wave = current_wave

    def instrument(*args, **kwargs):
        def decorator(fn):
            return fn

        return decorator

    def fault_tolerant_wrapper(busy_loop_func):
        # Mirrors the upstream wrapper contract that matters here: SystemExit
        # propagates, and exceptions re-raise while fault tolerance is off.
        def run_with_fault_tolerance(self):
            while True:
                try:
                    busy_loop_func(self)
                except SystemExit:
                    raise
                except Exception:
                    # Fault tolerance stays disabled in the fake: re-raise.
                    if not getattr(self, "enable_fault_tolerance", False):
                        raise
                    raise AssertionError(
                        "fault tolerance unsupported in fake"
                    ) from None

        return run_with_fault_tolerance

    def get_kv_cache_configs(vllm_config, kv_cache_specs, available_gpu_memory):
        del vllm_config, available_gpu_memory
        return kv_cache_specs

    def generate_scheduler_kv_cache_config(kv_cache_configs):
        del kv_cache_configs
        return SimpleNamespace(num_blocks=0, kv_cache_groups=[])

    def update_kv_cache_capacity(vllm_config, scheduler_kv_cache_config):
        vllm_config.cache_config.kv_cache_capacity_updated = True
        del scheduler_kv_cache_config

    def resolve_kv_cache_layout(vllm_config, supported_layouts, specs):
        del vllm_config, specs
        return SimpleNamespace(name=supported_layouts[0])

    def get_hash_fn_by_name(name):
        return name

    def init_none_hash(_hash_fn):
        return None

    def get_request_block_hasher(block_size, hash_fn):
        return block_size, hash_fn

    def register_all_kvcache_specs(_vllm_config):
        return None

    def resolve_kv_cache_block_sizes(_kv_cache_config, _vllm_config):
        return 16, 16

    core_module.EngineCore = EngineCore
    core_module._R = TypeVar("_R")
    core_module.EngineCoreProc = EngineCoreProc
    core_module.DPEngineCoreProc = DPEngineCoreProc
    core_module.EngineShutdownState = _EngineShutdownState
    core_module.EngineCoreRequestType = _EngineCoreRequestType
    core_module.VLLM_VERSION = "0.30.0"
    core_module.logger = logging.getLogger("fake-vllm-core")
    core_module.logger.info_once = lambda *args, **kwargs: None
    core_module.envs = SimpleNamespace(VLLM_ELASTIC_EP_SCALE_UP_LAUNCH=False)
    core_module.StructuredOutputManager = _StructuredOutputManager
    core_module.MULTIMODAL_REGISTRY = _MMRegistry()
    core_module.SchedulerStats = _SchedulerStats
    core_module.instrument = instrument
    core_module.fault_tolerant_wrapper = fault_tolerant_wrapper
    core_module.get_kv_cache_configs = get_kv_cache_configs
    core_module.generate_scheduler_kv_cache_config = generate_scheduler_kv_cache_config
    core_module.update_kv_cache_capacity = update_kv_cache_capacity
    core_module.resolve_kv_cache_layout = resolve_kv_cache_layout
    core_module.get_hash_fn_by_name = get_hash_fn_by_name
    core_module.init_none_hash = init_none_hash
    core_module.get_request_block_hasher = get_request_block_hasher
    core_module.register_all_kvcache_specs = register_all_kvcache_specs
    core_module.resolve_kv_cache_block_sizes = resolve_kv_cache_block_sizes
    core_module.freeze_gc_heap = lambda: None
    core_module.maybe_attach_gc_debug_callback = lambda: None
    core_module.enable_envs_cache = lambda: None
    core_module.EngineCoreOutputs = _engine_core_outputs

    monkeypatch.setitem(sys.modules, "vllm", vllm_module)
    monkeypatch.setitem(sys.modules, "vllm.v1", vllm_v1_module)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine", vllm_engine_module)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.core", core_module)
    monkeypatch.setitem(sys.modules, "vllm.plugins", plugins_module)
    return core_module


def _load_patch_module() -> types.ModuleType:
    module_name = "afd_plugin.compat.patches.engine_core"
    if module_name in sys.modules:
        return importlib.reload(sys.modules[module_name])
    return importlib.import_module(module_name)


def _config(role: str, *, async_dp: bool = False):
    class Scheduler:
        connector = None
        ec_connector = None

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.request_counts = (0, 0)

        def get_kv_connector(self):
            return None

        def get_request_counts(self):
            return self.request_counts

        def get_kv_cache_usage(self):
            return 0.0

        def shutdown(self):
            self.shutdown_called = True

    scheduler_config = SimpleNamespace(
        async_scheduling=False,
        enable_chunked_prefill=False,
        get_scheduler_cls=lambda: Scheduler,
    )
    cache_config = SimpleNamespace(
        block_size=16,
        enable_prefix_caching=False,
        prefix_caching_hash_algo="builtin",
        num_gpu_blocks=None,
        kv_cache_layout="layered",
    )
    parallel_config = SimpleNamespace(
        data_parallel_rank_local=0,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        world_size=1,
    )
    model_config = SimpleNamespace(
        max_model_len=8,
        runner_type="generate",
        is_diffusion=False,
    )

    def validate_block_size():
        cache_config.validated = True

    afd_config: dict[str, object] = {"role": role}
    if async_dp:
        afd_config.update(
            {
                "async": True,
                "connector": "CAMAsyncAFDConnector",
            }
        )

    return SimpleNamespace(
        additional_config={"afd": afd_config},
        parallel_config=parallel_config,
        device_config=SimpleNamespace(device_type="cuda"),
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        model_config=model_config,
        speculative_config=None,
        ec_transfer_config=None,
        kv_transfer_config=None,
        max_concurrent_batches=1,
        compilation_config=SimpleNamespace(
            compilation_time=0.0,
            encoder_compilation_time=0.0,
        ),
        validate_block_size=validate_block_size,
    )


@pytest.fixture
def profiler_rpc_case(monkeypatch):
    core_module = _install_fake_vllm_core(monkeypatch)
    multiproc_module = types.ModuleType("vllm.v1.executor.multiproc_executor")
    multiproc_module.MultiprocExecutor = ProfilerRpcExecutor
    monkeypatch.setitem(
        sys.modules, "vllm.v1.executor.multiproc_executor", multiproc_module
    )
    _load_patch_module()
    config = _config("attention")
    config.device_config.device_type = "npu"
    config.additional_config["afd"]["connector"] = HCCL_P2P_CONNECTOR
    return make_profiler_rpc_engine_case(
        core_module.EngineCoreProc,
        config,
        _EngineCoreRequestType.EXECUTOR_FAILED,
        failure=TimeoutError("profile response remains pending"),
    )


@pytest.mark.parametrize(
    "role,connector",
    [
        ("attention", HCCL_P2P_CONNECTOR),
        ("ffn", HCCL_P2P_CONNECTOR),
        ("ffn", WINDOW_CONNECTOR),
    ],
)
@pytest.mark.parametrize("method", ["profile", "afd_profiler_status"])
@pytest.mark.parametrize(
    "failure_type", [TimeoutError, RuntimeError, KeyboardInterrupt]
)
def test_failed_profiler_rpc_rejects_late_reply_and_execution(
    profiler_rpc_case, role, connector, method, failure_type
):
    case = profiler_rpc_case
    case.engine.vllm_config.additional_config["afd"].update(
        {"role": role, "connector": connector, "async": connector == WINDOW_CONNECTOR}
    )
    failure = failure_type("original profiler failure")
    case.executor.failure = failure
    with pytest.raises(failure_type) as caught:
        case.engine.collective_rpc(method, timeout=0)
    assert caught.value is failure
    case.executor.responses.append([None])
    for operation in (
        lambda: case.engine.collective_rpc("afd_profiler_status"),
        lambda: case.executor.execute_model(None),
    ):
        with pytest.raises(RuntimeError, match="^Executor failed\\.$"):
            operation()
    assert list(case.executor.responses) == [[None]]
    assert case.executor.transmitted == [(method, 0, (), None)]
    with pytest.raises(RuntimeError, match="^Executor failed\\.$"):
        case.engine._process_input_queue()
    assert case.engine.input_queue.empty()


@pytest.mark.parametrize("logging_failure", [False, True])
def test_profiler_fatal_notification_failure_preserves_original_error(
    profiler_rpc_case, monkeypatch, logging_failure
):
    case = profiler_rpc_case
    original = case.executor.failure

    def fail_notification():
        raise ValueError("fatal callback failed")

    def fail_log(*args, **kwargs):
        raise RuntimeError("logger failed")

    case.executor.failure_callback = fail_notification
    if logging_failure:
        monkeypatch.setattr(
            sys.modules["vllm.v1.engine.core"].logger, "exception", fail_log
        )
    with pytest.raises(TimeoutError) as caught:
        case.engine.collective_rpc("profile")
    assert caught.value is original
    case.executor.responses.append([None])
    with pytest.raises(RuntimeError, match="^Executor failed\\.$"):
        case.executor.execute_model(None)


@pytest.mark.parametrize(
    "scope", ["cuda", "other-connector", "non-afd", "method", "backend"]
)
def test_unrelated_collective_failure_preserves_native_executor_behavior(
    profiler_rpc_case, scope
):
    case = profiler_rpc_case
    config = case.engine.vllm_config
    method = "profile"
    if scope == "cuda":
        config.device_config.device_type = "cuda"
    elif scope == "other-connector":
        config.additional_config["afd"]["connector"] = CAMP2P_CONNECTOR
    elif scope == "non-afd":
        config.additional_config.clear()
    elif scope == "method":
        method = "get_supported_tasks"
    else:
        case.executor = NonMultiprocProfilerExecutor(case.executor.failure)
        case.engine.model_executor = case.executor
    original = case.executor.failure
    with pytest.raises(TimeoutError) as caught:
        case.engine.collective_rpc(method)
    assert caught.value is original
    case.executor.responses.append(["native response"])
    assert case.engine.collective_rpc("get_supported_tasks") == ["native response"]
    assert case.engine.input_queue.empty()


def test_successful_profiler_rpc_preserves_native_result_and_next_execution(
    profiler_rpc_case,
):
    case = profiler_rpc_case
    case.executor.failure = None
    case.executor.responses.extend(([None], ["model output"]))
    assert case.engine.collective_rpc("profile", kwargs={"is_start": False}) == [None]
    assert case.executor.execute_model(None) == ["model output"]
    assert case.engine.input_queue.empty()


def test_multiproc_subclass_failure_notifies_native_fatal_queue(profiler_rpc_case):
    case = profiler_rpc_case
    executor = MultiprocProfilerSubclass(case.executor.failure)
    executor.failure_callback = case.executor.failure_callback
    case.engine.model_executor = executor
    with pytest.raises(TimeoutError):
        case.engine.collective_rpc("profile")
    executor.responses.append([None])
    with pytest.raises(RuntimeError, match="^Executor failed\\.$"):
        executor.execute_model(None)
    with pytest.raises(RuntimeError, match="^Executor failed\\.$"):
        case.engine._process_input_queue()


@pytest.mark.parametrize("connector", [HCCL_P2P_CONNECTOR, WINDOW_CONNECTOR])
def test_failed_ffn_profiler_shutdown_does_not_send_stop_rpc(
    profiler_rpc_case, monkeypatch, connector
):
    case = profiler_rpc_case
    case.engine.vllm_config.additional_config["afd"].update(
        {"role": "ffn", "connector": connector, "async": connector == WINDOW_CONNECTOR}
    )
    monkeypatch.setattr(
        sys.modules["vllm.v1.engine.core"],
        "cleanup_dist_env_and_memory",
        lambda: None,
        raising=False,
    )
    with pytest.raises(TimeoutError):
        case.engine.collective_rpc("afd_profiler_status")
    case.executor.responses.append([None])
    case.engine.shutdown()
    assert case.executor.shutdown_complete
    assert [wire[0] for wire in case.executor.transmitted] == ["afd_profiler_status"]


def test_profiler_failure_without_callback_still_rejects_model_rpc(profiler_rpc_case):
    case = profiler_rpc_case
    case.executor.failure_callback = None
    original = case.executor.failure
    with pytest.raises(TimeoutError) as caught:
        case.engine.collective_rpc("profile")
    assert caught.value is original
    case.executor.responses.append([None])
    with pytest.raises(RuntimeError, match="^Executor failed\\.$"):
        case.executor.execute_model(None)


def test_native_profiler_timeout_blocks_delayed_reply_and_model_rpc():
    pytest.importorskip("torch")
    pytest.importorskip("vllm")
    pytest.importorskip("torch_npu")
    pytest.importorskip("vllm_ascend")
    from tests.unit.fakes.profiler_control import make_native_profiler_engine_case

    case = make_native_profiler_engine_case()
    patch_module = _load_patch_module()
    with pytest.raises(TimeoutError, match="RPC call to profile timed out"):
        # Call the installed seam directly so this case does not mutate native
        # class methods for other tests; the native executor/worker stay real.
        patch_module.core_module.EngineCore.collective_rpc(
            case.engine, "profile", timeout=0, kwargs={"is_start": False}
        )
    case.dispatch_pending()
    for operation in (
        lambda: case.engine.collective_rpc("afd_profiler_status"),
        lambda: case.executor.execute_model(None),
    ):
        with pytest.raises(RuntimeError, match="^Executor failed\\.$"):
            operation()
    assert case.queues.responses.get_nowait() == (case.success, None)
    assert [wire[0] for wire in case.queues.transmitted] == ["profile"]
    with pytest.raises(RuntimeError, match="Executor failed"):
        case.engine._handle_client_request(*case.engine.input_queue.get_nowait())


def test_engine_core_patch_skips_kv_scheduler_init_for_ffn(monkeypatch):
    core_module = _install_fake_vllm_core(monkeypatch)
    patch_module = _load_patch_module()
    importlib.reload(patch_module)

    class Executor:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config
            self.calls = []

        def register_failure_callback(self, callback):
            self.callback = callback

        def collective_rpc(self, method):
            self.calls.append(method)

        def shutdown(self):
            self.calls.append("shutdown")

    from afd_plugin.compat.patches.engine_core import _AFDFFNNoopScheduler

    engine = core_module.EngineCore(_config("ffn"), Executor, log_stats=True)

    assert not hasattr(engine, "original_init_called")
    assert engine.afd_config.role == "ffn"
    assert isinstance(engine.scheduler, _AFDFFNNoopScheduler)
    assert engine.structured_output_manager is None
    assert isinstance(engine.model_executor, Executor)


def test_ffn_noop_scheduler_tolerates_late_patch_load():
    """A cold FFN engine loads the patches mid-native-init.

    The native frame then runs on with the noop scheduler returned by the
    patched ``_initialize_kv_caches``, so the noop must expose every
    scheduler attribute upstream touches after KV-cache setup — including
    the ``ec_connector`` output-aggregator check and the ready handshake's
    ``get_kv_event_publisher_config()`` probe.
    """
    from afd_plugin.compat.patches.engine_core import _AFDFFNNoopScheduler

    scheduler = _AFDFFNNoopScheduler()
    assert scheduler.connector is None
    assert scheduler.ec_connector is None
    assert scheduler.get_kv_connector() is None
    assert scheduler.get_kv_event_publisher_config() is None
    assert scheduler.has_requests() is False


def test_ffn_early_init_satisfies_native_ready_handshake():
    """Both plugin-loading orders must survive the native ready handshake.

    When the patches are installed before FFN EngineCore construction (fork
    inheritance, in-process engines), the FFN divert at the top of
    ``EngineCore.__init__`` runs and ``_make_ready_response`` later calls
    ``scheduler.get_kv_event_publisher_config()`` unconditionally. The
    early-loaded path therefore needs the same noop scheduler the
    late-loaded path already gets.
    """
    from afd_plugin.compat.patches.engine_core import _AFDFFNNoopScheduler

    noop = _AFDFFNNoopScheduler()
    assert noop.connector is None
    assert noop.ec_connector is None
    assert noop.get_kv_connector() is None
    assert noop.get_ec_connector() is None
    assert noop.get_kv_event_publisher_config() is None
    assert noop.has_requests() is False
    assert noop.has_unfinished_requests() is False


def test_engine_core_patch_leaves_cuda_non_ffn_path_untouched(monkeypatch):
    core_module = _install_fake_vllm_core(monkeypatch)
    _load_patch_module()
    monkeypatch.setitem(sys.modules, "vllm_ascend", None)

    class Executor:
        max_concurrent_batches = 1

        def __init__(self, vllm_config):
            self.vllm_config = vllm_config
            self.warmup_called = False
            self.kv_cache_layout = None

        def get_kv_cache_specs(self):
            return []

        def get_supported_kv_cache_layouts(self):
            return ["layered"]

        def set_kv_cache_layout(self, layout_name):
            self.kv_cache_layout = layout_name

        def initialize_from_config(self, kv_cache_configs):
            self.kv_cache_configs = kv_cache_configs

        def compile_or_warm_up_model(self):
            self.warmup_called = True

        def shutdown(self):
            self.shutdown_called = True

    config = _config("attention")
    config.device_config = SimpleNamespace(device_type="cuda")
    engine = core_module.EngineCore(config, Executor, log_stats=False)

    assert not hasattr(engine, "original_init_called")
    assert isinstance(engine.model_executor, Executor)
    assert engine.scheduler is not None
    assert engine.available_gpu_memory_for_kv_cache == -1
    # vLLM 0.30.0 split warmup out of Executor.initialize_from_config; the
    # AFD copy of _initialize_kv_caches must still drive it for non-FFN
    # engines or CUDA graphs would never be captured.
    assert engine.model_executor.warmup_called
    # vLLM 0.30.0 resolves the KV cache layout before memory profiling and
    # pushes it onto the workers; the AFD copy must preserve that.
    assert engine.model_executor.kv_cache_layout == "layered"


def test_engine_core_patch_imports_ascend_kv_cache_patch_on_npu(monkeypatch):
    core_module = _install_fake_vllm_core(monkeypatch)
    _load_patch_module()
    imported = []
    real_import = __import__

    def tracking_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm_ascend.patch.platform.patch_kv_cache_utils":
            imported.append(name)
            return types.ModuleType(name)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", tracking_import)

    class Executor:
        max_concurrent_batches = 1

        def __init__(self, vllm_config):
            self.vllm_config = vllm_config

        def get_kv_cache_specs(self):
            return []

        def get_supported_kv_cache_layouts(self):
            return ["layered"]

        def set_kv_cache_layout(self, layout_name):
            return None

        def initialize_from_config(self, kv_cache_configs):
            self.kv_cache_configs = kv_cache_configs

        def compile_or_warm_up_model(self):
            return None

        def shutdown(self):
            self.shutdown_called = True

    config = _config("attention")
    config.device_config = SimpleNamespace(device_type="npu")
    engine = core_module.EngineCore(config, Executor, log_stats=False)

    assert imported == ["vllm_ascend.patch.platform.patch_kv_cache_utils"]
    assert engine.scheduler is not None


def test_async_attention_loop_publishes_counts_via_upstream_hook(monkeypatch):
    """vLLM 0.30.0 publishes request counts from the base busy loop.

    The AFD async-Attention engine therefore runs the copied upstream loop
    unchanged and relies on ``_maybe_publish_request_counts``; the former
    AFD publication helpers must be gone.
    """
    core_module = _install_fake_vllm_core(monkeypatch)
    _load_patch_module()

    from afd_plugin.compat.patches import engine_core as engine_core_patch

    assert not hasattr(engine_core_patch, "_run_async_attention_busy_loop")
    assert not hasattr(engine_core_patch, "_publish_async_attention_request_counts")

    class Executor:
        max_concurrent_batches = 1

        def __init__(self, vllm_config):
            self.vllm_config = vllm_config
            self.sleeping = False

        def get_kv_cache_specs(self):
            return []

        def get_supported_kv_cache_layouts(self):
            return ["layered"]

        def set_kv_cache_layout(self, layout_name):
            return None

        def initialize_from_config(self, kv_cache_configs):
            self.kv_cache_configs = kv_cache_configs

        def compile_or_warm_up_model(self):
            return None

        def shutdown(self):
            return None

    engine = core_module.EngineCoreProc(
        _config("attention", async_dp=True),
        Executor,
        log_stats=False,
    )
    engine.engine_index = 2
    engine.publish_dp_lb_stats = True
    engine.last_counts = (0, 0)
    published = []
    engine.output_queue = SimpleNamespace(
        put_nowait=lambda output: published.append(output)
    )

    loop_states = iter((True, True, False))
    count_states = iter(((0, 1), (1, 0), (1, 0), (0, 0)))
    engine._handle_shutdown = lambda: next(loop_states)
    engine._process_input_queue = lambda: setattr(
        engine.scheduler,
        "request_counts",
        next(count_states),
    )
    engine._process_engine_step = lambda: setattr(
        engine.scheduler,
        "request_counts",
        next(count_states),
    )

    def forbidden_sync_path(*_args, **_kwargs):
        pytest.fail("async Attention must not enter DP-wave synchronization")

    engine._has_global_unfinished_reqs = forbidden_sync_path
    engine.execute_dummy_batch = forbidden_sync_path

    with pytest.raises(SystemExit):
        engine.run_busy_loop()

    published_stats = [
        output.scheduler_stats for destination, output in published if destination == -1
    ]
    # Counts changed (0,1) -> (1,0) -> (0,0): every change is published once
    # with the upstream kv_cache_usage stamp.
    assert [
        (stats.num_waiting_reqs, stats.num_running_reqs) for stats in published_stats
    ] == [(1, 0), (0, 1), (0, 0)]
    assert all(stats.kv_cache_usage == 0.0 for stats in published_stats)


def test_engine_core_patch_runs_and_stops_ffn_loop(monkeypatch):
    core_module = _install_fake_vllm_core(monkeypatch)
    _load_patch_module()

    class Executor:
        def __init__(self, vllm_config):
            self.calls = []

        def collective_rpc(self, method):
            self.calls.append(method)

        def shutdown(self):
            self.calls.append("shutdown")

    engine = core_module.EngineCoreProc(_config("ffn"), Executor, log_stats=True)
    engine.shutdown_state = _EngineShutdownState.RUNNING

    from afd_plugin.compat.patches import engine_core as engine_core_patch

    def request_shutdown(_seconds):
        engine.shutdown_state = _EngineShutdownState.REQUESTED

    monkeypatch.setattr(engine_core_patch.time, "sleep", request_shutdown)

    with pytest.raises(SystemExit):
        engine.run_busy_loop()

    assert engine.model_executor.calls == [
        "start_ffn_server_loop",
        "raise_ffn_loop_error_if_any",
        "stop_ffn_server_loop",
    ]


@pytest.fixture
def hccl_engine(monkeypatch):
    core_module = _install_fake_vllm_core(monkeypatch)
    patch_module = _load_patch_module()
    monkeypatch.setattr(patch_module.time, "sleep", lambda _seconds: None)

    class Executor:
        supported_tasks = ("generate",)

        def __init__(self, vllm_config):
            self.messages = []
            self.service_replies = deque()
            self.start_error = None
            self.stop_error = None
            self.shutdown_error = None
            self.profiler = ProfilerControlExecutor()
            self.shutdown_complete = False

        def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
            self.messages.append(method)
            if method in ("profile", "afd_profiler_status"):
                return self.profiler.collective_rpc(method, timeout, args, kwargs)
            if method in ("start_ffn_server_loop", "raise_ffn_loop_error_if_any"):
                if self.start_error is not None:
                    raise self.start_error
                return None
            if method == "stop_ffn_server_loop":
                if self.stop_error is not None:
                    raise self.stop_error
                return None
            if not self.service_replies:
                raise AssertionError("FFN engine polled after the service stopped")
            reply = self.service_replies.popleft()
            if isinstance(reply, BaseException):
                raise reply
            return reply

        def profile(self, is_start, profile_prefix):
            self.collective_rpc(
                "profile", kwargs={"is_start": is_start, "profile_prefix": profile_prefix}
            )

        def shutdown(self):
            if self.shutdown_error is not None:
                raise self.shutdown_error
            self.shutdown_complete = True

    config = _config("ffn")
    config.additional_config["afd"]["connector"] = HCCL_P2P_CONNECTOR
    engine = core_module.EngineCoreProc(config, Executor, log_stats=False)
    engine.shutdown_state = _EngineShutdownState.RUNNING
    engine.engines_running = False
    engine.input_queue = queue.Queue()
    engine.output_queue = queue.Queue()
    engine.process_input_queue_block = True
    return engine


@pytest.fixture
def hccl_distributed_resources(monkeypatch, hccl_engine):
    resources = SimpleNamespace(is_initialized=True)

    def cleanup_dist_env_and_memory():
        resources.is_initialized = False

    monkeypatch.setattr(
        sys.modules["vllm.v1.engine.core"],
        "cleanup_dist_env_and_memory",
        cleanup_dist_env_and_memory,
        raising=False,
    )
    return resources


@pytest.fixture
def ff_npu_profiler_socket(hccl_engine, tmp_path_factory, monkeypatch):
    path = make_control_socket_path(tmp_path_factory)
    monkeypatch.setenv("AFD_NPU_FFN_PROFILER_ENABLE", "1")
    monkeypatch.setenv("AFD_NPU_FFN_PROFILER_CONTROL_PATH", str(path))
    hccl_engine.vllm_config.device_config = SimpleNamespace(device_type="npu")
    hccl_engine.vllm_config.profiler_config = None
    return path


@pytest.mark.parametrize("failed", [False, True])
def test_headless_ffn_control_uses_own_executor_and_closes_on_exit(
    hccl_engine, ff_npu_profiler_socket, failed
):
    path = ff_npu_profiler_socket
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(1)

        def open_control():
            client.connect(str(path))
            client.sendall(b'{"operation":"stop"}\n')

        hccl_engine.open_control = open_control
        hccl_engine.input_queue.put_nowait(
            (_EngineCoreRequestType.UTILITY, ("control", "open_control"))
        )
        hccl_engine.model_executor.service_replies.append(
            RuntimeError("service failed") if failed else [False]
        )
        with pytest.raises(RuntimeError if failed else SystemExit):
            hccl_engine.run_busy_loop()
        assert json.loads(client.recv(65_536)) == {
            "ok": True,
            "role": "ffn",
            "accepted": True,
        }
        assert not path.exists()
    assert (
        hccl_engine.model_executor.profiler.profile.session.status()["requested"]
        is False
    )
    assert hccl_engine.model_executor.messages == [
        "start_ffn_server_loop",
        "profile",
        "poll_hccl_ffn_service",
        *([] if failed else ["stop_ffn_server_loop"]),
    ]


@pytest.mark.parametrize("failure", [TimeoutError("pending"), RuntimeError("partial")])
def test_headless_ffn_rpc_failure_uses_process_cleanup_without_more_collectives(
    hccl_engine, ff_npu_profiler_socket, hccl_distributed_resources, caplog, failure
):
    path = ff_npu_profiler_socket
    hccl_engine.model_executor.profiler.failure = failure
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(1)

        def open_control():
            client.connect(str(path))
            client.sendall(b'{"operation":"stop"}\n')

        hccl_engine.open_control = open_control
        hccl_engine.input_queue.put_nowait(
            (_EngineCoreRequestType.UTILITY, ("control", "open_control"))
        )
        with pytest.raises(FfnProfilerControlError, match="terminal") as terminal:
            try:
                hccl_engine.run_busy_loop()
            finally:
                hccl_engine.shutdown()
        assert terminal.value.__cause__ is failure
        assert json.loads(client.recv(65_536))["ok"] is False
    assert not path.exists()
    assert hccl_engine.model_executor.messages == ["start_ffn_server_loop", "profile"]
    assert hccl_engine.model_executor.shutdown_complete
    assert not hccl_distributed_resources.is_initialized
    assert "AFD HCCL FFN peer STOP complete." not in caplog.text
    assert "AFD HCCL FFN engine cleanup complete." not in caplog.text


@pytest.mark.parametrize(
    "method", ["start_ffn_server_loop", "poll_hccl_ffn_service", "stop_ffn_server_loop"]
)
@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError("pending"),
        RuntimeError("partial"),
        KeyboardInterrupt(),
        SystemExit(7),
    ],
)
def test_failed_hccl_management_rpc_uses_process_cleanup_without_more_collectives(
    hccl_engine, hccl_distributed_resources, caplog, method, failure
):
    executor = hccl_engine.model_executor
    if method == "start_ffn_server_loop":
        executor.start_error = failure
        expected = [method]
    elif method == "poll_hccl_ffn_service":
        executor.service_replies.append(failure)
        expected = ["start_ffn_server_loop", method]
    else:
        executor.service_replies.append([False])
        executor.stop_error = failure
        expected = ["start_ffn_server_loop", "poll_hccl_ffn_service", method]
    with pytest.raises(type(failure)) as terminal:
        try:
            hccl_engine.run_busy_loop()
        finally:
            hccl_engine.shutdown()
    assert terminal.value is failure
    assert executor.messages == expected
    assert executor.shutdown_complete
    assert not hccl_distributed_resources.is_initialized
    assert "AFD HCCL FFN peer STOP complete." not in caplog.text
    assert "AFD HCCL FFN engine cleanup complete." not in caplog.text


@pytest.mark.parametrize("replies", [([False],), ([True], [False])])
def test_hccl_engine_exits_cleanly_when_the_peer_stops(
    hccl_engine, hccl_distributed_resources, caplog, replies
):
    hccl_engine.model_executor.service_replies.extend(replies)

    with (
        caplog.at_level(logging.INFO, logger="fake-vllm-core"),
        pytest.raises(SystemExit) as exited,
    ):
        try:
            hccl_engine.run_busy_loop()
        finally:
            hccl_engine.shutdown()

    assert exited.value.code in (None, 0)
    assert hccl_engine.shutdown_state == _EngineShutdownState.SHUTTING_DOWN
    assert hccl_engine.model_executor.messages == [
        "start_ffn_server_loop",
        *["poll_hccl_ffn_service" for _ in replies],
        "stop_ffn_server_loop",
        "stop_ffn_server_loop",
    ]
    assert not hccl_distributed_resources.is_initialized
    assert [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("AFD HCCL FFN ")
    ] == [
        "AFD HCCL FFN peer STOP complete.",
        "AFD HCCL FFN engine cleanup complete.",
    ]


@pytest.mark.parametrize("boundary", ["requested", "interrupt", "worker-failure"])
def test_hccl_shutdown_completion_logs_require_successful_peer_stop(
    hccl_engine, hccl_distributed_resources, caplog, boundary
):
    if boundary == "requested":
        hccl_engine.shutdown_state = _EngineShutdownState.REQUESTED
    else:
        hccl_engine.model_executor.service_replies.append(
            KeyboardInterrupt() if boundary == "interrupt" else RuntimeError("failed")
        )
    error_type = {
        "worker-failure": RuntimeError,
        "interrupt": KeyboardInterrupt,
        "requested": SystemExit,
    }[boundary]

    with (
        caplog.at_level(logging.INFO, logger="fake-vllm-core"),
        pytest.raises(error_type),
    ):
        try:
            hccl_engine.run_busy_loop()
        finally:
            hccl_engine.shutdown()

    assert not hccl_distributed_resources.is_initialized
    assert "AFD HCCL FFN peer STOP complete." not in caplog.text
    assert "AFD HCCL FFN engine cleanup complete." not in caplog.text


@pytest.mark.parametrize(
    "shutdown_error", [KeyboardInterrupt(), RuntimeError("failed"), SystemExit(7)]
)
def test_hccl_engine_cleanup_does_not_advertise_success_during_an_active_error(
    hccl_engine, hccl_distributed_resources, caplog, shutdown_error
):
    hccl_engine.model_executor.service_replies.append([False])

    with caplog.at_level(logging.INFO, logger="fake-vllm-core"):
        with pytest.raises(SystemExit):
            hccl_engine.run_busy_loop()
        with pytest.raises(type(shutdown_error)):
            try:
                raise shutdown_error
            finally:
                hccl_engine.shutdown()

    assert not hccl_distributed_resources.is_initialized
    assert "AFD HCCL FFN peer STOP complete." in caplog.text
    assert "AFD HCCL FFN engine cleanup complete." not in caplog.text


@pytest.mark.parametrize("world_size,dp_size", [(2, 1), (8, 1), (1, 4)])
def test_hccl_engine_waits_for_every_executor_worker_to_stop(
    hccl_engine, world_size, dp_size
):
    parallel_config = hccl_engine.vllm_config.parallel_config
    parallel_config.world_size = world_size
    parallel_config.data_parallel_size = dp_size
    rank_count = world_size * dp_size
    hccl_engine.vllm_config.afd_config = replace(
        hccl_engine.vllm_config.afd_config,
        num_attention_ranks=rank_count,
        num_ffn_ranks=rank_count,
    )
    hccl_engine.model_executor.service_replies.extend(
        ([True] + [False] * (world_size - 1), [False] * world_size)
    )
    with pytest.raises(SystemExit) as exited:
        hccl_engine.run_busy_loop()
    assert exited.value.code in (None, 0)
    assert hccl_engine.model_executor.messages == [
        "start_ffn_server_loop",
        "poll_hccl_ffn_service",
        "poll_hccl_ffn_service",
        "stop_ffn_server_loop",
    ]


def test_hccl_engine_answers_management_utility_requests(hccl_engine):
    hccl_engine.input_queue.put_nowait(
        (
            _EngineCoreRequestType.UTILITY,
            ("supported-task-query", "get_supported_tasks"),
        )
    )
    hccl_engine.model_executor.service_replies.append([False])

    with pytest.raises(SystemExit):
        hccl_engine.run_busy_loop()

    assert hccl_engine.output_queue.get_nowait() == (
        "supported-task-query",
        ("generate",),
    )


@pytest.mark.parametrize("connector", [WINDOW_CONNECTOR, AFD_ASYNC_CONNECTOR])
def test_async_npu_ffn_replies_to_idle_profiler_rpc(hccl_engine, monkeypatch, connector):
    engine = hccl_engine
    config = engine.vllm_config
    config.device_config.device_type = "npu"
    config.afd_config = replace(config.afd_config, connector=connector, async_dp=True)
    engine.input_queue.put_nowait((_EngineCoreRequestType.ADD, None))
    engine.input_queue.put_nowait(
        (_EngineCoreRequestType.UTILITY, ("profile-stop", "profile", False))
    )
    engine.input_queue.put_nowait(
        (_EngineCoreRequestType.UTILITY, ("profile-start", "profile", True, "trace"))
    )

    from afd_plugin.compat.patches import engine_core as engine_core_patch

    def request_shutdown(_seconds):
        engine.shutdown_state = _EngineShutdownState.REQUESTED

    monkeypatch.setattr(engine_core_patch.time, "sleep", request_shutdown)

    with pytest.raises(SystemExit):
        engine.run_busy_loop()

    assert engine.output_queue.get_nowait() == ("profile-stop", None)
    assert engine.output_queue.get_nowait() == ("profile-start", None)
    (status,) = engine.collective_rpc("afd_profiler_status")
    assert status["pending"] and not status["applied"]
    assert status["profile_prefix"] == "trace"


def test_hccl_engine_propagates_executor_failure_from_input(hccl_engine):
    hccl_engine.input_queue.put_nowait((_EngineCoreRequestType.EXECUTOR_FAILED, b""))
    hccl_engine.model_executor.service_replies.append([False])

    with pytest.raises(RuntimeError, match="Executor failed"):
        hccl_engine.run_busy_loop()


def test_hccl_engine_completes_requested_shutdown_through_native_state(hccl_engine):
    hccl_engine.shutdown_state = _EngineShutdownState.REQUESTED

    with pytest.raises(SystemExit) as exited:
        hccl_engine.run_busy_loop()

    assert exited.value.code in (None, 0)
    assert hccl_engine.shutdown_state == _EngineShutdownState.SHUTTING_DOWN


def test_hccl_engine_shutdown_preserves_primary_failure_and_resources(
    hccl_engine, hccl_distributed_resources
):
    native_error = ValueError("native FFN compute failed")
    primary_error = RuntimeError("AFD NPU FFN worker loop failed")
    primary_error.__cause__ = native_error
    hccl_engine.model_executor.service_replies.append(primary_error)
    hccl_engine.model_executor.shutdown_error = RuntimeError(
        "FFN receive still pending"
    )

    with pytest.raises(RuntimeError, match="worker loop failed") as failure:
        try:
            hccl_engine.run_busy_loop()
        finally:
            hccl_engine.shutdown()

    assert failure.value is primary_error
    assert failure.value.__cause__ is native_error
    assert hccl_distributed_resources.is_initialized


@pytest.mark.parametrize("clean_exit", [False, True])
def test_hccl_engine_shutdown_reports_cleanup_failure(
    hccl_engine, hccl_distributed_resources, caplog, clean_exit
):
    cleanup_error = RuntimeError("FFN receive still pending")
    hccl_engine.model_executor.shutdown_error = cleanup_error
    hccl_engine.model_executor.service_replies.append([False])

    with (
        caplog.at_level(logging.INFO, logger="fake-vllm-core"),
        pytest.raises(RuntimeError, match="receive still pending") as failure,
    ):
        try:
            if clean_exit:
                hccl_engine.run_busy_loop()
        finally:
            hccl_engine.shutdown()

    assert failure.value is cleanup_error
    assert hccl_distributed_resources.is_initialized
    assert "AFD HCCL FFN engine cleanup complete." not in caplog.text


def test_hccl_engine_shutdown_releases_resources_after_executor_stops(
    hccl_engine, hccl_distributed_resources
):
    hccl_engine.shutdown()

    assert not hccl_distributed_resources.is_initialized


@pytest.mark.parametrize(
    "connector", ["P2pNcclAFDConnector", CAMP2P_CONNECTOR, HCCL_P2P_CONNECTOR]
)
def test_late_loaded_ffn_shutdown_releases_resources_without_advertising_peer_stop(
    hccl_engine, hccl_distributed_resources, caplog, connector
):
    config = _config("ffn")
    config.additional_config["afd"]["connector"] = connector
    # A native constructor already on the stack reaches the newly patched KV
    # method without re-entering the AFD constructor installed during startup.
    engine = object.__new__(type(hccl_engine))
    engine.vllm_config = config
    engine.model_executor = hccl_engine.model_executor
    cache_config = engine._initialize_kv_caches(config)

    with caplog.at_level(logging.INFO, logger="fake-vllm-core"):
        engine.shutdown()

    assert cache_config.kv_cache_groups == []
    assert not hccl_distributed_resources.is_initialized
    assert "AFD HCCL FFN peer STOP complete." not in caplog.text
    assert "AFD HCCL FFN engine cleanup complete." not in caplog.text


@pytest.mark.parametrize(
    "rank_count,reply",
    [(1, []), (1, [None]), (1, [True, False]), (2, [False]), (2, [False, 0])],
)
def test_hccl_engine_requires_one_boolean_per_executor_worker(
    hccl_engine, rank_count, reply
):
    hccl_engine.vllm_config.parallel_config.world_size = rank_count
    hccl_engine.vllm_config.afd_config = replace(
        hccl_engine.vllm_config.afd_config,
        num_attention_ranks=rank_count,
        num_ffn_ranks=rank_count,
    )
    hccl_engine.model_executor.service_replies.append(reply)

    with pytest.raises(RuntimeError, match="one boolean"):
        hccl_engine.run_busy_loop()

    assert hccl_engine.model_executor.messages == [
        "start_ffn_server_loop",
        "poll_hccl_ffn_service",
        "stop_ffn_server_loop",
    ]


def test_hccl_worker_failure_preserves_cause_and_uses_process_cleanup(
    hccl_engine, hccl_distributed_resources
):
    native_error = ValueError("native FFN compute failed")
    worker_error = RuntimeError("AFD NPU FFN worker loop failed")
    worker_error.__cause__ = native_error
    hccl_engine.model_executor.service_replies.append(worker_error)
    with pytest.raises(RuntimeError, match="worker loop failed") as failure:
        try:
            hccl_engine.run_busy_loop()
        finally:
            hccl_engine.shutdown()

    assert failure.value is worker_error
    assert failure.value.__cause__ is native_error
    assert hccl_engine.model_executor.messages == [
        "start_ffn_server_loop",
        "poll_hccl_ffn_service",
    ]
    assert hccl_engine.model_executor.shutdown_complete
    assert not hccl_distributed_resources.is_initialized


def test_hccl_engine_reports_cleanup_failure_after_peer_stop(hccl_engine, caplog):
    cleanup_error = RuntimeError("HCCL worker cleanup failed after peer STOP")
    hccl_engine.model_executor.service_replies.append([False])
    hccl_engine.model_executor.stop_error = cleanup_error

    with (
        caplog.at_level(logging.INFO, logger="fake-vllm-core"),
        pytest.raises(RuntimeError, match="cleanup failed after peer STOP") as failure,
    ):
        hccl_engine.run_busy_loop()

    assert failure.value is cleanup_error
    assert "AFD HCCL FFN peer STOP complete." not in caplog.text
    assert "AFD HCCL FFN engine cleanup complete." not in caplog.text
    assert hccl_engine.model_executor.messages == [
        "start_ffn_server_loop",
        "poll_hccl_ffn_service",
        "stop_ffn_server_loop",
    ]


def test_shutdown_rpc_failure_after_peer_stop_cannot_advertise_clean_exit(
    hccl_engine, hccl_distributed_resources, caplog
):
    hccl_engine.model_executor.service_replies.append([False])
    with (
        caplog.at_level(logging.INFO, logger="fake-vllm-core"),
        pytest.raises(SystemExit),
    ):
        hccl_engine.run_busy_loop()
    hccl_engine.model_executor.stop_error = RuntimeError("shutdown RPC failed")
    hccl_engine.shutdown()
    assert hccl_engine.model_executor.shutdown_complete
    assert not hccl_distributed_resources.is_initialized
    assert "AFD HCCL FFN peer STOP complete." in caplog.text
    assert "AFD HCCL FFN engine cleanup complete." not in caplog.text
    prior_requests = list(hccl_engine.model_executor.messages)
    hccl_engine.shutdown()
    assert hccl_engine.model_executor.messages == prior_requests


def test_engine_core_ffn_readiness_log_follows_start_rpc(monkeypatch):
    core_module = _install_fake_vllm_core(monkeypatch)
    patch_module = _load_patch_module()
    importlib.reload(patch_module)

    events = []

    class Executor:
        def __init__(self, vllm_config):
            self.calls = []

        def collective_rpc(self, method):
            events.append(f"rpc:{method}")

        def shutdown(self):
            self.calls.append("shutdown")

    engine = core_module.EngineCoreProc(_config("ffn"), Executor, log_stats=True)
    engine.shutdown_state = _EngineShutdownState.RUNNING

    from afd_plugin.compat.patches import engine_core as engine_core_patch

    def request_shutdown(_seconds):
        events.append("sleep")
        engine.shutdown_state = _EngineShutdownState.REQUESTED

    monkeypatch.setattr(engine_core_patch.time, "sleep", request_shutdown)

    original_info = core_module.logger.info

    def recording_info(message, *args, **kwargs):
        events.append("log:started")
        return original_info(message, *args, **kwargs)

    monkeypatch.setattr(core_module.logger, "info", recording_info)

    with pytest.raises(SystemExit):
        engine.run_busy_loop()

    # The readiness log must not precede the collective start RPC: it is only
    # emitted after every FFN worker entered its connector loop.
    assert events.index("rpc:start_ffn_server_loop") < events.index("log:started")
    assert events.index("log:started") < events.index("rpc:raise_ffn_loop_error_if_any")


def test_engine_core_ffn_start_rpc_failure_emits_no_readiness_log(monkeypatch, caplog):
    core_module = _install_fake_vllm_core(monkeypatch)
    patch_module = _load_patch_module()
    importlib.reload(patch_module)

    class Executor:
        def __init__(self, vllm_config):
            self.calls = []

        def collective_rpc(self, method):
            if method == "start_ffn_server_loop":
                raise RuntimeError("start failed")
            self.calls.append(method)

        def shutdown(self):
            self.calls.append("shutdown")

    engine = core_module.EngineCoreProc(_config("ffn"), Executor, log_stats=True)
    engine.shutdown_state = _EngineShutdownState.RUNNING

    with (
        caplog.at_level(logging.INFO, logger="fake-vllm-core"),
        pytest.raises(RuntimeError, match="start failed"),
    ):
        engine.run_busy_loop()

    assert "AFD FFN EngineCore started; workers run connector loop." not in caplog.text
