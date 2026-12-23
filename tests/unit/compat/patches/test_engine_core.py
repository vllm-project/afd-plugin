# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# mypy: disable-error-code="attr-defined"

from __future__ import annotations

import importlib
import logging
import queue
import sys
import types
from enum import IntEnum
from types import SimpleNamespace
from typing import Any

import pytest

from afd_plugin.compat.vllm import ASCEND_VLLM_VERSION, TARGET_VLLM_VERSION


class _EngineShutdownState(IntEnum):
    RUNNING = 0
    REQUESTED = 1


def _install_fake_vllm_core(
    monkeypatch: pytest.MonkeyPatch,
    *,
    device_type: str = "cuda",
):
    # Reload a fresh patch module against the fake, leaving any existing real
    # module and its already-imported references untouched. Undo restores both
    # the sys.modules entry and the package attribute, including when absent.
    patch_name = "afd_plugin.compat.patches.engine_core"
    patch_package = importlib.import_module("afd_plugin.compat.patches")
    monkeypatch.setitem(sys.modules, patch_name, None)
    monkeypatch.delitem(sys.modules, patch_name)
    monkeypatch.setattr(patch_package, "engine_core", None, raising=False)

    vllm_module = types.ModuleType("vllm")
    vllm_module.__version__ = (
        ASCEND_VLLM_VERSION if device_type == "npu" else TARGET_VLLM_VERSION
    )
    platforms_module = types.ModuleType("vllm.platforms")
    platforms_module.current_platform = SimpleNamespace(device_type=device_type)
    vllm_v1_module = types.ModuleType("vllm.v1")
    vllm_engine_module = types.ModuleType("vllm.v1.engine")
    core_module = types.ModuleType("vllm.v1.engine.core")
    plugins_module = types.ModuleType("vllm.plugins")

    def load_general_plugins():
        return None

    plugins_module.load_general_plugins = load_general_plugins

    class EngineCoreRequestType:
        UTILITY = "utility"

    class UtilityResult:
        def __init__(self, result):
            self.result = result

    class UtilityOutput:
        def __init__(self, call_id):
            self.call_id = call_id
            self.failure_message = None
            self.result = None

    class EngineCoreOutputs:
        def __init__(self, *, utility_output):
            self.utility_output = utility_output

    class EngineCore:
        def __init__(
            self,
            vllm_config,
            executor_class,
            collect_stats,
            executor_fail_callback=None,
            include_finished_set=False,
        ):
            self.vllm_config = vllm_config
            self.model_executor = executor_class(vllm_config)
            self.structured_output_manager = object()
            core_module.measure_encoder_output_widths(vllm_config, self.collective_rpc)
            plan = self._initialize_kv_caches(vllm_config)
            self.scheduler = vllm_config.scheduler_config.get_scheduler_cls()(
                kv_cache_config=plan,
                collect_stats=collect_stats,
            )
            self.prefix_hash_config = (
                SimpleNamespace(
                    hash_algo=vllm_config.cache_config.prefix_caching_hash_algo,
                    num_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
                )
                if vllm_config.cache_config.enable_prefix_caching
                else None
            )

        def shutdown(self):
            self.original_shutdown_called = True

        def _initialize_kv_caches(self, vllm_config):
            # The planner and connector startup are native on both backends.
            return vllm_config.cache_config.native_plan

        def get_supported_tasks(self):
            supported_tasks = self.model_executor.supported_tasks
            self._log_pooler_config(supported_tasks)
            return supported_tasks

        def _log_pooler_config(self, supported_tasks):
            del supported_tasks
            if self._pooler_config_logged:
                return

            model_config = self.vllm_config.model_config
            pooler_config = model_config.pooler_config
            if (
                self.vllm_config.parallel_config.data_parallel_rank_local
                or model_config.runner_type != "pooling"
                or pooler_config is None
            ):
                return

        def checkpoint_state(self):
            return self._checkpoint_state, self._checkpoint_error

        def get_weight_version(self):
            return self._weight_version

        def reset_mm_cache(self):
            if self.scheduler.has_unfinished_requests():
                return
            if self.mm_receiver_cache is not None:
                self.mm_receiver_cache.clear_cache()
            self.model_executor.reset_mm_cache()

        def _handle_client_request(self, request_type, request):
            if request_type != EngineCoreRequestType.UTILITY:
                raise AssertionError(f"unexpected request type: {request_type}")

            client_idx, call_id, method_name, args = request
            output = UtilityOutput(call_id)
            try:
                result = getattr(self, method_name)(*args)
                output.result = UtilityResult(result)
            except Exception as exc:
                output.failure_message = f"Call to {method_name} method failed: {exc}"
            self.output_queue.put_nowait(
                (client_idx, EngineCoreOutputs(utility_output=output))
            )

        def collective_rpc(self, _method, *args, **kwargs):
            return []

    class EngineCoreProc(EngineCore):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.input_queue: queue.Queue[Any] = queue.Queue()
            self.output_queue: queue.Queue[Any] = queue.Queue()

        def _make_ready_response(self):
            return SimpleNamespace(prefix_hash_config=self.prefix_hash_config)

        def run_busy_loop(self):
            self.original_run_busy_loop_called = True

    class DPEngineCoreProc(EngineCoreProc):
        pass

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

    core_module.CheckpointState = SimpleNamespace(RUNNING="running")
    core_module.EngineCore = EngineCore
    core_module.EngineCoreProc = EngineCoreProc
    core_module.DPEngineCoreProc = DPEngineCoreProc
    core_module.EngineCoreRequestType = EngineCoreRequestType
    core_module.EngineShutdownState = _EngineShutdownState
    core_module.VLLM_VERSION = vllm_module.__version__
    core_module.logger = logging.getLogger("fake-vllm-core")
    core_module.KVCacheConfig = SimpleNamespace
    core_module.PauseState = SimpleNamespace(UNPAUSED=object())
    core_module.measure_encoder_output_widths = lambda _config, _rpc: None
    core_module.fault_tolerant_wrapper = fault_tolerant_wrapper
    core_module.get_watch_dog = lambda: SimpleNamespace(feed=lambda: None)
    monkeypatch.setitem(sys.modules, "vllm", vllm_module)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms_module)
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


def _native_executor(vllm_config):
    return SimpleNamespace(vllm_config=vllm_config, supported_tasks=())


def _config(role: str | None, *, device_type: str = "cuda"):
    class SchedulerConfig:
        enable_chunked_prefill = False
        scheduler_cls = SimpleNamespace

        def get_scheduler_cls(self):
            return self.scheduler_cls

    return SimpleNamespace(
        additional_config={} if role is None else {"afd": {"role": role}},
        parallel_config=SimpleNamespace(data_parallel_rank_local=0),
        device_config=SimpleNamespace(device_type=device_type),
        scheduler_config=SchedulerConfig(),
        cache_config=SimpleNamespace(
            enable_prefix_caching=False,
            prefix_caching_hash_algo="builtin",
            native_plan=object(),
        ),
        model_config=SimpleNamespace(runner_type="generate", pooler_config=None),
    )


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_engine_core_patch_skips_kv_scheduler_init_for_ffn(monkeypatch, device_type):
    core_module = _install_fake_vllm_core(monkeypatch, device_type=device_type)
    patch_module = _load_patch_module()
    importlib.reload(patch_module)

    config = _config("ffn", device_type=device_type)
    if device_type == "npu":
        engine = core_module.EngineCore(config, _native_executor, log_stats=True)
        assert engine.log_stats
    else:
        engine = core_module.EngineCore(config, _native_executor, collect_stats=True)
        assert engine.collect_stats
        assert engine.get_weight_version() == "default"
        assert engine.checkpoint_state() == (core_module.CheckpointState.RUNNING, None)
        assert engine.scheduler.make_stats() is None
        assert engine.scheduler.pause_state is core_module.PauseState.UNPAUSED

    assert engine.afd_config.role == "ffn"
    assert engine.get_supported_tasks() == ()
    assert engine.scheduler.get_kv_event_publisher_config() is None
    assert engine.structured_output_manager is None
    assert config.cache_config.num_gpu_blocks == 0
    assert config.cache_config.num_cpu_blocks == 0


@pytest.mark.parametrize(
    ("device_type", "chunked_prefill", "expected_chunked_prefill"),
    [("cuda", True, True), ("cuda", False, False), ("npu", True, False)],
)
def test_late_loaded_ffn_returns_empty_kv_without_executor(
    monkeypatch, device_type, chunked_prefill, expected_chunked_prefill
):
    core = _install_fake_vllm_core(monkeypatch, device_type=device_type)
    _load_patch_module()
    config = _config("ffn", device_type=device_type)
    config.cache_config.enable_prefix_caching = True
    config.scheduler_config.enable_chunked_prefill = chunked_prefill

    result = core.EngineCore._initialize_kv_caches(SimpleNamespace(), config)

    assert result.num_blocks == 0
    assert result.kv_cache_tensors == []
    assert result.kv_cache_groups == []
    assert config.cache_config.num_gpu_blocks == 0
    assert config.cache_config.num_cpu_blocks == 0
    assert config.cache_config.enable_prefix_caching is False
    assert config.scheduler_config.enable_chunked_prefill is expected_chunked_prefill
    scheduler = config.scheduler_config.get_scheduler_cls()()
    assert scheduler.connector is None
    assert scheduler.ec_connector is None
    assert scheduler.get_kv_connector() is None
    assert scheduler.get_ec_connector() is None
    assert scheduler.get_kv_event_publisher_config() is None
    assert scheduler.make_stats() is None
    assert scheduler.has_requests() is False
    assert scheduler.has_unfinished_requests() is False


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
@pytest.mark.parametrize("role", [None, "attention"])
def test_non_ffn_scheduler_receives_native_kv_plan_and_stats(
    monkeypatch, device_type, role
):
    core = _install_fake_vllm_core(monkeypatch, device_type=device_type)
    _load_patch_module()
    config = _config(role, device_type=device_type)
    if device_type == "npu":
        engine = core.EngineCore(config, _native_executor, log_stats=True)
    else:
        engine = core.EngineCore(config, _native_executor, collect_stats=True)

    assert engine.scheduler.kv_cache_config is config.cache_config.native_plan
    assert engine.scheduler.collect_stats is True


@pytest.mark.parametrize("role", [None, "attention"])
def test_non_ffn_ready_response_keeps_native_prefix_hash_config(monkeypatch, role):
    core = _install_fake_vllm_core(monkeypatch)
    _load_patch_module()
    config = _config(role)
    config.cache_config.enable_prefix_caching = True
    config.num_hash_lookahead_tokens = 3

    engine = core.EngineCoreProc(config, _native_executor, collect_stats=False)
    assert engine._make_ready_response().prefix_hash_config == SimpleNamespace(
        hash_algo="builtin", num_lookahead_tokens=3
    )


@pytest.mark.parametrize("engine_type", ["EngineCoreProc", "DPEngineCoreProc"])
def test_non_ffn_keeps_native_busy_loop_exit(monkeypatch, engine_type):
    core = _install_fake_vllm_core(monkeypatch)

    def exit_native_loop(self):
        raise SystemExit(engine_type)

    engine_class = getattr(core, engine_type)
    monkeypatch.setattr(engine_class, "run_busy_loop", exit_native_loop)
    engine = engine_class(_config(None), _native_executor, collect_stats=False)
    _load_patch_module()
    engine._handle_shutdown = lambda: False

    with pytest.raises(SystemExit, match=engine_type):
        engine.run_busy_loop()


@pytest.mark.parametrize("role", [None, "attention"])
def test_npu_measures_encoder_widths_before_kv_allocation(monkeypatch, role):
    core = _install_fake_vllm_core(monkeypatch, device_type="npu")
    config = _config(role, device_type="npu")
    config.ec_transfer_config = SimpleNamespace(
        is_ec_producer=True, mm_encoder_output_widths={}
    )
    widths = {"image": 1024}

    def measure_encoder_output_widths(config, _rpc):
        config.ec_transfer_config.mm_encoder_output_widths = widths

    def allocate_kv_cache(self, vllm_config):
        # The native EC producer must dummy-encode before KV memory allocation.
        return dict(vllm_config.ec_transfer_config.mm_encoder_output_widths)

    monkeypatch.setattr(
        core, "measure_encoder_output_widths", measure_encoder_output_widths
    )
    monkeypatch.setattr(core.EngineCore, "_initialize_kv_caches", allocate_kv_cache)
    _load_patch_module()

    engine = core.EngineCore(config, _native_executor, log_stats=False)

    assert engine.scheduler.kv_cache_config == widths


@pytest.mark.parametrize("engine_type", ["EngineCoreProc", "DPEngineCoreProc"])
def test_engine_core_patch_runs_and_stops_ffn_loop(monkeypatch, engine_type):
    core_module = _install_fake_vllm_core(monkeypatch, device_type="npu")
    _load_patch_module()

    class Executor:
        def __init__(self, vllm_config):
            self.calls = []

        def collective_rpc(self, method):
            self.calls.append(method)

        def shutdown(self):
            self.calls.append("shutdown")

    engine_class = getattr(core_module, engine_type)
    engine = engine_class(_config("ffn", device_type="npu"), Executor, log_stats=True)
    engine.shutdown_state = _EngineShutdownState.RUNNING
    watchdog_feeds = []
    monkeypatch.setattr(
        core_module,
        "get_watch_dog",
        lambda: SimpleNamespace(feed=lambda: watchdog_feeds.append(True)),
    )

    from afd_plugin.compat.patches import engine_core as engine_core_patch

    def request_shutdown(_seconds):
        engine.shutdown_state = _EngineShutdownState.REQUESTED

    monkeypatch.setattr(engine_core_patch.time, "sleep", request_shutdown)

    with pytest.raises(SystemExit):
        engine.run_busy_loop()

    assert watchdog_feeds == [True]
    assert engine.model_executor.calls == [
        "start_ffn_server_loop",
        "raise_ffn_loop_error_if_any",
        "stop_ffn_server_loop",
    ]


def test_ffn_shutdown_during_construction_skips_connector_start(monkeypatch):
    core = _install_fake_vllm_core(monkeypatch)
    _load_patch_module()
    commands: list[str] = []
    executor = SimpleNamespace(collective_rpc=commands.append)
    engine = core.EngineCoreProc(
        _config("ffn"), lambda config: executor, collect_stats=False
    )
    engine.shutdown_state = _EngineShutdownState.REQUESTED

    with pytest.raises(SystemExit):
        engine.run_busy_loop()

    assert commands == []


def test_ffn_connector_loop_replies_to_startup_utility_requests(monkeypatch):
    core_module = _install_fake_vllm_core(monkeypatch)
    _load_patch_module()

    class Executor:
        supported_tasks = ()

        def __init__(self, vllm_config):
            del vllm_config

        def collective_rpc(self, method):
            del method

        def reset_mm_cache(self):
            return None

        def shutdown(self):
            return None

    engine = core_module.EngineCoreProc(_config("ffn"), Executor, collect_stats=True)
    engine.shutdown_state = _EngineShutdownState.RUNNING
    engine.input_queue.put_nowait(
        (
            core_module.EngineCoreRequestType.UTILITY,
            (0, 41, "reset_mm_cache", ()),
        )
    )
    engine.input_queue.put_nowait(
        (
            core_module.EngineCoreRequestType.UTILITY,
            (0, 42, "get_supported_tasks", ()),
        )
    )

    from afd_plugin.compat.patches import engine_core as engine_core_patch

    def request_shutdown(_seconds):
        engine.shutdown_state = _EngineShutdownState.REQUESTED

    monkeypatch.setattr(engine_core_patch.time, "sleep", request_shutdown)

    with pytest.raises(SystemExit):
        engine.run_busy_loop()

    replies = {}
    while not engine.output_queue.empty():
        _client_idx, outputs = engine.output_queue.get_nowait()
        replies[outputs.utility_output.call_id] = outputs.utility_output

    assert replies[41].failure_message is None
    assert replies[41].result.result is None
    assert replies[42].failure_message is None
    assert replies[42].result.result == ()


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

    engine = core_module.EngineCoreProc(_config("ffn"), Executor, collect_stats=True)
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

    engine = core_module.EngineCoreProc(_config("ffn"), Executor, collect_stats=True)
    engine.shutdown_state = _EngineShutdownState.RUNNING

    with (
        caplog.at_level(logging.INFO, logger="fake-vllm-core"),
        pytest.raises(RuntimeError, match="start failed"),
    ):
        engine.run_busy_loop()

    assert "AFD FFN EngineCore started; workers run connector loop." not in caplog.text
