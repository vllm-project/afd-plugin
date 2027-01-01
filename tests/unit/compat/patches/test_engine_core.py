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

NATIVE_KV_CACHE_CONFIG = SimpleNamespace(kv_cache_groups=["native"])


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
    vllm_module.__version__ = "0.36.0"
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
            self.original_init_called = True
            self.model_executor = executor_class(vllm_config)
            self.structured_output_manager = object()
            self._initialize_kv_caches(vllm_config)
            self.prefix_hash_config = (
                SimpleNamespace(
                    hash_algo=vllm_config.cache_config.prefix_caching_hash_algo,
                    num_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
                )
                if vllm_config.cache_config.enable_prefix_caching
                else None
            )

        def _initialize_kv_caches(self, vllm_config):
            del vllm_config
            self.original_initialize_kv_caches_called = True
            return NATIVE_KV_CACHE_CONFIG

        def step(self):
            return None

        def step_with_batch_queue(self):
            return None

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

        def _initialize_effective_attention_block_size(self):
            self.vllm_config.cache_config.effective_attention_block_size = None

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

    core_module.EngineCore = EngineCore
    core_module.EngineCoreProc = EngineCoreProc
    core_module.DPEngineCoreProc = DPEngineCoreProc
    core_module.EngineCoreRequestType = EngineCoreRequestType
    core_module.EngineShutdownState = _EngineShutdownState
    core_module.CheckpointState = SimpleNamespace(RUNNING="running")
    core_module.cleanup_dist_env_and_memory = lambda: None
    core_module.VLLM_VERSION = vllm_module.__version__
    core_module.logger = logging.getLogger("fake-vllm-core")
    core_module.logger.info_once = lambda *args, **kwargs: None
    core_module.logger.debug_once = lambda *args, **kwargs: None
    core_module.envs = SimpleNamespace(VLLM_ELASTIC_EP_SCALE_UP_LAUNCH=False)
    core_module.instrument = instrument
    core_module.fault_tolerant_wrapper = fault_tolerant_wrapper
    core_module.get_watch_dog = lambda: SimpleNamespace(feed=lambda: None)
    monkeypatch.setitem(sys.modules, "vllm", vllm_module)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms_module)
    monkeypatch.setitem(sys.modules, "vllm.v1", vllm_v1_module)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine", vllm_engine_module)
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.core", core_module)
    monkeypatch.setitem(sys.modules, "vllm.plugins", plugins_module)
    return core_module


class _Executor:
    def __init__(self, vllm_config):
        self.vllm_config = vllm_config


def _load_patch_module() -> types.ModuleType:
    module_name = "afd_plugin.compat.patches.engine_core"
    if module_name in sys.modules:
        return importlib.reload(sys.modules[module_name])
    return importlib.import_module(module_name)


def _config(role: str | None, *, async_dp: bool = False, device_type: str = "cuda"):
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
        enable_extensible_kv_cache=False,
        prefix_caching_hash_algo="builtin",
        num_gpu_blocks=None,
        kv_cache_layout="layered",
    )
    parallel_config = SimpleNamespace(
        data_parallel_rank_local=0,
        cp_kv_cache_interleave_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    model_config = SimpleNamespace(
        max_model_len=8,
        runner_type="generate",
        is_diffusion=False,
        pooler_config=None,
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
        additional_config={} if role is None else {"afd": afd_config},
        parallel_config=parallel_config,
        device_config=SimpleNamespace(device_type=device_type),
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        model_config=model_config,
        speculative_config=None,
        ec_transfer_config=None,
        kv_transfer_config=None,
        adjust_dcp_kv_cache_interleave_size=lambda _groups: None,
        is_mm_encoder_only=False,
        max_concurrent_batches=1,
        compilation_config=SimpleNamespace(
            compilation_time=0.0,
            encoder_compilation_time=0.0,
        ),
        validate_block_size=validate_block_size,
    )


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_engine_core_patch_skips_kv_scheduler_init_for_ffn(monkeypatch, device_type):
    core_module = _install_fake_vllm_core(monkeypatch, device_type=device_type)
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

    config = _config("ffn", device_type=device_type)
    engine = core_module.EngineCore(config, Executor, collect_stats=True)

    assert engine.afd_config.role == "ffn"
    assert isinstance(engine.scheduler, _AFDFFNNoopScheduler)
    assert engine.structured_output_manager is None
    assert isinstance(engine.model_executor, Executor)
    assert config.cache_config.num_gpu_blocks == 0
    assert config.cache_config.num_cpu_blocks == 0


@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_late_loaded_ffn_returns_empty_kv_without_executor(monkeypatch, device_type):
    core = _install_fake_vllm_core(monkeypatch, device_type=device_type)
    _load_patch_module()
    config = _config("ffn", device_type=device_type)
    config.cache_config.enable_prefix_caching = True
    config.scheduler_config.enable_chunked_prefill = True

    result = core.EngineCore._initialize_kv_caches(SimpleNamespace(), config)

    assert result.kv_cache_groups == []
    assert config.cache_config.num_gpu_blocks == 0
    assert config.cache_config.num_cpu_blocks == 0
    assert config.cache_config.enable_prefix_caching is False
    # vLLM rejects a small step budget after the handshake if this is off.
    assert config.scheduler_config.enable_chunked_prefill is True
    scheduler = config.scheduler_config.get_scheduler_cls()()
    assert scheduler.get_kv_connector() is None
    assert scheduler.get_ec_connector() is None


def test_ffn_noop_scheduler_exposes_native_ready_protocol(monkeypatch):
    """Both plugin-loading orders must survive the native ready handshake.

    When the patches are installed before FFN EngineCore construction (fork
    inheritance, in-process engines), the FFN divert at the top of
    ``EngineCore.__init__`` runs and ``_make_ready_response`` later calls
    ``scheduler.get_kv_event_publisher_config()`` unconditionally. The
    early-loaded path therefore needs the same noop scheduler the
    late-loaded path already gets.
    """
    _install_fake_vllm_core(monkeypatch)
    _load_patch_module()
    from afd_plugin.compat.patches.engine_core import _AFDFFNNoopScheduler

    noop = _AFDFFNNoopScheduler()
    assert noop.connector is None
    assert noop.ec_connector is None
    assert noop.get_kv_connector() is None
    assert noop.get_ec_connector() is None
    assert noop.get_kv_event_publisher_config() is None
    assert noop.make_stats() is None
    assert noop.has_requests() is False
    assert noop.has_unfinished_requests() is False


@pytest.mark.parametrize("role", [None, "attention"])
def test_non_ffn_ready_response_keeps_native_prefix_hash_config(monkeypatch, role):
    core = _install_fake_vllm_core(monkeypatch)
    _load_patch_module()
    # This test exercises native initialization and the ready payload. KV
    # allocation is covered separately and does not participate in the check.
    monkeypatch.setattr(
        core.EngineCore,
        "_initialize_kv_caches",
        lambda self, config: SimpleNamespace(kv_cache_groups=[]),
    )
    config = _config(role)
    config.cache_config.enable_prefix_caching = True
    config.num_hash_lookahead_tokens = 3

    engine = core.EngineCoreProc(config, _Executor, collect_stats=False)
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
    engine = engine_class(_config(None), _Executor, collect_stats=False)
    _load_patch_module()
    engine._handle_shutdown = lambda: False

    with pytest.raises(SystemExit, match=engine_type):
        engine.run_busy_loop()


@pytest.mark.parametrize("role", [None, "attention"])
def test_non_ffn_keeps_native_kv_setup_and_shutdown_order(monkeypatch, role):
    core = _install_fake_vllm_core(monkeypatch)
    _load_patch_module()
    config = _config(role)

    events = []

    def record(name):
        return lambda *_args: events.append(name)

    engine = core.EngineCore(config, _Executor, collect_stats=False)
    engine.structured_output_manager = SimpleNamespace(clear_backend=record("grammar"))
    engine.model_executor = SimpleNamespace(shutdown=record("executor"))
    engine.scheduler = SimpleNamespace(shutdown=record("scheduler"))
    monkeypatch.setattr(core, "cleanup_dist_env_and_memory", record("dist"))
    engine.shutdown()

    assert engine.original_init_called
    assert engine._initialize_kv_caches(config) is NATIVE_KV_CACHE_CONFIG
    assert events == ["grammar", "executor", "scheduler", "dist"]
    assert config.cache_config.num_gpu_blocks is None


def test_ffn_shutdown_stops_the_connector_loop_before_the_executor(monkeypatch):
    core = _install_fake_vllm_core(monkeypatch)
    _load_patch_module()
    events = []

    class Executor(_Executor):
        def collective_rpc(self, method):
            events.append(method)

        def shutdown(self):
            events.append("shutdown")

    engine = core.EngineCore(_config("ffn"), Executor, collect_stats=False)
    engine.shutdown()

    assert events == ["stop_ffn_server_loop", "shutdown"]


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
    engine = engine_class(
        _config("ffn", device_type="npu"), Executor, collect_stats=True
    )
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


@pytest.mark.parametrize("fail", [None, RuntimeError, TimeoutError])
def test_mp_ffn_health_rpc_collects_result_before_stop(monkeypatch, fail):
    core = _install_fake_vllm_core(monkeypatch, device_type="npu")
    patch = _load_patch_module()
    calls = []

    def collect():
        calls.append("result")
        if fail:
            raise fail("worker failed")

    class Executor(_Executor):
        def collective_rpc(self, method, **kwargs):
            calls.append(method)
            if method == "wait_for_ffn_loop_error":
                assert kwargs == {"args": (0.5,), "non_block": True, "timeout": 5.0}
                return SimpleNamespace(result=collect)
            if method == "stop_ffn_server_loop":
                assert kwargs == {"timeout": 70.0}
                if fail:
                    raise TimeoutError("cleanup timeout")
                return
            assert not kwargs

    engine = core.EngineCoreProc(
        _config("ffn", device_type="npu"), Executor, collect_stats=False
    )
    engine.shutdown_state = _EngineShutdownState.RUNNING

    def sleep(seconds):
        assert seconds == 0.5
        calls.append("sleep")
        engine.shutdown_state = _EngineShutdownState.REQUESTED

    monkeypatch.setattr(patch, "_use_mp_ffn_health_wait", lambda _: True)
    monkeypatch.setattr(patch.time, "sleep", sleep)
    with pytest.raises(fail or SystemExit, match="worker failed" if fail else None):
        engine.run_busy_loop()
    assert calls == [
        "start_ffn_server_loop",
        "wait_for_ffn_loop_error",
        "sleep",
        "result",
        "stop_ffn_server_loop",
    ]


@pytest.mark.parametrize(
    "device,backend,tp,model,ffn,expected",
    [
        ("A2", "mp", 1, True, True, True),
        ("A3", "mp", 1, True, True, False),
        ("A5", "mp", 1, True, True, False),
        ("A2", "ray", 1, True, True, False),
        ("A2", "mp", 2, True, True, False),
        ("A2", "mp", 1, False, True, False),
        ("A2", "mp", 1, True, False, False),
    ],
)
def test_mp_ffn_health_wait_scope(
    monkeypatch, device, backend, tp, model, ffn, expected
):
    from afd_plugin import validation

    _install_fake_vllm_core(monkeypatch, device_type="npu")
    patch = _load_patch_module()
    config = _config("ffn", device_type="npu")
    parallel = config.parallel_config
    parallel.distributed_executor_backend = backend
    parallel.tensor_parallel_size = tp
    parallel.worker_cls = validation.NPU_FFN_WORKER_FQCN if ffn else "other.Worker"
    monkeypatch.setattr(validation, "is_v2_lite_bf16", lambda _: model)
    utils = SimpleNamespace(
        AscendDeviceType=SimpleNamespace(A2="A2"), get_ascend_device_type=lambda: device
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.utils", utils)
    assert patch._use_mp_ffn_health_wait(config) is expected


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
