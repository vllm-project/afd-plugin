# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
from __future__ import annotations

import logging
import threading
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.v1.worker import gpu_worker as gpu_worker_module  # noqa: E402

import afd_plugin.v1.worker.ffn_model_runner as ffn_model_runner_module  # noqa: E402
from afd_plugin.connectors import AFDControlPayload  # noqa: E402
from afd_plugin.connectors.base import AFDControlPlaneClosedError  # noqa: E402
from afd_plugin.v1.worker.cuda_graph import make_ffn_graph_key  # noqa: E402
from afd_plugin.v1.worker.ffn_model_runner import GPUFFNModelRunner  # noqa: E402
from afd_plugin.v1.worker.ffn_worker import AFDFFNWorker  # noqa: E402
from tests.unit.fakes.dp_metadata import (  # noqa: E402
    DPMetadataValues as _FakeDPMetadata,
)
from tests.unit.fakes.graph import Graph as _FakeGraph  # noqa: E402
from tests.unit.fakes.profiler import StepProfiler as _StepProfiler  # noqa: E402


@pytest.fixture
def loop_worker():
    def make(control_plane):
        worker = object.__new__(AFDFFNWorker)
        worker._ffn_thread = None
        worker._ffn_shutdown_event = threading.Event()
        worker._ffn_loop_error = None
        worker.device = SimpleNamespace(type="cpu")
        runner = object.__new__(GPUFFNModelRunner)
        runner.connector = SimpleNamespace(
            control_plane=control_plane, is_initialized=True
        )
        runner.use_cuda_graph = False
        runner.model = "owned weights"
        runner.device = SimpleNamespace(type="cpu")
        worker.model_runner = runner
        return worker

    return make


def test_ffn_worker_stops_receiver_before_native_resource_release(
    monkeypatch, loop_worker
):
    receiving = threading.Event()
    release = threading.Event()

    def receive():
        receiving.set()
        if not release.wait(timeout=5):
            raise TimeoutError("receiver was not cancelled")
        raise AFDControlPlaneClosedError("local close")

    plane = SimpleNamespace(recv_dp_metadata_list=receive, close=release.set)
    worker = loop_worker(plane)
    worker.start_ffn_server_loop()
    thread = worker._ffn_thread

    def native_shutdown(self):
        if thread.is_alive():
            raise RuntimeError("receiver still uses runner resources")
        self.model_runner.model = None

    monkeypatch.setattr(gpu_worker_module.Worker, "shutdown", native_shutdown)
    try:
        assert receiving.wait(timeout=5)
        worker.shutdown()
        assert worker.model_runner.model is None
    finally:
        release.set()
        thread.join(timeout=5)


def test_ffn_worker_timeout_retains_resources_and_remains_a_failure(
    monkeypatch, loop_worker
):
    worker = loop_worker(SimpleNamespace(close=lambda: None))
    worker._ffn_thread = SimpleNamespace(
        join=lambda timeout: None, is_alive=lambda: True
    )

    def native_shutdown(self):
        self.model_runner.model = None

    monkeypatch.setattr(gpu_worker_module.Worker, "shutdown", native_shutdown)

    for _ in range(2):
        with pytest.raises(RuntimeError, match="did not stop"):
            worker.shutdown()
        assert worker.model_runner.model == "owned weights"


@pytest.mark.parametrize(
    "error, request_stop, cancelled",
    [
        (AFDControlPlaneClosedError("closed"), True, True),
        (AFDControlPlaneClosedError("closed"), False, False),
        (RuntimeError("NCCL failure"), True, False),
        (ValueError("invalid metadata"), True, False),
    ],
)
def test_ffn_worker_only_consumes_explicit_receive_cancellation(
    loop_worker, error, request_stop, cancelled
):
    plane = SimpleNamespace()
    worker = loop_worker(plane)

    def receive():
        if request_stop:
            worker._ffn_shutdown_event.set()
        raise error

    plane.recv_dp_metadata_list = receive

    if cancelled:
        worker._run_ffn_server_loop()
    else:
        with pytest.raises(type(error)) as caught:
            worker._run_ffn_server_loop()
        assert caught.value is error


def test_ffn_worker_releases_native_resources_while_reporting_loop_failure(
    monkeypatch, loop_worker
):
    worker = loop_worker(SimpleNamespace(close=lambda: None))
    original = RuntimeError("recorded FFN failure")
    worker._ffn_loop_error = original

    def native_shutdown(self):
        self.model_runner.model = None

    monkeypatch.setattr(gpu_worker_module.Worker, "shutdown", native_shutdown)

    for _ in range(2):
        with pytest.raises(RuntimeError, match="FFN worker loop failed") as caught:
            worker.shutdown()
        assert caught.value.__cause__ is original
        assert worker.model_runner.model is None


def test_native_worker_finds_no_kv_transfer_to_poll_on_an_ffn_runner(monkeypatch):
    """The native worker's KV transfer polls find nothing to do on FFN.

    Why: vLLM's multiprocess worker asks the runner's KV connector for the next
    poll before every RPC, so a runner without one kills each FFN rank.
    """
    monkeypatch.setattr(ffn_model_runner_module, "_resolve_world_ranks", lambda: (0, 0))
    monkeypatch.setattr(
        ffn_model_runner_module, "create_afd_gpu_profiler", lambda _role: None
    )
    monkeypatch.setattr(
        ffn_model_runner_module.AFDConnectorFactory,
        "create_connector",
        lambda *_args: SimpleNamespace(control_plane=object()),
    )
    worker = object.__new__(AFDFFNWorker)
    worker.model_runner = GPUFFNModelRunner(
        SimpleNamespace(
            additional_config={"afd": {"role": "ffn"}},
            load_config=None,
            model_config=SimpleNamespace(
                dtype=torch.bfloat16,
                hf_text_config=SimpleNamespace(num_hidden_layers=1),
            ),
        ),
        torch.device("cpu"),
        afd_cudagraph_policy=SimpleNamespace(enable_ffn_graph_cache=False),
    )

    assert worker.next_kv_transfer_poll_time() is None
    worker.poll_kv_transfers()


def test_native_weight_update_finishes_without_ffn_lora_state(monkeypatch):
    events = []
    worker = object.__new__(AFDFFNWorker)
    worker.model_runner = object.__new__(GPUFFNModelRunner)
    worker.vllm_config = SimpleNamespace()
    worker._weight_update_active = True
    worker._weight_update_is_draft = False
    # vLLM 0.34 lends KV cache space to a weight update through an ExitStack
    # created in the native __init__; finish_weight_update closes it.
    worker._weight_update_kv_cache_loan = ExitStack()
    # The native session bookkeeping the same __init__ owns.
    worker._incomplete_weight_updates = set()
    worker.weight_transfer_engine = SimpleNamespace(
        finish_weight_update=lambda: events.append("finish"),
        reset_weight_update_target=lambda: events.append("reset_target"),
    )
    monkeypatch.setattr(worker, "_check_weight_transfer_engine", lambda: None)
    monkeypatch.setattr(
        gpu_worker_module, "set_current_vllm_config", lambda config: nullcontext()
    )

    worker.finish_weight_update()

    assert events == ["finish", "reset_target"]
    assert worker.model_runner.lora_config is None


class _RecordingRunner(GPUFFNModelRunner):
    """The shared runner lifecycle; records each step it runs eagerly."""

    def _ffn_forward(self, *, dp_metadata_list, **_flags):
        self.forward_steps.append(dp_metadata_list)


def _runner(**control_plane):
    runner = object.__new__(_RecordingRunner)
    runner.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    runner.connector = SimpleNamespace(control_plane=SimpleNamespace(**control_plane))
    runner.device = SimpleNamespace(type="cpu")
    runner.model = object()
    runner.use_cuda_graph = False
    runner._cuda_graphs = {}
    runner.prof = None
    runner.forward_steps = []
    return runner


def test_connector_driven_step_executes_the_received_payload():
    dp_metadata = {0: _FakeDPMetadata([1])}
    runner = _runner(
        recv_dp_metadata_list=lambda: AFDControlPayload(
            dp_metadata_list=dp_metadata,
            is_graph_capturing=False,
            is_warmup=False,
        )
    )

    assert runner.execute_connector_driven_step(cancel_requested=lambda: False)
    assert runner.forward_steps == [dp_metadata]


@pytest.mark.parametrize(
    "error, cancel_requested, returns_false",
    [
        (AFDControlPlaneClosedError("closed"), True, True),
        (AFDControlPlaneClosedError("closed"), False, False),
        (RuntimeError("NCCL failure"), True, False),
    ],
)
def test_connector_driven_step_reports_only_requested_cancellation(
    error, cancel_requested, returns_false
):
    def receive():
        raise error

    runner = _runner(recv_dp_metadata_list=receive)

    if returns_false:
        assert not runner.execute_connector_driven_step(
            cancel_requested=lambda: cancel_requested
        )
    else:
        with pytest.raises(type(error)) as caught:
            runner.execute_connector_driven_step(
                cancel_requested=lambda: cancel_requested
            )
        assert caught.value is error


def test_ffn_runner_requires_dp_metadata_list():
    runner = object.__new__(GPUFFNModelRunner)
    runner.prof = None

    with pytest.raises(RuntimeError, match="requires dp_metadata_list"):
        runner.execute_model()


def test_ffn_runner_profiles_zero_cudagraph_memory():
    """Native Worker.determine_available_memory calls this on CUDA when
    CUDA graphs are enabled; FFN graphs are captured lazily from the connector
    loop into their own pool, so the engine estimate must stay zero."""

    runner = object.__new__(GPUFFNModelRunner)
    assert GPUFFNModelRunner.profile_cudagraph_memory(runner) == 0


def test_ffn_runner_accepts_startup_mm_cache_reset():
    """Native Worker.reset_mm_cache forwards the startup utility RPC to the
    runner; AFD FFN runners have no multimodal cache state."""

    runner = object.__new__(GPUFFNModelRunner)
    assert GPUFFNModelRunner.reset_mm_cache(runner) is None


def test_ffn_runner_replays_cuda_graph_when_key_exists():
    runner = _runner()
    runner.use_cuda_graph = True
    graph = _FakeGraph()
    dp_metadata = {0: _FakeDPMetadata([1])}
    runner._cuda_graphs = {
        make_ffn_graph_key(dp_metadata): {"graph": graph},
    }

    runner.execute_model(
        dp_metadata_list=dp_metadata,
        is_graph_replaying=True,
    )

    assert graph.replay_count == 1
    assert runner.forward_steps == []


def test_ffn_runner_skips_replay_when_attention_is_eager():
    runner = _runner()
    runner.use_cuda_graph = True
    graph = _FakeGraph()
    dp_metadata = {0: _FakeDPMetadata([1])}
    runner._cuda_graphs = {
        make_ffn_graph_key(dp_metadata): {"graph": graph},
    }

    runner.execute_model(dp_metadata_list=dp_metadata)

    assert graph.replay_count == 0
    assert runner.forward_steps == [dp_metadata]


def test_ffn_runner_cuda_graph_miss_falls_back_to_eager():
    runner = _runner()
    runner.use_cuda_graph = True
    dp_metadata = {0: _FakeDPMetadata([1])}

    runner.execute_model(dp_metadata_list=dp_metadata, is_graph_replaying=True)

    assert runner.forward_steps == [dp_metadata]


def test_ffn_runner_runs_eagerly_after_a_weight_reload(monkeypatch):
    """A weight reload drops the CUDA graphs captured before it: a step
    Attention replays then runs eagerly on the reloaded weights.

    Why: captured graphs hold the old weights' and experts' workspace
    addresses, which the reload may free; a replay would read freed memory.
    """
    runner = _runner()
    runner.use_cuda_graph = True
    runner.load_config = SimpleNamespace()
    runner.model_config = SimpleNamespace()
    graph = _FakeGraph()
    dp_metadata = {0: _FakeDPMetadata([1])}
    runner._cuda_graphs = {make_ffn_graph_key(dp_metadata): {"graph": graph}}
    reloaded = []
    monkeypatch.setattr(
        ffn_model_runner_module,
        "get_model_loader",
        lambda load_config: SimpleNamespace(
            load_weights=lambda model, model_config: reloaded.append(model)
        ),
    )
    monkeypatch.setattr(
        ffn_model_runner_module,
        "DeviceMemoryProfiler",
        lambda: nullcontext(SimpleNamespace(consumed_memory=0)),
    )

    runner.reload_weights()
    runner.execute_model(dp_metadata_list=dp_metadata, is_graph_replaying=True)

    assert reloaded == [runner.model]
    assert graph.replay_count == 0
    assert graph.reset_count == 1
    assert runner.forward_steps == [dp_metadata]


def test_ffn_runner_loads_weights_inside_the_worker_allocation_scope(monkeypatch):
    """Weights load inside the scope ``Worker.load_model`` passes for them.

    Why: vLLM places and accounts for weights (sleep mode) through that scope;
    the FFN runner builds no runtime state for the second scope.
    """
    runner = _runner()
    runner.model = None
    runner.load_config = SimpleNamespace()
    runner.model_config = SimpleNamespace()
    events = []

    @contextmanager
    def scope(name):
        events.append(f"enter {name}")
        yield
        events.append(f"exit {name}")

    def load(**_kwargs):
        events.append("load")
        return object()

    monkeypatch.setattr(
        ffn_model_runner_module,
        "get_model_loader",
        lambda _config: SimpleNamespace(load_model=load),
    )
    monkeypatch.setattr(
        ffn_model_runner_module,
        "DeviceMemoryProfiler",
        lambda: nullcontext(SimpleNamespace(consumed_memory=0)),
    )

    runner.load_model(
        weights_allocation_context=scope("weights"),
        runtime_allocation_context=scope("runtime"),
    )

    assert events == ["enter weights", "load", "exit weights"]


def test_ffn_runner_releases_owned_runtime_state_on_shutdown(monkeypatch):
    runner = _runner()
    closed = []
    runner.connector.close = lambda: closed.append(True)
    runner.prof = _StepProfiler()
    graph = _FakeGraph()
    runner._cuda_graphs = {("graph",): {"graph": graph}}
    runner._graph_memory_pool = object()
    runner.vllm_config.compilation_config.static_forward_context["layer"] = object()
    rope_cache = {"rope": object()}
    workspace_resets = []
    monkeypatch.setattr(ffn_model_runner_module, "_ROPE_DICT", rope_cache)
    monkeypatch.setattr(
        ffn_model_runner_module,
        "reset_workspace_manager",
        lambda: workspace_resets.append(True),
    )
    model = runner.model
    unhooked: list[object] = []
    cublas_clears: list[bool] = []
    monkeypatch.setattr(
        ffn_model_runner_module, "remove_bytecode_hooks", unhooked.append
    )
    monkeypatch.setattr(
        ffn_model_runner_module,
        "current_platform",
        SimpleNamespace(is_cuda=lambda: True),
    )
    monkeypatch.setattr(
        ffn_model_runner_module.torch._C,
        "_cuda_clearCublasWorkspaces",
        lambda: cublas_clears.append(True),
        raising=False,
    )

    runner.shutdown()

    assert unhooked == [model]
    assert cublas_clears == [True]

    assert graph.reset_count == 1
    assert runner.vllm_config.compilation_config.static_forward_context == {}
    assert runner.model is None
    assert rope_cache == {}
    assert workspace_resets == [True]
    assert runner.prof.stopped is True
    assert closed == [True]


def test_ffn_worker_scheduler_execute_model_fails_fast():
    worker = object.__new__(AFDFFNWorker)

    with pytest.raises(RuntimeError, match="connector-driven"):
        worker.execute_model(scheduler_output=object())


def test_ffn_worker_reports_zero_compilation_times():
    worker = object.__new__(AFDFFNWorker)

    compilation_times = worker.compile_or_warm_up_model()

    assert compilation_times.language_model == 0.0
    assert compilation_times.encoder == 0.0


def test_ffn_worker_loop_rejects_connector_without_control_plane():
    worker = object.__new__(AFDFFNWorker)
    event = threading.Event()

    worker._ffn_shutdown_event = event
    worker.device = SimpleNamespace(type="cpu")
    worker.model_runner = object.__new__(GPUFFNModelRunner)
    worker.model_runner.connector = SimpleNamespace(control_plane=None)

    with pytest.raises(NotImplementedError, match="control-plane-driven"):
        worker._run_ffn_server_loop()


def test_ffn_worker_loop_logs_unexpected_thread_errors(caplog):
    worker = object.__new__(AFDFFNWorker)
    worker._ffn_thread = None
    worker._ffn_shutdown_event = None
    worker._ffn_loop_error = None
    worker.model_runner = SimpleNamespace(
        connector=SimpleNamespace(is_initialized=True),
    )

    expected_error = RuntimeError("boom")

    def fail_loop():
        raise expected_error

    worker._run_ffn_server_loop = fail_loop

    with caplog.at_level(logging.ERROR, logger="afd_plugin.v1.worker.ffn_worker"):
        worker.start_ffn_server_loop()
        assert worker._ffn_thread is not None
        worker._ffn_thread.join(timeout=5)

    assert "AFD FFN worker loop failed" in caplog.text
    with pytest.raises(RuntimeError, match="AFD FFN worker loop failed") as exc:
        worker.raise_ffn_loop_error_if_any()
    assert exc.value.__cause__ is expected_error
