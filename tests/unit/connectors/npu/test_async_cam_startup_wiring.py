# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Real startup call sites with host stubs; not device execution coverage.
# Create: 2026-10-19
# Note: The tests observe whether invalid configurations reach group creation.
# History: 2026-10-19 create
"""Real startup call sites with host stubs; not device execution coverage."""

import json
import sys
import threading
import weakref
from contextlib import contextmanager, nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

from afd_plugin.compat.npu.feature_validation import (
    fail_if_unsupported_npu_afd_features,
)
from afd_plugin.config import AFDConfig, parse_afd_config
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
    AsyncCAMGraphStartup,
    FFNGraphPlan,
    resolve_ffn_mode,
)
from afd_plugin.validation import validate_npu_model_runner_v2_config
from tests.unit.fakes.async_cam_startup import MemoryStore, startup_world
from tests.unit.fakes.async_ffn import (
    load_async_modules,
    load_ffn_owners,
    load_host_module,
)
from tests.unit.fakes.graph import Graph
from tests.unit.fakes.vllm_config import (
    configure_v2_lite_bf16,
    npu_dspark_config,
    npu_vllm_config,
)


@pytest.fixture
def ffn_owners(modules, monkeypatch):
    return load_ffn_owners(monkeypatch, modules)


@pytest.fixture
def modules(monkeypatch):
    return load_async_modules(monkeypatch)


@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize("model_type", ["deepseek_v2", "deepseek_v3", "deepseek_v32"])
def test_async_startup_rejects_models_without_layered_weights(role, model_type):
    config = npu_vllm_config(
        role=role,
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        extra_config={"dynamicQuant": 1},
    )
    config.model_config.hf_text_config.model_type = model_type
    with pytest.raises(RuntimeError, match="requires DeepSeek V4"):
        fail_if_unsupported_npu_afd_features(config)


@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize("dynamic_quant", [0, 1])
def test_async_startup_requires_dynamic_quantization_for_v4(
    modules, monkeypatch, role, dynamic_quant
):
    _, connector_module, _ = modules
    config = npu_vllm_config(
        role=role,
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        extra_config={"dynamicQuant": dynamic_quant},
    )
    config.model_config.hf_text_config.model_type = "deepseek_v4"
    factory = ModuleType("afd_plugin.connectors.factory")
    factory.__dict__["AFDConnectorFactory"] = SimpleNamespace(
        parse_connector_extra_info=lambda _, source: (
            connector_module.AFDAsyncExtraInfo.from_mapping(
                source.additional_config["afd"]["connector_extra_config"]
            )
        )
    )
    monkeypatch.setitem(sys.modules, factory.__name__, factory)
    if dynamic_quant:
        fail_if_unsupported_npu_afd_features(config)
    else:
        with pytest.raises(RuntimeError, match="dynamicQuant=1"):
            fail_if_unsupported_npu_afd_features(config)


@pytest.fixture
def camp2p_config_parser(modules, monkeypatch):
    class CAMP2PExtraInfo:
        def validate_supported(self):
            pass

    connector = ModuleType("afd_plugin.connectors.npu.camp2p")
    connector.__dict__["CAMP2PExtraInfo"] = CAMP2PExtraInfo
    factory = ModuleType("afd_plugin.connectors.factory")
    factory.__dict__["AFDConnectorFactory"] = SimpleNamespace(
        parse_connector_extra_info=lambda *_: CAMP2PExtraInfo()
    )
    monkeypatch.setitem(sys.modules, connector.__name__, connector)
    monkeypatch.setitem(sys.modules, factory.__name__, factory)


@pytest.mark.parametrize("model_type", ["deepseek_v2", "deepseek_v3"])
def test_sync_camp2p_does_not_require_layered_async_weights(
    camp2p_config_parser, model_type
):
    config = npu_vllm_config(connector="CAMP2pAFDConnector", use_mla=True)
    config.model_config.hf_text_config.model_type = model_type

    fail_if_unsupported_npu_afd_features(config)


@pytest.fixture
def layered_startup_runner(modules, monkeypatch, mode, invalid):
    _, _, runtime = modules

    def executor(layers):
        signature = repr(tuple(layer.layer_idx for layer in layers))
        return SimpleNamespace(
            layer_id_to_slot=None, graph_signature=lambda capacity: signature
        )

    monkeypatch.setattr(runtime, "AsyncCAMLayeredExecutor", executor)
    monkeypatch.setattr(
        runtime,
        "expert_weight_signature",
        lambda layers, capacity: repr(tuple(layer.layer_idx for layer in layers)),
    )
    target = (
        []
        if invalid == "target"
        else [
            SimpleNamespace(
                layer_idx=2, quantization="W4A8", per_channel=True, swiglu_limit=0
            )
        ]
    )
    draft = [] if invalid == "draft" else [SimpleNamespace(layer_idx=5)]
    if invalid == "layers":
        draft = [SimpleNamespace(layer_idx=6)]
    runner = runtime.AsyncNPUFFNModelRunner.__new__(runtime.AsyncNPUFFNModelRunner)
    runner.model = SimpleNamespace(
        get_experts_layer_indices=lambda: (2,),
        get_quantized_expert_weights=lambda: (target, "unsupported target"),
    )
    runner.draft_model = SimpleNamespace(
        get_experts_layer_indices=lambda: (5,),
        get_quantized_expert_weights=lambda: (draft, "unsupported draft"),
    )
    connector = SimpleNamespace(
        is_initialized=False,
        dynamic_quant=1,
        extra_info=SimpleNamespace(ffn_mega_moe=False),
        graph_startup=AsyncCAMGraphStartup(1, 1, 2),
    )
    connector.init_afd_connector = lambda: resolve_ffn_mode(
        [connector.graph_startup.plan]
    )
    runner.connector = connector
    runner._failure = runner._layered_executor = runner._mega_executor = None
    runner.requested_mode = mode
    runner.session = sys.modules["afd_plugin.connectors.base"].FFNExecutionSession()
    return runner, connector


@pytest.mark.parametrize(
    "mode,invalid,message",
    [
        (mode, invalid, message)
        for mode in ("eager", "full")
        for invalid, message in (
            ("target", "target weights"),
            ("draft", "draft weights"),
            ("layers", "layer IDs"),
        )
    ]
    + [("eager", None, None)],
)
def test_ffn_startup_validates_target_and_draft_weights(
    layered_startup_runner, mode, invalid, message
):
    runner, connector = layered_startup_runner
    if message:
        with pytest.raises(ValueError, match=message):
            runner.initialize_afd_connector()
    else:
        runner.initialize_afd_connector()
        assert runner.effective_mode == "eager"
        assert connector.graph_startup.plan.signature == "(2, 5)"


@pytest.mark.parametrize("mode", ["eager", "full"])
def test_mega_executor_failure_is_published_during_startup(modules, monkeypatch, mode):
    _, _, runtime = modules
    runner = runtime.AsyncNPUFFNModelRunner.__new__(runtime.AsyncNPUFFNModelRunner)
    runner.model = SimpleNamespace(
        get_experts_layer_indices=lambda: (2,),
        get_quantized_expert_weights=lambda: ([SimpleNamespace(layer_idx=2)], ""),
    )
    runner.draft_model = None
    runner._failure = runner._layered_executor = runner._mega_executor = None
    runner.requested_mode = mode
    connector = SimpleNamespace(
        is_initialized=False,
        extra_info=SimpleNamespace(ffn_mega_moe=True),
        dynamic_quant=1,
        topology=None,
        max_num_batched_tokens=8,
        topk=2,
        tp_size=1,
        graph_startup=AsyncCAMGraphStartup(1, 1, 2),
    )
    connector.init_afd_connector = lambda: resolve_ffn_mode(
        [connector.graph_startup.plan]
    )
    runner.connector = connector

    def fail_executor(*_args, **_kwargs):
        raise ValueError("unsupported Mega weights")

    monkeypatch.setattr(runtime, "AsyncCAMMegaExecutor", fail_executor)
    with pytest.raises(ValueError, match="unsupported Mega weights"):
        runner.initialize_afd_connector()
    assert connector.graph_startup.plan.executor_error == "unsupported Mega weights"


@pytest.fixture
def independent_mega_runner(modules, monkeypatch):
    _, _, runtime = modules
    peers = startup_world(attn=1, ffn=1)
    model = SimpleNamespace(
        get_experts_layer_indices=lambda: (2,),
        get_quantized_expert_weights=lambda: ([SimpleNamespace(layer_idx=2)], ""),
    )
    connector = SimpleNamespace(
        is_initialized=False,
        dynamic_quant=1,
        extra_info=SimpleNamespace(ffn_mega_moe=True),
        graph_startup=peers[1],
        topology=None,
        max_num_batched_tokens=8,
        topk=2,
        tp_size=1,
        comm_args=object(),
        group_name="ready",
    )

    def initialize():
        connector.graph_startup.mode = resolve_ffn_mode([connector.graph_startup.plan])
        connector.is_initialized = True

    connector.init_afd_connector = initialize
    fail_binding = [False]
    mega = MagicMock()

    def bind(*args):
        if not connector.is_initialized:
            raise RuntimeError("communication was bound before initialization")
        if fail_binding[0]:
            raise RuntimeError("communication binding failed")

    mega.bind_communication = bind

    def forbidden_layered(*args):
        raise AssertionError("Mega must not construct Layered")

    monkeypatch.setattr(runtime, "AsyncCAMLayeredExecutor", forbidden_layered)
    monkeypatch.setattr(runtime, "AsyncCAMMegaExecutor", lambda *args, **kw: mega)
    monkeypatch.setattr(
        runtime, "expert_weight_signature", lambda layers, capacity: "weights"
    )
    runner = runtime.AsyncNPUFFNModelRunner.__new__(runtime.AsyncNPUFFNModelRunner)
    runner.__dict__.update(
        model=model,
        draft_model=None,
        connector=connector,
        requested_mode="eager",
        _failure=None,
        _layered_executor=None,
        _mega_executor=None,
        _first_step=False,
        _graph=None,
        _is_shutdown=False,
        prof=None,
        session=sys.modules["afd_plugin.connectors.base"].FFNExecutionSession(),
    )
    return SimpleNamespace(
        runner=runner, connector=connector, peer=peers[0], fail_binding=fail_binding
    )


def test_mega_serves_without_constructing_layered(independent_mega_runner):
    h = independent_mega_runner
    h.runner.initialize_afd_connector()
    assert h.connector.graph_startup.plan.signature == "native_mc2:weights"
    assert h.runner.execute_connector_driven_step()
    h.peer.check_failure()


@pytest.mark.parametrize("mode", ["eager", "full"])
def test_mega_binding_failure_reaches_peer_and_retains_resources(
    independent_mega_runner, mode
):
    h = independent_mega_runner
    h.runner.requested_mode = mode
    h.fail_binding[0] = True
    with pytest.raises(RuntimeError, match="communication binding failed"):
        h.runner.initialize_afd_connector()
    with pytest.raises(RuntimeError, match="communication binding failed"):
        h.peer.check_failure()
    with pytest.raises(RuntimeError, match="startup retains resources"):
        h.runner.shutdown()
    assert h.connector.is_initialized


@pytest.mark.parametrize("mode", ["eager", "full"])
@pytest.mark.parametrize("role", ["attention", "ffn"])
@pytest.mark.parametrize("tokens,tp", [(65535, 1), (65536, 1), (65536, 2), (131072, 2)])
def test_full_row_bound_precedes_hccl_creation(
    modules, monkeypatch, mode, role, tokens, tp
):  # long-test: negotiated mode gates the same pre-HCCL boundary on both roles
    group, connector_module, _ = modules
    order = []
    store = MagicMock()
    rank = 0 if role == "attention" else tp
    monkeypatch.setattr(
        group, "rendezvous", lambda *a, **k: iter([(store, rank, tp + 1)])
    )
    monkeypatch.setattr(group, "PrefixStore", lambda *a: store)
    backend = SimpleNamespace(get_hccl_comm_name=lambda rank: "test")
    pg = MagicMock()
    pg._get_backend.return_value = backend

    def create(*args, **kwargs):
        order.append("hccl")
        return pg, None

    monkeypatch.setattr(group, "_new_process_group_helper", create)
    connector = connector_module.CAMAsyncAFDConnector.__new__(
        connector_module.CAMAsyncAFDConnector
    )
    connector.__dict__.update(
        _initialized=False,
        extra_info=connector_module.AFDAsyncExtraInfo(),
        afd_config=SimpleNamespace(host="localhost", port=1),
        topology=SimpleNamespace(world_size=tp + 1),
        world_rank=rank,
        attn_size=tp,
        ffn_size=1,
        hidden_size=32,
        topk=1,
        num_routed_experts=1,
        activation_dtype="bf16",
        dynamic_quant=1,
        tp_size=tp,
        max_num_batched_tokens=tokens,
        hccl_buffer_size_mb=256,
        local_rank=0,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(enable_dbo=False, use_ubatching=False),
        ),
        graph_startup=AsyncCAMGraphStartup(rank, tp, tp + 1),
    )
    connector._session = connector_module.PushCAMSession(connector.activation_dtype)

    def negotiate(store, signature):
        order.append("negotiate")
        connector.graph_startup.mode = mode

    monkeypatch.setattr(connector.graph_startup, "initialize", negotiate)
    monkeypatch.setattr(
        connector.graph_startup, "phase", lambda stage: order.append(stage)
    )
    monkeypatch.setattr(
        connector.graph_startup, "fail", lambda exc: order.append("failure")
    )
    monkeypatch.setattr(
        connector,
        "_run_attention_graph_startup",
        lambda: order.append("attention-warmup"),
    )
    if mode == "full" and tokens // tp > 65535:
        with pytest.raises(ValueError, match="uint16"):
            connector.init_afd_connector()
        assert order == ["negotiate", "failure"]
    else:
        connector.init_afd_connector()
        expected = ["negotiate"]
        if mode == "full":
            expected.append("validated")
        expected.append("hccl")
        if mode == "full" and role == "attention":
            expected.append("attention-warmup")
        assert order == expected


def test_executor_error_reaches_store_without_retrying_transport_loader(
    modules, monkeypatch
):  # long-test: real Store callback must publish the construction error before HCCL
    group, _, _ = modules

    def unavailable_transport_ops():
        raise RuntimeError("transport loader retried")

    monkeypatch.setattr(
        sys.modules["afd_plugin.compat.npu.ops"],
        "ensure_afd_async_ops_available",
        unavailable_transport_ops,
    )
    module = load_host_module(monkeypatch, "afd_plugin.connectors.npu.async_cam")
    config = npu_vllm_config(
        role="ffn",
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        extra_config={"dynamicQuant": 1},
    )
    config.model_config.dtype = "bf16"
    connector = module.CAMAsyncAFDConnector(1, 0, config, parse_afd_config(config), 0)
    connector.graph_startup.plan = FFNGraphPlan(
        executor_error="unsupported compute operator"
    )
    store = MemoryStore()
    nonce = "000000000000001"
    store.set("ffn_graph/nonce", nonce)
    store.set(
        f"ffn_graph/{nonce}/plan/0",
        json.dumps(
            {
                "transport": "wire",
                "shared_errors": True,
                "ffn": None,
            }
        ),
    )
    monkeypatch.setattr(group, "rendezvous", lambda *a, **k: iter([(store, 1, 2)]))
    monkeypatch.setattr(group, "PrefixStore", lambda *args: store)

    def unexpected_hccl(*args, **kwargs):
        pytest.fail("invalid executor must fail before HCCL construction")

    monkeypatch.setattr(group, "_new_process_group_helper", unexpected_hccl)
    with pytest.raises(ValueError, match="unsupported compute operator"):
        connector.init_afd_connector()
    assert (
        "unsupported compute operator" in store.get(f"ffn_graph/{nonce}/error").decode()
    )


@pytest.mark.parametrize(
    "role,native_flag,num_ubatches,error",
    [
        ("ffn", "enable_dbo", 2, "requires the Attention role"),
        ("ffn", "use_ubatching", 2, "requires the Attention role"),
        ("attention", "enable_dbo", 3, "requires exactly two ubatches"),
    ],
)
def test_graph_dbo_keeps_existing_role_and_count_validation(
    modules, role, native_flag, num_ubatches, error
):
    _, connector_module, _ = modules
    config = npu_vllm_config(
        role=role,
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        num_ubatches=num_ubatches,
    )
    config.model_config.enforce_eager = role == "attention"
    setattr(config.parallel_config, native_flag, True)
    with pytest.raises(RuntimeError, match=error):
        validate_npu_model_runner_v2_config(
            config, expected_role=role, device_type="npu"
        )


def test_ffn_announces_service_only_on_receiver_execution(modules):
    _, connector_module, runtime = modules
    runner = runtime.AsyncNPUFFNModelRunner.__new__(runtime.AsyncNPUFFNModelRunner)
    calls: list[str | tuple[str, str | int]] = []
    runner.__dict__.update(
        prof=None,
        _graph=object(),
        _service_announced=False,
        _first_step=True,
        _graph_stream=MagicMock(),
        device="npu:0",
        session=sys.modules["tests.unit.fakes.connector"].FakeFFNSession(),
        layer_ids=(2, 5),
        connector=SimpleNamespace(
            extra_info=connector_module.AFDAsyncExtraInfo(),
            graph_startup=SimpleNamespace(service_ready=lambda: calls.append("ready")),
        ),
        _submit_graph=lambda count: calls.append(("submit", count)),
        _complete_graph=lambda: True,
    )
    assert calls == []
    assert runner.execute_connector_driven_step()
    assert runner.execute_connector_driven_step()
    assert calls == ["ready", ("submit", 2), ("submit", 2)]


@pytest.mark.parametrize("session_serves", [False, True])
def test_ffn_step_lets_session_decide_service_after_shutdown(modules, session_serves):
    _, connector_module, runtime = modules
    runner = runtime.AsyncNPUFFNModelRunner.__new__(runtime.AsyncNPUFFNModelRunner)
    submitted: list[int] = []
    serving = [True] if session_serves else []
    runner.__dict__.update(
        prof=None,
        _graph=object(),
        _service_announced=True,
        _first_step=False,
        session=sys.modules["tests.unit.fakes.connector"].FakeFFNSession(
            serving=serving
        ),
        layer_ids=(2, 5),
        connector=SimpleNamespace(extra_info=connector_module.AFDAsyncExtraInfo()),
        _submit_graph=submitted.append,
        _complete_graph=lambda: True,
    )
    # Push stops on the shutdown request; Pull keeps serving until A is quiet.
    assert runner.execute_connector_driven_step(True) is session_serves
    assert submitted == ([2] if session_serves else [])


@pytest.mark.parametrize("capture_fails", [False, True])
def test_ffn_warmup_capture_order_and_failure_propagation(
    modules, monkeypatch, capture_fails
):  # long-test: warmup/capture/readiness are one ordered startup protocol
    _, connector_module, runtime = modules
    calls: list[str | tuple[str, str | int]] = []
    startup = AsyncCAMGraphStartup(2, 2, 4)
    startup.phase = lambda stage: calls.append(stage)
    startup.fail = lambda exc: calls.append(("failure", str(exc)))

    def initialize_connector():
        calls.append("connector")
        assert startup.plan.signature == "weights"
        assert startup.plan.layer_ids == (2, 5)
        startup.mode = "full"

    session = connector_module.BF16PushCAMSession("bf16", startup)

    def warmup(**kwargs):
        assert session.comm_id == connector_module.CAM_COMM_ID
        calls.append("transaction")

    def capture():
        assert session.comm_id != connector_module.CAM_COMM_ID
        calls.append("capture")
        if capture_fails:
            raise RuntimeError("capture failed")

    runner = runtime.AsyncNPUFFNModelRunner.__new__(runtime.AsyncNPUFFNModelRunner)
    runner.__dict__.update(
        _failure=None,
        requested_mode="full",
        device="npu:0",
        model=SimpleNamespace(get_experts_layer_indices=lambda: (5, 2)),
        draft_model=None,
        _initialize_ffn_executor=lambda: "weights",
        _layered_executor=None,
        _mega_executor=None,
        connector=SimpleNamespace(
            is_initialized=False,
            graph_startup=startup,
            extra_info=connector_module.AFDAsyncExtraInfo(),
            init_afd_connector=initialize_connector,
            attn_size=2,
            tp_size=1,
            graph_startup_chunks=lambda: 2,
        ),
        session=session,
        _ffn_forward_connector_driven=warmup,
        _wait_graph_device=lambda event: calls.append("device-done"),
        _initialize_graph=lambda stream: calls.append("graph-resources"),
        _capture_graph=capture,
    )
    if capture_fails:
        with pytest.raises(RuntimeError, match="capture failed"):
            runner.initialize_afd_connector()
    else:
        runner.initialize_afd_connector()
    assert calls == [
        "connector",
        *(["transaction"] * 4),
        "device-done",
        "warmup",
        "graph-resources",
        "capture",
        ("failure", "capture failed") if capture_fails else "captured",
    ]
    # Receiver readiness is intentionally not published by initialization.


def test_attention_keeps_paired_warmup_and_waits_for_receiver(modules):
    _, connector_module, _ = modules
    calls: list[str | tuple[str, str | int]] = []
    connector = connector_module.CAMAsyncAFDConnector.__new__(
        connector_module.CAMAsyncAFDConnector
    )
    connector.__dict__.update(
        local_rank=0,
        hidden_size=32,
        activation_dtype="bf16",
        topk=1,
        graph_startup=SimpleNamespace(
            warmup_layer_id=2,
            phase=lambda stage: calls.append(stage),
            wait_service_ready=lambda: calls.append("service"),
            fail=lambda exc: calls.append("failure"),
        ),
        send_attn_output=lambda *a, **k: calls.append("send"),
        recv_ffn_output=lambda *a, **k: calls.append("receive"),
        wait_graph_device=lambda event: calls.append("device-done"),
    )
    connector._run_attention_graph_startup()
    assert calls == ["send", "receive", "device-done", "warmup", "captured", "service"]


@pytest.fixture(params=["attention", "ffn"])
def npu_worker(request, ffn_owners, monkeypatch):
    _, _, ffn_module = ffn_owners
    role = request.param
    events = []

    def create_runner(config, device):
        events.append("runner")
        return SimpleNamespace(pool=worker.pool)

    if role == "attention":
        runner_module = ModuleType("afd_plugin.v1.worker.npu.attention_model_runner_v2")
        runner_module.__dict__["AFDNPUAttentionModelRunnerV2"] = create_runner
        monkeypatch.setitem(sys.modules, runner_module.__name__, runner_module)
        module = load_host_module(
            monkeypatch, "afd_plugin.v1.worker.npu.attention_worker"
        )
        worker_class = module.AFDNPUAttentionWorker
    else:
        module = ffn_module
        worker_class = module.AFDNPUFFNWorker
        monkeypatch.setattr(module, "create_npu_ffn_model_runner", create_runner)
        module.get_ascend_device_type.return_value = module.AscendDeviceType.A3
    config = npu_vllm_config(
        role=role,
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        num_ffn_ranks=2,
        data_parallel_size=2 if role == "ffn" else 1,
        extra_config={"dynamicQuant": 1},
        use_ubatching=role == "attention",
        num_ubatches=2,
        dbo_decode_token_threshold=2,
        dbo_prefill_token_threshold=2,
        worker_cls=(
            "afd_plugin.v1.worker.npu.AFDNPUAttentionWorker"
            if role == "attention"
            else "afd_plugin.v1.worker.npu.AFDNPUFFNWorker"
        ),
        all2all_backend="native-default",
    )
    config.model_config.hf_config.model_type = "deepseek_v4"
    config.model_config.hf_config.architectures = ["DeepseekV4ForCausalLM"]
    worker = worker_class.__new__(worker_class)
    worker.vllm_config = config
    worker.model_config = config.model_config
    compilation = SimpleNamespace(enable_static_kernel=False, enable_npugraph_ex=False)
    harness = SimpleNamespace(
        worker=worker,
        module=module,
        events=events,
        fail_ops=False,
        compilation=compilation,
    )
    ascend_config = sys.modules["vllm_ascend.ascend_config"].get_ascend_config()
    ascend_config.ascend_compilation_config = compilation
    kernel = sys.modules["vllm_ascend.compilation.static_kernel"]
    kernel.initialize_static_kernel_runtime.side_effect = lambda config, *, capture: (
        events.append("capture" if capture else "compile")
    )
    worker._release_static_kernel_runtime = lambda: events.append("release")

    def init_workspace(device, num_ubatches, num_lanes=1, alloc_context=nullcontext):
        events.append("workspace")

        def scratch_pool():
            with alloc_context():
                return worker.pool

        harness.workspaces = {
            (stage, lane): scratch_pool
            for stage in range(num_ubatches)
            for lane in range(num_lanes)
        }

    def initialize_device():
        events.append("device")
        return SimpleNamespace(type="npu", index=0)

    def load_ops():
        events.append("ops")
        if harness.fail_ops:
            raise RuntimeError("transport operators unavailable")

    worker._init_device = initialize_device
    monkeypatch.setattr(module, "ensure_afd_async_ops_available", load_ops)
    monkeypatch.setattr(module, "init_workspace_manager", init_workspace)
    return harness


@pytest.mark.parametrize(
    "invalid,error",
    [
        ("pp", "does not support PP or CP"),
        ("world", "ranks must match DP"),
        ("ep", "static expert parallelism"),
        ("quant", "dynamicQuant=1"),
        ("experts", "experts divisible by FFN ranks"),
    ],
)
def test_worker_rejects_deployment_before_device_initialization(
    npu_worker, invalid, error
):
    config = npu_worker.worker.vllm_config
    if invalid == "pp":
        config.parallel_config.pipeline_parallel_size = 2
    elif invalid == "world":
        config.parallel_config.data_parallel_size += 1
    elif invalid == "ep":
        config.parallel_config.enable_expert_parallel = False
    elif invalid == "quant":
        config.additional_config["afd"]["connector_extra_config"]["dynamicQuant"] = 2
    else:
        config.model_config.hf_config.n_routed_experts = 7
    with pytest.raises((RuntimeError, ValueError), match=error):
        npu_worker.worker.init_device()
    assert npu_worker.events == []


@pytest.mark.parametrize(
    "family,chip,allowed",
    [
        ("A2", "Ascend910B3", True),
        ("A2", "Ascend910B1", False),
        ("A3", "Ascend910_9391", False),
        ("A5", "Ascend950", False),
        ("A3", "Ascend910B3", False),
    ],
)
def test_bf16_push_checks_device_before_native_startup(
    npu_worker, monkeypatch, family, chip, allowed
):
    worker = npu_worker.worker
    worker.local_rank = 0
    config = worker.vllm_config
    configure_v2_lite_bf16(config)
    config.additional_config["afd"]["connector_extra_config"] = {"dynamicQuant": 0}
    utils = sys.modules["vllm_ascend.utils"]
    monkeypatch.setattr(utils, "AscendDeviceType", SimpleNamespace(A2="A2", A3="A3"))
    monkeypatch.setattr(utils, "get_ascend_device_type", lambda: family)
    monkeypatch.setattr(sys.modules["torch"].npu, "get_device_name", lambda rank: chip)

    if allowed:
        worker.init_device()
        assert npu_worker.events == ["ops", "device", "workspace", "runner"]
    else:
        with pytest.raises(ValueError, match="requires Ascend910B3"):
            worker.init_device()
        assert npu_worker.events == []


def test_worker_prepares_role_config_and_dbo_before_native_device(npu_worker):
    worker = npu_worker.worker
    worker.init_device()
    assert npu_worker.events == ["ops", "device", "workspace", "runner"]
    assert worker.model_config is worker.vllm_config.model_config
    assert worker.model_config.hf_config.architectures == ["AFDDeepseekV4ForCausalLM"]
    parallel = worker.vllm_config.parallel_config
    assert parallel.enable_dbo == (worker.afd_expected_role == "attention")
    assert parallel.all2all_backend == "flashinfer_all2allv"


def test_worker_separates_runner_storage_and_late_workspace_growth(npu_worker):
    worker = npu_worker.worker
    worker.init_device()
    assert worker.model_runner.pool == "runtime"
    assert worker.pool == "default"
    stages = 2 if worker.afd_expected_role == "attention" else 1
    assert [grow() for grow in npu_worker.workspaces.values()] == ["workspace"] * stages
    assert worker.pool == "default"


def test_dspark_keeps_a_separate_workspace_only_on_attention(npu_worker):
    worker = npu_worker.worker
    config = npu_dspark_config(role=worker.afd_expected_role)
    config.model_config.hf_config.architectures = ["DeepseekV4ForCausalLM"]
    config.parallel_config.worker_cls = worker.vllm_config.parallel_config.worker_cls
    config.parallel_config.all2all_backend = "native-default"
    config.speculative_config.uses_separate_workspace_lane = True
    worker.vllm_config = config
    worker.model_config = config.model_config
    worker.init_device()

    assert npu_worker.workspaces[0, 0]() == "workspace"
    if worker.afd_expected_role == "attention":
        assert npu_worker.workspaces[0, 1]() == "workspace"
    else:
        assert (0, 1) not in npu_worker.workspaces


def test_sync_workers_retain_explicit_ubatches_without_dbo(
    npu_worker, camp2p_config_parser
):
    worker = npu_worker.worker
    worker.vllm_config = npu_vllm_config(
        role=worker.afd_expected_role,
        worker_cls=worker.vllm_config.parallel_config.worker_cls,
        all2all_backend="native-default",
        data_parallel_size=2,
        use_ubatching=True,
        ubatch_size=2,
        num_ubatches=2,
    )
    worker.model_config = worker.vllm_config.model_config
    worker.init_device()
    assert not worker.vllm_config.parallel_config.enable_dbo
    assert [grow() for grow in npu_worker.workspaces.values()] == [
        "workspace",
        "workspace",
    ]


@pytest.mark.parametrize("npugraph_ex", [False, True])
def test_only_attention_owns_static_kernel_capture_outside_npugraph_ex(
    npu_worker, npugraph_ex
):
    worker = npu_worker.worker
    npu_worker.compilation.enable_static_kernel = True
    npu_worker.compilation.enable_npugraph_ex = npugraph_ex
    worker.init_device()
    expected = ["ops", "device", "workspace", "runner"]
    if worker.afd_expected_role == "attention":
        worker.shutdown()
        if not npugraph_ex:
            expected.extend(["capture", "release"])
    assert npu_worker.events == expected


@pytest.mark.parametrize("npu_worker", ["attention"], indirect=True)
def test_dbo_normalization_rechecks_threshold_before_device(npu_worker):
    npu_worker.worker.vllm_config.parallel_config.dbo_decode_token_threshold = 1
    with pytest.raises(ValueError, match="at least the number of microbatches"):
        npu_worker.worker.init_device()
    assert npu_worker.events == []


def test_dspark_transport_dimensions_fail_before_device(npu_worker):
    config = npu_worker.worker.vllm_config
    config.parallel_config.use_ubatching = False
    config.speculative_config = npu_dspark_config().speculative_config
    config.speculative_config.draft_model_config.hf_text_config.hidden_size = 64
    config.scheduler_config.max_num_seqs = 2
    with pytest.raises(ValueError, match="transport hidden_size mismatch"):
        npu_worker.worker.init_device()
    assert npu_worker.events == []


def test_missing_transport_operators_fail_before_native_device_and_hccl(npu_worker):
    npu_worker.fail_ops = True
    with pytest.raises(RuntimeError, match="transport operators unavailable"):
        npu_worker.worker.init_device()
    assert npu_worker.events == ["ops"]


@pytest.mark.parametrize("failure", ["none", "before", "during"])
def test_mp_ffn_health_wait(ffn_owners, failure):
    _, _, module = ffn_owners
    cls = module.AFDNPUFFNWorker
    worker = cls.__new__(cls)
    error = ValueError("failed")
    worker._ffn_loop_error = error if failure == "before" else None
    worker._requires_async_drain = lambda: False
    waits = []

    def join(*, timeout):
        waits.append(timeout)
        if failure == "during":
            worker._ffn_loop_error = error

    worker._ffn_thread = SimpleNamespace(join=join)
    if failure == "none":
        worker.wait_for_ffn_loop_error(0.5)
    else:
        with pytest.raises(RuntimeError, match="FFN worker loop failed") as exc:
            worker.wait_for_ffn_loop_error(0.5)
        assert exc.value.__cause__ is error
    assert waits == ([] if failure == "before" else [0.5])
    worker.raise_ffn_loop_error_if_any()


@pytest.mark.parametrize("npu_worker", ["ffn"], indirect=True)
def test_ffn_device_capability_fails_before_workspace_or_runner(npu_worker):
    npu_worker.module.get_ascend_device_type.return_value = object()
    with pytest.raises(ValueError, match="requires Ascend 910C/A3"):
        npu_worker.worker.init_device()
    assert npu_worker.events == []


@pytest.fixture
def receiver_graph_worker(ffn_owners, monkeypatch):
    _, runtime, module = ffn_owners
    # Admission has its own tests; this host loader replaces connector bases.
    config = npu_vllm_config(
        role="ffn",
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
        enable_expert_parallel=True,
        enable_elastic_ep=False,
    )
    state = SimpleNamespace(
        token_nums_rankid_layeridx=object(),
        group_list=object(),
        dynamic_scales=object(),
    )
    connector = SimpleNamespace(
        is_initialized=True,
        graph_startup=SimpleNamespace(service_ready=lambda: None),
        ffn_session=sys.modules["afd_plugin.connectors.base"].FFNExecutionSession,
        close=lambda: None,
        recv_attn_output=lambda: SimpleNamespace(
            hidden_states=object(), context=SimpleNamespace(states=state)
        ),
        send_ffn_output=lambda *args: None,
    )
    runner = runtime.AsyncNPUFFNModelRunner(
        config, SimpleNamespace(type="npu"), connector
    )
    runner.effective_mode = "full"
    monkeypatch.setattr(runtime.torch.npu, "NPUGraph", Graph)
    monkeypatch.setattr(
        runtime.torch.npu, "graph", lambda *args, **kwargs: nullcontext()
    )
    runner._layered_executor = lambda hidden, *args, **kwargs: hidden
    runner._initialize_graph(runtime.torch.npu.Stream(device=runner.device))
    runner._capture_graph()
    shutdown = ModuleType("vllm.v1.worker.gpu.shutdown")
    shutdown.__dict__["free_before_shutdown"] = lambda config: None
    monkeypatch.setitem(sys.modules, shutdown.__name__, shutdown)
    worker = module.AFDNPUFFNWorker.__new__(module.AFDNPUFFNWorker)
    worker.model_runner = runner
    worker.device = runner.device
    worker._ffn_thread = None
    worker._ffn_loop_error = None
    worker._cpu_binding_attempted = True
    return worker, weakref.ref(runner._graph)


def test_receiver_exit_prevents_further_graph_submission(receiver_graph_worker):
    worker, _ = receiver_graph_worker
    worker.model_runner.layer_ids = (2,)
    worker.model_runner.mark_receiver_exited()
    with pytest.raises(RuntimeError, match="not ready for replay"):
        worker.model_runner.execute_connector_driven_step()


@pytest.mark.parametrize("failure", [None, "serve", "drain", "finish", "pending"])
def test_full_receiver_exit_releases_graph_only_after_success(
    receiver_graph_worker, failure
):
    worker, graph = receiver_graph_worker
    runner = worker.model_runner
    runner.session = sys.modules["tests.unit.fakes.connector"].FakeFFNSession(
        serving=(False,),
        requires_drain=True,
        drain_error=RuntimeError("drain failed") if failure == "drain" else None,
        finish_error=RuntimeError("finish failed") if failure == "finish" else None,
    )

    def step(shutdown_requested):
        if failure == "serve":
            raise RuntimeError("partial device completion")
        if failure == "pending":
            runner._submit_graph()
        return False

    runner.execute_connector_driven_step = step
    worker.start_ffn_server_loop()
    thread: threading.Thread = worker._ffn_thread
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert graph() is not None
    if failure:
        with pytest.raises(RuntimeError, match="FFN worker loop failed"):
            worker.stop_ffn_server_loop()
        assert graph() is not None
        with pytest.raises(RuntimeError, match="FFN worker loop failed"):
            worker.raise_ffn_loop_error_if_any()
    else:
        worker.stop_ffn_server_loop()
        worker.raise_ffn_loop_error_if_any()
        assert graph() is None


@pytest.mark.parametrize("state", ["live", "failed", "drained"])
@pytest.mark.parametrize("requires_drain", [False, True])
def test_worker_retains_resources_until_clean_exit(ffn_owners, state, requires_drain):
    _, runtime, module = ffn_owners
    calls = []
    timeouts = []
    runner = runtime.AsyncNPUFFNModelRunner.__new__(runtime.AsyncNPUFFNModelRunner)
    runner.effective_mode = "full"
    runner.session = SimpleNamespace(requires_drain=requires_drain)
    runner.connector = SimpleNamespace(close=lambda: calls.append("connector-close"))
    runner.shutdown = lambda: calls.append("release")
    worker = module.AFDNPUFFNWorker.__new__(module.AFDNPUFFNWorker)
    worker.model_runner = runner
    worker._ffn_shutdown_event = SimpleNamespace(set=lambda: calls.append("stop"))

    def join(**kwargs):
        calls.append("join")
        timeouts.append(kwargs["timeout"])

    worker._ffn_thread = SimpleNamespace(
        join=join,
        is_alive=lambda: state == "live",
    )
    worker._ffn_loop_error = (
        RuntimeError("native failure") if state == "failed" else None
    )
    if state == "drained":
        worker.stop_ffn_server_loop()
        assert calls == ["stop", "join", "release"]
    else:
        with pytest.raises(RuntimeError, match="retain resources|loop failed"):
            worker.stop_ffn_server_loop()
        assert calls == ["stop", "join"]
        if state == "failed":
            for _ in range(2):
                with pytest.raises(RuntimeError, match="loop failed"):
                    worker.raise_ffn_loop_error_if_any()
            with pytest.raises(RuntimeError):
                worker.start_ffn_server_loop()
    assert timeouts == [60 if requires_drain else 5]


@pytest.mark.parametrize(
    "config,error",
    [
        (AFDConfig(role="invalid"), "AFD role"),
        (AFDConfig(num_ffn_ranks=0), "num_ffn_ranks must be positive"),
        (AFDConfig(port=0), "AFD port"),
    ],
)
def test_connector_factory_validates_supplied_config_before_construction(
    modules, monkeypatch, config, error
):
    factory = load_host_module(monkeypatch, "afd_plugin.connectors.factory")
    with pytest.raises(ValueError, match=error):
        factory.AFDConnectorFactory.create_connector(0, 0, object(), config)


@pytest.mark.parametrize("async_connector", [False, True])
def test_worker_selects_runner_for_connector(ffn_owners, monkeypatch, async_connector):
    _, _, worker = ffn_owners
    config, device, calls = object(), SimpleNamespace(type="npu", index=3), MagicMock()
    parsed = SimpleNamespace(
        connector="CAMAsyncAFDConnector" if async_connector else "CAMP2pAFDConnector"
    )
    monkeypatch.setattr(worker, "parse_afd_config", lambda *a, **k: parsed)
    monkeypatch.setattr(worker, "get_world_group", lambda: SimpleNamespace(rank=7))
    monkeypatch.setattr(worker.AFDConnectorFactory, "create_connector", calls.connector)
    monkeypatch.setattr(worker, "AFDNPUFFNModelRunner", calls.sync)
    monkeypatch.setattr(worker, "AsyncNPUFFNModelRunner", calls.asynchronous)
    selected = calls.asynchronous if async_connector else calls.sync
    assert worker.create_npu_ffn_model_runner(config, device) is selected.return_value


@pytest.fixture
def ffn_load_environment(monkeypatch, ffn_owners):
    sync_runtime, async_runtime, _ = ffn_owners
    state = SimpleNamespace(pool="default", capacity=0, mask_ready=False)

    @contextmanager
    def allocation(pool):
        previous, state.pool = state.pool, pool
        try:
            yield
        finally:
            state.pool = previous

    def reserve(config, max_seqs, width):
        state.capacity = max_seqs * width

    def build_mask(config, device):
        state.mask_ready = True

    def load_model(*, vllm_config, model_config):
        return SimpleNamespace(
            pool=state.pool,
            capacity=state.capacity,
            mask_ready=state.mask_ready,
            config=vllm_config,
            checkpoint=model_config,
        )

    def get_loader(load_config):
        return SimpleNamespace(load_model=load_model)

    for name, attrs in (
        (
            "vllm.model_executor.model_loader",
            {"get_model_loader": get_loader, "get_model": load_model},
        ),
        (
            "vllm.utils.mem_utils",
            {
                "DeviceMemoryProfiler": lambda: nullcontext(
                    SimpleNamespace(consumed_memory=1234)
                )
            },
        ),
        (
            "vllm_ascend.ascend_forward_context",
            {"set_mc2_tokens_capacity": reserve, "set_mc2_mask": build_mask},
        ),
    ):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(async_runtime, "create_afd_npu_profiler", lambda role: None)
    monkeypatch.setattr(
        sync_runtime.current_platform, "get_global_graph_pool", lambda: None
    )

    def make_runner(config, *, async_connector):
        owner = (
            async_runtime.AsyncNPUFFNModelRunner
            if async_connector
            else sync_runtime.AFDNPUFFNModelRunner
        )
        connector = SimpleNamespace(
            ffn_session=sys.modules["afd_plugin.connectors.base"].FFNExecutionSession
        )
        config.model_config.hf_config.num_hidden_layers = 43
        config.scheduler_config.max_num_seqs = 6
        config.load_config = object()
        return owner(config, SimpleNamespace(type="npu"), connector)

    return SimpleNamespace(state=state, allocation=allocation, make_runner=make_runner)


@pytest.mark.parametrize("async_connector", [False, True])
@pytest.mark.parametrize("width,scoped", [(1, False), (4, True), (1, True)])
def test_ffn_runner_loads_model_and_rejects_second_load(
    ffn_load_environment, async_connector, width, scoped
):
    env = ffn_load_environment
    connector = "CAMAsyncAFDConnector" if async_connector else "CAMP2pAFDConnector"
    config = npu_vllm_config(role="ffn", connector=connector)
    config.uniform_decode_query_len = width
    if scoped:
        config.speculative_config = SimpleNamespace(
            method="mtp",
            num_speculative_tokens=3,
            prefill_skip_draft_verification=width == 1,
        )
    runner = env.make_runner(config, async_connector=async_connector)
    if scoped:
        runner.load_model(
            weights_allocation_context=env.allocation("weights"),
            runtime_allocation_context=env.allocation("runtime"),
        )
    else:
        runner.load_model()
    assert env.state.pool == "default"
    assert runner.get_model().pool == ("weights" if scoped else "default")
    assert runner.get_model().mask_ready
    assert runner.get_model().capacity == config.scheduler_config.max_num_seqs * width
    assert runner.model_memory_usage == 1234
    with pytest.raises(RuntimeError, match="already loaded"):
        runner.load_model()


@pytest.fixture
def dspark_load_environment(ffn_load_environment, monkeypatch):
    env = ffn_load_environment
    config = npu_dspark_config(role="ffn")
    config.model_config.model = "target"
    config.quant_config = "target-quantizer"
    config.uniform_decode_query_len = (
        1 + config.speculative_config.num_speculative_tokens
    )
    spec = config.speculative_config
    spec.draft_load_config = "draft-source"
    config.kernel_config = SimpleNamespace(moe_backend="target-backend")
    spec.apply_draft_overrides = lambda draft: replace(
        draft, kernel_config=SimpleNamespace(moe_backend="draft-backend")
    )
    env.state.target = config
    env.state.draft = False

    @contextmanager
    def draft_context():
        env.state.draft = True
        try:
            yield
        finally:
            env.state.draft = False

    def replace(config, **updates):
        new = SimpleNamespace(**(vars(config) | updates))
        if not env.state.draft:
            env.state.target = new
        return new

    monkeypatch.setitem(vars(sys.modules["vllm.config"]), "replace", replace)
    monkeypatch.setitem(
        vars(sys.modules["vllm_ascend.ascend_config"]),
        "draft_config_context",
        draft_context,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.model_loader.utils",
        SimpleNamespace(
            get_draft_load_config=lambda cfg: cfg.speculative_config.draft_load_config
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models.utils",
        SimpleNamespace(get_draft_quant_config=lambda cfg: "separate-quantizer"),
    )
    return env, config


@pytest.mark.parametrize(
    "checkpoint,quantizer",
    [("target", "target-quantizer"), ("separate", "separate-quantizer")],
)
def test_dspark_ffn_load_keeps_target_config_and_resolves_draft_weights(
    dspark_load_environment, checkpoint, quantizer
):
    env, config = dspark_load_environment
    config.speculative_config.draft_model_config.model = checkpoint
    runner = env.make_runner(config, async_connector=True)
    runner.load_model(weights_allocation_context=env.allocation("weights"))

    assert env.state.target is config and not env.state.draft
    assert runner.get_model().config.quant_config == "target-quantizer"
    assert runner.draft_model.checkpoint.model == checkpoint
    assert runner.draft_model.config.quant_config == quantizer
    assert runner.draft_model.config.load_config == "draft-source"
    assert runner.draft_model.config.kernel_config.moe_backend == "draft-backend"
    assert runner.get_model().config.kernel_config.moe_backend == "target-backend"
    assert runner.draft_model.pool == "weights"


@pytest.fixture
def connector_world(monkeypatch):
    _, module, runtime = load_async_modules(monkeypatch)
    owners = startup_world()
    connectors = []
    for rank, startup in enumerate(owners):
        role = "attention" if rank < 2 else "ffn"
        config = npu_vllm_config(
            role=role,
            connector="CAMAsyncAFDConnector",
            num_attention_ranks=2,
            num_ffn_ranks=2,
            extra_config={"ffn_mega_moe": True, "dynamicQuant": 1},
        )
        config.model_config.hf_config = SimpleNamespace(
            hidden_size=32, num_experts_per_tok=2, n_routed_experts=4
        )
        config.model_config.dtype = "bfloat16"
        connector = module.CAMAsyncAFDConnector(
            rank, 0, config, parse_afd_config(config), rank % 2
        )
        connector.graph_startup = startup
        connector.ffn_session().startup = startup
        connector._initialized = True
        connector.ffn_session().comm_args = object()
        connectors.append(connector)
    return SimpleNamespace(connectors=connectors, runtime=runtime)


def test_default_session_obeys_shutdown_without_drain(connector_world):
    session = sys.modules["afd_plugin.connectors.base"].FFNExecutionSession()
    assert session.keep_serving(False)
    assert not session.keep_serving(True)
    assert not session.requires_drain
    session.before_first_step()
    session.after_step()
    session.drain(lambda: pytest.fail("Push must not execute a drain transaction"))
    session.finish_receiver()
    session.finish_receiver()
    session.validate_shutdown()


@pytest.mark.parametrize("failure", ["unfinished", "active", "status"])
def test_close_preserves_receiver_communication_on_unsafe_session(
    connector_world, monkeypatch, failure
):
    connector = connector_world.connectors[2]
    resource = connector.comm_args
    connector.cam_pg = group = object()
    session = connector.ffn_session()
    if failure != "unfinished":
        monkeypatch.setattr(
            connector.ffn_session(), "pull_has_active_source", lambda: False
        )
        session.drain(lambda: pytest.fail("idle source must not launch"))
        for attention in connector_world.connectors[:2]:
            attention.graph_startup._publish("pull_quiet")
        session.finish_receiver()
    if failure == "active":
        monkeypatch.setattr(
            connector.ffn_session(), "pull_has_active_source", lambda: True
        )
    elif failure == "status":

        def fail_status():
            raise RuntimeError("sticky status -5")

        monkeypatch.setattr(connector.ffn_session(), "check_pull_status", fail_status)
    expected = "sticky status -5" if failure == "status" else "has not drained"
    with pytest.raises(RuntimeError, match=expected):
        connector.close()
    assert connector.is_initialized and connector.comm_args is resource
    assert connector.cam_pg is group


@pytest.mark.parametrize("failure", ["body", "status"])
def test_attention_step_recovers_after_error(connector_world, monkeypatch, failure):
    connector = connector_world.connectors[0]
    error: list[RuntimeError | None] = [None]

    def check_status():
        if error[0] is not None:
            raise error[0]

    monkeypatch.setattr(connector.ffn_session(), "check_pull_status", check_status)
    expected = ValueError if failure == "body" else RuntimeError
    with pytest.raises(expected, match="failed"), connector.attention_step():
        if failure == "body":
            raise ValueError("model failed")
        error[0] = RuntimeError("status failed")
    error[0] = RuntimeError("status failed after recovery")
    with (
        pytest.raises(RuntimeError, match="after recovery"),
        connector.attention_step(),
    ):
        pass
    error[0] = None
    with connector.attention_step():
        pass


def test_nested_attention_step_defers_status_until_outer_boundary(
    connector_world, monkeypatch
):
    connector = connector_world.connectors[0]

    def check_status():
        raise RuntimeError("sticky status")

    monkeypatch.setattr(connector.ffn_session(), "check_pull_status", check_status)
    with pytest.raises(RuntimeError, match="sticky status"), connector.attention_step():
        with connector.attention_step():
            pass
        # Reaching this line proves the nested scope did not check sticky status.
        completed_inner_scope = True
    assert completed_inner_scope


@pytest.mark.parametrize("fails", [False, True])
def test_runner_drain_returns_completed_response_or_session_error(
    connector_world, fails
):
    runtime = connector_world.runtime
    runner = runtime.AsyncNPUFFNModelRunner.__new__(runtime.AsyncNPUFFNModelRunner)
    runner.model = object()
    runner.connector = connector_world.connectors[2]
    runner.session = sys.modules["tests.unit.fakes.connector"].FakeFFNSession(
        transactions=1,
        drain_error=RuntimeError("source did not drain") if fails else None,
    )
    runner._graph = None
    runner.layer_ids = (2, 5)
    responses = []
    runner.connector.send_ffn_output = lambda output, context: responses.append(output)
    # The host executor emits a peer response; it does not simulate device compute.
    runner._mega_executor = lambda: runner.connector.send_ffn_output("response", None)
    if fails:
        with pytest.raises(RuntimeError, match="source did not drain"):
            runner.drain()
    else:
        runner.drain()
    assert responses == ["response"]


@pytest.mark.parametrize("failure", ["unfinished", "active", "status"])
def test_runner_shutdown_retains_model_and_communication_on_unsafe_session(
    connector_world, monkeypatch, failure
):
    runtime = connector_world.runtime
    connector = connector_world.connectors[2]
    runner = runtime.AsyncNPUFFNModelRunner(
        connector.vllm_config, SimpleNamespace(type="npu"), connector
    )
    runner.model = model = object()
    runner.mark_receiver_exited()
    resource = connector.comm_args
    if failure != "unfinished":
        monkeypatch.setattr(
            connector.ffn_session(), "pull_has_active_source", lambda: False
        )
        runner.session.drain(lambda: pytest.fail("idle source must not launch"))
        for attention in connector_world.connectors[:2]:
            attention.graph_startup._publish("pull_quiet")
        runner.session.finish_receiver()
    if failure == "active":
        monkeypatch.setattr(
            connector.ffn_session(), "pull_has_active_source", lambda: True
        )
    elif failure == "status":

        def fail_status():
            raise RuntimeError("status failed; retain resources")

        monkeypatch.setattr(connector.ffn_session(), "check_pull_status", fail_status)
    with pytest.raises(RuntimeError, match="retain resources"):
        runner.shutdown()
    assert runner.get_model() is model
    assert connector.is_initialized and connector.comm_args is resource


@pytest.mark.parametrize(
    "capacity,available,expected",
    [
        (256, True, "layered"),
        (4096, True, "layered"),
        (257, True, "native"),
        (256, False, "native"),
    ],
)
@pytest.mark.parametrize("chip", ["Ascend910B3", "Ascend910B2", "Ascend910_9391"])
def test_bf16_backend_selection(
    ffn_owners, monkeypatch, capacity, available, expected, chip
):
    from pathlib import Path

    _, runtime, _ = ffn_owners
    monkeypatch.setattr(
        runtime.torch.npu, "get_device_name", lambda: chip, raising=False
    )
    if chip != "Ascend910B3":
        expected = "native"
    cls = runtime.AsyncNPUFFNModelRunner
    runner = cls.__new__(cls)
    owner = SimpleNamespace(w13_weight=SimpleNamespace(shape=(16, 2048, 2816)))
    runner.model = SimpleNamespace(get_bf16_expert_owners=lambda: [owner] * 26)
    runner.layer_ids = tuple(range(1, 27))
    monkeypatch.setattr(runtime, "cam_receive_capacity", lambda: capacity)
    original = Path.is_file
    monkeypatch.setattr(
        Path,
        "is_file",
        lambda p: available if p.name == "_layered_bf16.so" else original(p),
    )
    for name, tag in (
        ("AsyncCAMBF16Executor", "native"),
        ("AsyncCAMLayeredBF16Executor", "layered"),
    ):
        monkeypatch.setattr(
            runtime, name, MagicMock(return_value=SimpleNamespace(signature=tag))
        )
    assert runner._initialize_ffn_executor() == expected


def test_layered_library_contract(monkeypatch):
    import ctypes

    pytest.importorskip("torch")
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_layered import (
        _load_layered_library,
    )

    library = SimpleNamespace()
    monkeypatch.setattr(ctypes, "CDLL", lambda path: library)
    with pytest.raises(RuntimeError, match="Cannot load"):
        _load_layered_library("missing-symbol")
    identity = MagicMock(return_value=b"910B2:v1:" + b"a" * 64)
    library.afd_layered_identity_v1 = identity
    with pytest.raises(RuntimeError, match="Incompatible"):
        _load_layered_library("wrong-target")
    identity.return_value = b"910B3:v1:" + b"a" * 64
    with pytest.raises(RuntimeError, match="Cannot load"):
        _load_layered_library("missing-enqueue")
    library.afd_layered_enqueue_v1 = MagicMock()
    enqueue, build = _load_layered_library("valid")
    assert enqueue is library.afd_layered_enqueue_v1
    assert build == identity.return_value.decode()
    monkeypatch.setattr(ctypes, "CDLL", MagicMock(side_effect=OSError))
    with pytest.raises(RuntimeError, match="Cannot load"):
        _load_layered_library("broken")


def test_layered_rejects_nz_before_packing():
    torch = pytest.importorskip("torch")
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_layered import (
        _validate_layered_weights,
    )

    owners = [
        SimpleNamespace(
            w13_weight=torch.empty(16, 2048, 2816, dtype=torch.bfloat16, device="meta"),
            w2_weight=torch.empty(16, 1408, 2048, dtype=torch.bfloat16, device="meta"),
        )
        for _ in range(26)
    ]

    def fmt(param):
        return 29 if param is owners[-1].w2_weight else 2

    with pytest.raises(ValueError, match="ND BF16 w2_weight"):
        _validate_layered_weights(owners, torch.device("meta"), fmt)


def test_layered_enqueue_failure(monkeypatch):
    torch = pytest.importorskip("torch")
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_layered import (
        AsyncCAMLayeredBF16Executor,
    )

    executor = AsyncCAMLayeredBF16Executor.__new__(AsyncCAMLayeredBF16Executor)
    executor.device = torch.device("cpu")
    executor.w13 = executor.w2 = torch.empty(1)
    executor.enqueue = MagicMock(return_value=-1)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_stream=lambda device: SimpleNamespace(npu_stream=1)),
        raising=False,
    )
    with pytest.raises(RuntimeError, match="Failed to enqueue"):
        executor(
            torch.empty((1, 2048), dtype=torch.bfloat16),
            None,
            torch.zeros(16, dtype=torch.int64),
            torch.zeros(5, dtype=torch.int64),
        )
