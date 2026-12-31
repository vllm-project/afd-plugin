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
import time
import weakref
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, call

# Real torch, imported at collection time before the fake runtime registers
# its stub torch; tests that need the stub import torch inside the test body.
import pytest
import torch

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
    fake_megaffn_service,
    load_async_modules,
    load_ffn_owners,
    load_host_module,
    service_model,
)
from tests.unit.fakes.graph import Graph
from tests.unit.fakes.vllm_config import (
    npu_dspark_config,
    npu_v41_dbo_config,
    npu_vllm_config,
)


@pytest.fixture
def ffn_owners(modules, monkeypatch):
    return load_ffn_owners(monkeypatch, modules)


@pytest.fixture
def modules(monkeypatch):
    return load_async_modules(monkeypatch)


@pytest.fixture
def core_world(modules, monkeypatch):
    _, cam, _ = modules
    monkeypatch.setattr(
        sys.modules["afd_plugin.compat.npu.ops"],
        "uses_afd_async_registered_buffers",
        lambda: True,
    )
    # Only attention may access ACL via the plugin. The backend below exposes
    # a different local budget on each F without sharing its device limits.
    vector_only = SimpleNamespace(
        get_device_info=lambda device, attr: ({201: 48}[attr], 0),
        get_device_res_limit=lambda device, kind: ({1: 48}[kind], 0),
        get_res_in_current_thread=lambda kind: ({1: 48}[kind], 0),
        get_stream_res_limit=lambda stream, kind: ({1: 48}[kind], 0),
    )
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=vector_only))

    def world(attn, ffn, draft=False, *, fault=None, manual=None):
        def resolve(*, device_id, communication_aivs, requested):
            if device_id == attn and fault == "probe":
                raise RuntimeError("device probe failed")
            limit = {attn: 24, attn + 1: 20}[device_id]
            if requested and requested > limit:
                raise ValueError("budget exceeds local limit")
            if communication_aivs != 8:
                raise ValueError("unexpected communication width")
            return requested or limit

        monkeypatch.setitem(
            sys.modules,
            "blockrt.models.mega_ffn.cam_service",
            SimpleNamespace(resolve_aic_budget=resolve),
        )
        peers = []
        for rank in range(attn + ffn):
            extra: dict[str, Any] = {"dynamicQuant": 0}
            if rank == attn and fault == "width":
                extra["megaffn_core_config"] = {"communication_aiv_num": 16}
            elif manual is not None:
                extra["megaffn_core_config"] = {"mode": "manual", "aic_num": manual}
            cfg = npu_vllm_config(
                role="attention" if rank < attn else "ffn",
                connector="CAMAsyncAFDConnector",
                num_attention_ranks=attn,
                num_ffn_ranks=ffn,
                extra_config=extra,
                async_dp=True,
                compute_gate_on_attention=True,
            )
            cfg.additional_config["afd"]["ffn_compute_backend"] = "mega_ffn"
            cfg.model_config.dtype = cam.torch.bfloat16
            cfg.model_config.hf_config.hidden_size = 64
            cfg.model_config.hf_config.n_routed_experts = 2 * ffn
            cfg.model_config.hf_config.num_hidden_layers = 3
            if draft:
                cfg.model_config.hf_text_config.model_type = "deepseek_v41"
                cfg.model_config.hf_text_config.num_hidden_layers = 3
                cfg.speculative_config = SimpleNamespace(
                    method="dspark",
                    draft_model_config=SimpleNamespace(
                        hf_text_config=SimpleNamespace(
                            n_routed_experts=2, num_experts_per_tok=1
                        )
                    ),
                )
            peer = cam.CAMAsyncAFDConnector(
                rank,
                rank,
                cfg,
                parse_afd_config(cfg),
                rank if rank < attn else rank - attn,
            )
            peers.append(peer)
        return peers

    return world


def _admit_world(peers, layer_ids=(0, 1, 2)):
    for peer in peers:
        peer.graph_startup.plan = FFNGraphPlan(
            signature="mega_ffn", layer_ids=layer_ids, requires_service_start=True
        )
    store = MemoryStore()
    with ThreadPoolExecutor(max_workers=len(peers)) as pool:
        futures = [pool.submit(peer._initialize_graph_startup, store) for peer in peers]
        return [future.exception(timeout=5) for future in futures]


@pytest.mark.parametrize(
    ("attn", "ffn", "draft"),
    [(1, 1, False), (2, 1, False), (1, 2, False), (2, 2, False), (2, 2, True)],
)
@pytest.mark.parametrize("manual", [None, 9])
def test_core_admission_keeps_ffn_budgets_local(core_world, attn, ffn, draft, manual):
    peers = core_world(attn, ffn, draft, manual=manual)
    assert _admit_world(peers) == [None] * len(peers)
    assert [p.ffn_session().aic_num for p in peers] == [None] * attn + (
        [manual] * ffn if manual else [24, 20][:ffn]
    )
    if draft:
        assert all(p.ffn_session().draft_layout == (3, 1, 1) for p in peers)


@pytest.mark.parametrize(
    ("fault", "manual", "message"),
    [
        ("width", None, "transport signatures"),
        ("probe", None, "device probe failed"),
        (None, 21, "budget exceeds local limit"),
    ],
)
def test_core_admission_fails_all_peers_before_hccl(core_world, fault, manual, message):
    errors = _admit_world(core_world(2, 2, fault=fault, manual=manual))
    for error in errors:
        assert isinstance(error, (ValueError, RuntimeError))
        assert message in str(error)


@pytest.mark.parametrize("different", ["registered_rows", "hccl_mib"])
def test_afd_async_peers_reject_different_allocations_before_hccl(
    modules, monkeypatch, different
):
    group, cam, _ = modules
    store = MemoryStore()
    monkeypatch.setattr(
        group,
        "rendezvous",
        lambda method, rank, world_size, **kw: iter([(store, rank, world_size)]),
    )
    monkeypatch.setattr(group, "PrefixStore", lambda name, backend: backend)
    monkeypatch.setattr(
        group,
        "_new_process_group_helper",
        lambda *a, **kw: pytest.fail("allocated a mismatched HCCL group"),
    )
    monkeypatch.setattr(
        sys.modules["afd_plugin.compat.npu.ops"],
        "uses_afd_async_registered_buffers",
        lambda: True,
    )
    monkeypatch.setattr(cam.torch, "bfloat16", "bf16")
    monkeypatch.setattr(cam, "create_hccl_process_group_options", lambda size: size)
    peers = []
    for rank, role in enumerate(("attention", "ffn")):
        budget = 64 if rank and different == "registered_rows" else 32
        monkeypatch.setattr(cam, "cam_receive_capacity", lambda rows=budget: rows)
        cfg = npu_vllm_config(
            role=role,
            connector="CAMAsyncAFDConnector",
            extra_config={
                "dynamicQuant": 0,
                "hccl_buffer_size": (
                    1024 if rank and different == "hccl_mib" else 2048
                ),
            },
        )
        cfg.model_config.dtype = cam.torch.bfloat16
        peer = cam.CAMAsyncAFDConnector(0, 0, cfg, parse_afd_config(cfg), 0)
        peer.graph_startup.plan = FFNGraphPlan(
            signature="afd_async_mxfp4", layer_ids=(3, 7)
        )
        peers.append(peer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(peer.init_afd_connector) for peer in peers]
        for future in futures:
            with pytest.raises(
                (ValueError, RuntimeError), match="transport signatures"
            ):
                future.result(timeout=5)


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


@pytest.mark.parametrize("model_type", ["deepseek_v2", "deepseek_v3"])
def test_sync_camp2p_does_not_require_layered_async_weights(
    modules, monkeypatch, model_type
):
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
    config = npu_vllm_config(connector="CAMP2pAFDConnector", use_mla=True)
    config.model_config.hf_text_config.model_type = model_type

    fail_if_unsupported_npu_afd_features(config)


def backend_module():
    return sys.modules["afd_plugin.v1.worker.npu.ffn_compute_backend"]


@pytest.fixture
def layered_startup_runner(modules, monkeypatch, mode, invalid):
    _, cam, runtime = modules
    backend = backend_module()

    def executor(layers):
        signature = repr(tuple(layer.layer_idx for layer in layers))
        return SimpleNamespace(
            layer_id_to_slot=None, graph_signature=lambda capacity: signature
        )

    monkeypatch.setattr(backend, "AsyncCAMLayeredExecutor", executor)
    monkeypatch.setattr(
        backend,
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
    runner.afd_config = AFDConfig()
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
    session = cam.PushCAMSession(runtime.torch.bfloat16)
    # The compute backend reads the session through the connector, matching
    # the production ffn_session() handoff.
    connector.ffn_session = lambda: session
    runner.session = session
    runner.device = SimpleNamespace(type="npu", index=0)
    runner._failure = None
    runner.requested_mode = mode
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
    runner.afd_config = AFDConfig()
    runner.model = SimpleNamespace(
        get_experts_layer_indices=lambda: (2,),
        get_quantized_expert_weights=lambda: ([SimpleNamespace(layer_idx=2)], ""),
    )
    runner.draft_model = None
    runner.device = SimpleNamespace(type="npu", index=0)
    runner._failure = None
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

    monkeypatch.setattr(backend_module(), "AsyncCAMMegaExecutor", fail_executor)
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

    backend = backend_module()
    monkeypatch.setattr(backend, "AsyncCAMLayeredExecutor", forbidden_layered)
    monkeypatch.setattr(backend, "AsyncCAMMegaExecutor", lambda *args, **kw: mega)
    monkeypatch.setattr(
        backend, "expert_weight_signature", lambda layers, capacity: "weights"
    )
    runner = runtime.AsyncNPUFFNModelRunner.__new__(runtime.AsyncNPUFFNModelRunner)
    runner.afd_config = AFDConfig()
    runner.__dict__.update(
        model=model,
        draft_model=None,
        connector=connector,
        requested_mode="eager",
        device=SimpleNamespace(type="npu", index=0),
        layer_ids=(),
        _failure=None,
        _first_step=False,
        _graph=None,
        _is_shutdown=False,
        prof=None,
        session=sys.modules["tests.unit.fakes.connector"].FakeFFNSession(),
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


@pytest.mark.parametrize(
    "field",
    [
        "ffn_two_stream",
        "ffn_compute_aic_num",
        "ffn_compute_aiv_num",
        "ffn_combine_aiv_num",
    ],
)
def test_removed_two_stream_options_are_rejected(modules, field):
    _, connector, _ = modules
    with pytest.raises(ValueError, match="unknown AFD async connector_extra_config"):
        connector.AFDAsyncExtraInfo.from_mapping({field: True})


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
        afd_config=SimpleNamespace(
            host="localhost", port=1, ffn_compute_backend="native"
        ),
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
            use_v2_model_runner=True,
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

    def capture():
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
        _compute_backend=SimpleNamespace(
            build=lambda *args: "weights",
            start=lambda connector: None,
            requires_service_start=False,
            signature="weights",
        ),
        connector=SimpleNamespace(
            is_initialized=False,
            graph_startup=startup,
            extra_info=connector_module.AFDAsyncExtraInfo(),
            init_afd_connector=initialize_connector,
            attn_size=2,
            tp_size=1,
            graph_startup_chunks=lambda: 2,
        ),
        _ffn_forward_connector_driven=lambda **kw: calls.append("transaction"),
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
    if role == "attention":
        runner_module = ModuleType("afd_plugin.v1.worker.npu.attention_model_runner_v2")
        runner_module.__dict__["AFDNPUAttentionModelRunnerV2"] = lambda *args: (
            events.append("runner")
        )
        monkeypatch.setitem(sys.modules, runner_module.__name__, runner_module)
        module = load_host_module(
            monkeypatch, "afd_plugin.v1.worker.npu.attention_worker"
        )
        worker_class = module.AFDNPUAttentionWorker
    else:
        module = ffn_module
        worker_class = module.AFDNPUFFNWorker
        monkeypatch.setattr(
            module, "create_npu_ffn_model_runner", lambda *args: events.append("runner")
        )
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
    harness = SimpleNamespace(
        worker=worker, module=module, events=events, fail_ops=False, cam_v2=None
    )

    def initialize_device():
        events.append("device")
        return SimpleNamespace(type="npu", index=0)

    def load_ops(*, cam_v2):
        harness.cam_v2 = cam_v2
        events.append("ops")
        if harness.fail_ops:
            raise RuntimeError("transport operators unavailable")

    worker._init_device = initialize_device
    monkeypatch.setattr(module, "ensure_afd_async_ops_available", load_ops)
    monkeypatch.setattr(
        module, "init_workspace_manager", lambda *args: events.append("workspace")
    )
    return harness


@pytest.mark.parametrize(
    "invalid,error",
    [
        ("v1", "requires ModelRunnerV2"),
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
    if invalid == "v1":
        config.use_v2_model_runner = False
    elif invalid == "pp":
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


@pytest.fixture
def engram_worker(ffn_owners, monkeypatch):
    observed = []

    class NativeWorker:
        vllm_config: Any

        def _init_worker_distributed_environment(self):
            observed.append(self.vllm_config.engram_config)

    monkeypatch.setattr(
        sys.modules["vllm_ascend.worker.worker"], "NPUWorker", NativeWorker
    )
    runner = ModuleType("afd_plugin.v1.worker.npu.attention_model_runner_v2")
    runner.AFDNPUAttentionModelRunnerV2 = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    module = load_host_module(monkeypatch, "afd_plugin.v1.worker.npu.attention_worker")
    worker = module.AFDNPUAttentionWorker.__new__(module.AFDNPUAttentionWorker)
    return worker, observed


@pytest.mark.parametrize(
    "dp,offload,shared,local",
    [(2, False, False, True), (1, False, False, False), (2, True, True, False)],
)
def test_async_dspark_engram_groups(engram_worker, dp, offload, shared, local):
    worker, observed = engram_worker
    config = worker.vllm_config = npu_dspark_config()
    config.model_config.architecture = "DeepseekV41ForCausalLM"
    config.parallel_config.data_parallel_size = dp
    config.additional_config["afd"].update(
        num_attention_ranks=dp, ffn_compute_backend="mega_ffn"
    )
    engram = config.engram_config = SimpleNamespace(
        cpu_offload=offload, dp_shared_memory=shared, embedding_across_dp=False
    )
    worker._init_worker_distributed_environment()
    assert observed == [None if local else engram]
    assert worker.vllm_config is config
    assert config.engram_config is engram


@pytest.mark.parametrize("opt_in", [True, False])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize(
    "offload,shared,across_dp",
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
    ],
    ids=["hbm", "host", "shared", "gather"],
)
def test_engram_group_follows_storage_independently_of_dbo(
    engram_worker, monkeypatch, opt_in, enabled, offload, shared, across_dp
):
    worker, observed = engram_worker
    # DBO opt-in is driven only by the native ``parallel_config`` flags.
    monkeypatch.setenv("VLLM_PLUGINS", "ascend,afd")
    sys.modules["vllm.platforms"].current_platform = SimpleNamespace(device_type="npu")  # type: ignore[attr-defined]
    config = worker.vllm_config = npu_v41_dbo_config(
        attention=2, ffn=4, cpu_offload=offload
    )
    config.parallel_config.enable_dbo = opt_in and enabled
    config.parallel_config.ubatch_size = 2 if (opt_in or enabled) else None
    engram = config.engram_config
    engram.dp_shared_memory = shared
    engram.embedding_across_dp = across_dp
    worker._init_worker_distributed_environment()
    assert observed == [engram if shared or across_dp else None]
    assert worker.vllm_config is config
    assert config.engram_config is engram


@pytest.fixture(params=[False, True], ids=["v1", "v2"])
def worker_transport(npu_worker, request, monkeypatch):
    if request.param:
        import torch

        monkeypatch.setattr(
            sys.modules["afd_plugin.compat.npu.ops"],
            "uses_afd_async_registered_buffers",
            lambda: True,
        )
        monkeypatch.setattr(
            sys.modules["afd_plugin.compat.npu.feature_validation"],
            "check_afd_async_mxfp_stack",
            lambda: None,
        )
        sys.modules["vllm_ascend.utils"].get_ascend_device_type.return_value = "A5"
        worker = npu_worker.worker
        config = worker.vllm_config
        config.model_config.dtype = torch.bfloat16
        config.parallel_config.use_ubatching = False
        extra = config.additional_config["afd"]["connector_extra_config"]
        extra.update(
            cam_version="v2",
            cam_v2_pd_role=(
                "pa" if worker.afd_expected_role == "attention" else "shared_ffn"
            ),
            attention_topology="pa",
            dynamicQuant=0,
        )
    return request.param


def test_worker_prepares_role_config_and_dbo_before_native_device(
    npu_worker, worker_transport
):
    worker = npu_worker.worker
    worker.init_device()
    assert npu_worker.cam_v2 is worker_transport
    assert npu_worker.events == ["ops", "device", "workspace", "runner"]
    assert worker.model_config is worker.vllm_config.model_config
    assert worker.model_config.hf_config.architectures == ["AFDDeepseekV4ForCausalLM"]
    parallel = worker.vllm_config.parallel_config
    assert parallel.enable_dbo == (
        worker.afd_expected_role == "attention" and not worker_transport
    )
    assert parallel.all2all_backend == "flashinfer_all2allv"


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


def test_missing_transport_operators_fail_before_native_device_and_hccl(
    npu_worker, worker_transport
):
    npu_worker.fail_ops = True
    with pytest.raises(RuntimeError, match="transport operators unavailable"):
        npu_worker.worker.init_device()
    assert npu_worker.cam_v2 is worker_transport
    assert npu_worker.events == ["ops"]


@pytest.mark.parametrize("npu_worker", ["ffn"], indirect=True)
def test_ffn_device_initialization_defers_compute_backend_admission(
    npu_worker, monkeypatch
):
    monkeypatch.setattr(
        sys.modules["afd_plugin.compat.npu.ops"],
        "uses_afd_async_registered_buffers",
        lambda: True,
    )
    import torch

    npu_worker.worker.vllm_config.model_config.dtype = torch.bfloat16
    sys.modules["vllm_ascend.utils"].get_ascend_device_type.return_value = "A5"
    npu_worker.worker.init_device()
    assert npu_worker.events == ["ops", "device", "workspace", "runner"]


@pytest.mark.parametrize("mode,invalid", [("eager", None)])
def test_native_ffn_admits_a5_before_communication_startup(
    layered_startup_runner, mode, invalid
):
    # Ascend 950/A5 is a supported native platform since the registered-buffer
    # CAM work: admission no longer rejects it, and a clean build publishes an
    # error-free plan before communication starts.
    sys.modules["vllm_ascend.utils"].get_ascend_device_type.return_value = "A5"
    runner, connector = layered_startup_runner
    runner.initialize_afd_connector()
    assert connector.graph_startup.plan.executor_error == ""
    assert connector.graph_startup.plan.signature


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
        ffn_session=sys.modules["tests.unit.fakes.connector"].FakeFFNSession,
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
    native_type = backend_module().CamV2ComputeBackend
    backend = native_type.__new__(native_type)
    backend._layered_executor = lambda hidden, *args, **kwargs: hidden
    backend._mega_executor = None
    backend._afd_async_executor = None
    backend._registered_work = None
    backend._signature = "layered"
    backend._connector = connector
    backend._layer_ids = (2,)
    runner._compute_backend = backend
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


@pytest.mark.parametrize("async_connector", [False, True])
@pytest.mark.parametrize("speculative_tokens", [None, 3])
def test_ffn_runner_loads_model_and_rejects_second_load(
    ffn_owners, monkeypatch, async_connector, speculative_tokens
):  # long-test: loader setup
    sync_runtime, async_runtime, _ = ffn_owners
    runtime = async_runtime if async_connector else sync_runtime
    calls = MagicMock()
    monkeypatch.setattr(runtime, "create_afd_npu_profiler", lambda role: None)
    connector = SimpleNamespace(
        ffn_session=sys.modules["tests.unit.fakes.connector"].FakeFFNSession
    )
    device, model = SimpleNamespace(type="npu"), object()
    connector_name = "CAMAsyncAFDConnector" if async_connector else "CAMP2pAFDConnector"
    config = npu_vllm_config(role="ffn", connector=connector_name)
    config.model_config.enforce_eager = False
    config.model_config.hf_config = SimpleNamespace(num_hidden_layers=43)
    config.scheduler_config.max_num_seqs = 6
    config.load_config = object()
    if speculative_tokens is not None:
        config.speculative_config = SimpleNamespace(
            method="mtp", num_speculative_tokens=speculative_tokens
        )
    monkeypatch.setattr(
        sync_runtime.current_platform, "get_global_graph_pool", calls.pool
    )
    owner = (
        runtime.AsyncNPUFFNModelRunner
        if async_connector
        else runtime.AFDNPUFFNModelRunner
    )
    runner = owner(config, device, connector)

    def get_loader(load_config):
        assert load_config is config.load_config
        assert calls.mock_calls[-2:] == [
            call.capacity(config, 6, 1 + (speculative_tokens or 0)),
            call.mask(config, device),
        ]
        return SimpleNamespace(load_model=calls.load)

    calls.load.return_value = model
    profiler = MagicMock()
    profiler.__enter__.return_value.consumed_memory = 1234
    for name, attrs in (
        ("vllm.model_executor.model_loader", {"get_model_loader": get_loader}),
        ("vllm.utils.mem_utils", {"DeviceMemoryProfiler": lambda: profiler}),
        (
            "vllm_ascend.ascend_forward_context",
            {"set_mc2_tokens_capacity": calls.capacity, "set_mc2_mask": calls.mask},
        ),
    ):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    runner.load_model()
    calls.load.assert_called_once_with(
        vllm_config=config, model_config=config.model_config
    )
    assert runner.get_model() is model and runner.model_memory_usage == 1234
    with pytest.raises(RuntimeError, match="already loaded"):
        runner.load_model()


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
    native_type = backend_module().CamV2ComputeBackend
    backend = native_type.__new__(native_type)
    backend._mega_executor = lambda: runner.connector.send_ffn_output("response", None)
    backend._afd_async_executor = None
    backend._registered_work = None
    backend._layered_executor = None
    backend._signature = "mega"
    backend._connector = runner.connector
    backend._layer_ids = (2, 5)
    runner._compute_backend = backend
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


@pytest.fixture
def service_worker(ffn_owners, monkeypatch, request):
    persistent = request.param
    _, runtime, module = ffn_owners
    events = []
    runner = runtime.AsyncNPUFFNModelRunner.__new__(runtime.AsyncNPUFFNModelRunner)
    runner.effective_mode = "eager"
    # A built persistent service waives the eager fence and orders shutdown;
    # the None backend keeps the mature fence-and-close behavior.
    runner._compute_backend = (
        SimpleNamespace(
            signature="megaffn_service",
            request_service_stop=lambda: events.append("request"),
            needs_eager_fence=False,
            requires_ordered_shutdown=True,
            requires_service_start=True,
            failure=None,
        )
        if persistent
        else None
    )
    runner.session = SimpleNamespace(
        requires_drain=False, finish_receiver=lambda: events.append("finished")
    )
    serving = iter((True, True, False))
    runner.execute_connector_driven_step = lambda stop: next(serving)
    runner.drain = lambda: events.append("drain")
    runner.shutdown = lambda: events.append("shutdown")
    runner.connector = SimpleNamespace(close=lambda: events.append("close"))
    worker = module.AFDNPUFFNWorker.__new__(module.AFDNPUFFNWorker)
    worker.model_runner, worker.device = runner, "npu:2"
    worker._ffn_shutdown_event = threading.Event()
    worker._ffn_loop_error = None
    worker._ffn_thread = SimpleNamespace(
        join=lambda **kw: events.append("join"), is_alive=lambda: False
    )
    monkeypatch.setattr(
        runtime.torch.npu, "synchronize", lambda: events.append("fence")
    )
    return worker, events, persistent


@pytest.mark.parametrize("service_worker", [False, True], indirect=True)
def test_service_worker_avoids_device_wide_fence_and_closes_after_join(service_worker):
    worker, events, persistent = service_worker
    worker._run_ffn_server_loop()
    worker.stop_ffn_server_loop()
    if persistent:
        assert events == ["drain", "finished", "request", "join", "shutdown"]
    else:
        assert events == ["fence", "fence", "drain", "finished", "close", "join"]


def service_config(layer_ids, local_experts=2):
    from dataclasses import make_dataclass

    config_type = make_dataclass(
        "ServiceConfig",
        ["layer_ids", "local_experts", "groups", ("swiglu_limit", float, 0.0)],
        frozen=True,
    )
    return config_type(layer_ids, local_experts, len(layer_ids) * local_experts)


@pytest.fixture
def unbuilt_service_runner(monkeypatch):
    _, connector_module, module = load_async_modules(monkeypatch)
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
        AsyncCAMGraphStartup,
        resolve_ffn_mode,
    )

    events = []
    connector = SimpleNamespace(
        is_initialized=False,
        dynamic_quant=0,
        topk=2,
        ffn_size=1,
        topology=SimpleNamespace(role_rank=0),
        release_megaffn_service=lambda: None,
        graph_startup=AsyncCAMGraphStartup(2, 2, 3),
        ffn_session=sys.modules["tests.unit.fakes.connector"].FakeFFNSession,
        recv_attn_output=Mock(side_effect=AssertionError("external DR")),
        send_ffn_output=Mock(side_effect=AssertionError("external CS")),
        close=lambda: events.append("close"),
    )

    def prepare_megaffn_service(*, layer_ids, local_experts, device):
        return connector_module.MegaFFNServiceBinding(
            owner=object(),
            group_name="test-local",
            num_topk=2,
            recv_rank=0,
            device=device,
        )

    connector.prepare_megaffn_service = prepare_megaffn_service
    connector.graph_startup.phase = lambda *a, **kw: None

    def initialize():
        connector.graph_startup.mode = resolve_ffn_mode([connector.graph_startup.plan])
        connector.is_initialized = True

    connector.init_afd_connector = initialize
    cfg = npu_vllm_config(
        role="ffn",
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
    )
    cfg.additional_config["afd"]["ffn_compute_backend"] = "mega_ffn"
    cfg.model_config.enforce_eager = True
    cfg.model_config.hf_config.num_hidden_layers = 43
    connector.vllm_config = cfg
    runner = module.AsyncNPUFFNModelRunner(
        cfg, SimpleNamespace(type="cpu", index=2), connector
    )
    runner.attach_model(service_model(runner.device), parameter_bytes=0)
    service = fake_megaffn_service(monkeypatch, events)
    return runner, connector, service, events


@pytest.fixture
def service_runner(unbuilt_service_runner):
    runner, _, _, _ = unbuilt_service_runner
    runner._initialize_compute_backend()
    return unbuilt_service_runner


def test_service_submits_one_epoch_per_step_without_external_dr_cs(service_runner):
    runner, connector, _, events = service_runner
    sys.modules["vllm_ascend.utils"].get_ascend_device_type.return_value = "A5"
    runner.initialize_afd_connector()
    for _ in range(4):
        assert runner.execute_connector_driven_step()
    runner.mark_receiver_exited()
    runner.shutdown()
    runner.shutdown()
    assert events == ["start", "epoch", "epoch", "epoch", "epoch", "stop", "close"]
    connector.recv_attn_output.assert_not_called()
    connector.send_ffn_output.assert_not_called()


def test_service_stop_failure_retains_communication_and_model(service_runner):
    runner, _, service, events = service_runner
    runner.initialize_afd_connector()
    model = runner.get_model()
    service.stop_persistent = Mock(side_effect=RuntimeError("stop failed"))
    runner.mark_receiver_exited()
    with pytest.raises(RuntimeError, match="stop failed"):
        runner.shutdown()
    assert runner.get_model() is model
    assert "close" not in events


def test_service_failure_is_not_followed_by_resource_release(service_runner):
    runner, _, service, events = service_runner
    runner.initialize_afd_connector()
    service.submit_service = Mock(side_effect=RuntimeError("epoch failed"))
    with pytest.raises(RuntimeError, match="epoch failed"):
        runner.execute_connector_driven_step()
    with pytest.raises(RuntimeError, match="retains resources"):
        runner.shutdown()
    assert "close" not in events


def test_megaffn_build_failure_publishes_executor_error_to_peer(modules, monkeypatch):
    """A failed MegaFFN build reaches Attention as the negotiated FFN error.

    The build runs inside the startup-negotiation try, so Attention fails
    fast on the published executor error instead of waiting out the whole
    rendezvous timeout, and the F side retains the backend for diagnostics.
    """
    from dataclasses import replace

    _, _, module = modules
    fake_megaffn_service(monkeypatch, [])  # Registers the blockrt stub imports.
    afd_config = replace(
        AFDConfig(),
        ffn_compute_backend="mega_ffn",
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
    )
    peers = startup_world(attn=1, ffn=1)
    model = SimpleNamespace(
        get_experts_layer_indices=lambda: (2,),
        get_expert_weight_bundles=Mock(side_effect=ValueError("bundle export boom")),
    )
    connector = SimpleNamespace(
        is_initialized=False,
        graph_startup=peers[1],
        ffn_session=sys.modules["tests.unit.fakes.connector"].FakeFFNSession,
    )

    def initialize():
        connector.graph_startup.mode = resolve_ffn_mode([connector.graph_startup.plan])
        connector.is_initialized = True

    connector.init_afd_connector = initialize
    runner = module.AsyncNPUFFNModelRunner.__new__(module.AsyncNPUFFNModelRunner)
    runner.__dict__.update(
        afd_config=afd_config,
        model=model,
        draft_model=None,
        connector=connector,
        requested_mode="eager",
        device=SimpleNamespace(type="npu", index=0),
        layer_ids=(),
        _failure=None,
        _is_shutdown=False,
    )
    with pytest.raises(ValueError, match="bundle export boom"):
        runner.initialize_afd_connector()
    assert connector.graph_startup.plan.executor_error == "bundle export boom"
    # Attention sees the same negotiated failure, not a rendezvous timeout.
    with pytest.raises(RuntimeError, match="bundle export boom"):
        peers[0].check_failure()
    # The failed build is retained for diagnostics; nothing was released.
    assert runner.compute_backend is not None
    assert runner.compute_backend.signature is None
    with pytest.raises(RuntimeError, match="startup retains resources"):
        runner.shutdown()


@pytest.fixture
def service_rendezvous(modules, monkeypatch):
    group, cam, _ = modules
    store = MemoryStore()
    monkeypatch.setattr(
        group,
        "rendezvous",
        lambda method, rank, world_size, **kw: iter([(store, rank, world_size)]),
    )
    monkeypatch.setattr(group, "PrefixStore", lambda name, backend: backend)
    create_group = Mock(return_value=(MagicMock(), None))
    monkeypatch.setattr(group, "_new_process_group_helper", create_group)
    monkeypatch.setattr(cam, "create_hccl_process_group_options", lambda size: size)
    return store, create_group


def _start_service_peers(attention, runner, store, monkeypatch):
    # Bound Store polling even if a regression forgets to publish a plan/error.
    # Use a common join deadline with no executor context that can wait forever.
    deadline = time.monotonic() + 3
    check = store.check

    def bounded_check(keys):
        if time.monotonic() >= deadline:
            raise TimeoutError("test Store deadline expired")
        return check(keys)

    monkeypatch.setattr(store, "check", bounded_check)
    errors = {}

    def initialize(role, start):
        try:
            start()
        except BaseException as exc:
            errors[role] = exc

    threads = [
        threading.Thread(target=initialize, args=(role, start), daemon=True)
        for role, start in (
            ("attention", attention.init_afd_connector),
            ("ffn", runner.initialize_afd_connector),
        )
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=max(0, deadline + 1 - time.monotonic()))
    assert not any(thread.is_alive() for thread in threads), "A/F startup did not exit"
    return errors


@pytest.mark.parametrize("device_type", ["A3"])
def test_real_cam_peers_fail_before_hccl_without_megaffn_binding(
    modules, monkeypatch, device_type, service_rendezvous
):
    _, cam, runtime = modules
    backend_module = sys.modules["afd_plugin.v1.worker.npu.ffn_compute_backend"]
    events: list[str] = []
    fake_megaffn_service(monkeypatch, events)
    ops = sys.modules["afd_plugin.compat.npu.ops"]
    monkeypatch.setattr(
        ops, "uses_afd_async_registered_buffers", lambda: device_type == "A5"
    )
    sys.modules["vllm_ascend.utils"].get_ascend_device_type.return_value = device_type
    monkeypatch.setattr(cam, "cam_receive_capacity", lambda: 32)
    store, create_group = service_rendezvous
    create_group.side_effect = AssertionError("unexpected HCCL group creation")

    peers = []
    for role in ("attention", "ffn"):
        config = npu_vllm_config(
            role=role,
            connector="CAMAsyncAFDConnector",
            async_dp=True,
            compute_gate_on_attention=True,
            extra_config={"dynamicQuant": 0 if device_type == "A5" else 1},
        )
        config.additional_config["afd"]["ffn_compute_backend"] = "mega_ffn"
        config.model_config.dtype = cam.torch.bfloat16
        config.model_config.hf_config.hidden_size = 64
        config.model_config.hf_config.n_routed_experts = 2
        peers.append(
            cam.CAMAsyncAFDConnector(0, 0, config, parse_afd_config(config), 0)
        )
    attention, ffn = peers
    assert (attention.world_rank, ffn.world_rank) == (0, 1)
    session_type = (
        cam.RegisteredBufferSession if device_type == "A5" else cam.PushCAMSession
    )
    assert all(isinstance(peer.ffn_session(), session_type) for peer in peers)
    device = SimpleNamespace(type="npu", index=0)
    runner = runtime.AsyncNPUFFNModelRunner(ffn.vllm_config, device, ffn)
    runner.attach_model(service_model(device), parameter_bytes=0)

    errors = _start_service_peers(attention, runner, store, monkeypatch)

    reason = "CAM MegaFFN service communication binding is not available"
    assert set(errors) == {"attention", "ffn"}
    for error in errors.values():
        assert isinstance(error, (ValueError, RuntimeError))
        assert reason in str(error)
    nonce = store.get("ffn_graph/nonce").decode()
    ffn_plan = json.loads(store.get(f"ffn_graph/{nonce}/plan/1"))["ffn"]
    assert ffn_plan["executor_error"] == reason
    assert ffn.graph_startup.plan.executor_error == reason
    assert isinstance(runner._startup_error, NotImplementedError)
    assert type(runner.compute_backend) is backend_module.MegaFFNServiceBackend
    assert runner.compute_backend.signature is None
    assert runner.compute_backend.service is None
    assert events == []
    assert all(not peer.is_initialized and peer.cam_pg is None for peer in peers)
    create_group.assert_not_called()


def test_service_drain_epoch_does_not_fence_persistent_daemon(
    service_runner, monkeypatch
):
    runner, _, _, events = service_runner
    runner.initialize_afd_connector()
    import torch

    monkeypatch.setattr(
        torch.npu, "synchronize", Mock(side_effect=AssertionError("daemon fence"))
    )
    runner.session.drain = lambda run_one: run_one()
    runner.drain()
    assert events == ["start", "epoch"]


def test_service_rejects_unbound_pull_retirement(service_runner):
    runner, connector, _, _ = service_runner
    # The backend consults the connector session, the same object the runner
    # borrowed at construction; point the fake at the runner's instance.
    connector.ffn_session = lambda: runner.session
    runner.session.requires_drain = True
    with pytest.raises(ValueError, match="Pull"):
        runner._initialize_compute_backend()


@pytest.mark.parametrize("wrong_rank", [False, True])
@pytest.mark.parametrize("ranks", [2, 4])
def test_service_checks_loaded_draft_expert_ownership(
    service_runner, wrong_rank, ranks
):
    runner, connector, service, _ = service_runner
    connector.ffn_size, connector.expert_per_rank = ranks, 2
    connector.topology.role_rank = ranks - 1
    connector.linear_draft_layout = lambda: (3, 1, 1)
    runner.draft_model = service_model(runner.device, start=3, count=1)
    for moe in runner.model.layers.values():
        moe.experts.routed_experts.expert_map = SimpleNamespace(
            tolist=lambda: [-1, -1] * (ranks - 1) + [0, 1]
        )
    for moe in runner.draft_model.layers.values():
        ids = [-1] * ranks
        ids[0 if wrong_rank else -1] = 0
        moe.experts.routed_experts.expert_map = SimpleNamespace(tolist=ids.copy)
    runner._compute_backend = None
    if wrong_rank:
        with pytest.raises(
            ValueError, match=f"F{ranks - 1} layer 3 expert map mismatch"
        ):
            runner._initialize_compute_backend()
    else:
        runner._initialize_compute_backend()
        assert service.args.n_routed_experts == 9


@pytest.mark.parametrize("draft_ids", [(), (43, 44, 45)])
def test_mxfp_merges_target_and_draft_into_one_service(service_runner, draft_ids):
    runner, _, service, _ = service_runner
    original = runner.model.get_expert_weight_bundles()[0]
    target = {i: original for i in range(43)}
    draft = {i: original for i in draft_ids}
    runner.model = SimpleNamespace(
        get_experts_layer_indices=lambda: tuple(target),
        get_expert_weight_bundles=lambda: target,
    )
    runner.draft_model = (
        None
        if not draft
        else SimpleNamespace(
            get_experts_layer_indices=lambda: tuple(draft),
            get_expert_weight_bundles=lambda: draft,
            get_ffn_layer_id_limit=lambda: 46,
        )
    )
    merged = backend_module().merge_expert_weight_bundles(
        runner.model, runner.draft_model
    )
    expected = {**target, **draft}
    assert merged == expected
    assert all(merged[i] is layer for i, layer in expected.items())
    runner._compute_backend = None
    runner._initialize_compute_backend()
    assert runner.compute_backend.service is service
    assert tuple(service.loaded_matrices) == tuple(expected)
    runner.initialize_afd_connector()
    assert runner.layer_ids == tuple(expected)
    assert service.model.config.model_total_layers == (46 if draft_ids else 43)


@pytest.mark.parametrize(
    "exported,declared,message",
    [
        ((0,), (0,), "duplicate"),
        ((43,), (43, 44), "layer IDs"),
        ((43, 44), (43,), "layer IDs"),
    ],
)
def test_mxfp_merge_rejects_collisions_and_incomplete_exports(
    service_runner, exported, declared, message
):
    runner, _, _, _ = service_runner
    runner.draft_model = SimpleNamespace(
        get_experts_layer_indices=lambda: declared,
        get_expert_weight_bundles=lambda: {i: object() for i in exported},
    )
    with pytest.raises(ValueError, match=message):
        backend_module().merge_expert_weight_bundles(runner.model, runner.draft_model)


@pytest.mark.parametrize("limits", [(10.0, 10.0, 10.0), (0.0, 10.0, 10.0)])
def test_service_passes_shared_limit_or_rejects_mixed_limits(service_runner, limits):
    runner, _, service, _ = service_runner
    runner._compute_backend = None
    for layer in runner.model.layers.values():
        layer.experts.moe_config.swiglu_limit = limits[0]
    # One layer carries a divergent limit in the rejection case.
    runner.model.layers[2].experts.moe_config.swiglu_limit = limits[2]
    if len(set(limits)) != 1:
        # The bundle validator rejects the heterogeneous layer set before the
        # backend's own shared-limit admission runs.
        with pytest.raises(ValueError, match="swiglu_limit"):
            runner._initialize_compute_backend()
    else:
        runner._initialize_compute_backend()
        assert runner.compute_backend.service is service
        runner.initialize_afd_connector()
        assert service.model.config.swiglu_limit == 10.0


def test_backend_initialization_binds_loaded_experts(service_runner):
    runner, connector, service, events = service_runner
    runner._compute_backend = None
    connector.prepare_megaffn_service = Mock(
        return_value=connector.prepare_megaffn_service(
            layer_ids=(0, 1, 2), local_experts=2, device=runner.device
        )
    )
    runner._initialize_compute_backend()
    connector.prepare_megaffn_service.assert_not_called()
    runner.initialize_afd_connector()
    connector.prepare_megaffn_service.assert_called_once_with(
        layer_ids=(0, 1, 2), local_experts=2, device=runner.device
    )
    assert runner.compute_backend.service is service
    assert events == ["start"]


def test_native_backend_does_not_prepare_service(service_runner):
    from dataclasses import replace

    runner, connector, _, _ = service_runner
    runner._compute_backend = None
    runner.afd_config = replace(runner.afd_config, ffn_compute_backend="native")
    connector.prepare_megaffn_service = Mock()
    runner._initialize_compute_backend()
    connector.prepare_megaffn_service.assert_not_called()
    # Native compute admits during connector startup; nothing was built here.
    assert runner._compute_backend is None
    with pytest.raises(RuntimeError, match="was not built"):
        runner._require_built_backend()


def test_selected_service_cannot_fall_back_to_native(service_runner):
    runner, _, _, _ = service_runner
    runner._compute_backend = None
    with pytest.raises(RuntimeError, match="was not built"):
        runner._require_built_backend()


def test_service_prepares_weights_without_touching_uninitialized_transport(
    service_runner,
):
    runner, connector, service, events = service_runner
    assert not connector.is_initialized
    assert tuple(service.loaded_matrices) == (0, 1, 2)
    assert service.graph is None
    runner.initialize_afd_connector()
    assert service.graph is not None
    assert events == ["start"]


def test_service_stop_before_start_does_not_stop_runtime(service_runner):
    runner, _, _, events = service_runner
    runner.compute_backend.stop()
    assert events == []


@pytest.mark.parametrize("stage", ["binding", "graph", "start", "stop"])
def test_service_lifecycle_failures_respect_allocation_lease(service_runner, stage):
    runner, connector, service, events = service_runner
    leased = []
    prepare = connector.prepare_megaffn_service

    def acquire(**kwargs):
        if stage == "binding":
            raise RuntimeError("binding failed")
        binding = prepare(**kwargs)
        leased.append(binding.owner)
        return binding

    connector.prepare_megaffn_service = acquire
    connector.release_megaffn_service = leased.clear
    if stage in ("graph", "start"):
        name = "build_graph" if stage == "graph" else "start_persistent"
        setattr(service, name, Mock(side_effect=RuntimeError(stage + " failed")))
    if stage == "stop":
        runner.initialize_afd_connector()
        service.stop_persistent = Mock(side_effect=RuntimeError("stop failed"))
        runner.mark_receiver_exited()
        with pytest.raises(RuntimeError, match="stop failed"):
            runner.shutdown()
    else:
        with pytest.raises(RuntimeError, match=stage + " failed"):
            runner.initialize_afd_connector()
    assert bool(leased) == (stage in ("start", "stop"))
    assert "close" not in events
    assert (runner.compute_backend.failure is not None) == (stage != "stop")


def test_binding_is_requested_only_after_registered_resources_exist(service_runner):
    runner, connector, _, _ = service_runner
    prepare = connector.prepare_megaffn_service

    def after_registration(**kwargs):
        assert connector.is_initialized
        return prepare(**kwargs)

    connector.prepare_megaffn_service = after_registration
    runner.initialize_afd_connector()
    runner.mark_receiver_exited()
    runner.shutdown()


def test_attention_megaffn_readiness_timeout_publishes_failure(modules, monkeypatch):
    _, cam, _ = modules
    connector = cam.CAMAsyncAFDConnector.__new__(cam.CAMAsyncAFDConnector)
    connector._initialized = False
    connector.afd_config = SimpleNamespace(
        host="localhost", port=1234, ffn_compute_backend="mega_ffn"
    )
    connector.topology = SimpleNamespace(world_size=2)
    connector.world_rank = 0
    connector.attn_size = 1
    connector.local_rank = 0
    connector.hccl_buffer_size_mb = 1024
    connector.extra_info = cam.AFDAsyncExtraInfo(registration_timeout_s=1)
    connector._session = Mock()
    connector.graph_startup = Mock(mode="eager")
    failure = TimeoutError("MegaFFN startup timeout")
    connector.graph_startup.phase.side_effect = failure
    monkeypatch.setattr(cam, "init_afd_process_group", Mock(return_value=Mock()))
    monkeypatch.setattr(cam, "create_hccl_process_group_options", lambda _: None)
    with pytest.raises(TimeoutError, match="MegaFFN startup timeout"):
        connector.init_afd_connector()
    connector.graph_startup.fail.assert_called_once_with(failure)
    assert not connector.is_initialized


@pytest.mark.parametrize(
    "outcome,count", [("stopped_empty", 0), ("stopped_drained", 1)]
)
def test_service_stop_result_exits_receiver_without_tensor(
    service_runner, outcome, count
):
    runner, _, service, events = service_runner
    runner.initialize_afd_connector()
    service.submit_service = lambda: service.stop_result_type(outcome, 3, count)
    runner.request_shutdown()
    assert runner.execute_connector_driven_step() is False
    assert runner.compute_backend.failure is None
    runner.mark_receiver_exited()
    runner.shutdown()
    assert events == ["start", "request", "stop", "close"]


@pytest.mark.parametrize(
    "failure", ["request", "join", "final", "unverified", "release", "close", None]
)
def test_worker_two_phase_shutdown_retains_resources_and_retries(
    service_runner, monkeypatch, failure
):  # long-test: lifecycle protocol failure boundaries share a complete Worker/Runner
    runner, connector, service, events = service_runner
    runner.initialize_afd_connector()
    _, _, module = load_ffn_owners(
        monkeypatch, (None, None, sys.modules[runner.__module__])
    )
    worker = module.AFDNPUFFNWorker.__new__(module.AFDNPUFFNWorker)
    worker.model_runner = runner
    worker._ffn_shutdown_event = threading.Event()
    worker._ffn_loop_error = None
    error = RuntimeError("injected " + str(failure))
    blocked = [True]

    def request_stop():
        events.append("request")
        assert worker._ffn_shutdown_event.is_set()
        if failure == "request" and blocked[0]:
            raise error

    service.request_service_stop = request_stop

    def join(**kwargs):
        events.append("join")
        if not (failure == "join" and blocked[0]):
            runner.mark_receiver_exited()

    worker._ffn_thread = SimpleNamespace(
        join=join, is_alive=lambda: failure == "join" and blocked[0]
    )

    def final_stop():
        events.append("stop")
        if failure == "final" and blocked[0]:
            raise error
        service.stop_verified = not (failure == "unverified" and blocked[0])

    service.stop_persistent = final_stop

    def release():
        events.append("release")
        if failure == "release" and blocked[0]:
            raise error

    connector.release_megaffn_service = release

    def close():
        events.append("close")
        if failure == "close" and blocked[0]:
            raise error

    connector.close = close
    model = runner.get_model()
    if failure is not None:
        with pytest.raises(RuntimeError) as raised:
            worker.stop_ffn_server_loop()
        if failure in ("request", "final", "release", "close"):
            assert raised.value is error
        assert runner.get_model() is model
        if failure not in ("release", "close"):
            assert "release" not in events and "close" not in events
        if failure == "release":
            assert "close" not in events
        if failure in ("request", "join"):
            assert "stop" not in events
        blocked[0] = False
    worker.stop_ffn_server_loop()
    worker.stop_ffn_server_loop()
    with pytest.raises(RuntimeError, match="model has not been loaded"):
        runner.get_model()
    assert events.index("request") < events.index("join") < events.index("stop")
    assert events.index("stop") < events.index("release") < events.index("close")
    assert runner.compute_backend is None


def test_service_submit_shutdown_concurrency_keeps_normal_completion(service_runner):
    runner, _, service, events = service_runner
    runner.initialize_afd_connector()
    entered, released = threading.Event(), threading.Event()
    output = object()

    def submit():
        entered.set()
        assert released.wait(5)
        return output

    service.submit_service = submit
    service.request_service_stop = released.set
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(runner.execute_connector_driven_step)
        assert entered.wait(5)
        runner.request_shutdown()
        assert future.result(timeout=5) is True
    runner.mark_receiver_exited()
    runner.shutdown()
    assert runner.compute_backend is None


def test_native_stop_request_does_not_touch_service(receiver_graph_worker):
    worker, _ = receiver_graph_worker
    worker.model_runner.request_shutdown()
    assert worker.model_runner.compute_backend.failure is None


def test_service_terminal_result_prevents_another_submit(service_runner):
    runner, _, service, _ = service_runner
    runner.initialize_afd_connector()
    service.submit_service = Mock(
        return_value=service.stop_result_type("stopped_empty", 1, 0)
    )
    assert runner.execute_connector_driven_step() is False
    assert runner.execute_connector_driven_step() is False
    service.submit_service.assert_called_once_with()


def test_service_unknown_stop_result_is_a_real_failure(service_runner):
    runner, _, service, _ = service_runner
    runner.initialize_afd_connector()
    service.submit_service = lambda: service.stop_result_type("unknown", 1, 0)
    with pytest.raises(RuntimeError, match="Unknown MegaFFN stop outcome") as raised:
        runner.execute_connector_driven_step()
    assert runner.compute_backend.failure is raised.value


@pytest.mark.parametrize("stage", ["start", "ready"])
@pytest.mark.parametrize("stop_failure", [None, "request", "final", "unverified"])
def test_service_failed_startup_can_stop_and_retry(service_runner, stage, stop_failure):
    runner, connector, service, events = service_runner
    error = RuntimeError(stage + " startup failed")
    if stage == "start":
        service.start_persistent = Mock(side_effect=error)
    else:
        connector.graph_startup.phase = Mock(side_effect=error)
    connector.release_megaffn_service = lambda: events.append("release")
    with pytest.raises(RuntimeError) as raised:
        runner.initialize_afd_connector()
    assert raised.value is error
    model = runner.get_model()
    assert "release" not in events and "close" not in events
    blocked = [True]

    def request():
        events.append("request")
        if stop_failure == "request" and blocked[0]:
            raise RuntimeError("request retry")

    def final():
        events.append("stop")
        if stop_failure == "final" and blocked[0]:
            raise RuntimeError("final retry")
        service.stop_verified = not (stop_failure == "unverified" and blocked[0])

    service.request_service_stop = request
    service.stop_persistent = final
    if stop_failure:
        with pytest.raises(RuntimeError):
            runner.request_shutdown()
            runner.shutdown()
        assert runner.get_model() is model
        assert "release" not in events and "close" not in events
        blocked[0] = False
    runner.request_shutdown()
    runner.shutdown()
    runner.shutdown()
    assert events.index("request") < events.index("stop") < events.index("release")
    assert events.index("release") < events.index("close")
    assert service.stop_verified
    with pytest.raises(RuntimeError, match="model has not been loaded"):
        runner.get_model()


@pytest.mark.parametrize("stage", ["graph", "ready"])
def test_service_startup_preserves_original_when_failure_publish_fails(
    service_runner, stage
):
    runner, connector, service, _ = service_runner
    error = RuntimeError("original " + stage)
    if stage == "graph":
        service.build_graph = Mock(side_effect=error)
    else:
        connector.graph_startup.phase = Mock(side_effect=error)
    connector.graph_startup.fail = Mock(side_effect=RuntimeError("peer publication"))
    with pytest.raises(RuntimeError) as raised:
        runner.initialize_afd_connector()
    assert raised.value is error
    assert any("peer publication" in note for note in error.__notes__)
    runner.request_shutdown()
    runner.shutdown()


def test_service_graph_failure_retries_lease_release_without_device_stop(
    service_runner,
):
    runner, connector, service, events = service_runner
    error = RuntimeError("graph construction")
    service.build_graph = Mock(side_effect=error)
    connector.release_megaffn_service = Mock(
        side_effect=[RuntimeError("lease release"), None]
    )
    service.stop_persistent = Mock()
    with pytest.raises(RuntimeError) as raised:
        runner.initialize_afd_connector()
    assert raised.value is error
    assert any("lease release" in note for note in error.__notes__)
    runner.request_shutdown()
    runner.shutdown()
    connector.release_megaffn_service.assert_has_calls([call(), call()])
    service.stop_persistent.assert_not_called()
    assert "close" in events


@pytest.mark.parametrize("role", ["pa", "da", "shared_ffn"])
def test_cam_v2_connector_round_trip(modules, role):
    _, connector, _ = modules
    parse = connector.AFDAsyncExtraInfo.from_mapping
    common = {"cam_v2_pd_role": role, "attn_ranks_per_dp": 2, "dynamicQuant": 0}
    assert parse(common).to_mapping() == {
        **common,
        "dispatch_dtype": "mxfp8",
        "pa_comm_round_tokens": 32768,
        "attention_topology": "mixed",
    }
    override = {
        **common,
        "dispatch_dtype": "bf16",
        "pa_comm_round_tokens": 512,
        "attention_topology": "da" if role == "da" else "pa",
    }
    assert parse(override).to_mapping() == override


@pytest.mark.parametrize(
    "option",
    [
        {"dispatch_dtype": "fp8"},
        {"pa_comm_round_tokens": 0},
        {"pa_comm_round_tokens": 32769},
        {"attention_topology": "both"},
        {"dynamicQuant": 1},
    ],
)
def test_cam_v2_connector_rejects_invalid_options(modules, option):
    _, connector, _ = modules
    with pytest.raises(ValueError):
        connector.AFDAsyncExtraInfo.from_mapping({"cam_v2_pd_role": "pa", **option})


def test_cam_v2_settings_require_role(modules):
    _, connector, _ = modules
    with pytest.raises(ValueError, match="cam_v2_pd_role"):
        connector.AFDAsyncExtraInfo.from_mapping({"dispatch_dtype": "bf16"})


@pytest.fixture
def cam_v2_session(monkeypatch, modules):
    prefix = "afd_plugin.connectors.npu.async_cam_runtime"
    load_host_module(monkeypatch, prefix + ".cam_v2_a5_session")
    pd = load_host_module(monkeypatch, prefix + ".cam_v2_a5_pd_session")
    monkeypatch.delenv("BATCH_SIZE_FACTOR", raising=False)

    def create(
        n=4,
        role="shared_ffn",
        windows=1,
        tp=2,
        shape=(4096, 256, 6),
        ffn=None,
        **settings,
    ):
        hidden, experts, topk = shape
        partitions = n if ffn is None else ffn
        rank = n if role == "shared_ffn" else n // 2 if role == "da" else 0
        topology = SimpleNamespace(
            attn_size=n,
            ffn_size=partitions,
            expert_per_rank=experts // partitions,
            world_rank=rank,
        )
        return pd.CamV2A5PDSession(
            AsyncCAMGraphStartup(rank, n, n + partitions),
            topology,
            hidden,
            topk,
            32768,
            tp,
            pd_role=role,
            da_window_count=windows,
            **settings,
        )

    return create


@pytest.mark.parametrize(
    "n,tp,quantum,rows",
    [
        (4, 2, 32768, 59008),
        (4, 1, 32768, 59008),
        (4, 2, 16384, 29504),
        (4, 2, 8192, 14752),
        (4, 2, 512, 928),
        (2, 1, 32768, 117984),
        (2, 1, 128, 480),
        (4, 2, 1, 192),
        (4, 2, 127, 256),
    ],
)
def test_cam_v2_capacity_per_dp(cam_v2_session, n, tp, quantum, rows):
    signatures = {
        cam_v2_session(
            n, role, tp=tp, pa_comm_round_tokens=quantum
        ).allocation_signature("128")
        for role in ("pa", "da", "shared_ffn")
    }
    pa = (1 << (n // 2)) - 1
    da = ((1 << n) - 1) ^ pa
    assert signatures == {
        (
            32768,
            "128",
            quantum,
            (quantum + tp - 1) // tp,
            rows,
            pa,
            da,
            int(n == 4 and tp == 1),
            tp,
            n * 2,
            n,
            "logical_experts_role_table_v3",
            "mxfp8",
        )
    }


@pytest.mark.parametrize(
    "attention,ffn,tp,expected_rows",
    [
        (8, 1, 1, 204544),
        (8, 1, 4, 794368),
        (4, 2, 2, 397184),
        (2, 4, 1, 198592),
        (8, 16, 2, 73728),
    ],
)
def test_cam_v2_pa_limit_only_counts_one_dp(
    cam_v2_session, monkeypatch, attention, ffn, tp, expected_rows
):
    monkeypatch.setenv("BATCH_SIZE_FACTOR", "6")
    for role in ("pa", "da", "shared_ffn"):
        session = cam_v2_session(attention, role, tp=tp, ffn=ffn)
        assert session.allocation_signature("128")[4] == expected_rows


@pytest.mark.parametrize(
    "quantum,factor,rows",
    [
        (32768, "1", 49152),
        (640, "1.1", 1056),
        (640, "1.10000000000000001", 1088),
        (1, "2.5", 192),
        (32768, "6", 294912),
    ],
)
def test_cam_v2_factor_negotiates_aligned_budget(
    cam_v2_session, monkeypatch, quantum, factor, rows
):
    monkeypatch.setenv("BATCH_SIZE_FACTOR", factor)
    assert (
        cam_v2_session(pa_comm_round_tokens=quantum).allocation_signature("128")[4]
        == rows
    )


@pytest.mark.parametrize("windows,rows", [(1, 8128), (2, 14272), (3, 8128)])
def test_cam_v2_caps_pa_and_da_independently(cam_v2_session, windows, rows):
    session = cam_v2_session(role="da", windows=windows)
    assert session.capacity == 512 and session.da_window_count == windows
    limits = session.dispatch_limits
    assert limits.window_count == limits.max_inflight == windows
    assert limits.max_tokens_per_dispatch == limits.max_tokens_per_round == 512
    assert limits.supports_concurrent_dispatch is (windows > 1)
    assert session.da_rows == rows
    assert session.pa_rows == 59008


def test_round_source_separates_message_capacity_from_round_size(cam_v2_session):
    session = cam_v2_session(role="pa", tp=1, pa_comm_round_tokens=4096)
    limits = session.dispatch_limits
    assert limits.window_count == limits.max_inflight == 1
    assert limits.max_tokens_per_dispatch == 32768
    assert limits.max_tokens_per_round == 4096
    assert not limits.supports_concurrent_dispatch


@pytest.mark.parametrize("quantum", [0, 32769])
def test_cam_v2_rejects_invalid_round(cam_v2_session, quantum):
    with pytest.raises(ValueError, match="pa_comm_round_tokens"):
        cam_v2_session(pa_comm_round_tokens=quantum)


@pytest.mark.parametrize(
    "factor", ["NaN", "infinity", "text", "0.9", "6.000001", "1_0", "0.03125"]
)
def test_cam_v2_rejects_invalid_pa_budget(cam_v2_session, monkeypatch, factor):
    monkeypatch.setenv("BATCH_SIZE_FACTOR", factor)
    with pytest.raises(ValueError, match="BATCH_SIZE_FACTOR"):
        cam_v2_session()


def test_cam_v2_mxfp8_collective_contract(cam_v2_session):
    baseline = cam_v2_session().allocation_signature("128")
    assert baseline[-1] == "mxfp8"
    for role in ("pa", "da", "shared_ffn"):
        assert cam_v2_session(role=role, dispatch_dtype="bf16").allocation_signature(
            "128"
        ) == baseline[:-1] + ("bf16",)


@pytest.mark.parametrize("windows", [0, 4])
def test_cam_v2_rejects_windows_outside_supported_range(cam_v2_session, windows):
    with pytest.raises(ValueError, match="between 1 and 3"):
        cam_v2_session(windows=windows)


@pytest.mark.parametrize(
    "config",
    [
        {"mode": "auto"},
        {"mode": "auto", "communication_aiv_num": 16},
        {"mode": "manual", "aic_num": 9},
    ],
)
def test_megaffn_core_config_roundtrip(modules, config):
    _, connector, _ = modules
    parse = connector.AFDAsyncExtraInfo.from_mapping
    assert "megaffn_core_config" not in parse({}).to_mapping()
    parsed = parse({"megaffn_core_config": config})
    assert parse(parsed.to_mapping()) == parsed


@pytest.mark.parametrize(
    "config",
    [
        None,
        {"mode": "invalid"},
        {"mode": "manual"},
        {"aic_num": 9},
        {"mode": "manual", "aic_num": True},
        {"mode": "manual", "aic_num": -1},
        {"communication_aiv_num": 3},
        {"communication_aiv_num": 66},
        {"communication_aiv_num": False},
        {"communication_aiv_num": 0},
        {"communication_aiv_num": "8"},
        {"partition": [1, 27]},
    ],
)
def test_invalid_megaffn_core_config(modules, config):
    _, connector, _ = modules
    with pytest.raises(ValueError):
        connector.AFDAsyncExtraInfo.from_mapping({"megaffn_core_config": config})


@pytest.fixture
def registered_service_peers(modules, monkeypatch, core_world, service_rendezvous):
    _, cam, runtime = modules
    store, create_group = service_rendezvous
    sys.modules["vllm_ascend.utils"].get_ascend_device_type.return_value = "A5"
    devices = [SimpleNamespace(type="npu", index=i) for i in range(2)]
    monkeypatch.setattr(
        cam.torch,
        "device",
        {"npu": devices[0], "npu:0": devices[0], "npu:1": devices[1]}.__getitem__,
    )

    # Stub only the transport allocation. The registered sessions construct
    # the real owner and binding from the buffers returned for each rank.
    buffers = [MagicMock(), MagicMock()]
    for buf in buffers:
        buf.recv_x.element_size.return_value = 2
        buf.camConfig.return_value = {"num_vec_cores": 8, "num_hidden_bytes": 64 * 2}
    monkeypatch.setitem(
        sys.modules,
        "deep_ep",
        SimpleNamespace(AFDBuffer=lambda rank, *_: buffers[rank]),
    )
    service = fake_megaffn_service(monkeypatch, [])
    service.build_graph = Mock(wraps=service.build_graph)

    def start(manual):
        attention, ffn = core_world(1, 1, manual=manual)
        runner = runtime.AsyncNPUFFNModelRunner(ffn.vllm_config, devices[1], ffn)
        runner.attach_model(service_model(devices[1]), parameter_bytes=0)
        return _start_service_peers(attention, runner, store, monkeypatch)

    return start, service, buffers[1], create_group


@pytest.mark.parametrize(("manual", "expected"), [(None, 24), (9, 9)])
def test_registered_ffn_budget_reaches_service_graph(
    registered_service_peers, manual, expected
):
    start, service, ffn_buffer, _ = registered_service_peers
    assert start(manual) == {}
    args = service.build_graph.call_args.kwargs
    assert args["aic_num"] == expected
    assert args["owner"].allocation is ffn_buffer
    assert args["owner"].cfg["num_vec_cores"] == 8
    assert "aic_num" not in args["model_config"]


def test_rejected_ffn_budget_stops_both_peers_before_hccl(registered_service_peers):
    start, _, _, create_group = registered_service_peers
    errors = start(25)
    assert set(errors) == {"attention", "ffn"}
    for error in errors.values():
        assert isinstance(error, (ValueError, RuntimeError))
        assert "budget exceeds local limit" in str(error)
    create_group.assert_not_called()


@pytest.mark.parametrize("n,expected", [(2, 9024), (4, 9120)])
def test_cam_v2_da_rows_cover_local_expert_padding(cam_v2_session, n, expected):
    session = cam_v2_session(n=n, tp=n // 2, shape=(5120, 384, 6))
    assert session.da_rows == expected


@pytest.mark.parametrize(
    "shape", [(4096, 384, 6), (5120, 256, 6), (4096, 256, 8), (5120, 512, 6)]
)
def test_cam_v2_rejects_missing_specialization(cam_v2_session, shape):
    with pytest.raises(ValueError, match="CAM V2"):
        cam_v2_session(shape=shape)


@pytest.mark.parametrize(
    "n,ffn,tp,pa_dps,pa_count,da_count,slots",
    [
        (8, 8, 1, 5, 5, 3, 8),
        (8, 8, 1, 3, 3, 5, 8),
        (8, 8, 2, 3, 6, 2, 8),
        (6, 2, 1, 1, 1, 5, 8),
        (16, 4, 1, 12, 12, 4, 16),
        (32, 16, 1, 16, 16, 16, 16),
    ],
)
def test_cam_v2_mixed_negotiates_actual_role_counts(
    cam_v2_session, n, ffn, tp, pa_dps, pa_count, da_count, slots
):
    session = cam_v2_session(n=n, ffn=ffn, tp=tp, num_pa_dps=pa_dps)
    signature = session.allocation_signature("")
    assert signature[5].bit_count() == pa_count
    assert signature[6].bit_count() == da_count
    assert signature[9] == slots << 8 | ffn
    assert session.da_rows == da_count * 512 * 6 + 32 * ((31 * (256 // ffn) + 31) // 32)


@pytest.mark.parametrize(
    "pa_dps, masks, first_ffn",
    [(4, (0x0F, 0x0F), 4), (2, (0x03, 0xFC), 8)],
)
def test_cam_v2_binding_preserves_source_positions(
    cam_v2_session, pa_dps, masks, first_ffn
):
    # Equal population counts cannot distinguish compacted DA indices from
    # global indices. Check the actual masks exchanged by the two endpoints.
    for role in ("da", "shared_ffn"):
        session = cam_v2_session(n=8, role=role, tp=1, num_pa_dps=pa_dps)
        assert session.allocation_signature("")[5:7] == masks
        if role == "shared_ffn":
            assert session.transport_rank == first_ffn


@pytest.mark.parametrize("count", [0, -1, 4, 5, True, 1.5])
def test_cam_v2_mixed_rejects_invalid_pa_dp_count(cam_v2_session, count):
    with pytest.raises(ValueError, match="num_pa_dps"):
        cam_v2_session(n=8, tp=2, num_pa_dps=count)


@pytest.mark.parametrize(
    "role, count, accepted",
    [
        ("pa", 1, True),
        ("pa", 2, False),
        ("da", 1, True),
        ("da", 2, True),
        ("da", 3, True),
        ("da", 4, False),
        ("shared_ffn", 1, False),
    ],
)
def test_source_window_offer_respects_wire_geometry(modules, role, count, accepted):
    _, connector, _ = modules
    config = {"cam_v2_pd_role": role, "window_count": count}
    if not accepted:
        with pytest.raises(ValueError, match="window"):
            connector.AFDAsyncExtraInfo.from_mapping(config)
        return
    parsed = connector.AFDAsyncExtraInfo.from_mapping(config)
    assert parsed.to_mapping()["window_count"] == count


def test_cam_v2_pa_dp_count_round_trips(modules):
    _, connector, _ = modules
    config = {"cam_v2_pd_role": "shared_ffn", "num_pa_dps": 5}
    options = connector.AFDAsyncExtraInfo.from_mapping(config)
    assert options.to_mapping()["num_pa_dps"] == 5


@pytest.mark.parametrize(
    "extra,role",
    [
        ({}, None),
        ({"cam_version": "v1"}, None),
        ({"cam_v2_pd_role": "pa"}, "pa"),
        ({"cam_version": "v2", "cam_v2_pd_role": "shared_ffn"}, "shared_ffn"),
    ],
)
def test_cam_version_preserves_legacy_selection(modules, extra, role):
    _, connector, _ = modules
    parsed = connector.AFDAsyncExtraInfo.from_mapping(extra)
    assert parsed.cam_v2_pd_role == role
    assert parsed.cam_version == extra.get("cam_version")


@pytest.mark.parametrize(
    "extra",
    [
        {"cam_version": "v3"},
        {"cam_version": "v2"},
        {"cam_version": "v1", "cam_v2_pd_role": "pa"},
        {"cam_version": "v2", "cam_v2_pd_role": "unknown"},
    ],
)
def test_cam_version_rejects_conflicts(modules, extra):
    _, connector, _ = modules
    with pytest.raises(ValueError, match="cam_version"):
        connector.AFDAsyncExtraInfo.from_mapping(extra)


@pytest.fixture
def pd_dspark_world(modules, cam_v2_session, monkeypatch):
    _, cam, _ = modules
    monkeypatch.setattr(
        sys.modules["afd_plugin.compat.npu.ops"],
        "uses_afd_async_registered_buffers",
        lambda: True,
    )

    def create(ffn_experts):
        peers = []
        for rank, role in enumerate(("pa", "da", "shared_ffn", "shared_ffn")):
            cfg = npu_dspark_config(role="attention" if rank < 2 else "ffn")
            cfg.additional_config["afd"].update(
                num_attention_ranks=2,
                num_ffn_ranks=2,
                ffn_compute_backend="mega_ffn",
                connector_extra_config=dict(
                    cam_v2_pd_role=role, dynamicQuant=0, dispatch_dtype="bf16"
                ),
            )
            cfg.model_config.dtype = cam.torch.bfloat16
            target = cfg.model_config.hf_text_config
            target.model_type, target.num_hidden_layers = "deepseek_v41_text", 3
            target.hidden_size = 5120
            target.n_routed_experts, target.num_experts_per_tok = 384, 6
            if role == "pa" or (role == "shared_ffn" and ffn_experts is None):
                cfg.speculative_config = None
            else:
                draft = cfg.speculative_config.draft_model_config.hf_text_config
                draft.num_hidden_layers, draft.hidden_size = 3, 5120
                draft.n_routed_experts = 128 if role == "da" else ffn_experts
                draft.num_experts_per_tok = 3
            peers.append(
                cam.CAMAsyncAFDConnector(
                    rank, rank, cfg, parse_afd_config(cfg), rank % 2
                )
            )
        return peers

    return create


@pytest.mark.parametrize(
    "ffn_experts,depth,error",
    [
        (128, 6, None),
        (None, 3, "layouts differ"),
        (64, 6, "layouts differ"),
        (128, 3, "lacks DSpark"),
    ],
)
def test_v2_target_only_pa_can_share_matching_draft_bank(
    pd_dspark_world, ffn_experts, depth, error
):
    peers = pd_dspark_world(ffn_experts)
    layers = tuple(range(depth))
    errors = _admit_world(peers, layers)
    if error is None:
        assert errors == [None] * 4
        assert all(peer.graph_startup.layer_ids == layers for peer in peers)
    else:
        assert all(error in str(exc) for exc in errors)


def test_pd_persistent_needs_two_registered_owners(cam_v2_session):
    session = cam_v2_session(
        n=8,
        tp=1,
        windows=2,
        shape=(5120, 384, 6),
        persistent=True,
        dispatch_dtype="bf16",
        attention_topology="mixed",
        num_pa_dps=4,
    )
    assert session.requires_drain
    with pytest.raises(ValueError, match="registered PA and DA"):
        session.prepare_megaffn_service((0,), 48, None)


@pytest.fixture
def pd_runner(unbuilt_service_runner, monkeypatch):
    runner, connector, service, events = unbuilt_service_runner
    session = runner.session
    session.requires_drain = session.persistent_pd = True
    session.source_slots, session.hidden = 4, 5120
    session.topology = SimpleNamespace(ffn_size=8, expert_per_rank=48)
    connector.ffn_session = lambda: session
    connector.extra_info = SimpleNamespace(registration_timeout_s=1)
    connector.graph_startup = startup_world(2, 1)[2]
    provider = ModuleType("blockrt.models.mega_ffn.cam_v2")
    provider.load_network_provider = lambda *args: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    service.release_pd_graph = lambda: events.append("unbound")
    connector.release_megaffn_service = lambda: events.append("release")
    return unbuilt_service_runner


@pytest.mark.parametrize(
    ("slot", "bank", "local_slot", "width"),
    [(2, "target", 2, 96), (3, "draft", 0, 32), (5, "draft", 2, 32)],
)
def test_native_pd_selects_compact_mxfp_bank(
    cam_v2_session, slot, bank, local_slot, width
):
    # Two banks of three layers each, 384/128 experts on four F ranks.
    session = cam_v2_session(shape=(5120, 384, 6), draft_layout=(3, 32, 3))
    module = backend_module()
    backend = module.CamV2ComputeBackend(AFDConfig(), torch.device("cpu"), "eager")
    banks = {}
    for name, experts in (("target", 96), ("draft", 32)):
        executor = Mock(spec=module.AfdAsyncMXFPExecutor)
        executor.device_layered = True
        executor.layers = range(3)
        executor.local_experts = experts
        banks[name] = executor
    backend._afd_async_executor = banks["target"]
    backend._draft_executor = banks["draft"]
    backend._connector = Mock()
    runtime = sys.modules[
        "afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_session"
    ]
    counts = torch.zeros(session.topology.expert_per_rank, dtype=torch.int64)
    counts[0] = 1
    index = torch.full((1,), slot, dtype=torch.int64)
    state = runtime.CamV2Slice(1, 0, (), None, None, None, index, counts)
    batch = Mock()
    batch.context = SimpleNamespace(
        metadata=SimpleNamespace(layer_idx=slot), states=state
    )
    backend._registered_work = Mock()
    backend._registered_work.poll_experts.return_value = batch
    backend.execute_transaction()
    chosen = banks[bank].run_device_selected
    chosen.assert_called_once()
    _, groups, layer, _ = chosen.call_args.args
    assert groups.is_set_to(counts[:width])
    assert layer.item() == local_slot and index.item() == slot
    backend._connector.send_ffn_output.assert_called_once_with(
        chosen.return_value, batch.context
    )


@pytest.fixture
def pd_draft_runner(pd_runner):
    runner, connector, service, _ = pd_runner
    connector.vllm_config.model_config.hf_config.num_hidden_layers = 3
    connector.expert_per_rank = 2
    connector.linear_draft_layout = lambda: (3, 1, 1)
    runner.draft_model = service_model(runner.device, start=3, count=1)
    loader = sys.modules["blockrt.models.mega_ffn.weight_loader"]
    loader.ServiceWeightBank = namedtuple(
        "ServiceWeightBank", "group_keys hidden intermediate w13 w13_scale w2 w2_scale"
    )

    def pack(args, matrices, **kwargs):
        rows = torch.cat(
            [
                torch.full((weight.shape[0],), layer + 1)
                for layer, (weight, _) in matrices.items()
            ]
        )
        return loader.ServiceWeightBank((), 64, 64, *(rows + n for n in range(4)))

    loader.build_service_weights = pack
    return runner, service


def test_pd_persistent_registers_dense_draft_after_target(pd_draft_runner):
    runner, service = pd_draft_runner
    runner.initialize_afd_connector()
    assert service.model.config.layer_ids == tuple(range(6))
    assert service.model.config.model_total_layers == 6
    assert service.model.config.local_experts == 2
    assert service.args.n_routed_experts == 12
    bank = service.model.weights
    assert bank.group_keys == tuple((i, e) for i in range(6) for e in range(2))
    for n, tensor in enumerate((bank.w13, bank.w13_scale, bank.w2, bank.w2_scale)):
        assert tensor[::2].tolist() == [i + n for i in range(1, 7)]
        assert tensor[1::2].tolist() == [1 + n, 2 + n, 3 + n, 0, 0, 0]


def test_pd_lifetime_includes_drain_and_verified_stop(pd_runner):
    runner, connector, _, events = pd_runner
    runner.initialize_afd_connector()
    assert connector.graph_startup.plan.requires_service_start
    connector.graph_startup.wait_service_ready(timeout_seconds=0)
    runner.request_shutdown()
    # Sources are quiet in the fake, so the shutdown path must publish Stop
    # immediately instead of suppressing it behind a blocked receiver.
    assert events == ["start", "request"]
    assert runner.execute_connector_driven_step()
    runner.drain()
    runner.session.finish_receiver()
    runner.mark_receiver_exited()
    runner.shutdown()
    assert events == [
        "start",
        "request",
        "epoch",
        "stop",
        "unbound",
        "release",
        "close",
    ]


@pytest.mark.parametrize("stage", ["build_graph", "start_persistent", "peer"])
def test_pd_service_partial_start_failure(pd_runner, stage):
    runner, connector, service, events = pd_runner
    if stage == "peer":
        connector.graph_startup = startup_world(2, 2)[2]
        connector.extra_info.registration_timeout_s = 0
        error: type[Exception] = TimeoutError
    else:
        setattr(service, stage, Mock(side_effect=RuntimeError(stage)))
        error = RuntimeError
    with pytest.raises(error):
        runner.initialize_afd_connector()
    # The bounded-cleanup gate is a local fact: it holds only for a rank
    # that failed before its own service key existed. A rank that already
    # opened its receiver (peer stage) keeps its owners and retires them
    # through the full verified-stop shutdown below.
    assert connector.graph_startup.failed_before_service_ready() is (stage != "peer")
    if stage != "build_graph":
        assert "release" not in events
    runner.shutdown()
    expected = [] if stage == "build_graph" else ["stop", "unbound"]
    assert events[-(len(expected) + 2) :] == expected + ["release", "close"]


def test_pd_partial_ffn_failure_leaves_unlaunched_rank_cleanable():
    """A dead FFN rank without its own service key must admit bounded cleanup.

    Interleaving matters: a peer that DID open its receiver must not unlock
    the crashed rank's owner retirement, and the crashed rank must not be
    forced to retain owners for a receiver it never launched.
    """
    store = MemoryStore()
    owners = startup_world(2, 2, store=store)
    ready, dead = owners[2], owners[3]
    ready.service_ready()
    dead.fail(RuntimeError("F3 crashed before opening service"))
    with pytest.raises(RuntimeError, match="F3 crashed before opening service"):
        ready.check_failure()
    assert ready.failed_before_service_ready() is False
    assert dead.failed_before_service_ready() is True


def _pd_graph_peers(modules, owners, *, budget, tp=1):
    """``tp`` DA attention ranks and one shared FFN rank sharing one Store."""
    _, cam, _ = modules
    peers = []
    for rank, role in enumerate(("da",) * tp + ("shared_ffn",)):
        peers.append(
            SimpleNamespace(
                world_rank=rank,
                attn_size=tp,
                ffn_size=1,
                hidden_size=64,
                topk=2,
                num_routed_experts=8,
                activation_dtype="bfloat16",
                dynamic_quant=0,
                hccl_buffer_size_mb=1024,
                max_num_batched_tokens=budget,
                tp_size=tp,
                local_rank=0,
                extra_info=cam.AFDAsyncExtraInfo(
                    cam_v2_pd_role=role,
                    attention_topology="da",
                    attn_ranks_per_dp=tp,
                    num_pa_dps=None,
                ),
                vllm_config=SimpleNamespace(
                    parallel_config=SimpleNamespace(num_ubatches=2, use_ubatching=True)
                ),
                _session=SimpleNamespace(
                    shares_scheduler_batch_limit=False,
                    draft_layout=None,
                    signature_prefix="t:",
                    allocation_signature=lambda hccl_mib: ("alloc",),
                    core_config=None,
                ),
                graph_startup=owners[rank],
            )
        )
    return cam.CAMAsyncAFDConnector._initialize_graph_startup, peers


@pytest.mark.parametrize(
    "budget, tp, admitted",
    [
        (512, 1, True),
        (513, 1, False),
        # A non-divisible budget rounds a rank's share up: 1025 over 2 and
        # 2049 over 4 can each place 513 source rows on one rank — over one
        # window — even though floor division reports 512.
        (1024, 2, True),
        (1025, 2, False),
        (2048, 4, True),
        (2049, 4, False),
    ],
)
def test_da_window_budget_is_validated_before_hccl(modules, budget, tp, admitted):
    """The profile run dispatches the full admitted budget as one DA window.

    A DA source whose per-rank budget exceeds one window must fail the
    startup rendezvous — never reach HCCL construction or crash later
    inside the profile run. The boundary is judged on the worst-case rank
    share (budget / tp rounded up), so a non-divisible budget just over
    the product boundary is rejected too. The exact boundary stays
    admitted.
    """
    from afd_plugin.distributed.cam_v2_pd import DA_WINDOW_TOKENS

    owners = startup_world(tp, 1)
    owners[tp].plan = FFNGraphPlan(
        signature="mega_ffn", layer_ids=(0,), requires_service_start=True
    )
    startup, peers = _pd_graph_peers(modules, owners, budget=budget, tp=tp)
    store = MemoryStore()
    with ThreadPoolExecutor(max_workers=tp + 1) as pool:
        futures = [pool.submit(startup, peer, store) for peer in peers]
        outcomes = [future.exception(timeout=10) for future in futures]
    if not admitted:
        assert all(exc is not None for exc in outcomes)
        assert any("DA window" in str(exc) for exc in outcomes)
        # The error must stay actionable at the non-divisible boundary too.
        assert any(str(DA_WINDOW_TOKENS * tp) in str(exc) for exc in outcomes), [
            str(exc) for exc in outcomes
        ]
        return
    assert all(exc is None for exc in outcomes), outcomes
    assert all(owner.da_window_count == 2 for owner in owners)
    assert store.check(owners[0]._keys("da-window", range(tp + 1)))


@pytest.mark.parametrize("windows", [1, 3])
def test_source_offer_is_independent_of_two_logical_stages(modules, windows):
    owners = startup_world(1, 1)
    owners[1].plan = FFNGraphPlan(
        signature="mega_ffn", layer_ids=(0,), requires_service_start=True
    )
    startup, peers = _pd_graph_peers(modules, owners, budget=512)
    peers[0].extra_info = type(peers[0].extra_info)(
        cam_v2_pd_role="da", attention_topology="da", window_count=windows
    )
    store = MemoryStore()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(startup, peer, store) for peer in peers]
        for future in futures:
            future.result(timeout=10)
    assert all(owner.da_window_count == windows for owner in owners)


@pytest.mark.parametrize("pa_dbo,da_dbo", [(True, False), (False, True), (True, True)])
def test_mixed_persistent_window_negotiation(modules, pa_dbo, da_dbo):
    store = MemoryStore()
    owners = startup_world(4, 4, store)
    for owner in owners[4:]:
        owner.plan = FFNGraphPlan(
            signature="mega_ffn",
            layer_ids=tuple(range(40)),
            requires_service_start=True,
        )
    peers = []
    for rank, role in enumerate(("pa", "pa", "da", "da") + ("shared_ffn",) * 4):
        startup, templates = _pd_graph_peers(modules, owners, budget=512)
        peer = templates[1 if role == "shared_ffn" else 0]
        peer.world_rank = rank
        peer.graph_startup = owners[rank]
        peer.attn_size = peer.ffn_size = 4
        peer.hidden_size, peer.topk, peer.num_routed_experts = 5120, 6, 384
        peer.max_num_batched_tokens = 512 if role == "da" else 2048
        enabled = {"pa": pa_dbo, "da": da_dbo, "shared_ffn": False}[role]
        peer.vllm_config.parallel_config = SimpleNamespace(
            num_ubatches=2 if enabled else 1, use_ubatching=enabled
        )
        peer.extra_info = type(peer.extra_info)(
            cam_v2_pd_role=role,
            attention_topology="mixed",
            num_pa_dps=2,
            attn_ranks_per_dp=1,
            dispatch_dtype="bf16",
        )
        peers.append(peer)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(startup, peer, store) for peer in peers]
        for future in futures:
            future.result(timeout=10)
    assert {owner.da_window_count for owner in owners} == {2 if da_dbo else 1}
    assert all(owner.requires_service_start for owner in owners)
    assert all(owner.layer_ids == tuple(range(40)) for owner in owners)


def test_bad_window_coverage_wakes_all_startup_peers(modules):
    store = MemoryStore()
    owners = startup_world(1, 1, store)
    owners[1].plan = FFNGraphPlan(signature="mega_ffn", layer_ids=(0,))
    startup, peers = _pd_graph_peers(modules, owners, budget=512)
    peers[0].vllm_config.parallel_config.num_ubatches = 3
    peers[0].extra_info = type(peers[0].extra_info)(
        cam_v2_pd_role="da", attention_topology="da", window_count=2
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(startup, peer, store) for peer in peers]
        errors = [future.exception(timeout=5) for future in futures]
    assert all("one shared window" in str(error) for error in errors)


def test_pd_shutdown_wakes_inflight_submit_after_source_quiet(pd_runner):
    """The blocked PD Submit must observe Stop published from the main thread.

    The real persistent receiver blocks inside a one-epoch Submit until
    traffic or Stop arrives. This fake models that contract: submit blocks
    until request_service_stop wakes it, then returns the empty-stop
    terminal result.
    """
    runner, connector, service, events = pd_runner
    runner.initialize_afd_connector()
    entered, released = threading.Event(), threading.Event()
    stop = service.stop_result_type("stopped_empty", 1, 0)

    def submit():
        entered.set()
        assert released.wait(5), "PD Stop never woke the in-flight Submit"
        return stop

    service.submit_service = submit

    def request():
        events.append("request")
        released.set()

    service.request_service_stop = request
    with ThreadPoolExecutor(max_workers=1) as pool:
        step = pool.submit(runner.execute_connector_driven_step)
        assert entered.wait(5)
        runner.request_shutdown()
        assert step.result(timeout=5) is False
    runner.mark_receiver_exited()
    runner.shutdown()
    assert events == ["start", "request", "stop", "unbound", "release", "close"]


def test_pd_shutdown_withholds_stop_when_quiet_unproven(pd_runner):
    runner, connector, _, events = pd_runner
    runner.session.quiet_result = "timeout"
    runner.initialize_afd_connector()
    runner.request_shutdown()
    # Without proven quiet (or a peer failure) the Stop must stay
    # unpublished so tail traffic is never rejected by mistake.
    assert events == ["start"]


def test_wait_for_source_quiet_reports_quiet_failed_and_timeout(modules):
    from afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_session import (
        CamV2A5Session,
    )

    store = MemoryStore()
    owners = startup_world(2, 1, store=store)
    session = CamV2A5Session.__new__(CamV2A5Session)
    session.startup = owners[2]
    session.store = store
    session.topology = SimpleNamespace(attn_size=2)
    assert session.wait_for_source_quiet(timeout_seconds=0.05) == "timeout"
    owners[0]._publish("native_a5_source_quiet")
    owners[1]._publish("native_a5_source_quiet")
    assert session.wait_for_source_quiet(timeout_seconds=1) == "quiet"
    owners[0].fail(RuntimeError("A0 died before draining"))
    assert session.wait_for_source_quiet(timeout_seconds=1) == "failed"


def test_pd_loader_offload_accepts_cam_routed_model(pd_runner):
    """The PD offload dispatches through the CAM-routed model hook."""
    import torch

    runner, connector, _, _ = pd_runner
    torch.npu.memory_allocated.return_value = 0
    runner.device.type = "npu"  # Same device object the bundles carry.
    offloads = []
    real = runner.model

    class HookedRoutedModel:
        """CAMRoutedModel surface: full contract, no torch recursion."""

        def __getattr__(self, name):
            if name == "_apply":
                raise AttributeError(name)
            return getattr(real, name)

        def offload_loader_to_cpu(self, fn):
            offloads.append(fn)

    runner.model = HookedRoutedModel()
    runner.initialize_afd_connector()
    assert [fn.__name__ for fn in offloads] == ["_loader_tensor_to_cpu"]
    assert connector.graph_startup.plan.executor_error == ""


def test_pd_loader_offload_rejects_plain_object(pd_runner):
    import torch

    runner, connector, _, _ = pd_runner
    torch.npu.memory_allocated.return_value = 0
    runner.device.type = "npu"  # Same device object the bundles carry.
    real = runner.model

    class BareRoutedModel:
        """Neither hook nor torch recursion: the startup error must name it."""

        def __getattr__(self, name):
            if name in ("offload_loader_to_cpu", "_apply"):
                raise AttributeError(name)
            return getattr(real, name)

    runner.model = BareRoutedModel()
    # The dispatch error is both the negotiated executor error and a
    # fail-fast startup failure, never a silently skipped offload.
    with pytest.raises(ValueError, match="offload_loader_to_cpu"):
        runner.initialize_afd_connector()
    assert "offload_loader_to_cpu" in connector.graph_startup.plan.executor_error


def test_loader_tensor_to_cpu_copies_packed_rows_and_restores_axes(pd_runner):
    """The offload copies NZ-packed memory once and re-axes the CPU copy."""
    import sys

    helper = sys.modules[
        "afd_plugin.v1.worker.npu.async_ffn_model_runner"
    ]._loader_tensor_to_cpu
    # Post-load MXFP4 exposes a logical view transposed over NZ-packed rows.
    packed = torch.zeros(2, 8, 4)
    logical = packed.transpose(1, 2)
    out = helper(logical)
    assert out.shape == (2, 4, 8)
    assert out.permute(0, 2, 1).is_contiguous()
    assert (out.permute(0, 2, 1) == packed).all()
    # Layouts without a contiguous packed twin pass through unchanged.
    flat = torch.zeros(2, 8)
    assert helper(flat) is flat
    plain = torch.zeros(2, 8, 4, 6)
    assert helper(plain) is plain


@pytest.mark.parametrize(
    "role,pd", [("attention", "shared_ffn"), ("ffn", "pa"), ("ffn", "da")]
)
def test_pd_rejects_wrong_process_role(role, pd):
    with pytest.raises(ValueError, match="requires role"):
        parse_afd_config(
            {
                "afd": dict(
                    connector="CAMAsyncAFDConnector",
                    role=role,
                    connector_extra_config={"cam_version": "v2", "cam_v2_pd_role": pd},
                )
            }
        )
