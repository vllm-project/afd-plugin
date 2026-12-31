# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Load Async FFN host orchestration without device/runtime dependencies.
# Create: 2026-10-22
# Note: Host fixtures isolate upstream runtime imports and native compute.
# History: 2026-10-22 create
"""Load Async FFN host orchestration without device/runtime dependencies."""

import importlib.util
import sys
from contextlib import nullcontext
from dataclasses import make_dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

from afd_plugin.config import AFDConfig


def load_host_module(monkeypatch, name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[3] / (name.replace(".", "/") + ".py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    parent_name, _, child_name = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    if parent is not None:
        # A cached package attribute otherwise keeps the previous module alive.
        monkeypatch.setitem(vars(parent), child_name, module)
    return module


def load_async_modules(monkeypatch):
    def stub(name, **attributes):
        module = ModuleType(name)
        module.__dict__.update(attributes)
        module.__dict__["__getattr__"] = lambda attr: MagicMock(name=attr)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    npu = MagicMock()
    npu.get_stream_limit.return_value = {"cube_core_num": 24, "vector_core_num": 48}
    # Stable dtype tokens: the real expert_weights module compares tensor
    # dtypes, and a fresh MagicMock per attribute access would never compare
    # equal to itself across accesses on fake tensors.
    stub(
        "torch",
        inference_mode=lambda: lambda function: function,
        npu=npu,
        bfloat16="bfloat16",
        float32="float32",
        int8="int8",
        int32="int32",
        int64="int64",
        uint8="uint8",
    )
    for name in (
        "torch_npu",
        "torch.distributed",
        "torch.distributed.distributed_c10d",
        "torch.distributed.rendezvous",
        "vllm.logger",
        "vllm.distributed",
        "vllm.utils.torch_utils",
        "vllm.v1.worker.gpu.shutdown",
        "afd_plugin.compat.npu.forward_context",
        "afd_plugin.compat.npu.profiler",
        "afd_plugin.connectors.npu.async_cam_runtime.async_cam_layered",
        "afd_plugin.connectors.npu.async_cam_runtime.async_cam_mega",
        "afd_plugin.v1.worker.ffn_metadata",
    ):
        stub(name)
    stub("afd_plugin.compat.npu.ops", uses_afd_async_registered_buffers=lambda: False)
    stub(
        "vllm_ascend.utils",
        AscendDeviceType=SimpleNamespace(A3="A3", A5="A5"),
        get_ascend_device_type=MagicMock(return_value="A3"),
    )
    stub("vllm.forward_context")
    load_host_module(monkeypatch, "afd_plugin.connectors.metadata")
    load_host_module(monkeypatch, "afd_plugin.connectors.base")
    load_host_module(
        monkeypatch, "afd_plugin.connectors.npu.async_cam_runtime.compact_payload"
    )
    load_host_module(monkeypatch, "afd_plugin.connectors.npu.async_cam_runtime.io_log")
    # Don't reload the CPU-safe session and backend contracts: the worker
    # checks the exact exception and session types raised by the connector.
    # These modules capture torch at import time. Scope their module entries
    # and parent attributes to the same fixture as the substituted runtime.
    load_host_module(
        monkeypatch,
        "afd_plugin.connectors.npu.async_cam_runtime.registered_buffer_session",
    )
    # The real weight contracts load under the stubbed torch so bundle
    # validation runs for real; a stub would silently accept anything. This
    # must precede afd_async_experts: it imports expert_weights at import
    # time, and an unmanaged import would register a stub-torch copy that
    # monkeypatch later restores as the "previous" sys.modules entry, so the
    # stale copy survives the fixture and breaks dtype classification in
    # later tests sharing this process.
    load_host_module(monkeypatch, "afd_plugin.model_executor.ffn.npu.expert_weights")
    load_host_module(monkeypatch, "afd_plugin.model_executor.ffn.npu.afd_async_experts")
    load_host_module(monkeypatch, "afd_plugin.model_executor.ffn.npu.afd_async_mxfp")
    load_host_module(monkeypatch, "tests.unit.fakes.connector")
    group = load_host_module(monkeypatch, "afd_plugin.distributed.afd_process_group")
    stub("afd_plugin.distributed", init_afd_process_group=group.init_afd_process_group)
    connector = load_host_module(monkeypatch, "afd_plugin.connectors.npu.async_cam")
    load_host_module(monkeypatch, "afd_plugin.v1.worker.npu.ffn_compute_backend")
    runtime = load_host_module(
        monkeypatch, "afd_plugin.v1.worker.npu.async_ffn_model_runner"
    )
    return group, connector, runtime


class HostAsyncOutput:
    """Async output marker recognized by the host-only worker harness."""


class _PullDestination:
    """Report the window a native Pull transaction would use."""

    quantization = "W4A8"

    def bind_communication(self, window, group):
        self.destination = (window, group)

    def __call__(self):
        return self.destination


def recovery_ffn_backend(monkeypatch, connector):
    """Use native transaction and rebind logic with host-only weight metadata."""
    runtime = sys.modules["afd_plugin.v1.worker.npu.ffn_compute_backend"]
    backend = runtime.CamV2ComputeBackend(AFDConfig(role="ffn"), "npu:0", "eager")
    layer = SimpleNamespace(
        layer_idx=1, quantization="W4A8", per_channel=True, swiglu_limit=0
    )
    model = SimpleNamespace(get_quantized_expert_weights=lambda: ([layer], ""))
    monkeypatch.setattr(runtime, "expert_weight_signature", lambda *_: "host-weights")
    monkeypatch.setattr(
        runtime, "AsyncCAMMegaExecutor", lambda *args, **kwargs: _PullDestination()
    )
    backend.build(model, None, connector, (layer.layer_idx,))
    return backend


class _HostWorker:
    """Model execution boundary of the upstream NPU worker."""

    model_runner: SimpleNamespace

    def execute_model(self, scheduler_output):
        return self.model_runner.execute_model(scheduler_output)

    def sample_tokens(self, grammar):
        return self.model_runner.sample_tokens(grammar)

    def take_draft_token_ids(self):
        return self.model_runner.take_draft_token_ids()


def load_ffn_owners(monkeypatch, modules):
    _, _, async_runtime = modules
    for name in (
        "vllm.compilation.monitor",
        "vllm.config",
        "vllm.forward_context",
        "vllm.platforms",
        "afd_plugin.v1.worker.attention_metadata",
        "afd_plugin.v1.worker.cuda_graph",
        "vllm.distributed.parallel_state",
        "vllm.v1.worker.worker_base",
        "vllm.v1.worker.workspace",
        "vllm_ascend.ascend_config",
        "vllm_ascend.cpu_binding",
        "vllm_ascend.worker.worker",
    ):
        module = ModuleType(name)
        module.__dict__["__getattr__"] = lambda attr: MagicMock(name=attr)
        if name == "vllm_ascend.worker.worker":
            module.__dict__["NPUWorker"] = _HostWorker
        monkeypatch.setitem(sys.modules, name, module)
    outputs = ModuleType("vllm.v1.outputs")
    scheduler = ModuleType("vllm.v1.core.sched.output")
    scheduler.__dict__["SchedulerOutput"] = SimpleNamespace(
        make_empty=lambda: SimpleNamespace(finished_req_ids=set())
    )
    monkeypatch.setitem(sys.modules, scheduler.__name__, scheduler)
    outputs.__dict__.update(
        AsyncModelRunnerOutput=HostAsyncOutput,
        ModelRunnerOutput=SimpleNamespace,
    )
    monkeypatch.setitem(sys.modules, outputs.__name__, outputs)
    load_host_module(monkeypatch, "afd_plugin.model_executor.models.model_utils")
    load_host_module(monkeypatch, "afd_plugin.connectors.factory")
    sync_runtime = load_host_module(
        monkeypatch, "afd_plugin.v1.worker.npu.ffn_model_runner"
    )
    # Worker selection needs the runner class, not the device connector runtime.
    mega_connector = ModuleType("afd_plugin.connectors.npu.async_mega")
    monkeypatch.setattr(
        mega_connector, "CAMAsyncMegaAFDConnector", object, raising=False
    )
    monkeypatch.setitem(sys.modules, mega_connector.__name__, mega_connector)
    load_host_module(
        monkeypatch, "afd_plugin.v1.worker.npu.async_mega_ffn_model_runner"
    )
    worker = load_host_module(monkeypatch, "afd_plugin.v1.worker.npu.ffn_worker")
    return sync_runtime, async_runtime, worker


def mxfp_runtime(monkeypatch, torch):
    """Isolate the native MX kernels while running layer/row selection on CPU."""

    def quantize(rows, *, dst_type):
        return rows.to(dst_type), rows.new_ones((len(rows), 1))

    def grouped_matmul(
        *,
        x,
        weight,
        antiquant_scale,
        per_token_scale,
        group_list,
        split_item,
        group_type,
        group_list_type,
        output_dtype,
        weight_dtype,
        per_token_scale_dtype,
    ):
        assert group_list_type == 1 and x[0].dtype == torch.float8_e4m3fn
        gains = torch.repeat_interleave(weight[0], group_list)
        return [(x[0].to(output_dtype) * gains[:, None]).to(output_dtype)]

    def swiglu(rows, *, topk_weight, group_index, dst_type, quant_mode, clamp_value):
        assert topk_weight is None and quant_mode == 2
        quant, scales = quantize(rows, dst_type=dst_type)
        return quant, scales, None

    monkeypatch.setattr(
        torch.ops._C_ascend, "npu_swiglu_group_quant", swiglu, raising=False
    )
    modules: dict[str, dict[str, object]] = {
        "torch_npu": dict(
            float4_e2m1fn_x2="fp4",
            float8_e8m0fnu="e8m0",
            npu_dynamic_mx_quant=quantize,
            npu_grouped_matmul=grouped_matmul,
        ),
        "vllm_ascend.ops.fused_moe.moe_utils": dict(
            maybe_normalize_mxfp_scale_layout=lambda s: s
        ),
        "vllm_ascend.quantization.quant_type": dict(
            QuantType=SimpleNamespace(W4A8MXFP="fp4")
        ),
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "torch", torch)
    executor = load_host_module(
        monkeypatch, "afd_plugin.model_executor.ffn.npu.afd_async_mxfp"
    ).AfdAsyncMXFPExecutor
    config = SimpleNamespace(
        swiglu_limit=0.0,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
    )
    layers = {}
    for index in (3, 7):
        owner = torch.nn.Module()
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            weight = torch.tensor([index, index + 1], dtype=torch.bfloat16)
            if name == "w2_weight":
                weight = torch.ones_like(weight)
            owner.register_parameter(
                name, torch.nn.Parameter(weight, requires_grad=False)
            )
        owner.dynamic_eplb = False
        owner.activation = "silu"
        owner.quant_method = SimpleNamespace(
            quant_method=SimpleNamespace(group_size=32)
        )
        layers[index] = SimpleNamespace(
            experts=SimpleNamespace(
                quant_type="fp4",
                routed_experts=owner,
                _shared_experts=None,
                moe_config=config,
            )
        )
    return executor, layers


def eager_mxfp_runner(monkeypatch, torch, runtime, layers, payloads, registered, send):
    """Start the eager runner with a host queue and registered return buffer."""
    from afd_plugin.compat.npu import afd_async_mxfp_stack
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
        AsyncCAMGraphStartup,
        resolve_ffn_mode,
    )
    from tests.unit.fakes.vllm_config import npu_vllm_config

    class Model:
        def get_mxfp_expert_layers(self):
            return layers

        def get_experts_layer_indices(self):
            return tuple(layers)

    module = ModuleType("afd_plugin.model_executor.models.npu.deepseek_v4")
    module.__dict__["AFDDeepseekV4ForCausalLM"] = Model
    monkeypatch.setitem(sys.modules, module.__name__, module)
    # The fixture provides the native SwiGLU operation on CPU.
    monkeypatch.setattr(
        afd_async_mxfp_stack, "load_afd_async_ffn_extension", lambda: "cpu-fixture"
    )
    graph_startup = AsyncCAMGraphStartup(1, 1, 2)
    from afd_plugin.connectors.npu.async_cam_runtime.registered_buffer_session import (
        RegisteredBufferSession,
    )

    transport = RegisteredBufferSession(
        graph_startup, SimpleNamespace(attn_size=1), 2, 1, 32, 1, 32
    )
    transport.owner = SimpleNamespace(combine_x=registered)
    queued = iter(payloads)

    def receive(*, wait):
        payload = next(queued, None)
        transport.current_slice = None if payload is None else payload.context
        return payload

    monkeypatch.setattr(transport, "receive", receive)
    connector = SimpleNamespace(
        dynamic_quant=0,
        world_rank=1,
        expert_per_rank=2,
        is_initialized=False,
        graph_startup=graph_startup,
        ffn_session=lambda: transport,
        init_afd_connector=lambda: resolve_ffn_mode([graph_startup.plan]),
        send_ffn_output=send,
    )
    cfg = npu_vllm_config(
        role="ffn",
        connector="CAMAsyncAFDConnector",
        async_dp=True,
        compute_gate_on_attention=True,
    )
    session = runtime.AsyncNPUFFNModelRunner(cfg, torch.device("cpu"), connector)
    session.attach_model(Model(), parameter_bytes=0)
    session.initialize_afd_connector()
    return session


def fake_megaffn_service(monkeypatch, events):
    """Service graph boundary only; no Device planner/compute is simulated."""
    service = SimpleNamespace(graph=None, model=None)

    def make(args, device_id):
        service.args = args
        service.device = SimpleNamespace(index=device_id)
        return service

    def build(owner, weights, model_config, group_name, **kwargs):
        service.graph = object()
        service.model = SimpleNamespace(
            config=SimpleNamespace(**model_config), weights=weights
        )

    def pack(args, matrices, rank_idx=0, scales=None, **kwargs):
        service.loaded_matrices = matrices
        service.loaded_scales = scales
        service.rank_idx = rank_idx
        return SimpleNamespace(
            hidden=args.hidden_size, intermediate=args.moe_intermediate_size
        )

    stop_type = make_dataclass(
        "ServiceStopResult",
        ["outcome", "generation", "completed_transactions", ("submitted", bool, True)],
        frozen=True,
    )
    stop_module = ModuleType("blockrt.models.mega_ffn.cam_service")
    vars(stop_module)["ServiceStopResult"] = stop_type
    monkeypatch.setitem(sys.modules, stop_module.__name__, stop_module)
    service.stop_result_type = stop_type
    service.stop_verified = False

    def final_stop():
        events.append("stop")
        service.stop_verified = True

    service.service_lifecycle = lambda: dict(stop_verified=service.stop_verified)
    service.request_service_stop = lambda: events.append("request")
    service.build_graph = build
    service.start_persistent = lambda: events.append("start")
    service.submit_service = lambda: events.append("epoch")
    service.stop_persistent = final_stop
    for suffix, name, value in (
        ("ffn_args", "MegaFfnArgs", SimpleNamespace),
        ("ffn_runtime", "MegaFfnRunner", make),
        ("weight_loader", "build_service_weights", pack),
    ):
        full = "blockrt.models.mega_ffn." + suffix
        module = ModuleType(full)
        vars(module)[name] = value
        monkeypatch.setitem(sys.modules, full, module)
    return service


def service_model(device, *, start=0, count=2):
    """Three BF16 expert layers exporting backend-standardized bundles.

    Shapes follow the BF16 bundle contract: w13=[E, H, 2I], w2=[E, I, H]
    with E=2, H=64, I=64. ``layers`` stays exposed so tests can mutate the
    underlying MoE semantics (for example SwiGLU limits) before export.
    """
    from afd_plugin.model_executor.ffn.npu.expert_weights import (
        expert_weight_bundle,
    )

    layers = {
        layer: SimpleNamespace(
            experts=SimpleNamespace(
                routed_experts=SimpleNamespace(
                    w13_weight=SimpleNamespace(
                        shape=(count, 64, 128), device=device, dtype="bfloat16"
                    ),
                    w2_weight=SimpleNamespace(
                        shape=(count, 64, 64), device=device, dtype="bfloat16"
                    ),
                    dynamic_eplb=False,
                    activation=SimpleNamespace(value="silu"),
                ),
                _shared_experts=None,
                moe_config=SimpleNamespace(
                    swiglu_limit=0,
                    swiglu_alpha=1,
                    swiglu_beta=0,
                    activation_situ_beta=None,
                    activation_situ_linear_beta=None,
                ),
            )
        )
        for layer in range(start, start + 3)
    }

    def bundles():
        return {
            layer: expert_weight_bundle(
                layer,
                experts,
                routed_scaling_factor=2.5,
            )
            for layer, experts in layers.items()
        }

    return SimpleNamespace(
        layers=layers,
        get_experts_layer_indices=lambda: tuple(layers),
        get_ffn_layer_id_limit=lambda: start + 3,
        get_mxfp_expert_layers=lambda: layers,
        get_expert_weight_bundles=bundles,
    )


def cpu_registered_attention(
    monkeypatch,
    runtime,
    torch,
    *,
    megaffn,
    capacity=32,
    backend_rows=128,
    topk=2,
    experts=2,
    ranks=1,
    draft_layout=None,
):
    """Real Host dispatch/combine with CPU tensors and simulated NPU boundaries."""
    session = runtime.RegisteredBufferSession(
        None,
        SimpleNamespace(
            attn_size=ranks,
            ffn_size=ranks,
            expert_per_rank=experts // ranks,
            world_rank=0,
        ),
        4,
        topk,
        capacity,
        1,
        backend_rows,
        megaffn=megaffn,
        draft_layout=draft_layout,
    )
    current = MagicMock()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            Event=MagicMock,
            current_stream=lambda *_: current,
            stream=lambda _: nullcontext(),
        ),
        raising=False,
    )
    session.device, session.group = torch.device("cpu"), "cpu-test"
    session.layout = SimpleNamespace(layers=(0,))
    session.send_stream = MagicMock()
    storage = torch.zeros(32, dtype=torch.int32)
    session.owner = SimpleNamespace(
        **{
            name: storage
            for name in (
                "context",
                "control_buffer",
                "round_ledger",
                "workspace",
                "jetty_ptrs",
                "payload",
                "combine_recv_workspace",
            )
        }
    )
    # Native status outputs must accept writes without requiring host reads.
    session.owner.send_status = torch.empty(32, dtype=torch.uint8, device="meta")
    session.owner.recv_status = torch.empty_like(session.owner.send_status)
    session.cfg = dict(
        num_ranks=ranks,
        num_experts=experts,
        num_tokens_per_tile=32,
        timeout_cycles=1000,
        num_vec_cores=8,
    )
    session.sf = session.progress = storage
    tasks = []
    returns = []

    def publish(*args):
        tasks.append(bytes(args[5].tolist()))
        args[11].zero_()

    def combine(*args):
        returns.append(bytes(args[1].tolist()))
        args[10].zero_()

    session.ops = SimpleNamespace(
        afd_async_dispatch_send_arch35=publish,
        afd_async_combine_recv_arch35=combine,
    )
    return session, tasks, returns
