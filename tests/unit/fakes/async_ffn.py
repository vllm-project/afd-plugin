# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Load Async FFN host orchestration without device/runtime dependencies."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock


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
    stub("torch", inference_mode=lambda: lambda function: function, npu=npu)
    # Stable dtype tokens: the real expert_weights module compares tensor
    # dtypes, and a fresh MagicMock per attribute access would never compare
    # equal to itself across accesses on fake tensors.
    torch = sys.modules["torch"]
    torch.bfloat16 = "bfloat16"
    torch.float32 = "float32"
    torch.int8 = "int8"
    torch.int32 = "int32"
    torch.int64 = "int64"
    torch.uint8 = "uint8"
    for name in (
        "torch.distributed",
        "torch.distributed.distributed_c10d",
        "torch.distributed.rendezvous",
        "vllm.logger",
        "vllm.distributed",
        "vllm.utils.torch_utils",
        "vllm_ascend.utils",
        "vllm.v1.worker.gpu.shutdown",
        "afd_plugin.compat.npu.ops",
        "afd_plugin.compat.npu.forward_context",
        "afd_plugin.compat.npu.profiler",
        "afd_plugin.connectors.npu.async_cam_runtime.async_cam_layered",
        "afd_plugin.connectors.npu.async_cam_runtime.async_cam_mega",
        "afd_plugin.v1.worker.ffn_metadata",
    ):
        stub(name)
    utils = sys.modules["vllm_ascend.utils"]
    utils.AscendDeviceType = SimpleNamespace(A3="A3", A5="A5")
    utils.get_ascend_device_type = MagicMock(return_value="A3")
    stub("vllm.forward_context")
    load_host_module(monkeypatch, "afd_plugin.connectors.metadata")
    load_host_module(monkeypatch, "afd_plugin.connectors.base")
    load_host_module(monkeypatch, "tests.unit.fakes.connector")
    # The real weight contracts load under the stubbed torch so bundle
    # validation runs for real; a stub would silently accept anything.
    load_host_module(
        monkeypatch, "afd_plugin.model_executor.ffn.npu.expert_weights"
    )
    group = load_host_module(monkeypatch, "afd_plugin.distributed.afd_process_group")
    stub("afd_plugin.distributed", init_afd_process_group=group.init_afd_process_group)
    connector = load_host_module(monkeypatch, "afd_plugin.connectors.npu.async_cam")
    load_host_module(
        monkeypatch, "afd_plugin.v1.worker.npu.ffn_compute_backend"
    )
    runtime = load_host_module(
        monkeypatch, "afd_plugin.v1.worker.npu.async_ffn_model_runner"
    )
    return group, connector, runtime


def fake_megaffn_service(monkeypatch, events):
    """Service graph boundary only; no Device planner/compute is simulated."""
    service = SimpleNamespace(graph=None, model=None)

    def make(args, device_id):
        service.args = args
        service.device = SimpleNamespace(index=device_id)
        return service

    def build(owner, weights, config, group_name, **kwargs):
        service.graph = object()
        service.model = SimpleNamespace(config=config, weights=weights)

    def pack(args, matrices, rank_idx=0, scales=None, **kwargs):
        service.loaded_matrices = matrices
        service.loaded_scales = scales
        service.rank_idx = rank_idx
        return SimpleNamespace(
            hidden=args.hidden_size, intermediate=args.moe_intermediate_size
        )

    service.build_graph = build
    service.start_persistent = lambda: events.append("start")
    service.submit_service = lambda: events.append("epoch")
    service.stop_persistent = lambda: events.append("stop")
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


def service_model(device):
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
                        shape=(2, 64, 128), device=device, dtype="bfloat16"
                    ),
                    w2_weight=SimpleNamespace(
                        shape=(2, 64, 64), device=device, dtype="bfloat16"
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
        for layer in (0, 1, 2)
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
        get_experts_layer_indices=lambda: (0, 1, 2),
        get_expert_weight_bundles=bundles,
    )
