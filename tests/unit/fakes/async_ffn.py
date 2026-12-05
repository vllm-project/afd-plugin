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
        "afd_plugin.model_executor.ffn.npu.expert_weights",
        "afd_plugin.v1.worker.ffn_metadata",
    ):
        stub(name)
    stub("vllm.forward_context")
    load_host_module(monkeypatch, "afd_plugin.connectors.metadata")
    load_host_module(monkeypatch, "afd_plugin.connectors.base")
    load_host_module(monkeypatch, "tests.unit.fakes.connector")
    group = load_host_module(monkeypatch, "afd_plugin.distributed.afd_process_group")
    stub("afd_plugin.distributed", init_afd_process_group=group.init_afd_process_group)
    connector = load_host_module(monkeypatch, "afd_plugin.connectors.npu.async_cam")
    runtime = load_host_module(
        monkeypatch, "afd_plugin.v1.worker.npu.async_ffn_model_runner"
    )
    return group, connector, runtime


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
            module.__dict__["NPUWorker"] = object
        monkeypatch.setitem(sys.modules, name, module)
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


class GPUAsyncHostCase:
    """Host receive/compute/reply fixture; no device or graph simulation."""

    def __init__(self, runtime, torch):
        from collections import deque

        from afd_plugin.connectors import (
            AFDTransferContext,
            AFDTransferMetadata,
        )
        from tests.unit.fakes.async_gpu import recording_async_connector
        from tests.unit.fakes.profiler import StepProfiler

        self.arrivals: deque = deque()
        self.replies: list[tuple] = []
        self.context = SimpleNamespace(
            dp_metadata="not async",
            additional_kwargs={},
            all_moe_layers=[],
        )
        runner = object.__new__(runtime.GPUAsyncFFNModelRunner)
        runner.vllm_config = SimpleNamespace()
        runner.prof = StepProfiler()
        runner._first_step = True
        runner._padded_hidden = None
        runner._padded_shared = None
        runner._padded_counts = None
        runner._padded_buckets = ()
        runner._padded_graphs = {}
        runner._padded_max_routed = 0
        runner._padded_max_shared = 0

        def receive(**kwargs):
            if not self.arrivals:
                raise TimeoutError("idle")
            payload = self.arrivals.popleft()
            if isinstance(payload, BaseException):
                raise payload
            if (
                payload.context.states is not None
                and payload.context.states.staged_routed
            ):
                staged = kwargs["routed_out"][: payload.hidden_states.shape[0]]
                staged.copy_(payload.hidden_states)
                payload.hidden_states = staged
            return payload

        def send(routed, context, *, shared_output):
            self.replies.append((routed, context, shared_output))

        def compute(hidden_states, layer_idx, *, group_list, expand_x_shared):
            return runtime.AFDF2ATransferPayload(
                routed_output=hidden_states * 2,
                shared_output=expand_x_shared,
            )

        runner.connector = recording_async_connector(role="ffn")
        runner.connector.recv_attn_output = receive
        runner.connector.send_ffn_output = send
        runner.session = runner.connector.ffn_session()
        runner.model = SimpleNamespace(compute_ffn_output=compute)
        self.runner = runner
        self.torch = torch
        self.runtime = runtime
        self.make_context = AFDTransferContext
        self.make_metadata = AFDTransferMetadata.create_attention_metadata

    def install_replay(self, layer_idx, bucket, shared_rows):
        """Supply fixed CPU buffers to the runner's replay callback seam."""
        runner, torch = self.runner, self.torch
        hidden = torch.zeros(bucket, 4)
        counts = torch.zeros(2, dtype=torch.int32)
        shared = torch.zeros(shared_rows, 4)
        routed_out, shared_out = torch.zeros_like(hidden), torch.zeros_like(shared)

        def replay():
            weights = torch.tensor([2, 3]).repeat_interleave(counts)
            routed_out.copy_(hidden * weights[:, None])
            shared_out.copy_(shared + 1)

        runner._padded_buckets = (bucket,)
        runner._padded_max_routed, runner._padded_max_shared = bucket, shared_rows
        runner._padded_hidden, runner._padded_counts, runner._padded_shared = (
            hidden,
            counts,
            shared,
        )
        runner._padded_graphs[(layer_idx, bucket)] = self.runtime._PaddedFFNGraph(
            graph=SimpleNamespace(replay=replay),
            routed_out=routed_out,
            shared_out=shared_out,
        )

    def add(self, *, layer_idx=3, stage_idx=1, routed_rows=2, shared_rows=1):
        hidden = self.torch.ones(routed_rows, 4)
        shared = self.torch.full((shared_rows, 4), 3.0)
        state = self.runtime.GpuAsyncTransferState(
            routed_tokens=routed_rows,
            shared_tokens=shared_rows,
            group_list=self.torch.tensor([routed_rows], dtype=self.torch.int32),
            expand_x_shared=shared,
        )
        payload = self.runtime.AFDA2FTransferPayload(
            hidden_states=hidden,
            context=self.make_context(
                metadata=self.make_metadata(
                    layer_idx=layer_idx,
                    stage_idx=stage_idx,
                    seq_len=routed_rows,
                ),
                states=state,
            ),
        )
        self.arrivals.append(payload)
        return payload
