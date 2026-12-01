# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Test-only observations at already fenced Async CAM completion boundaries."""

from __future__ import annotations

import json
import os
import time
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from weakref import WeakKeyDictionary

import torch

from afd_plugin.connectors.npu.async_cam import CAMAsyncAFDConnector
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_mega import (
    AsyncCAMMegaExecutor,
)
from afd_plugin.v1.worker.npu.async_ffn_model_runner import AsyncNPUFFNModelRunner
from afd_plugin.v1.worker.npu.attention_model_runner_v2 import (
    AFDNPUAttentionModelRunnerV2,
)
from afd_plugin.v1.worker.npu.ffn_compute_backend import (
    MegaFFNServiceBackend,
    NativeCAMComputeBackend,
)
from afd_plugin.v1.worker.npu.ffn_worker import AFDNPUFFNWorker


def runner_mega_executor(runner):
    """Native mega executor selected by the runner's compute backend, if any."""
    backend = runner.compute_backend
    if isinstance(backend, NativeCAMComputeBackend):
        return backend._mega_executor
    return None


def snapshot(runner) -> dict:
    connector = runner.connector
    result = {
        "observed_ns": time.monotonic_ns(),
        "runner": type(runner).__name__,
        "rank": connector.world_rank,
        "transport_live": connector.is_initialized,
    }
    if isinstance(runner, AsyncNPUFFNModelRunner):
        backend = runner.compute_backend
        execution = "uninitialized"
        if isinstance(backend, MegaFFNServiceBackend):
            execution = "mega_ffn"
        elif isinstance(backend, NativeCAMComputeBackend):
            execution = "mega" if backend._mega_executor is not None else "layered"
        result.update(
            execution=execution,
            mode=runner.effective_mode,
            requested=runner.requested_mode,
            capture_count=runner._graph_capture_count
            if runner._graph is not None
            else 0,
            replay_count=runner._graph_replay_count if runner._graph is not None else 0,
            receiver_exited=runner.receiver_exited,
            step_pending=runner._graph_pending if runner._graph is not None else False,
            shutdown=runner._is_shutdown,
            model_released=runner.model is None,
            completion=getattr(connector, "_e2e_completion", {}),
            layer_ids=(
                sorted(runner.model.get_experts_layer_indices())
                if runner.model is not None
                else []
            ),
        )
    else:
        result.update(attention=getattr(runner, "_e2e_attention", {}))
    return result


def record(runner, phase: str) -> None:
    directory = Path(os.environ["AFD_FFN_GRAPH_EVIDENCE_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    event = {"phase": phase, **snapshot(runner)}
    with (directory / f"rank-{event['rank']}.jsonl").open("a") as output:
        output.write(json.dumps(event) + "\n")


class FFNGraphEvidence:
    """Use vLLM's existing collective_rpc API to snapshot host-only counters."""

    model_runner: AsyncNPUFFNModelRunner | AFDNPUAttentionModelRunnerV2

    def afd_ffn_graph_snapshot(self) -> dict:
        return snapshot(self.model_runner)


def install_observers() -> None:
    initialize = AsyncNPUFFNModelRunner.initialize_afd_connector
    owners: WeakKeyDictionary[AsyncCAMMegaExecutor, CAMAsyncAFDConnector] = (
        WeakKeyDictionary()
    )
    complete = AsyncNPUFFNModelRunner._complete_graph
    send_eager = CAMAsyncAFDConnector.send_ffn_output
    execute_mega = AsyncCAMMegaExecutor.__call__
    execute = AFDNPUAttentionModelRunnerV2.execute_model
    shutdown_attention = AFDNPUAttentionModelRunnerV2.shutdown
    shutdown_ffn = AsyncNPUFFNModelRunner.shutdown
    health_check = AFDNPUFFNWorker.raise_ffn_loop_error_if_any
    stop_ffn = AFDNPUFFNWorker.stop_ffn_server_loop

    def observe(connector, context):
        # Only called after DR/FFN/CS completion on the execution thread.
        # RPC snapshots read this host copy without touching device buffers.
        state = context.states
        header = state.token_nums_rankid_layeridx.cpu().tolist()
        if header[2] < 0:
            return  # Pull idle returns are not layer transactions.
        rows = int(state.group_list.sum().item())
        previous = getattr(connector, "_e2e_completion", {})
        layers = dict(previous.get("layers", {}))
        layer = str(header[2])
        layers[layer] = layers.get(layer, 0) + 1
        connector._e2e_completion = {
            "transactions": previous.get("transactions", 0) + 1,
            "layers": layers,
            "last_header": header[:5],
            "max_rows": max(previous.get("max_rows", 0), rows),
            "zero_rows": previous.get("zero_rows", 0) + int(rows == 0),
        }

    def mega_context(executor):
        return SimpleNamespace(
            states=SimpleNamespace(
                token_nums_rankid_layeridx=executor.batch_info,
                group_list=executor.group_list,
            )
        )

    @wraps(complete)
    def completed(self):
        result = complete(self)
        if result:
            mega = runner_mega_executor(self)
            context = (
                mega_context(mega)
                if mega is not None
                else self._graph_payload.context
            )
            observe(self.connector, context)
        return result

    @wraps(initialize)
    def initialized(self):
        result = initialize(self)
        mega = runner_mega_executor(self)
        if mega is not None:
            owners[mega] = self.connector
        return result

    @wraps(execute_mega)
    def mega_executed(self):
        result = execute_mega(self)
        connector = owners.get(self)
        if connector is not None and connector.graph_startup.mode == "eager":
            # Never read device headers while FULL is warming up or capturing.
            torch.npu.current_stream().synchronize()
            observe(connector, mega_context(self))
        return result

    @wraps(send_eager)
    def sent(self, output, context, **kwargs):
        result = send_eager(self, output, context, **kwargs)
        if self.graph_startup.mode == "eager":
            # Functional coverage only. This fixture adds an eager event fence
            # for observations and must not be used for performance reporting.
            torch.npu.current_stream().synchronize()
            observe(self, context)
        return result

    @wraps(execute)
    def executed(self, scheduler_output, *args, **kwargs):
        result = execute(self, scheduler_output, *args, **kwargs)
        phase = (
            "profile"
            if kwargs.get("is_profile")
            else "dummy"
            if kwargs.get("dummy_run")
            else "live"
        )
        previous = getattr(self, "_e2e_attention", {})
        counts = dict(previous.get("phases", {}))
        counts[phase] = counts.get(phase, 0) + 1
        token_counts = dict(previous.get("scheduled_tokens", {}))
        if phase == "live":
            size = str(scheduler_output.total_num_scheduled_tokens)
            token_counts[size] = token_counts.get(size, 0) + 1
        self._e2e_attention = {"phases": counts, "scheduled_tokens": token_counts}
        return result

    @wraps(shutdown_attention)
    def attention_closed(self):
        record(self, "shutdown_enter")
        result = shutdown_attention(self)
        record(self, "shutdown_complete")
        return result

    @wraps(shutdown_ffn)
    def ffn_closed(self):
        record(self, "shutdown_enter")
        result = shutdown_ffn(self)
        record(self, "shutdown_complete")
        return result

    @wraps(health_check)
    def checked(self):
        result = health_check(self)
        data = snapshot(self.model_runner)
        directory = Path(os.environ["AFD_FFN_GRAPH_EVIDENCE_DIR"])
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"latest-ffn-{data['rank']}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data))
        temporary.replace(path)
        return result

    @wraps(stop_ffn)
    def ffn_stop_requested(self):
        record(self.model_runner, "stop_rpc_enter")
        result = stop_ffn(self)
        record(self.model_runner, "stop_rpc_complete")
        return result

    AsyncNPUFFNModelRunner.initialize_afd_connector = initialized
    AsyncNPUFFNModelRunner._complete_graph = completed
    CAMAsyncAFDConnector.send_ffn_output = sent
    AsyncCAMMegaExecutor.__call__ = mega_executed
    AFDNPUAttentionModelRunnerV2.execute_model = executed
    AFDNPUAttentionModelRunnerV2.shutdown = attention_closed
    AsyncNPUFFNModelRunner.shutdown = ffn_closed
    AFDNPUFFNWorker.raise_ffn_loop_error_if_any = checked
    AFDNPUFFNWorker.stop_ffn_server_loop = ffn_stop_requested


install_observers()
