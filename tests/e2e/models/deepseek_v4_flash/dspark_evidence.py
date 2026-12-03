# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Opt-in DSpark ownership and remote-expert execution evidence.
# Create: 2026-11-02
# Note: Return counts are attributed to the layer in the compact receive descriptor.
# History: 2026-11-02 create
"""Opt-in DSpark ownership and remote-expert execution evidence.

Layered execution requires reading the device header after each eager return,
adding synchronization. FULL observations use the separate completion-boundary
extension. Disable these fixtures for performance measurements.
"""

from __future__ import annotations

import json
import os
import sys
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING

from afd_plugin.connectors.npu.async_cam import CAMAsyncAFDConnector
from afd_plugin.connectors.npu.async_cam_runtime import AFD_ASYNC_LAYER_INDEX
from afd_plugin.v1.worker.npu.async_ffn_model_runner import AsyncNPUFFNModelRunner
from afd_plugin.v1.worker.npu.ffn_compute_backend import (
    MegaFFNServiceBackend,
    NativeCAMComputeBackend,
)
from afd_plugin.v1.worker.npu.ffn_worker import AFDNPUFFNWorker

if TYPE_CHECKING:
    from afd_plugin.v1.worker.npu.attention_model_runner_v2 import (
        AFDNPUAttentionModelRunnerV2,
    )


def snapshot(runner) -> dict:
    is_ffn = isinstance(runner, AsyncNPUFFNModelRunner)
    executor = None
    execution = "uninitialized"
    if is_ffn:
        backend = runner.compute_backend
        if isinstance(backend, MegaFFNServiceBackend):
            # The persistent service backend exposes the layer set directly.
            execution = "mega_ffn"
            executor = backend
        elif isinstance(backend, NativeCAMComputeBackend):
            executor = backend._mega_executor or backend._layered_executor
            if executor is not None:
                execution = (
                    "mega" if backend._mega_executor is not None else "layered"
                )
    draft = runner.draft_model if is_ffn else runner.speculator.model
    if draft is None:
        return {
            "rank": runner.connector.world_rank,
            "role": "ffn",
            "released": True,
        }
    names = tuple(name for name, _ in draft.named_parameters())
    kv_groups = []
    if not is_ffn:
        speculator = runner.speculator
        tables = speculator.block_tables
        # Ascend stores manager block sizes on the table. Each draft backend's
        # metadata builder owns the effective kernel block size for its group.
        kv_groups = [
            {
                "group": gid,
                "physical_block_size": tables.block_sizes[gid],
                "kernel_block_sizes": sorted(
                    {
                        group.get_metadata_builder().kv_cache_spec.block_size
                        for group in speculator.attn_groups[gid]
                    }
                ),
            }
            for gid in speculator.draft_kv_cache_group_ids
        ]
    return {
        "pid": os.getpid(),
        "runtime": {
            "executable": sys.executable,
            "prefix": sys.prefix,
            "base_prefix": sys.base_prefix,
            "version": sys.version,
            "sys_path": [str(path) for path in sys.path],
            "modules": {
                name: str(Path(origin).resolve())
                for name in (
                    "afd_plugin",
                    "numpy",
                    "safetensors",
                    "tokenizers",
                    "torch",
                    "torch_npu",
                    "transformers",
                    "vllm",
                    "vllm_ascend",
                )
                if (module := sys.modules.get(name)) is not None
                and (origin := getattr(module, "__file__", None))
            },
        },
        "native_maps": sorted(
            {
                line.split()[-1]
                for line in Path("/proc/self/maps").read_text().splitlines()
                if "afd_plugin" in line and ".so" in line
            }
        ),
        "rank": runner.connector.world_rank,
        "role": "ffn" if is_ffn else "attention",
        "draft_class": type(draft).__name__,
        "draft_wire_layer_ids": draft.get_experts_layer_indices(),
        "owns_routed_experts": any(".experts." in name for name in names),
        "owns_shared_experts": any(".shared_experts." in name for name in names),
        "owns_attention": any(".self_attn." in name for name in names),
        "submitted_returns": dict(runner.connector.__dict__.get("_dspark_returns", {})),
        "draft_kv_groups": kv_groups,
        **(
            {
                "ffn_execution": execution,
                "executor_layer_ids": list(executor.layer_ids)
                if executor is not None
                else [],
                "ffn_mode": runner.effective_mode,
                "graph_capture_count": runner._graph_capture_count,
                "graph_replay_count": runner._graph_replay_count,
            }
            if is_ffn
            else {}
        ),
    }


class DSparkEagerEvidence:
    model_runner: AsyncNPUFFNModelRunner | AFDNPUAttentionModelRunnerV2

    def afd_dspark_snapshot(self) -> dict:
        return snapshot(self.model_runner)


def install_observers() -> None:
    send = CAMAsyncAFDConnector.send_ffn_output
    check = AFDNPUFFNWorker.raise_ffn_loop_error_if_any

    @wraps(send)
    def sent(self, ffn_output, context, **kwargs):
        result = send(self, ffn_output, context, **kwargs)
        if self.graph_startup.mode == "eager":
            # Functional observer only: the header copy fences the return
            # before a later receive can reuse this work item's metadata.
            header = context.states.token_nums_rankid_layeridx.cpu().tolist()
            counters = self.__dict__.setdefault("_dspark_returns", {})
            layer = str(header[AFD_ASYNC_LAYER_INDEX])
            counters[layer] = counters.get(layer, 0) + 1
        return result

    @wraps(check)
    def checked(self):
        result = check(self)
        record = snapshot(self.model_runner)
        directory = Path(os.environ["AFD_DSPARK_EVIDENCE_DIR"])
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"rank-{record['rank']}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(path)
        return result

    CAMAsyncAFDConnector.send_ffn_output = sent
    AFDNPUFFNWorker.raise_ffn_loop_error_if_any = checked


install_observers()
