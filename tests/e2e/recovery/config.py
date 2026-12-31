# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepSeek-V4-Flash deployment for the local Async CAM recovery suite."""

from __future__ import annotations

import json
import os
import shlex
from dataclasses import dataclass

from tests.e2e.case import (
    NPU_ASYNC_VLLM_SHUTDOWN_TIMEOUT_S,
    NPU_ASYNC_WORKER_SHUTDOWN_TIMEOUT_S,
    WORKER_SHUTDOWN_TIMEOUT_ENV,
    CaseEnvironment,
)
from tests.e2e.environment import required_env

DP_PORT_OFFSET = 10000
GRAPH_BUCKETS = (1, 2, 4)
ATTENTION_REPLICAS = 2
FFN_RANKS = 4
MODEL_NAME = "dsv4"
CONTROL_TIMEOUT = 1200


@dataclass(frozen=True)
class Slot:
    name: str
    port: int
    devices: tuple[str, ...]
    offset: int | None
    tp: int = 1

    @property
    def attention(self) -> bool:
        return self.name.startswith("A")

    @property
    def dp(self) -> int:
        return len(self.devices) // self.tp


@dataclass(frozen=True)
class Profile:
    name: str
    tp: int = 1
    attention_graph: str | None = None
    ffn_graph: bool = False
    recovery: bool = True
    pull: bool = False
    global_dp: bool = False
    weight_filter: bool | None = None
    timeout: int = CONTROL_TIMEOUT
    dbo: bool = False
    sp: bool = False
    async_scheduling: bool = False
    dspark: bool = False

    @property
    def attention_ranks(self) -> int:
        return ATTENTION_REPLICAS * self.tp

    def layout(self, env: CaseEnvironment) -> tuple[Slot, ...]:
        devices = env.devices
        port = env.api_port_base
        if self.global_dp:
            return (
                Slot("A", port, devices[:2], None),
                Slot("F", port + 1, devices[2:6], None),
            )
        width = self.tp
        start = self.attention_ranks
        half = FFN_RANKS // 2
        attention = (
            (Slot("A0", port, devices[:start], 0, width),)
            if self.sp
            else (
                Slot("A0", port, devices[:width], 0, width),
                Slot("A1", port + 2, devices[width:start], 1, width),
            )
        )
        return (
            *attention,
            Slot("F0", port + 1, devices[start : start + half], 0),
            Slot("F1", port + 3, devices[start + half : start + FFN_RANKS], half),
        )

    def target(self, slot: Slot, host: str, port: int) -> dict:
        target = {
            "host": host,
            "port": port,
            "num_attention_ranks": self.attention_ranks,
            "num_ffn_ranks": FFN_RANKS,
        }
        if slot.offset is not None:
            target["dp_rank_offset" if slot.attention else "ep_rank_offset"] = (
                slot.offset
            )
        return target

    def command(
        self, env: CaseEnvironment, slot: Slot, port: int, change: str | None = None
    ) -> list[str]:
        afd = {
            **self.target(slot, env.afd_host, port),
            "role": "attention" if slot.attention else "ffn",
            "connector": "CAMAsyncAFDConnector",
            "async_dp": True,
            "compute_gate_on_attention": True,
            "connector_extra_config": {
                "dynamicQuant": 1,
                "attn_ranks_per_dp": self.tp,
                "ffn_mega_moe": self.pull,
            },
            "control_timeout_s": self.timeout,
        }
        if change:
            afd["change_id"] = change
        config = {
            "enable_cpu_binding": False,
            "enable_force_eplb": False,
            "multistream_dsv4_dsa_overlap": False,
            "afd": afd,
        }
        executor = "mp" if slot.tp > 1 else "uni"
        backend = "allgather_reducescatter" if slot.attention else "flashinfer_all2allv"
        cmd = [env.vllm_bin, "serve", env.model] + shlex.split(f"""
            --host {env.api_host} --port {slot.port}
            --data-parallel-rpc-port {slot.port + DP_PORT_OFFSET}
            --served-model-name {MODEL_NAME} --api-server-count 1
            --shutdown-timeout {NPU_ASYNC_VLLM_SHUTDOWN_TIMEOUT_S}
            --distributed-executor-backend {executor}
            --tensor-parallel-size {slot.tp}
            --data-parallel-size {slot.dp} --data-parallel-size-local {slot.dp}
            --enable-expert-parallel --all2all-backend {backend} --seed 1024
            --max-model-len 4096 --max-num-batched-tokens 512 --max-num-seqs 4
            --block-size 128 --gpu-memory-utilization 0.85 --quantization ascend
            --attention_config.indexer_kv_dtype int8 --tokenizer-mode deepseek_v4
            --trust-remote-code --no-enable-prefix-caching --enable-chunked-prefill
            --no-disable-hybrid-kv-cache-manager
        """)
        if self.recovery:
            cmd.append(
                "--async-scheduling"
                if slot.attention and self.async_scheduling
                else "--no-async-scheduling"
            )
        if slot.attention and self.dbo:
            cmd.extend(
                [
                    "--enable-dbo",
                    "--dbo-decode-token-threshold",
                    "2",
                    "--dbo-prefill-token-threshold",
                    "2",
                ]
            )
        if slot.attention and self.sp:
            config["enable_flashcomm1"] = True
        if self.dspark:
            cmd.extend(
                [
                    "--speculative-config",
                    json.dumps(
                        {
                            "method": "dspark",
                            "model": env.model,
                            "num_speculative_tokens": 5,
                            "enforce_eager": not slot.attention,
                        }
                    ),
                ]
            )
        if self.weight_filter is not None:
            cmd.append(
                "--enable-ep-weight-filter"
                if self.weight_filter
                else "--no-enable-ep-weight-filter"
            )
        graph = (
            self.attention_graph
            if slot.attention
            else ("FULL" if self.ffn_graph else None)
        )
        if graph:
            cmd.extend(
                [
                    "--compilation-config",
                    json.dumps(
                        {
                            "mode": 0,
                            "cudagraph_mode": graph,
                            "cudagraph_capture_sizes": (1, 6, 20, 24)
                            if self.dspark and slot.attention
                            else GRAPH_BUCKETS,
                        }
                    ),
                ]
            )
        else:
            cmd.append("--enforce-eager")
        return [*cmd, "--additional-config", json.dumps(config)]

    def environment(self, env: CaseEnvironment, slot: Slot) -> dict[str, str]:
        interface = required_env("HCCL_SOCKET_IFNAME")
        settings = dict(os.environ)
        settings.update(
            HCCL_IF_IP=env.afd_host,
            GLOO_SOCKET_IFNAME=interface,
            TP_SOCKET_IFNAME=interface,
            VLLM_HOST_IP=env.afd_host,
            ASCEND_RT_VISIBLE_DEVICES=",".join(slot.devices),
            VLLM_USE_V2_MODEL_RUNNER="1",
            TASK_QUEUE_ENABLE="0" if self.recovery else "1",
            VLLM_PLUGINS="ascend,afd,afd_recovery" if self.recovery else "ascend,afd",
            VLLM_LOGGING_LEVEL="INFO",
            VLLM_ASCEND_ENABLE_FLASHCOMM1="1" if slot.attention and self.sp else "0",
            BATCH_SIZE_FACTOR="0.00390625",
            HCCL_BUFFSIZE="256",
            LCCL_BUFFER_SIZE="408",
            OMP_NUM_THREADS="4",
            PYTHONUNBUFFERED="1",
        )
        settings.setdefault(
            WORKER_SHUTDOWN_TIMEOUT_ENV, str(NPU_ASYNC_WORKER_SHUTDOWN_TIMEOUT_S)
        )
        return settings
