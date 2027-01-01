# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Real persistent CAM V2 AFD run: 2A/2F, TP=PCP=1, BF16, mixed PA/DA.

Rank 0 is PA idle, rank 1 is DA active, ranks 2/3 are F peers.  The F side
drives a real MegaFFN-style persistent service built from the sibling
``real_service`` module; the DA side exercises ``real_attention``.
"""

import argparse
import ctypes
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu

from afd_plugin.connectors.npu.async_cam import AFDAsyncTopology
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
    AsyncCAMGraphStartup,
    FFNGraphPlan,
)
from afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_pd_session import (
    CamV2A5PDSession,
)

# Sibling phase-3 harness modules are imported without requiring package
# installation; the directory containing this script is added to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_attention
import real_service

WIDTH = 5120
EXPERTS = 384
TOPK = 6
DA_ROWS = 512
FULL_PA_ROWS = 32768
DEFAULT_CAPACITY = FULL_PA_ROWS



class FixtureSession(CamV2A5PDSession):
    def prepare_force_eplb(self):
        # This operator fixture supplies explicit expert IDs on both F ranks.
        # No vLLM engine or model-level load balancer runs in this process.
        self._force_eplb_ids = None


def emit(rank, **d):
    os.write(1, (json.dumps(dict(rank=rank, **d)) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1, help="DA steps")
    parser.add_argument("--tokens", type=int, default=128, help="DA tokens per step")
    parser.add_argument(
        "--windows", type=int, default=1, choices=(1, 2), help="DA windows"
    )
    parser.add_argument(
        "--capacity", type=int, default=DEFAULT_CAPACITY, help="source window capacity"
    )
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--variable", action="store_true")
    args = parser.parse_args()

    layers = tuple(range(args.layers))
    if args.steps < 1 or not layers:
        raise ValueError("steps must be positive")
    if args.tokens < 1:
        raise ValueError("tokens must be positive")
    if args.capacity < 1:
        raise ValueError("capacity must be positive")

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 4:
        raise RuntimeError("real_af.py requires WORLD_SIZE=4")
    n = 2
    ffn = 2
    tp = 1
    attention = ("pa", "da")
    pd = attention[rank] if rank < n else "shared_ffn"

    if args.tokens > DA_ROWS:
        raise ValueError("DA token count exceeds the registered window")
    torch.set_num_threads(2)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    device = torch.device("npu", local_rank)

    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    store = dist.TCPStore(
        os.environ["MASTER_ADDR"],
        int(os.environ["AFD_FIXTURE_STORE_PORT"]),
        world,
        rank == 0,
        timedelta(seconds=180),
    )

    topology = AFDAsyncTopology(
        "attention" if rank < n else "ffn",
        rank if rank < n else rank - n,
        rank,
        n,
        ffn,
        EXPERTS // ffn,
    )
    startup = AsyncCAMGraphStartup(rank, n, world)
    if rank >= n:
        startup.plan = FFNGraphPlan(
            signature="real-af-persistent",
            layer_ids=layers,
            requires_service_start=True,
        )

    session = FixtureSession(
        startup,
        topology,
        WIDTH,
        TOPK,
        args.capacity,
        tp,
        pd_role=pd,
        dp_width=tp,
        persistent=True,
        da_window_count=args.windows,
        attention_topology="mixed",
        num_pa_dps=1,
        dispatch_dtype="bf16",
        pa_comm_round_tokens=FULL_PA_ROWS,
    )

    startup.initialize(
        store,
        session.signature_prefix + repr(session.allocation_signature("")),
        da_offer=(0b10, args.windows if rank == 1 else 0),
    )

    service = None
    if rank >= n:
        service = real_service.build_peer(session, device, rank, layers)

    ctypes.CDLL("libtorch_python.so", mode=os.RTLD_GLOBAL)
    emit(rank, stage="session_init") 
    session.initialize(str(device), "")

    if service is not None:
        emit(rank, stage="starting_F")
        service.start()

    emit(rank, stage="barrier")
    dist.barrier()
    emit(rank, service_ready=True, windows=session.da_window_count)

    try:
        if rank == 1:
            try:
                result = real_attention.run_attention(
                    session, device, rank, store, args.steps, args.tokens, layers, args.windows, args.variable
                )
                emit(rank, attention_result=result)
            finally:
                session.stream.synchronize()
                store.set("da_done", "1")
        elif service is not None:
            service.serve(store)
            service.stop()
            session.finish_receiver()
        session.prepare_close(initialized=True)
        emit(rank, clean_exit=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with torch.inference_mode():
        main()
