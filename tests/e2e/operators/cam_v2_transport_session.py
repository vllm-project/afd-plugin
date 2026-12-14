# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""2A2F session check with MXFP8 or BF16 dispatch and an identity FFN.

Use a dedicated TCPStore port and the E2E recipe in CAM_V2_REGRESSION.zh.md.
This deliberately inspects DR rows on the host. It is not a model benchmark.
"""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from time import perf_counter_ns

import torch
import torch.distributed as dist
import torch_npu

from afd_plugin.connectors.metadata import AFDTransferContext, AFDTransferMetadata
from afd_plugin.connectors.npu.async_cam import AFDAsyncTopology
from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
    AsyncCAMGraphStartup,
    FFNGraphPlan,
)
from afd_plugin.connectors.npu.async_cam_runtime.cam_v2_a5_pd_session import (
    CamV2A5PDSession,
)

WIDTH = 4096
TOPK = 6
DA_WINDOWS = 3
PA_ROWS = 257
FULL_PA_ROWS = 32768
EXPERTS = 256
DA_ROWS = 512
SCALE_GROUP = 32
LAYERS = (1, 9, 17)


def emit(rank, **d):
    print(json.dumps(dict(rank=rank, **d)), flush=True)


def inputs(device, role, slot, batch=0, pa_rows=PA_ROWS):
    size = pa_rows if role == "pa" else DA_ROWS
    key = torch.arange(size)
    base = (
        key[:, None] + torch.arange(WIDTH)[None, :] + slot * 17 + batch * 7
    ) % 23 - 10
    shifts = (torch.arange(WIDTH) // SCALE_GROUP) % 7 - 3
    x = (base * (2.0**shifts)[None, :]).bfloat16().to(device)
    routes = torch.arange(TOPK).repeat(size, 1)
    if role == "da":
        routes += (key[:, None] % 2) * 128
    elif size == FULL_PA_ROWS:
        # Every expert sees 768 rows and no padding. Each F must finish
        # this balanced DP in a single slice at the default capacity.
        routes = (routes + key[:, None]) % EXPERTS
    weights = torch.tensor(
        [0.5, 0.25, 1.0, 0.125, 0.0625, 0.0625], dtype=torch.float32
    ).repeat(size, 1)
    layer = LAYERS[slot] if role == "da" else LAYERS[-1]
    ctx = AFDTransferContext(
        AFDTransferMetadata.create_attention_metadata(
            layer_idx=layer, stage_idx=slot, seq_len=size
        )
    )
    return ctx, x, routes.to(device), weights.to(device), size


def to_bf16(x, packed):
    assert (
        x.dtype == torch.float8_e4m3fn
        and packed.dtype == torch.int16
        and tuple(packed.shape) == (len(x), WIDTH // 64)
    )
    raw = x.view(torch.uint8).cpu().view(torch.float8_e4m3fn).float()
    exp = packed.view(torch.uint8).cpu().int() - 127
    return (
        torch.ldexp(raw.view(-1, WIDTH // 32, 32), exp[..., None])
        .reshape(-1, WIDTH)
        .bfloat16()
    )


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-attention-step",
        action="store_true",
        help="submit two batches per window within one forward on a separate stream",
    )
    parser.add_argument("--dispatch-dtype", choices=("mxfp8", "bf16"), default="mxfp8")
    parser.add_argument(
        "--attention-topology", choices=("mixed", "pa", "da"), default="mixed"
    )
    parser.add_argument(
        "--full-pa-round",
        action="store_true",
        help="exercise a balanced 32768-token PA round in the mixed topology",
    )
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--profile-dir", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.warmup_steps < 0:
        parser.error("steps must be positive and warmup steps must be nonnegative")
    if args.full_pa_round and args.attention_topology != "mixed":
        parser.error("--full-pa-round requires the mixed topology")
    check_attention_step = args.check_attention_step
    batches = 2 if check_attention_step else 1
    assert os.environ["WORLD_SIZE"] == "4"
    rank = int(os.environ["RANK"])
    torch.set_num_threads(2)
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    store = dist.TCPStore(
        "127.0.0.1",
        int(os.environ["AFD_FIXTURE_STORE_PORT"]),
        4,
        rank == 0,
        timedelta(seconds=180),
    )
    mode = args.attention_topology
    attention = ("pa", "da") if mode == "mixed" else (mode, mode)
    pd = (*attention, "shared_ffn", "shared_ffn")[rank]
    da_mask = sum(1 << i for i, name in enumerate(attention) if name == "da")
    windows = DA_WINDOWS if mode == "mixed" else 1
    role = "attention" if rank < 2 else "ffn"
    topology = AFDAsyncTopology(role, rank % 2, rank, 2, 2, 128)
    startup = AsyncCAMGraphStartup(rank, 2, 4)
    if role == "ffn":
        startup.plan = FFNGraphPlan(
            signature="transport-check", layer_ids=LAYERS, requires_service_start=True
        )
    session = CamV2A5PDSession(
        startup,
        topology,
        WIDTH,
        TOPK,
        FULL_PA_ROWS if args.full_pa_round and pd == "pa" else DA_ROWS,
        1 if mode == "mixed" else 2,
        pd_role=pd,
        attention_topology=mode,
        dispatch_dtype=args.dispatch_dtype,
        pa_comm_round_tokens=FULL_PA_ROWS if args.full_pa_round else 128,
    )
    startup.initialize(
        store,
        session.signature_prefix + repr(session.allocation_signature("")),
        da_offer=(da_mask, windows if pd == "da" else 0) if da_mask else None,
    )
    session.initialize(str(device), "")
    assert session.da_window_count == windows
    # DP tokens x 6 / 2 x 1.2, rounded up to the next multiple of 32.
    assert session.pa_rows == (117984 if args.full_pa_round else 480)
    assert session.da_rows == {"mixed": 7040, "pa": 0, "da": 10112}[mode]
    emit(
        rank,
        dispatch_dtype=args.dispatch_dtype,
        pa_rows=session.pa_rows,
        da_rows=session.da_rows,
    )
    dist.barrier()
    profiler = None
    if args.profile_dir is not None:
        experimental_config = torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        )
        profiler = torch_npu.profiler.profile(
            experimental_config=experimental_config,
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            record_shapes=True,
            schedule=torch_npu.profiler.schedule(
                wait=0, warmup=args.warmup_steps, active=args.steps, repeat=1
            ),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                str(args.profile_dir / f"rank-{rank}")
            ),
        )
    if role == "attention":
        run_attention(session, device, pd, rank, batches, args, profiler)
    else:
        run_ffn(session, device, rank, batches, args, profiler)
        session.finish_receiver()
    session.prepare_close(initialized=True)
    dist.destroy_process_group()
    emit(rank, clean_exit=True)


def run_attention(session, device, role, rank, batches, args, profiler):
    mode = args.attention_topology
    stages = (0,) if role == "pa" else range(session.da_window_count)
    pa_rows = FULL_PA_ROWS if args.full_pa_round else PA_ROWS
    if mode == "pa":
        pa_rows = 65
    ready = []
    for batch in range(batches):
        for slot in stages:
            # With PA TP2, 129 tokens split into 65 and 64 valid rows.
            # Both ranks must publish the second round, including the empty tail.
            ctx, x, ids, w, n = inputs(device, role, slot, batch + rank, pa_rows)
            if mode == "pa":
                n -= rank
            expected = x.cpu()
            if session.dispatch_fp8:
                q, scale = torch_npu.npu_dynamic_mx_quant(
                    x, dst_type=torch.float8_e4m3fn
                )
                packed = (
                    scale.contiguous()
                    .view(torch.uint8)
                    .reshape(len(x), -1)
                    .view(torch.int16)
                )
                expected = to_bf16(q, packed)
            expected[n:] = 0
            ready.append((ctx, x, ids, w, n, (expected * 2).bfloat16()))
    producer = torch.npu.current_stream(device)
    consumer = (
        torch.npu.Stream(device=device) if args.check_attention_step else producer
    )
    consumer.wait_stream(producer)
    if profiler is not None:
        profiler.start()
    try:
        for step in range(args.steps + args.warmup_steps):
            outputs = []
            submit_us = []
            begin = perf_counter_ns()
            with torch.npu.stream(consumer), session.attention_step():
                for batch in range(batches):
                    inflight = []
                    for offset in range(len(stages)):
                        ctx, x, ids, w, n, expected = ready[
                            batch * len(stages) + offset
                        ]
                        # Drop the cross-stream temporaries before CR completes.
                        session.dispatch(ctx, x.clone(), ids.clone(), w.clone(), n)
                        inflight.append((ctx, expected))
                    for ctx, expected in reversed(inflight):
                        before = perf_counter_ns()
                        y = session.combine(ctx.metadata.stage_idx, ctx)
                        submit_us.append((perf_counter_ns() - before) / 1000)
                        outputs.append((ctx, y.clone(), expected))
            step_submit_us = (perf_counter_ns() - begin) / 1000
            producer.wait_stream(consumer)
            for ctx, y, expected in outputs:
                actual = y.cpu()
                assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                if step >= args.warmup_steps:
                    emit(
                        rank,
                        step=step,
                        slot=ctx.metadata.stage_idx,
                        layer=ctx.metadata.layer_idx,
                        rows=len(actual),
                        bits_match=True,
                    )
            if step >= args.warmup_steps:
                emit(
                    rank,
                    step=step,
                    combine_submit_us=submit_us,
                    forward_submit_us=step_submit_us,
                    cross_stream=args.check_attention_step,
                )
            if profiler is not None:
                profiler.step()
    finally:
        if profiler is not None:
            profiler.stop()


def run_ffn(session, device, rank, batches, args, profiler):
    mode = args.attention_topology
    sizes = [1536] * DA_WINDOWS + (
        [384, 384, 384, 384, 192] if rank == 2 else [0, 0, 0]
    )
    if args.full_pa_round:
        sizes = [1536] * DA_WINDOWS + [FULL_PA_ROWS * TOPK // 2]
    elif mode == "pa":
        sizes = [384, 384, 192] if rank == 2 else [0, 0]
    elif mode == "da":
        # Two DA sources may be scheduled together or separately.
        sizes = [1536, 1536]
    # Attention ranks may advance at different speeds, so a nominal FFN step
    # counts transactions and does not assert which request each came from.
    seen = []
    if profiler is not None:
        profiler.start()
    try:
        for _ in range(args.steps + args.warmup_steps):
            remaining = batches * len(sizes)
            while remaining:
                result = session.receive(wait=True)
                ctx = result.context
                state = ctx.states
                used = int(state.device_group_list.sum().item())
                rows = len(result.hidden_states)
                assert rows in (session.pa_rows, session.da_rows) and used <= rows
                if args.full_pa_round and rows == session.pa_rows:
                    assert state.device_group_list.tolist() == [
                        FULL_PA_ROWS * TOPK // EXPERTS
                    ] * (EXPERTS // 2)
                if mode == "da":
                    assert used in (1536, 3072)
                    remaining -= used // 1536
                else:
                    remaining -= 1
                assert remaining >= 0
                layer = int(state.device_layer_index.item())
                assert layer in (0, 1, 2)
                x = result.hidden_states
                if session.dispatch_fp8:
                    # The test's CPU decoder represents only the materialized
                    # prefix. The fixed-capacity tail is not defined.
                    x = to_bf16(x[:used], state.dispatch_scale[:used])
                if used:
                    assert torch.isfinite(x[:used]).all()
                seen.append((layer, used, int(state.transaction)))
                if len(x) == rows:
                    output = x.to(device)
                else:
                    # The fixed-capacity CS path needs its full output tensor.
                    # Its group list limits reads to the prefix written here.
                    output = torch.empty((rows, WIDTH), dtype=x.dtype, device=device)
                    output[:used].copy_(x)
                session.send_ffn(output, ctx)
            if profiler is not None:
                profiler.step()
    finally:
        if profiler is not None:
            profiler.stop()
    total_batches = batches * (args.steps + args.warmup_steps)
    if mode == "da":
        assert sum(n for _, n, _ in seen) == sum(sizes) * total_batches
        assert all(layer == 0 for layer, _, _ in seen)
    else:
        assert sorted(n for _, n, _ in seen) == sorted(sizes * total_batches), seen
        if mode == "mixed":
            assert sorted(layer for layer, n, _ in seen if n == 1536) == sorted(
                [0, 1, 2] * total_batches
            )
        else:
            assert all(layer == 2 for layer, _, _ in seen)
    emit(rank, finished=seen)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
