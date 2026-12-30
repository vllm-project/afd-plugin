# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CAM V2 rank and DP session check with MXFP8 or BF16 and a synthetic FFN.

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

TRANSPORTS = {"flash": (4096, 256), "flash41": (5120, 384)}
TOPK = 6
DA_WINDOWS = 3
PA_ROWS = 257
CROSS_FFN_PA_ROWS = 128
FULL_PA_ROWS = 32768
DA_ROWS = 512
SCALE_GROUP = 32
LAYERS = (1, 9, 17)
QUEUE_LANES = 64
SCALEUP_JETTIES = 256


def emit(rank, **d):
    os.write(1, (json.dumps(dict(rank=rank, **d)) + "\n").encode())


def expert_tag(ids):
    # Three base-8 digits identify every real expert. Even the largest
    # weighted sum (7 * 2 * 16) fits the BF16 significand exactly.
    return torch.stack([ids % 8, ids // 8 % 8, ids // 64], dim=-1).float()


def inputs(device, role, slot, batch, pa_rows, session, args):
    # Keep DA rows contiguous and aligned on each actual F, including
    # FFN counts that do not divide the 512-token window.
    block = 32 * session.topology.ffn_size
    size = pa_rows if role == "pa" else DA_ROWS // block * block
    key = torch.arange(size)
    base = (
        key[:, None] + torch.arange(session.hidden)[None, :] + slot * 17 + batch * 7
    ) % 23 - 10
    shifts = (torch.arange(session.hidden) // SCALE_GROUP) % 7 - 3
    x = (base * (2.0**shifts)[None, :]).bfloat16().to(device)
    routes = torch.arange(TOPK).repeat(size, 1)
    if args.mixed_cross_ffn:
        # Rotate the six local expert IDs across four F ranks. Each token
        # reaches every F and each active group is aligned even at TP1.
        local = session.topology.expert_per_rank
        destinations = (key[:, None] + routes) % session.topology.ffn_size
        routes += destinations * local
        for peer in range(session.topology.ffn_size):
            assert (routes // local == peer).any(dim=1).all()
    elif args.balanced:
        # Straddle F boundaries while touching all local experts equally.
        groups = min(TOPK, session.topology.ffn_size)
        offsets = routes % groups * session.topology.expert_per_rank + routes // groups
        routes = (key[:, None] + offsets) % session.routed_experts
    elif role == "da":
        routes += (
            key[:, None] % session.topology.ffn_size
        ) * session.topology.expert_per_rank
    elif size == FULL_PA_ROWS:
        # Every expert sees the same number of rows and no padding. Each F must finish
        # this balanced DP in a single slice at the default capacity.
        routes = (routes + TOPK * key[:, None]) % session.routed_experts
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
    width = x.size(1)
    assert (
        x.dtype == torch.float8_e4m3fn
        and packed.dtype == torch.int16
        and tuple(packed.shape) == (len(x), width // 64)
    )
    raw = x.view(torch.uint8).cpu().view(torch.float8_e4m3fn).float()
    exp = packed.view(torch.uint8).cpu().int() - 127
    return (
        torch.ldexp(raw.view(-1, width // 32, 32), exp[..., None])
        .reshape(-1, width)
        .bfloat16()
    )


def audit_layer0_queues(context, source_slots, peers, channels):
    # DeviceContext starts with uint64_t scaleup_jetties[256]. The audit
    # kernel reads only the first 64 entries, so page a copy on the owner
    # stream. A DA peer at source 2 still occupies page 2 on the F side.
    page_bytes = QUEUE_LANES * 8
    reports = []
    for index, peer in enumerate(peers):
        page = peer - source_slots if peer >= source_slots else peer
        assert 0 <= page < SCALEUP_JETTIES // QUEUE_LANES
        offset = page * page_bytes
        handles = context[offset : offset + page_bytes]
        start = index * QUEUE_LANES
        expected = channels[start : start + QUEUE_LANES, :8]
        # Check the handles before the kernel dereferences the device table.
        assert torch.equal(handles.cpu().view(torch.int64), expected[:, 0]), peer
        probe = context.clone()
        probe[:page_bytes].copy_(handles)
        report = torch.ops.afd_ascend.afd_ffn_queue_audit_v2(probe).cpu()[:, :8]
        assert torch.equal(report, expected), f"Layer 0 queue mismatch for peer {peer}"
        reports.append(report)
    return torch.cat(reports)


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
    parser.add_argument(
        "--num-pa-dps", type=int, help="number of complete PA DPs in a mixed test"
    )
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument("--transport", choices=tuple(TRANSPORTS), default="flash")
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="exercise all PA experts and up to six destinations per token",
    )
    parser.add_argument(
        "--mixed-cross-ffn",
        action="store_true",
        help="route every PA and DA token to all four F ranks in 2PA+2DA+4F",
    )
    parser.add_argument("--attention-ranks", type=int)
    parser.add_argument("--dp-width", type=int)
    parser.add_argument("--da-windows", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument(
        "--skew-dp",
        action="store_true",
        help="hold one rank of DP0 until each F has returned a full DP1 transaction",
    )
    args = parser.parse_args()
    width, experts = TRANSPORTS[args.transport]
    world = int(os.environ["WORLD_SIZE"])
    n = args.attention_ranks if args.attention_ranks is not None else world // 2
    ffn = world - n
    tp = args.dp_width or (1 if args.attention_topology == "mixed" else n)
    if not 0 < n < world or experts % ffn or not 1 <= tp <= n or n % tp:
        parser.error("invalid A/F split, DP width or expert partition")
    if args.skew_dp and (
        n != 2 * tp or tp < 2 or not (args.balanced or args.attention_topology == "da")
    ):
        parser.error(
            "the delayed-member test requires two multi-rank DPs and uniform routes"
        )
    args.repeats = 16 if tp % 2 else 8
    if args.balanced and (args.full_pa_round or args.attention_topology != "pa"):
        parser.error("--balanced requires pure PA without --full-pa-round")
    if (
        not args.balanced
        and args.attention_topology == "pa"
        and (n, ffn, tp) != (2, 2, 2)
    ):
        parser.error("use --balanced for a PA routing sweep")
    if args.attention_topology == "mixed":
        pa_dps = n // tp // 2 if args.num_pa_dps is None else args.num_pa_dps
        if not 0 < pa_dps < n // tp:
            parser.error("mixed test needs at least one DP in each role")
    elif args.num_pa_dps is not None:
        parser.error("--num-pa-dps requires mixed roles")
    if args.mixed_cross_ffn and (
        args.attention_topology != "mixed"
        or args.full_pa_round
        or (n, ffn, tp, pa_dps) != (4, 4, 1, 2)
    ):
        parser.error("--mixed-cross-ffn requires 2PA+2DA+4F, TP=1 and short PA")
    if args.full_pa_round and (n != 2 or ffn != 2):
        parser.error("the 32K full-round fixture uses 2A2F")
    if args.steps < 1 or args.warmup_steps < 0:
        parser.error("steps must be positive and warmup steps must be nonnegative")
    if args.full_pa_round and args.attention_topology != "mixed":
        parser.error("--full-pa-round requires the mixed topology")
    check_attention_step = args.check_attention_step
    batches = 2 if check_attention_step else 1
    rank = int(os.environ["RANK"])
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
    mode = args.attention_topology
    if mode == "mixed":
        attention = ("pa",) * (pa_dps * tp) + ("da",) * (n - pa_dps * tp)
    else:
        attention = (mode,) * n
    pd = attention[rank] if rank < n else "shared_ffn"
    da_mask = sum(1 << i for i, name in enumerate(attention) if name == "da")
    windows = DA_WINDOWS if mode == "mixed" else args.da_windows
    if mode != "da" and args.da_windows != 1:
        parser.error("--da-windows is for pure DA runs")
    if args.skew_dp and windows != 1:
        parser.error("use one window for the delayed DP fixture")
    role = "attention" if rank < n else "ffn"
    topology = AFDAsyncTopology(
        role, rank if rank < n else rank - n, rank, n, ffn, experts // ffn
    )
    startup = AsyncCAMGraphStartup(rank, n, world)
    if role == "ffn":
        startup.plan = FFNGraphPlan(
            signature="transport-check", layer_ids=LAYERS, requires_service_start=True
        )
    pa_comm_round_tokens = 128
    if args.full_pa_round:
        pa_comm_round_tokens = FULL_PA_ROWS
    elif args.balanced:
        pa_comm_round_tokens = args.repeats * experts * tp
    elif args.mixed_cross_ffn:
        pa_comm_round_tokens = CROSS_FFN_PA_ROWS * tp
    session = CamV2A5PDSession(
        startup,
        topology,
        width,
        TOPK,
        FULL_PA_ROWS if args.full_pa_round or args.balanced else DA_ROWS,
        tp,
        pd_role=pd,
        attention_topology=mode,
        num_pa_dps=args.num_pa_dps,
        dispatch_dtype=args.dispatch_dtype,
        pa_comm_round_tokens=pa_comm_round_tokens,
    )
    startup.initialize(
        store,
        session.signature_prefix + repr(session.allocation_signature("")),
        da_offer=(da_mask, windows if pd == "da" else 0) if da_mask else None,
    )
    session.initialize(str(device), "")
    assert session.da_window_count == windows
    identities = [set() for _ in range(8)]
    for path, owner in session._owners.items():
        audit = owner.audit()
        lanes = audit["ctp_channel_lane_plan"]
        peers = audit["ctp_channel_peer_plan"]
        opposite = sorted(p["rank"] for p in audit["opposite_role_peers"])
        assert set(lanes) == set(range(QUEUE_LANES))
        assert (
            len(lanes)
            == len(set(zip(lanes, peers, strict=True)))
            == audit["ctp_ready_queue_count"]
        )
        assert sorted(set(peers)) == opposite
        assert audit["network_layer"] in (0, 1)
        layer0 = audit["network_layer"] == 0
        endpoints = QUEUE_LANES * len(opposite) if layer0 else QUEUE_LANES
        assert audit["local_jetty_count"] == endpoints
        assert audit["dp_width"] == tp
        with torch.npu.stream(session.stream):
            channels = owner.audit_role_queues()
            assert len(channels) == len(lanes)
            if layer0:
                assert peers == [p for p in opposite for _ in range(QUEUE_LANES)]
                assert lanes == list(range(QUEUE_LANES)) * len(opposite)
                active = audit_layer0_queues(
                    session._arenas[path]["device_context"],
                    session.source_slots,
                    opposite,
                    channels,
                )
            else:
                active = torch.ops.afd_ascend.afd_ffn_queue_audit_v2(
                    session._arenas[path]["device_context"]
                ).cpu()
                assert torch.equal(channels[:, 1:8], active[lanes, 1:8]), (
                    "Channel did not share its assigned SQ/CQ"
                )
        for index in range(0 if layer0 else 1, 8):
            existing = identities[index]
            observed = set(active[:, index].tolist())
            assert 0 not in observed and len(observed) == endpoints
            assert not existing.intersection(observed), "PA/DA queues alias"
            existing.update(observed)
        emit(
            rank,
            role=path,
            registered_bytes=audit["arena_bytes"],
            source_slots=session.source_slots,
            source_mask=audit["role_source_mask"],
            network_layer=audit["network_layer"],
            endpoints=endpoints,
            channels=len(lanes),
            peers=sorted(set(peers)),
            dp_width=tp,
            queue_identities_match=True,
        )
    # DP tokens x 6 / 2 x 1.2, rounded up to the next multiple of 32.
    if not args.balanced and ffn == 2:
        assert session.pa_rows == (117984 if args.full_pa_round else 480)
    assert session.da_rows == (
        (
            (
                DA_ROWS * TOPK * da_mask.bit_count() * (2 if windows == 2 else 1)
                + experts // ffn * 31
                + 31
            )
            // 32
            * 32
        )
        if da_mask
        else 0
    )
    emit(
        rank,
        transport=args.transport,
        dispatch_dtype=args.dispatch_dtype,
        mixed_cross_ffn=args.mixed_cross_ffn,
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
        if args.skew_dp and rank == tp - 1:
            store.wait([f"returned/{peer}" for peer in range(n, world)])
        elif args.skew_dp and rank >= tp:
            store.wait(["partial"])
        run_attention(session, device, pd, rank, batches, args, profiler, store)
    else:
        run_ffn(session, device, rank, batches, args, profiler, store)
        session.finish_receiver()
    session.prepare_close(initialized=True)
    dist.destroy_process_group()
    emit(rank, clean_exit=True)


def run_attention(session, device, role, rank, batches, args, profiler, store):
    mode = args.attention_topology
    stages = (0,) if role == "pa" else range(session.da_window_count)
    pa_rows = FULL_PA_ROWS if args.full_pa_round else PA_ROWS
    if args.mixed_cross_ffn:
        pa_rows = CROSS_FFN_PA_ROWS
    elif mode == "pa":
        pa_rows = args.repeats * session.routed_experts if args.balanced else 65
    ready = []
    for batch in range(batches):
        for slot in stages:
            # With PA TP2, 129 tokens split into 65 and 64 valid rows.
            # Both ranks must publish the second round, including the empty tail.
            ctx, x, ids, w, n = inputs(
                device, role, slot, batch + rank, pa_rows, session, args
            )
            if mode == "pa" and not args.balanced:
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
            expected = (expected * 2).bfloat16()
            if args.balanced or args.mixed_cross_ffn:
                outgoing = expert_tag(ids.cpu()) * w.cpu().unsqueeze(-1)
                expected[:, :3] = outgoing.sum(dim=1).bfloat16()
            ready.append((ctx, x, ids, w, n, expected))
    # Make stale returns observable even on the last step or a reused DA slot.
    # Use the final columns so that F keeps the source tag alongside its expert tag.
    stamp_batches = os.getenv("AFD_CAM_V2_MESH") == "1" and not session.dispatch_fp8
    if stamp_batches:
        stamps = torch.tensor(
            [
                [
                    [[rank, step, batch, slot] for slot in stages]
                    for batch in range(batches)
                ]
                for step in range(args.steps + args.warmup_steps)
            ],
            dtype=torch.bfloat16,
        )
        device_stamps = stamps.to(device)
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
            padded_inputs = []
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
                        routes = ids.clone()
                        payload = x.clone()
                        if stamp_batches:
                            payload[:n, -4:] = device_stamps[step, batch, offset]
                            expected = expected.clone()
                            expected[:n, -4:] = stamps[step, batch, offset] * 2
                        session.dispatch(ctx, payload, routes, w.clone(), n)
                        if args.skew_dp and rank == 0 and not (step or batch or offset):
                            # Publish one member and prove it is already visible
                            # before releasing either rank of the other DP.
                            session.stream.synchronize()
                            store.set("partial", "1")
                        if n < len(ids):
                            padded_inputs.append((routes, ids))
                        inflight.append((ctx, expected))
                    for ctx, expected in reversed(inflight):
                        before = perf_counter_ns()
                        y = session.combine(ctx.metadata.stage_idx, ctx)
                        submit_us.append((perf_counter_ns() - before) / 1000)
                        outputs.append((batch, ctx, y.clone(), expected))
            step_submit_us = (perf_counter_ns() - begin) / 1000
            producer.wait_stream(consumer)
            for routes, original in padded_inputs:
                assert torch.equal(routes.cpu(), original.cpu())
            for batch, ctx, y, expected in outputs:
                actual = y.cpu()
                assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                if step >= args.warmup_steps:
                    emit(
                        rank,
                        step=step,
                        batch=batch,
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


def run_ffn(session, device, rank, batches, args, profiler, store):
    mode = args.attention_topology
    t = session.topology
    one_da = session.dp_width * (DA_ROWS // (32 * t.ffn_size)) * 32 * TOPK
    sizes = []
    if mode == "mixed" and not args.full_pa_round:
        pa_dps = (
            args.num_pa_dps
            if args.num_pa_dps is not None
            else t.attn_size // session.dp_width // 2
        )
        da_dps = t.attn_size // session.dp_width - pa_dps
        assert session.pa_rows != session.da_rows
        # Keep a ledger per complete DP. Arrival order and DA coalescing
        # can differ between F ranks without changing the output contract.
        if args.mixed_cross_ffn:
            # One aligned PA piece per DP on every F.
            assert session.pa_round_tokens == CROSS_FFN_PA_ROWS
            sizes = [CROSS_FFN_PA_ROWS * session.dp_width * TOPK // t.ffn_size]
        else:
            # Only F0 receives PA records. Every other F owes one empty
            # receipt per round. Split hot expert rows at the aligned budget.
            max_tokens = (session.pa_rows // TOPK // 32) * 32
            for start in range(0, PA_ROWS, session.pa_round_tokens):
                if rank != t.attn_size:
                    sizes.append(0)
                    continue
                valid = min(session.pa_round_tokens, PA_ROWS - start)
                tokens = valid * session.dp_width
                for begin in range(0, tokens, max_tokens):
                    end = min(max_tokens, tokens - begin)
                    sizes.append(((end + 31) // 32 * 32) * TOPK)
        pa_pieces = sizes * pa_dps
        sizes = pa_pieces + [one_da] * (DA_WINDOWS * da_dps)
    if args.balanced:
        sizes = [
            args.repeats * session.dp_width * session.topology.expert_per_rank * TOPK
        ] * (session.topology.attn_size // session.dp_width)
    elif args.full_pa_round:
        sizes = [1536] * DA_WINDOWS + [FULL_PA_ROWS * TOPK // 2]
    elif mode == "pa":
        sizes = [384, 384, 192] if rank == 2 else [0, 0]
    elif mode == "da":
        # DA may batch multiple whole DPs, but no fractional DP.
        sizes = [one_da] * (t.attn_size // session.dp_width * session.da_window_count)
    # Attention ranks may advance at different speeds, so a nominal FFN step
    # counts transactions and does not assert which request each came from.
    seen = []
    pa_seen = []
    da_seen = []
    remaining = 0
    if profiler is not None:
        profiler.start()
    try:
        for _ in range(args.steps + args.warmup_steps):
            remaining += batches * len(sizes)
            while remaining > 0:
                result = session.receive(wait=True)
                ctx = result.context
                state = ctx.states
                if args.skew_dp:
                    workspace = session._arenas[mode]["workspace"]
                    first = 9 * 1024**2
                    mask = workspace[first : first + 24].view(torch.int64)[1].item()
                    group = (1 << session.dp_width) - 1
                    assert mask in (
                        group,
                        group << session.dp_width,
                        group | group << session.dp_width,
                    )
                    if not seen:
                        assert mask == group << session.dp_width, mask
                    emit(rank, active_mask=mask, generation=state.transaction)
                used = int(state.device_group_list.sum().item())
                rows = len(result.hidden_states)
                assert rows in (session.pa_rows, session.da_rows) and used <= rows
                if args.balanced:
                    assert (
                        state.device_group_list.tolist()
                        == [args.repeats * session.dp_width * TOPK]
                        * session.topology.expert_per_rank
                    )
                if args.full_pa_round and rows == session.pa_rows:
                    assert (
                        state.device_group_list.tolist()
                        == [FULL_PA_ROWS * TOPK // session.routed_experts]
                        * session.topology.expert_per_rank
                    )
                layer = int(state.device_layer_index.item())
                is_da = mode == "da" or (mode == "mixed" and rows == session.da_rows)
                if is_da:
                    assert used > 0 and used % one_da == 0
                    if mode == "mixed" and not args.full_pa_round:
                        assert used // one_da <= da_dps
                    remaining -= used // one_da
                    da_seen.append((layer, used))
                else:
                    remaining -= 1
                    pa_seen.append((layer, used))
                if args.mixed_cross_ffn:
                    if not is_da:
                        assert used == pa_pieces[0]
                    expected_counts = [used // TOPK] * TOPK
                    expected_counts.extend([0] * (t.expert_per_rank - TOPK))
                    assert state.device_group_list.tolist() == expected_counts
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
                    output = torch.empty(
                        (rows, session.hidden), dtype=x.dtype, device=device
                    )
                    output[:used].copy_(x)
                if args.balanced or args.mixed_cross_ffn:
                    # Equal counts alone cannot detect a permutation of the
                    # experts. Mark rows by the actual F and local group.
                    local = session.topology.expert_per_rank
                    first = (rank - session.topology.attn_size) * local
                    groups = TOPK if args.mixed_cross_ffn else local
                    tags = expert_tag(torch.arange(first, first + groups))
                    tagged = tags.repeat_interleave(used // groups, dim=0)
                    output[:used, :3].copy_(tagged.to(device, dtype=output.dtype))
                session.send_ffn(output, ctx)
                if args.skew_dp and len(seen) == 1:
                    session.stream.synchronize()
                    store.set(f"returned/{rank}", "1")
            if profiler is not None:
                profiler.step()
    finally:
        if profiler is not None:
            profiler.stop()
    total_batches = batches * (args.steps + args.warmup_steps)
    assert remaining == 0
    if mode == "mixed" and not args.full_pa_round:
        assert sorted(pa_seen) == sorted(
            [(2, rows) for rows in pa_pieces] * total_batches
        )
        for slot in range(DA_WINDOWS):
            assert (
                sum(rows for layer, rows in da_seen if layer == slot)
                == one_da * da_dps * total_batches
            )
    elif mode == "da":
        assert sum(n for _, n, _ in seen) == sum(sizes) * total_batches
        for slot in range(session.da_window_count):
            assert sum(rows for layer, rows, _ in seen if layer == slot) == (
                sum(sizes) // session.da_window_count * total_batches
            )
    else:
        assert sorted(n for _, n, _ in seen) == sorted(sizes * total_batches), seen
        if mode == "mixed":
            expected = [(i, one_da) for i in range(DA_WINDOWS)]
            expected.extend((2, rows) for rows in sizes[DA_WINDOWS:])
            assert sorted((layer, n) for layer, n, _ in seen) == sorted(
                expected * total_batches
            )
        else:
            assert all(layer == 2 for layer, _, _ in seen)
    emit(rank, finished=seen)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
