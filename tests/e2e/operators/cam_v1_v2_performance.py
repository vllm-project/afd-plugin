# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Time Ascend 950 V1 and V2 on the same BF16 dispatch and expert results.

Run both arms with the same physical device list via torchrun. The host Store
holds DR until all DS have completed, and CR until all CS have drained. Collect
device task durations with msprof. Store, Poll/Scheduler, reference checks,
and output preparation run outside the four operator samples.
"""

import argparse
import faulthandler
import hashlib
import json
import os
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import native_afd_dispatch_round as fixture
import numpy as np
from native_afd_dispatch_recv import (
    ACTIVE_EXPERTS,
    ALIGNMENT,
    CAPACITY,
    HIDDEN,
    STORAGE_EXPERTS,
    TOPK,
)


def fixed_activation(tokens, source):
    hidden = np.arange(HIDDEN)
    # Match the existing Native fixture without importing the separate DeepEP
    # benchmark package. The older V1 owner does not provide flush_l2_cache.
    values = ((tokens[:, None] % 37) * 5 + 7 * source + hidden % 257 - 128) / 64
    return values.astype(np.float32)


def fixed_inputs(torch, phase, rank, ranks, device):
    tokens = np.arange(phase.tokens_per_attention[rank])
    x = torch.from_numpy(fixed_activation(tokens, rank)).bfloat16().to(device)
    topk = torch.from_numpy(fixture.expert_routes(tokens, rank, ranks, phase)).to(
        device
    )
    weights = torch.from_numpy(
        fixture.route_weights(tokens, np.full(tokens.size, rank), phase)
    ).to(device)
    sf = torch.zeros((1, 1), dtype=torch.int16, device=device)
    return x, sf, topk, weights


def emit(event, rank, **fields):
    os.write(1, (json.dumps({"event": event, "rank": rank, **fields}) + "\n").encode())


def check_return(torch, x, weights, rows):
    golden = weights.sum(dim=1, keepdim=True).bfloat16().expand(rows, HIDDEN)
    torch.testing.assert_close(x[:rows], golden, atol=0, rtol=0)


def check_v2_receive(torch, result, prefixes, phase, expected, ranks, rank):
    x, _, weights, metadata = result
    for actual, golden in zip(
        prefixes, (expected.rank_prefix, expected.expert_prefix), strict=True
    ):
        np.testing.assert_array_equal(actual.cpu().numpy(), golden)
    rows, records, sources, tokens, route_weights = fixture.landed_rows(
        phase, expected, ranks, rank, metadata[: expected.record_ids.size].cpu().numpy()
    )
    host_weights = weights[: expected.physical_rows].cpu().numpy()
    np.testing.assert_array_equal(host_weights[rows], route_weights)
    np.testing.assert_array_equal(host_weights[expected.padding], 0)
    for source in range(ranks // 2):
        selection = np.flatnonzero(sources[records] == source)
        for begin in range(0, len(selection), fixture.PAYLOAD_CHUNK):
            piece = selection[begin : begin + fixture.PAYLOAD_CHUNK]
            index = torch.from_numpy(rows[piece].astype(np.int64)).to(x.device)
            golden = torch.from_numpy(
                fixed_activation(tokens[records[piece]], source)
            ).bfloat16()
            torch.testing.assert_close(x[index].cpu(), golden, atol=0, rtol=0)


def run_v2(torch, args, control, store, rank, ranks, device, phases):
    source = rank < ranks // 2
    module = fixture.import_extension(args.extension)
    owner = module.CamV2Owner.create(
        store, args.session, rank, ranks, False, args.timeout
    )
    owner.wait_peer_ready(store)
    identity = owner.audit()
    assert (
        identity["network_layer"] == 1
        and identity["physical_device"] == args.devices[rank]
    )
    arena = owner.tensors()
    owner_fields = (
        "network_layer",
        "physical_device",
        "capacity",
        "local_jetty_count",
        "arena_bytes",
    )
    emit(
        "paired_owner",
        rank,
        arm="v2",
        identity={key: identity[key] for key in owner_fields},
    )
    phases = [replace(phase, capacity=identity["capacity"]) for phase in phases]
    tokens = args.tokens
    stream = torch.npu.current_stream()
    first = phases[0]
    if source:
        x, sf, topk, weights = fixed_inputs(torch, first, rank, ranks, device)
        operands = x, sf, topk, weights
    else:
        counts = fixture.expected_recv(first, ranks, rank)
        row_capacity = ranks // 2 * first.capacity * TOPK + STORAGE_EXPERTS // ranks * (
            ALIGNMENT - 1
        )
        expert_y = torch.empty(
            (row_capacity, HIDDEN), dtype=torch.bfloat16, device=device
        )
        prefixes = (
            torch.empty(ranks, dtype=torch.int32, device=device),
            torch.empty(STORAGE_EXPERTS // ranks, dtype=torch.int32, device=device),
        )
    copy = fixture.device_to_host_copy()
    ffn = tuple(range(ranks // 2, ranks))
    attention = tuple(range(ranks // 2))
    for i, phase in enumerate(phases):
        verify = i in (0, len(phases) - 1)
        if source:
            buffers = fixture.submit_send(
                torch, arena, operands, ranks, rank, tokens, phase.generation
            )
            stream.synchronize()
            assert not owner.last_error()
            control.put(phase, rank, "sent")
            control.wait(phase, ffn, "returned")
            fixture.trace_input_ready(
                copy, arena, phase, rank, ranks, "CR", returning=True
            )
            out, returned_weights = fixture.submit_combine_recv(
                torch, arena, phase, topk, ranks, rank, local_ready=True
            )
            stream.synchronize()
            assert not owner.last_error()
            if verify:
                check_return(torch, out, weights, tokens)
                torch.testing.assert_close(returned_weights, weights, atol=0, rtol=0)
            del buffers, out, returned_weights
            control.put(phase, rank, "retired")
        else:
            control.wait(phase, attention, "sent")
            fixture.trace_input_ready(copy, arena, phase, rank, ranks, "DR")
            result = fixture.submit_recv(
                torch, arena, prefixes, ranks, rank, row_capacity, False, phase
            )
            stream.synchronize()
            assert not owner.last_error()
            if verify:
                check_v2_receive(torch, result, prefixes, phase, counts, ranks, rank)
            # V1 sends BF16 ones per route and applies the weights in CR.
            # V2 receives the same ones after the BF16 preweight step.
            valid_y = expert_y[: counts.physical_rows]
            valid_y.copy_(
                result[2][: counts.physical_rows]
                .bfloat16()
                .unsqueeze(1)
                .expand_as(valid_y)
            )
            sent = fixture.submit_combine_send(
                torch,
                arena,
                phase,
                (expert_y, result[2], result[3], prefixes[0]),
                ranks,
                rank,
            )
            stream.synchronize()
            assert not owner.last_error()
            del result, sent
            control.put(phase, rank, "returned")
            control.wait(phase, attention, "retired")
        emit("paired_sample", rank, arm="v2", iteration=i, oracle_checked=verify)
    arena.clear()
    owner.close(store)


def run_v1(torch, dist, args, rank, ranks, device, phases):
    import deep_ep
    from deep_ep.utils.envs import get_hccl_group_name

    from afd_plugin.compat.npu.ops import ensure_afd_async_ops_available
    from afd_plugin.connectors.metadata import AFDTransferContext, AFDTransferMetadata
    from afd_plugin.connectors.npu.async_cam import AFDAsyncTopology
    from afd_plugin.connectors.npu.async_cam_runtime import registered_buffer_session
    from afd_plugin.connectors.npu.async_cam_runtime.async_cam_startup import (
        AsyncCAMGraphStartup,
        FFNGraphPlan,
    )

    ensure_afd_async_ops_available()
    source_count = ranks // 2
    source = rank < source_count
    topology = AFDAsyncTopology(
        "attention" if source else "ffn",
        rank % source_count,
        rank,
        source_count,
        source_count,
        ACTIVE_EXPERTS // source_count,
    )
    startup = AsyncCAMGraphStartup(rank, source_count, ranks)
    startup.plan = FFNGraphPlan(signature="paired-cam-v1-v2", layer_ids=(1,))
    startup.initialize(dist.distributed_c10d._get_default_store(), "paired-cam-v1-v2")
    emit("paired_startup", rank, arm="v1", step="framework_negotiated")
    expected = [
        fixture.expected_recv(phases[0], ranks, f).physical_rows
        for f in range(source_count, ranks)
    ]
    capacity = max(
        args.tokens,
        int(fixture.align_up((max(expected) + source_count - 1) // source_count)),
    )
    # Compare both stock V1 and equal AIV budgets without patching the kernel.
    # The isolated torchrun worker owns this setting for its one session.
    if args.v1_cores is not None:
        registered_buffer_session._AIV_CORES = args.v1_cores
    # Treat the A ranks as members of the same DP so DR sees a single transaction.
    session = registered_buffer_session.RegisteredBufferSession(
        startup, topology, HIDDEN, TOPK, capacity, source_count, capacity * source_count
    )
    group = get_hccl_group_name(dist.distributed_c10d._get_default_group(), rank)
    emit("paired_startup", rank, arm="v1", step="hccl_group_ready")
    session.initialize(str(device), group)
    with Path(deep_ep._C.__file__).open("rb") as owner_binary:
        owner_sha = hashlib.file_digest(owner_binary, "sha256").hexdigest()
    emit("paired_owner", rank, arm="v1", cfg=session.cfg, owner_sha256=owner_sha)
    if source:
        x, _, topk, weights = fixed_inputs(torch, phases[0], rank, ranks, device)
        # V1 uses expert IDs 0..255. V2 reserves that range for the A ranks.
        topk = topk - ACTIVE_EXPERTS
    for i, _phase in enumerate(phases):
        verify = i in (0, len(phases) - 1)
        if source:
            context = AFDTransferContext(AFDTransferMetadata(1, i % 2, [args.tokens]))
            session.dispatch(context, x, topk, weights, args.tokens)
            session._check_dispatch_status(session.pending)
        # DS has synchronized and verified status on every A.
        dist.barrier()
        if not source:
            payload = session.receive(wait=False)
            assert payload is not None
            assert payload.hidden_states.shape == (
                expected[rank - source_count],
                HIDDEN,
            )
            result = session.result_buffer(payload.context)
            result.fill_(1)
            session.send_ffn(result, payload.context)
            torch.npu.synchronize()
            assert not session.continuation
        # CS completion and remote publication precede every CR launch.
        dist.barrier()
        if source:
            out = session.combine(i % 2, context)
            if verify:
                check_return(torch, out, weights, args.tokens)
            assert session.pending is None
        torch.npu.synchronize()
        dist.barrier()
        emit("paired_sample", rank, arm="v1", iteration=i, oracle_checked=verify)
    session.prepare_close(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("v1", "v2"), required=True)
    parser.add_argument("--tokens", type=int, choices=(32, 2048), required=True)
    parser.add_argument(
        "--devices", type=lambda s: [int(dev) for dev in s.split(",")], required=True
    )
    parser.add_argument("--session", required=True)
    parser.add_argument("--extension", type=Path)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--v1-cores", type=int, choices=(32, 64))
    args = parser.parse_args()
    if os.environ.get("AFD_BENCH_DIAGNOSTIC") == "1":
        faulthandler.dump_traceback_later(90, repeat=True)
    if (
        args.warmup < 0
        or args.samples < 1
        or len(set(args.devices)) not in (4, 8)
        or len(set(args.devices)) != len(args.devices)
    ):
        parser.error("require 4 or 8 distinct devices and positive sample count")
    if args.arm == "v2" and args.extension is None:
        parser.error("the V2 arm requires the tested extension path")
    if args.arm != "v1" and args.v1_cores is not None:
        parser.error("--v1-cores applies only to the V1 arm")

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401 -- register the NPU and HCCL backends

    rank, ranks = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    assert len(args.devices) == ranks and os.environ["EP_HCCL_NET_LAYER"] == "1"
    torch.npu.set_device(rank)
    _, actual = fixture.actual_device()
    assert actual == args.devices[rank]
    device = torch.device(f"npu:{rank}")
    dist.init_process_group(
        "hccl" if args.arm == "v1" else "gloo", timeout=timedelta(seconds=args.timeout)
    )
    store = dist.distributed_c10d._get_default_store()
    control = fixture.RoundStore(store, args.session, timedelta(seconds=args.timeout))
    phase = replace(
        fixture.full_round(ranks, CAPACITY),
        tokens_per_attention=(args.tokens,) * (ranks // 2),
    )
    phases = [
        replace(phase, generation=i + 1) for i in range(1 + args.warmup + args.samples)
    ]
    input_hash = hashlib.sha256()
    for source in range(ranks // 2):
        tokens = np.arange(args.tokens)
        input_hash.update(fixed_activation(tokens, source).tobytes())
        input_hash.update(fixture.expert_routes(tokens, source, ranks, phase).tobytes())
        input_hash.update(
            fixture.route_weights(tokens, np.full(args.tokens, source), phase).tobytes()
        )
    emit(
        "paired_protocol",
        rank,
        arm=args.arm,
        device=actual,
        input_routing_sha256=input_hash.hexdigest(),
        layer=1,
        tokens=args.tokens,
        warmup=args.warmup,
        samples=args.samples,
        hidden=HIDDEN,
    )
    with torch.inference_mode():
        if args.arm == "v1":
            run_v1(torch, dist, args, rank, ranks, device, phases)
        else:
            run_v2(torch, args, control, store, rank, ranks, device, phases)
    dist.destroy_process_group()
    emit("paired_pass", rank, arm=args.arm)


if __name__ == "__main__":
    main()
