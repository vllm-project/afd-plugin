# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Measure Poll and reference scheduling with DA window 0 ready."""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from time import monotonic

from cam_v2_role_windows import finish_source, import_extension, post, source_inputs
from native_afd_dispatch_recv import ACTIVE_EXPERTS, TOPK, experts_on_ffn

DA_ROWS = 8192
GENERATION_BASE = 8192
DEPARTURE_WORDS = 7
DA_PHASE = 2


def expected_rows(rank, sources, tokens, spread, generation, layer):
    width = ACTIVE_EXPERTS // sources
    result = []
    for src in range(sources):
        counts = [0] * width
        for t in range(rank - sources, tokens, sources):
            start = ((t // sources) * TOPK + src * 13) if spread else 0
            for k in range(TOPK):
                counts[(start + k) % width] += 1
        for e, n in enumerate(counts):
            if n:
                result.append(
                    [
                        generation,
                        e,
                        layer,
                        n,
                        0,
                        src,
                        0,
                        0,
                        0,
                        0,
                        0,
                        src + sources + 1,
                        2,
                        0,
                    ]
                )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    rank, local, world = (
        int(os.environ[name]) for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    )
    assert rank == local and world in (4, 8)
    torch.npu.set_device(local)
    device = torch.device(f"npu:{local}")
    ext = import_extension(args.extension)
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    store = dist.distributed_c10d._get_default_store()
    sources = world // 2
    mask = (1 << sources) - 1
    owner = ext.CamV2Owner.create(
        store, args.session, rank, world, False, 80, False, 1, 1, False, 0, mask, False
    )
    owner.wait_peer_ready(store)
    assert owner.audit()["network_layer"] == 1
    arena = owner.tensors()
    ops = torch.ops.afd_ascend
    comm = torch.ops.afd_async_op_lib
    is_a = rank < sources
    for index, (tokens, spread) in enumerate(
        ((32, False), (32, True), (512, True), (512, False))
    ):
        if is_a:
            operands = source_inputs(torch, device, rank, tokens, 3, world)
            if spread:
                x, _, weights = operands
                routes = [
                    [
                        (t % sources) * (ACTIVE_EXPERTS // sources)
                        + ((t // sources) * TOPK + rank * 13 + k)
                        % (ACTIVE_EXPERTS // sources)
                        for k in range(TOPK)
                    ]
                    for t in range(tokens)
                ]
                operands = (
                    x,
                    torch.tensor(routes, dtype=torch.int64, device=device),
                    weights,
                )
        else:
            timestamps = torch.zeros(128, dtype=torch.int64, device=device)
            rank_prefix = torch.empty(world, dtype=torch.int32, device=device)
            expert_prefix = torch.empty(
                experts_on_ffn(world), dtype=torch.int32, device=device
            )
        dist.barrier()
        for iteration in range(args.warmup + args.samples):
            generation = (
                GENERATION_BASE + index * (args.warmup + args.samples) + iteration
            )
            layer = iteration % 2
            if is_a:
                scratch = post(
                    torch, arena, operands, rank, world, generation, layer, 0
                )
                finish_source(torch, arena, operands, rank, world, generation, 0)
                del scratch
                continue
            control, workspace = arena["control"], arena["workspace"]
            deadline = monotonic() + 55
            while True:
                ready = ops.afd_ffn_poll_v2(control, world).tolist()[:sources]
                if all(epoch == generation for epoch in ready):
                    break
                if monotonic() >= deadline:
                    raise TimeoutError((rank, generation, ready))
            observation = ops.cam_afd_ffn_poll_timestamp_v2(
                control,
                workspace,
                control,
                workspace,
                timestamps,
                world,
                0,
                mask,
                2,
            )
            departures, pick = ops.cam_afd_ffn_reference_scheduler_v2(
                workspace,
                workspace,
                observation,
                world,
                0,
                mask,
                2,
                DA_ROWS,
            )
            x, _, weights, meta = comm.afd_async_dispatch_recv_arch35_v2(
                arena["buffer"],
                workspace,
                rank_prefix,
                expert_prefix,
                arena["device_context"],
                control,
                None,
                world,
                rank,
                DA_ROWS,
                False,
                3,
            )
            reply = comm.afd_async_combine_send_arch35_v2(
                x,
                weights,
                meta,
                rank_prefix,
                arena["buffer"],
                workspace,
                arena["device_context"],
                arena["return_control"],
                world,
                rank,
                3,
            )
            torch.npu.synchronize()
            code = owner.last_error()
            if code:
                raise RuntimeError(
                    (
                        rank,
                        generation,
                        tokens,
                        spread,
                        code,
                        hex(code),
                        pick.tolist(),
                        observation[:16].tolist(),
                    )
                )
            assert pick.tolist() == [generation, mask, 1, layer, 1], (
                rank,
                pick.tolist(),
            )
            expected = expected_rows(rank, sources, tokens, spread, generation, layer)
            words = (
                observation.view(torch.int64)
                .flatten()[: 144 + len(expected) * 14]
                .tolist()
            )
            nrows = words[8] & 0xFFFFFFFF
            assert nrows == len(expected), (rank, nrows, len(expected))
            # The consumer owns exactly this prefix. Unpublished entries
            # may be scratch until the next transaction.
            packed = departures.tolist()
            assert packed[-1] == nrows, (rank, packed[-1], nrows)
            for i, row in enumerate(expected):
                received = words[144 + 14 * i : 158 + 14 * i]
                assert received == row, (rank, i, received, row)
                begin = i * DEPARTURE_WORDS
                entry = packed[begin : begin + DEPARTURE_WORDS]
                assert entry == [
                    generation,
                    row[1] | (layer << 16) | (row[3] << 32),
                    row[5],
                    0,
                    0,
                    0,
                    row[11] | (DA_PHASE << 16),
                ], (rank, i, entry)
            for lane in range(sources, 2 * sources):
                base = 16 + 8 * lane
                assert (
                    words[base] == generation
                    and words[base + 1]
                    and words[base + 2] == layer
                )
            del reply
        print(
            json.dumps(
                {
                    "rank": rank,
                    "event": "case-pass",
                    "tokens": tokens,
                    "spread": spread,
                    "samples": args.samples,
                    "warmup": args.warmup,
                    "ranks": world,
                    "ready_checked": True,
                    "rows": 0 if is_a else nrows,
                }
            ),
            flush=True,
        )
    dist.barrier()
    torch.npu.synchronize()
    if not is_a:
        del control, workspace
    arena.clear()
    owner.close(store)
    dist.destroy_process_group()
    print(json.dumps({"rank": rank, "event": "ready-perf-pass"}), flush=True)


if __name__ == "__main__":
    main()
