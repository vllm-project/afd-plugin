# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# Description: Execute the bundled A5 Mega operator chain without a model service.
# Create: 2026-12-01
# Note: Launch standalone precision and timing directly with torchrun.
# History: 2026-12-01 create
"""Shared precision/performance runner; --dry-run needs only standard Python."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import statistics
import subprocess
import time
from collections import Counter
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

from tests.npu import mega_reference

if TYPE_CHECKING:
    import torch

    from afd_plugin.connectors.npu.async_mega.ops import AsyncMegaBuffer

MERGE_PATTERNS = ("same-dp", "cross-dp", "both", "mixed-layer")


def arguments(performance: bool) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention-ranks", type=int, default=4)
    parser.add_argument("--ffn-ranks", type=int, default=4)
    parser.add_argument(
        "--tp", type=int, default=1, help="Attention ranks per DP (CP width)"
    )
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--intermediate", type=int, default=2304)
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--weight-precision", choices=("mxfp4",), default="mxfp4")
    parser.add_argument("--routing", choices=("random", "hotspot"), default="random")
    parser.add_argument("--uneven", action="store_true")
    parser.add_argument(
        "--empty-member",
        action="store_true",
        help="TP member 1 sends zero rows; requires TP >= 2",
    )
    parser.add_argument("--seed", type=int, default=603)
    parser.add_argument("--clamp", type=float, default=10.0)
    parser.add_argument("--relative-l2", type=float, default=0.01)
    parser.add_argument("--peak-error", type=float, default=0.02)
    parser.add_argument("--atol", type=float, default=0.001)
    parser.add_argument("--iterations", type=int, default=30 if performance else 97)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument(
        "--reference-tokens",
        type=int,
        default=32,
        help="Performance preflight rows per rank; precision checks all rows",
    )
    parser.add_argument("--timeout-seconds", type=int, default=600)
    parser.add_argument("--output", type=Path, default=Path("mega-results"))
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Export a separate per-rank torch_npu trace; timings are diagnostic",
    )
    parser.add_argument(
        "--check-merge",
        action="store_true",
        help="CP1 precision only. Check dual-slot, cross-DP and mixed-layer claims.",
    )
    parser.add_argument(
        "--check-reinit",
        action="store_true",
        help="Reuse the Store with changed settings and one delayed peer.",
    )
    parser.add_argument(
        "--check-idle",
        action="store_true",
        help="Hold A1's first publication until each F reports an idle return.",
    )
    parser.add_argument(
        "--check-routing",
        action="store_true",
        help="Compare one uneven CP1 round with the original routing path.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.check_routing and (
        performance
        or args.tp != 1
        or not args.uneven
        or args.iterations != 1
        or args.check_idle
        or args.check_merge
        or args.check_reinit
        or args.trace
    ):
        parser.error(
            "--check-routing requires CP1 precision, --uneven and --iterations 1"
        )
    valid = (
        (args.attention_ranks, args.ffn_ranks) == (4, 4)
        and args.tp in (1, 2, 4)
        and (
            not args.check_merge
            or (
                not performance
                and args.tp == 1
                and args.layers >= 2
                and args.iterations >= len(MERGE_PATTERNS)
            )
        )
        and not (args.check_idle and args.check_merge)
        and 0 < args.tokens <= args.capacity
        and args.layers >= 1
        and args.hidden > 0
        and args.hidden % 512 == 0
        and args.intermediate >= 512
        and args.intermediate % 256 == 0
        and 0 < args.experts <= 512
        and args.experts % 64 == 0
        and 0 < args.top_k <= 32
        and args.iterations > 0
        and args.warmup >= 0
        and args.reference_tokens > 0
        and (not args.empty_member or args.tp >= 2)
        and args.timeout_seconds > 0
        and all(
            math.isfinite(v) and v > 0
            for v in (args.clamp, args.relative_l2, args.peak_error, args.atol)
        )
    )
    if not valid:
        parser.error("invalid geometry, topology, iteration count or error budget")
    return args


def summarize(samples: list[float]) -> dict[str, float | int]:
    ordered = sorted(samples)
    return {
        "count": len(ordered),
        "mean_ms": statistics.fmean(ordered),
        "median_ms": statistics.median(ordered),
        "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }


def weight_bank(args: argparse.Namespace, rank: int) -> list:
    import torch

    from afd_plugin.connectors.npu.async_mega import ops

    shared = rank < args.attention_ranks
    local = 1 if shared else args.experts // args.ffn_ranks
    first = -1 if shared else (rank - args.attention_ranks) * local
    bank = []
    for layer in range(args.layers):
        pair = []
        for column, (n, k) in enumerate(
            ((2 * args.intermediate, args.hidden), (args.hidden, args.intermediate))
        ):
            parts, scales = [], []
            for expert in range(first, first + local):
                stored, scale, _ = mega_reference.expert_weight(
                    seed=args.seed,
                    layer=layer,
                    expert=expert,
                    projection=column + 1,
                    rows=n,
                    columns=k,
                    precision="mxfp8" if shared else args.weight_precision,
                    decode=False,
                )
                parts.append(stored)
                scales.append(scale)
            data = parts[0] if shared else torch.stack(parts).view(torch.int8)
            sf = scales[0] if shared else torch.stack(scales)
            pair.append((data, sf.view(torch.int16).squeeze(-1)))
        l1, l2 = ops.transform_weights_for_mega_moe(*pair)
        bank.append(tuple((w.to("npu"), sf.to("npu")) for w, sf in (l1, l2)))
    return bank


def token_count(args: argparse.Namespace, rank: int) -> int:
    if args.empty_member and rank % args.tp == 1:
        return 0
    return max(1, args.tokens - rank % 7) if args.uneven else args.tokens


def prepare_input(
    args: argparse.Namespace, buffer: AsyncMegaBuffer, iteration: int, slot: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    rank = buffer.rank
    cpu_input = mega_reference.request(
        seed=args.seed,
        rank=rank,
        iteration=iteration,
        tokens=token_count(args, rank),
        hidden=args.hidden,
        experts=args.experts,
        top_k=args.top_k,
        routing=args.routing,
    )
    # The DG send operator consumes a populated MXFP8 slot.
    x, ids, scores = cpu_input
    data, sf = mega_reference.mxfp8(x)
    device_input = buffer.acquire(slot, len(x))
    sf = sf.reshape(len(x), args.hidden // 32).view(torch.int16)
    for dst, src in zip(device_input, (data, sf, ids.long(), scores), strict=True):
        dst.copy_(src.to("npu"))
    return cpu_input


def check_output(
    args: argparse.Namespace,
    cpu_input: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    layer: int,
    performance: bool,
) -> dict:
    item: dict = {}
    count = (
        min(args.reference_tokens, output.shape[0]) if performance else output.shape[0]
    )
    inputs = tuple(value[:count] for value in cpu_input)
    expected, fp32_reference = mega_reference.references(
        *inputs,
        seed=args.seed,
        layer=layer,
        hidden=args.hidden,
        intermediate=args.intermediate,
        precision=args.weight_precision,
        clamp=args.clamp,
    )
    actual = output[:count].cpu()
    item["accuracy"] = mega_reference.compare(
        actual,
        expected,
        relative_l2=args.relative_l2,
        peak_error=args.peak_error,
        atol=args.atol,
    )
    item["quantization_loss_vs_fp32"] = mega_reference.error_metrics(
        expected, fp32_reference
    )
    item["total_error_vs_fp32"] = mega_reference.error_metrics(actual, fp32_reference)
    item["checked_rows"] = count
    return item


def check_claims(
    published: list[list[int]], claims: list[list[list[int]]], owner: int, limit: int
) -> None:
    # Each publication carries one independent route count per F after
    # (generation, physical lane, layer, rows). Claim order is owner-local.
    expected = [row[:4] + [row[4 + owner]] for row in published]
    actual = [row for claim in claims for row in claim]
    if sorted(expected) != sorted(actual):
        raise ValueError(f"F{owner} expected {expected}, claimed {claims}")
    remaining = Counter(row[2] for row in expected)
    for claim in claims:
        if not claim or len({row[2] for row in claim}) != 1:
            raise ValueError(f"F{owner} idle or mixed-layer claim {claim}")
        layer = claim[0][2]
        if len(claim) != min(limit, remaining[layer]):
            raise ValueError(f"F{owner} partial claim {claim}, remaining={remaining}")
        remaining[layer] -= len(claim)


def merge_round(
    args: argparse.Namespace, buffer: AsyncMegaBuffer, iteration: int
) -> dict:
    """Publish all inputs before claiming to test deterministic membership."""
    import torch
    import torch.distributed as dist

    from afd_plugin.connectors.npu.async_mega import ops
    from afd_plugin.connectors.npu.async_mega.ops.mega.async_mega import (
        RECEIPT_WORDS,
        SLOTS,
    )

    rank = buffer.rank
    pattern = MERGE_PATTERNS[iteration % len(MERGE_PATTERNS)]
    pending = []
    posts = []
    if rank < args.attention_ranks and (pattern != "same-dp" or rank == 0):
        for slot in range(1 if pattern == "cross-dp" else SLOTS):
            layer = (
                iteration + (slot if pattern == "mixed-layer" else 0)
            ) % args.layers
            inputs = prepare_input(args, buffer, iteration * SLOTS + slot, slot)
            ticket = ops.async_attn_send(buffer, slot, layer)
            pending.append((ticket, inputs))
            owners = inputs[1].long().flatten() // (args.experts // args.ffn_ranks)
            counts = torch.bincount(owners, minlength=args.ffn_ranks).tolist()
            posts.append(
                [ticket.generation, rank * SLOTS + slot, layer, ticket.rows, *counts]
            )
    torch.npu.synchronize()
    world = dist.get_world_size()
    gathered: list[list[list[int]]] = [[] for _ in range(world)]
    dist.all_gather_object(gathered, posts)
    published = [row for group in gathered for row in group]
    per_layer = Counter(row[2] for row in published)
    calls = sum(math.ceil(n / buffer.merge_limit) for n in per_layer.values())
    claims = []
    if rank >= args.attention_ranks:
        receipts = torch.empty(
            (calls, buffer.merge_capacity, RECEIPT_WORDS),
            device="npu",
            dtype=torch.int32,
        )
        for receipt in receipts:
            ops.async_mega_ffn(buffer, receipt)
        claims = [
            [row for row in group if any(row)] for group in receipts.cpu().tolist()
        ]
        check_claims(published, claims, rank - args.attention_ranks, buffer.merge_limit)
    # Don't start a blocking Recv until all owners checked their receipts.
    dist.barrier()
    slots = []
    for ticket, inputs in pending:
        output = ops.async_attn_recv(buffer, ticket)
        slots.append(
            dict(
                slot=ticket.slot,
                layer=ticket.layer,
                **check_output(args, inputs, output, ticket.layer, False),
            )
        )
    reports: list[dict] = [{} for _ in range(world)]
    dist.all_gather_object(reports, dict(rank=rank, slots=slots, claims=claims))
    passed = all(
        slot["accuracy"]["passed"] for report in reports for slot in report["slots"]
    )
    return dict(
        phase="precision",
        pattern=pattern,
        iteration=iteration,
        ranks=reports,
        passed=passed,
        published=published,
    )


def direct_control(
    args: argparse.Namespace, group: torch.distributed.ProcessGroup, bank: list
) -> torch.Tensor | None:
    """Replay the same layer, weights and seeds through the original transport."""
    import torch
    import torch.distributed as dist

    from afd_plugin.connectors.npu.async_mega import ops

    with patch.dict(
        os.environ,
        {
            "AFD_DG_MERGE_LIMIT": "1",
            "AFD_DG_DISPATCH_TRANSPORT": "mte",
            "AFD_DG_DISPATCH_MESH_AIVS": "auto",
            "AFD_DG_DISPATCH_P1_AIVS": "0",
            "AFD_DG_COMBINE_TRANSPORT": "urma",
            "AFD_DG_COMBINE_MESH_AIVS": "0",
            "AFD_DG_COMBINE_P1_AIVS": "0",
            "AFD_DG_SEND_BUCKET": "0",
            "AFD_DG_EARLY_REDUCE": "0",
        },
    ):
        control = ops.AsyncMegaBuffer(
            group,
            shape=ops.MegaShape(
                args.hidden, args.intermediate, args.experts, args.top_k
            ),
            clamp=args.clamp,
        )
        ops.precompile_async(arch=3510, shape=control.shape)
    control.bind_weights(bank)
    attention = control.rank < args.attention_ranks
    if attention:
        prepare_input(args, control, 0, 0)
        ticket = ops.async_attn_send(control, 0, 0)
    # All four Sends must be visible for the four limit-one claims on each F.
    torch.npu.synchronize()
    dist.barrier()
    result = None
    if attention:
        result = ops.async_attn_recv(control, ticket).cpu()
    else:
        for _ in range(args.attention_ranks):
            ops.async_mega_ffn(control)
    control.finish()
    return result


def run(performance: bool) -> int:
    args = arguments(performance)
    config = vars(args) | {"output": str(args.output), "performance": performance}
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return 0
    import torch
    import torch.distributed as dist
    import torch_npu

    from afd_plugin.connectors.npu.async_mega import ops
    from afd_plugin.connectors.npu.async_mega.ops.mega.async_mega import (
        CAPACITY,
        MAX_LAYERS,
        RECEIPT_WORDS,
    )

    limit = ops._C._async_merge_capacity if args.check_merge else 1
    os.environ.setdefault("AFD_DG_MERGE_LIMIT", str(limit))
    shape = ops.MegaShape(args.hidden, args.intermediate, args.experts, args.top_k)
    if args.layers > MAX_LAYERS:
        raise ValueError("Requested layer count exceeds the ticket encoding")
    if args.capacity > CAPACITY:
        raise ValueError("Requested capacity exceeds the built A-slot row limit")
    config.update(merge_limit=limit, transport=ops.selected_transport(None))

    rank = int(os.environ["RANK"])
    world = args.attention_ranks + args.ffn_ranks
    if int(os.environ["WORLD_SIZE"]) != world:
        raise ValueError(f"torchrun requires {world} processes")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    if "950" not in torch.npu.get_device_name():
        raise RuntimeError("Mega qualification requires Ascend 950 (A5)")
    torch.set_num_threads(1)
    # Host control stays on Gloo: no barrier or report collective is enqueued
    # behind a device kernel waiting for another role's published input.
    timeout = timedelta(seconds=args.timeout_seconds)
    dist.init_process_group("gloo", timeout=timeout)
    group = dist.new_group(list(range(world)), backend="hccl", timeout=timeout)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    store = None
    bank = None
    control_output = None
    if args.check_routing:
        threshold = ops._C._async_send_bucket_min_tokens
        if args.tokens != threshold + 1:
            raise ValueError(f"--check-routing needs --tokens {threshold + 1}")
        bank = weight_bank(args, rank)
        control_output = direct_control(args, group, bank)
        dist.barrier()
    if args.check_reinit:
        store = dist.PrefixStore("reinit", dist.distributed_c10d._get_default_store())
        first = ops.AsyncMegaBuffer(group, shape=shape, union_store=store, clamp=0.0)
        bank = weight_bank(args, rank)
        first.bind_weights(bank)
        first.finish()
        del first
        dist.barrier()
        if rank == world - 1:
            # Make rank zero publish the new settings before the last rank joins.
            store.wait(["dg/2/config/0"], timeout)
    buffer = ops.AsyncMegaBuffer(
        group,
        shape=shape,
        attn_ranks_per_dp=args.tp,
        clamp=args.clamp,
        union_store=store,
    )
    if args.check_routing and not (
        buffer.options.bucket
        and buffer.options.early_reduce
        and buffer.options.dispatch == buffer.options.combine == "urma"
    ):
        raise ValueError("--check-routing requires URMA, bucketing and early reduction")
    if buffer.merge_limit != limit:
        raise ValueError(f"This measurement requires AFD_DG_MERGE_LIMIT={limit}")
    ops.precompile_async(arch=3510, shape=shape, attn_ranks_per_dp=args.tp)
    buffer.bind_weights(bank if bank is not None else weight_bank(args, rank))
    config["source_order"] = buffer.source_order
    config["operator_options"] = asdict(buffer.options)
    config["compiled_rows_per_slot"] = CAPACITY
    torch.npu.synchronize()
    rounds: list[dict] = []
    passed = True
    preflight = args.layers if performance else 0
    total = (
        preflight + args.warmup + args.iterations if performance else args.iterations
    )
    # A fixed group has a single receipt. CP1 keeps the full compiled layout
    # even when merging is disabled. Allocate before the timing window.
    calls = args.attention_ranks // args.tp
    if rank >= args.attention_ranks and not args.check_merge:
        receipts = torch.empty(
            (calls, buffer.merge_capacity if args.tp == 1 else 1, RECEIPT_WORDS),
            device="npu",
            dtype=torch.int32,
        )
    idle_store = dist.distributed_c10d._get_default_store() if args.check_idle else None
    idle_keys = [f"mega-idle/{r}" for r in range(args.attention_ranks, world)]
    profiler = None
    if args.trace:
        profiler = torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ]
        )
        profiler.start()
    for iteration in range(total):
        if args.check_merge:
            evidence = merge_round(args, buffer, iteration)
            if rank == 0:
                rounds.append(evidence)
            passed = evidence["passed"]
            if not passed:
                break
            continue
        layer = iteration % args.layers
        validate = not performance or iteration < preflight
        cpu_input = None
        if rank < args.attention_ranks:
            cpu_input = prepare_input(args, buffer, iteration, 0)
        torch.npu.synchronize()
        dist.barrier()
        begin = time.perf_counter()
        events = []
        for _ in range(3 if cpu_input is not None else calls + 1):
            events.append(torch.npu.Event(enable_timing=True))
        events[0].record()
        output = None
        if cpu_input is not None:
            if idle_store is not None and iteration == 0 and rank == 1:
                idle_store.wait(idle_keys, timeout)
            ticket = ops.async_attn_send(buffer, 0, layer)
            events[1].record()
            output = ops.async_attn_recv(buffer, ticket)
            events[2].record()
            events[-1].synchronize()
            end = time.perf_counter()
        else:
            # Prepost the whole batch. Read receipts once after its last event,
            # outside the normal timing window, and only replace idle calls.
            remaining = calls
            completed = []
            attempts = 0
            while remaining:
                if time.perf_counter() - begin >= args.timeout_seconds:
                    raise TimeoutError(f"F rank {rank} still needs {remaining} claims")
                for receipt in receipts[:remaining]:
                    ops.async_mega_ffn(buffer, receipt)
                    attempts += 1
                    if attempts == len(events):
                        events.append(torch.npu.Event(enable_timing=True))
                    events[attempts].record()
                events[-1].synchronize()
                end = time.perf_counter()
                for index, batch in enumerate(
                    receipts[:remaining].cpu().tolist(), start=attempts - remaining
                ):
                    generation, lane = batch[0][:2]
                    if generation:
                        completed.append(index)
                    elif lane != -1:
                        raise RuntimeError("FFN closed before consuming all tickets")
                remaining = calls - len(completed)
                if idle_store is not None and iteration == 0 and attempts == calls:
                    if not remaining:
                        raise RuntimeError("Expected an idle FFN receipt")
                    idle_store.set(f"mega-idle/{rank}", "1")
        wall_ms = (end - begin) * 1000
        item: dict = {
            "rank": rank,
            "iteration": iteration,
            "layer": layer,
            "sequence": iteration + 1,
            "host_to_completion_ms": wall_ms,
            "device_chain_ms": events[0].elapsed_time(events[-1]),
        }
        if output is not None:
            item["atten_send_ms"] = events[0].elapsed_time(events[1])
            item["atten_recv_ms"] = events[1].elapsed_time(events[2])
            if validate:
                assert cpu_input is not None
                item.update(check_output(args, cpu_input, output, layer, performance))
                if control_output is not None:
                    item["vs_direct"] = mega_reference.compare(
                        output.cpu(),
                        control_output,
                        relative_l2=args.relative_l2,
                        peak_error=args.peak_error,
                        atol=args.atol,
                    )
        else:
            item["idle_returns"] = attempts - calls
            item["mega_ffn_calls_ms"] = [
                events[i].elapsed_time(events[i + 1]) for i in completed
            ]
        reports: list[dict | None] = [None] * world
        dist.all_gather_object(reports, item)
        records = [record for record in reports if record is not None]
        good = all(
            record.get("accuracy", {}).get("passed", True)
            and record.get("vs_direct", {}).get("passed", True)
            for record in records
        )
        passed = passed and good
        if rank == 0:
            rounds.append(
                {
                    "phase": "precision"
                    if validate
                    else "warmup"
                    if iteration < preflight + args.warmup
                    else "timed",
                    "max_rank_host_to_completion_ms": max(
                        r["host_to_completion_ms"] for r in records
                    ),
                    "ranks": records,
                }
            )
        if not good:
            break  # All ranks observe the same failure; no further launches.
    torch.npu.synchronize()
    dist.barrier()
    if profiler is not None:
        profiler.stop()
        profiler.export_chrome_trace(str(args.output / f"trace-rank{rank}.json"))
    buffer.finish()
    dist.destroy_process_group(group)
    dist.destroy_process_group()
    if rank == 0:
        versions = {}
        for package in ("torch", "torch-npu", "vllm", "vllm-ascend", "vllm-afd-plugin"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = "not installed"
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        report = {
            "schema_version": 2,
            "status": "passed" if passed else "failed",
            "accuracy_reference": "dg_mxfp4_routed_mxfp8_shared",
            "config": config,
            "versions": versions,
            "plugin_commit": head,
            "sequence_max": (1 << 32) - 1,
            "rounds": rounds,
            "timing_scope": "untimed merge verification"
            if args.check_merge
            else (
                "device events include peer waits; host maxima include enqueue overhead"
            ),
            "reservation": os.environ.get("AFD_MEGA_RESERVED_RUN"),
            "measurement_mode": "diagnostic_trace" if args.trace else "unprofiled",
        }
        timed = [r for r in rounds if r["phase"] == "timed"]
        if timed:
            report["timing_selection"] = {
                "phase": "timed",
                "iterations": [step["ranks"][0]["iteration"] for step in timed],
                "excluded_phases": ["precision", "warmup"],
            }
            report["chain"] = summarize(
                [r["max_rank_host_to_completion_ms"] for r in timed]
            )
            report["per_rank"] = {
                str(r): {
                    key: summarize([step["ranks"][r][key] for step in timed])
                    for key in (
                        "device_chain_ms",
                        "host_to_completion_ms",
                        "atten_send_ms",
                        "atten_recv_ms",
                    )
                    if key in timed[0]["ranks"][r]
                }
                for r in range(world)
            }
            report["ffn_calls"] = {
                str(r): summarize(
                    [
                        sample
                        for step in timed
                        for sample in step["ranks"][r]["mega_ffn_calls_ms"]
                    ]
                )
                for r in range(args.attention_ranks, world)
            }
        (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if passed else 1
