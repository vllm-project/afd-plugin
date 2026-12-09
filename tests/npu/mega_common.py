# SPDX-License-Identifier: MIT
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Description: Execute the bundled A5 Mega operator chain without a model service.
# Create: 2026-12-01
# Note: Device runs require torchrun and an exclusive, monitored NPU allocation.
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
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from tests.npu import mega_reference

if TYPE_CHECKING:
    import torch


def arguments(performance: bool) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention-ranks", type=int, default=2)
    parser.add_argument("--ffn-ranks", type=int, default=2)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--capacity", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--intermediate", type=int, default=256)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument(
        "--weight-precision", choices=("mxfp4", "mxfp8"), default="mxfp4"
    )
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
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    valid = (
        args.attention_ranks > 0
        and args.ffn_ranks > 0
        and args.tp > 0
        and args.attention_ranks % args.tp == 0
        and 0 < args.tokens <= args.capacity
        and args.layers > 0
        and 1024 <= args.hidden <= 8192
        and args.hidden % 64 == 0
        and 256 <= args.intermediate <= 4096
        and args.intermediate % 128 == 0
        and args.experts >= args.ffn_ranks
        and args.experts % args.ffn_ranks == 0
        and 0 < args.top_k <= min(32, args.experts)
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


def weight_bank(args: argparse.Namespace, rank: int) -> tuple[list[torch.Tensor], ...]:
    import torch
    import torch_npu

    local = args.experts // args.ffn_ranks
    first = (rank - args.attention_ranks) * local
    bank: tuple[list[torch.Tensor], ...] = ([], [], [], [])
    for layer in range(args.layers):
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
                    precision=args.weight_precision,
                )
                parts.append(stored)
                scales.append(scale)
            dense = torch.stack(parts)
            if args.weight_precision == "mxfp4":
                # Construct the byte-container NZ layout directly from logical
                # rows. Do not use production conversion to define the oracle.
                packed_k = k // 2
                physical = dense.reshape(local, n // 16, 16, packed_k // 16, 16)
                physical = physical.permute(0, 3, 1, 2, 4).contiguous().to("npu")
                weight = torch_npu.empty_with_format(
                    (local, n, packed_k), dtype=torch.uint8, device="npu", acl_format=50
                )
                if weight.untyped_storage().nbytes() != physical.numel():
                    raise RuntimeError("unexpected padded FP4 storage")
                torch.ops.npu.copy_memory_(weight, physical)
                scale_tensor = torch.stack(scales).to("npu")
            else:
                weight = dense.to("npu")
                scale_tensor = torch.stack(scales).to("npu").view(torch.float8_e8m0fnu)
            bank[column].append(weight)
            bank[column + 2].append(scale_tensor)
    return bank


def token_count(args: argparse.Namespace, rank: int) -> int:
    if args.empty_member and rank % args.tp == 1:
        return 0
    return max(1, args.tokens - rank % 7) if args.uneven else args.tokens


def run(performance: bool) -> int:
    args = arguments(performance)
    config = vars(args) | {"output": str(args.output), "performance": performance}
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return 0
    import torch
    import torch.distributed as dist
    import torch_npu

    from afd_plugin.connectors.npu.async_mega import mega_runtime as ops

    rank = int(os.environ["RANK"])
    world = args.attention_ranks + args.ffn_ranks
    if int(os.environ["WORLD_SIZE"]) != world:
        raise ValueError(f"torchrun requires {world} processes")
    if performance and not os.environ.get("AFD_MEGA_RESERVED_RUN"):
        raise RuntimeError("launch performance through tests.npu.mega_device_guard")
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
    buffer = ops.create_mega_split_buffer(
        group,
        args.attention_ranks,
        args.ffn_ranks,
        args.experts,
        args.capacity,
        args.hidden,
        args.intermediate,
        args.top_k,
        attn_ranks_per_dp=args.tp,
        activation_parameters=(args.clamp, 1.702, 1.0),
    )
    bank = weight_bank(args, rank) if rank >= args.attention_ranks else None
    torch.npu.synchronize()
    rounds: list[dict] = []
    passed = True
    preflight = args.layers if performance else 0
    total = (
        preflight + args.warmup + args.iterations if performance else args.iterations
    )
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
        layer = iteration % args.layers
        validate = not performance or iteration < preflight
        cpu_input = None
        device_input = None
        if rank < args.attention_ranks:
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
            device_input = tuple(value.to("npu") for value in cpu_input)
        torch.npu.synchronize()
        dist.barrier()
        begin = time.perf_counter()
        events = []
        calls = 2 if rank < args.attention_ranks else args.attention_ranks // args.tp
        for _ in range(calls + 1):
            events.append(torch.npu.Event(enable_timing=True))
        events[0].record()
        output = None
        if device_input is not None:
            start = rank // args.tp * args.tp
            ticket = ops.atten_send(
                *device_input,
                buffer,
                list(range(start, start + args.tp)),
                ops.split_sequence(iteration + 1),
                layer_index=layer,
            )
            events[1].record()
            output = ops.atten_recv(ticket, buffer)
            events[2].record()
        else:
            assert bank is not None
            for call in range(calls):
                # Exactly one call per published DP. The kernel selects the
                # ready DP/layer; the host does not pass a source or generation.
                ops.mega_ffn(*bank, buffer)
                events[call + 1].record()
        events[-1].synchronize()
        wall_ms = (time.perf_counter() - begin) * 1000
        item: dict = {
            "rank": rank,
            "iteration": iteration,
            "layer": layer,
            "sequence": ops.split_sequence(iteration + 1),
            "host_to_completion_ms": wall_ms,
            "device_chain_ms": events[0].elapsed_time(events[-1]),
        }
        if output is not None:
            item["atten_send_ms"] = events[0].elapsed_time(events[1])
            item["atten_recv_ms"] = events[1].elapsed_time(events[2])
            if validate:
                assert cpu_input is not None
                count = (
                    min(args.reference_tokens, output.shape[0])
                    if performance
                    else output.shape[0]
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
                item["total_error_vs_fp32"] = mega_reference.error_metrics(
                    actual, fp32_reference
                )
                item["checked_rows"] = count
        else:
            item["mega_ffn_calls_ms"] = [
                events[i].elapsed_time(events[i + 1]) for i in range(calls)
            ]
        reports: list[dict | None] = [None] * world
        dist.all_gather_object(reports, item)
        records = [record for record in reports if record is not None]
        good = all(record.get("accuracy", {}).get("passed", True) for record in records)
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
    buffer.destroy()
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
            "accuracy_reference": "mxfp8_bf16_contract",
            "config": config,
            "versions": versions,
            "plugin_commit": head,
            "sequence_max": ops.SPLIT_SEQUENCE_MAX,
            "rounds": rounds,
            "timing_scope": (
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
