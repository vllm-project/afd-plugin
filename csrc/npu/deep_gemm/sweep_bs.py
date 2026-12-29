# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Single-launch 128..65536 rows per source. Record per-rank device times."""

import argparse
import importlib
import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from bench_inputs import check, digest
from compare_equal import (
    CLAMP,
    DP,
    EXPERTS,
    HIDDEN,
    INTERMEDIATE,
    LOCAL,
    SLOTS,
    TOPK,
    fill,
    fingerprint,
    packed,
    sync,
)
from measure_ready import HostFence, Ready, event

CAP = 65536
SAMPLE_ROWS = 512
TICKS = (2_000_000, 6_000_000)


def snapshot(y):
    # Retain every channel, stratified across the full batch, including the final row.
    n = y.shape[0]
    if n > SAMPLE_ROWS:
        a = y[:: n // SAMPLE_ROWS].contiguous().cpu()
        a[-1].copy_(y[-1].cpu())
    else:
        a = y.cpu()
    check(bool(torch.isfinite(a).all() and a.any()), "nonfinite or empty")
    return digest((a,))


def routed_half(routed, half):
    start = half * (LOCAL // 2)
    return tuple(tuple(t.narrow(0, start, LOCAL // 2) for t in pair) for pair in routed)


def repeats(args, rows):
    # Interleave both delays in each round. Larger shapes require less repetition.
    return args.pairs if rows <= 16384 else max(4, args.pairs // 2)


class SplitSweep(Ready):
    """For each A publication, time all the F claims, including every logical DP."""

    def __init__(self, dg, rank, cp):
        self.cp = cp
        self.groups = DP // cp
        self.rank = rank
        buf = dg.AsyncMegaBuffer(dist.group.WORLD, attn_ranks_per_dp=cp, clamp=CLAMP)
        check(dg._C._async_dims[3] == CAP, "wrong test capacity")
        w = packed(dg, rank % DP, rank < DP)
        self.weights = fingerprint(w)
        buf.bind_weights([w])
        super().__init__(SimpleNamespace(buf=buf, dg=dg, attn=rank < DP), HostFence())
        self.claims = torch.empty(
            (SLOTS, self.groups, 5), device="npu", dtype=torch.int32
        )

    def issue(self, stage, index, diagnostic=False):
        if stage != "ffn":
            return super().issue(stage, index, diagnostic)
        for j in range(self.groups):
            self.post(self.claims[index, j] if diagnostic else None)

    def validate_group(self):
        if self.a:
            return [snapshot(y) for y in self.outputs]
        actual = sorted(self.claims.view(-1, 5).cpu().tolist())
        expected = sorted(
            [
                self.gens[i],
                d * SLOTS + i,
                0,
                self.cp * self.rows,
                self.rows * TOPK // self.groups,
            ]
            for d in range(self.groups)
            for i in range(SLOTS)
        )
        check(actual == expected, f"claim mismatch {actual} {expected}")
        return actual

    def run_shape(self, args, n):
        self.rows = n
        self.outputs = []
        inputs = []
        if self.a:
            for slot in range(SLOTS):
                views = tuple(x[:n] for x in self.ep.inputs(slot))
                inputs.append(fill(views, self.rank, n, slot))
                self.outputs.append(
                    torch.full(
                        (n, HIDDEN), float("nan"), dtype=torch.bfloat16, device="npu"
                    )
                )
        # Include diagnostics and warmup in the same specialization. Read back
        # once per shape after the last validation, retaining timed pairs only.
        per_pair = SLOTS * self.groups
        warm = (1 + args.warmup) * per_pair
        timed = args.rounds * repeats(args, n) * per_pair
        self.reserve_pipeline(warm + timed + per_pair)
        sync()
        self.staged(SLOTS, TICKS[0], True)
        initial = self.validate_group()
        sync()
        for _ in range(args.warmup):
            self.staged(SLOTS, TICKS[0])
        rounds = []
        for r in range(args.rounds):
            series = []
            for p in range(repeats(args, n)):
                ticks = TICKS[(p + r) % 2]
                series.append(dict(ticks=ticks, **self.staged(SLOTS, ticks)))
            rounds.append(series)
        if self.a:
            for y in self.outputs:
                y.fill_(float("nan"))
        sync()
        self.staged(SLOTS, TICKS[1], True)
        final = self.validate_group()
        if self.a:
            check(initial == final, "outputs changed")
        result = dict(inputs=inputs, initial=initial, final=final, rounds=rounds)
        if self.pipeline is not None:
            result["ffn_pipeline"] = self.read_pipeline()[warm : warm + timed]
        return result


class ImageSweep:
    def __init__(self, dg, rank, world):
        self.dg = dg
        self.rank = rank
        self.world = world
        self.buf = dg.SymmBuffer(
            dist.group.WORLD,
            EXPERTS,
            CAP,
            TOPK,
            HIDDEN,
            INTERMEDIATE,
            num_shared_experts=1,
        )
        self.shared = packed(dg, rank % DP, True)
        owner = rank * DP // world
        self.w = packed(dg, owner, False)
        halves = [fingerprint(routed_half(self.w, h)) for h in (0, 1)]
        if world != DP:
            self.w = routed_half(self.w, rank % 2)
        self.weights = dict(
            shared=fingerprint(self.shared), routed=fingerprint(self.w), halves=halves
        )
        self.sleep = dg._C.npu_sleep
        self.sleep(0)
        self.marks = [event() for _ in range(SLOTS + 2)]
        for m in self.marks:
            m.record()
        sync()

    def issue(self, stats=None):
        self.dg.fp8_fp4_mega_moe(
            self.y,
            *self.w,
            self.buf,
            shared_l1_weights=self.shared[0],
            shared_l2_weights=self.shared[1],
            cumulative_local_expert_recv_stats=stats,
            activation_clamp=CLAMP,
        )

    def pair(self, ticks):
        # Sync all native ranks before the delay. Keep internal waits inside the kernel.
        sync()
        before = time.monotonic_ns()
        self.marks[0].record()
        self.sleep(ticks)
        self.marks[1].record()
        for i in range(SLOTS):
            self.issue()
            self.marks[i + 2].record()
        submitted = time.monotonic_ns()
        self.marks[-1].synchronize()
        return dict(
            ticks=ticks,
            native=dict(
                before=before,
                submitted=submitted,
                done=time.monotonic_ns(),
                sleep_ms=self.marks[0].elapsed_time(self.marks[1]),
                ms=[
                    self.marks[i + 1].elapsed_time(self.marks[i + 2])
                    for i in range(SLOTS)
                ],
            ),
        )

    def run_shape(self, args, n):
        inputs = {}
        outputs = {}
        counters = {}
        self.y = torch.empty((n, HIDDEN), dtype=torch.bfloat16, device="npu")
        views = tuple(
            x[:n]
            for x in (
                self.buf.x,
                self.buf.x_sf,
                self.buf.topk_idx,
                self.buf.topk_weights,
            )
        )
        slots = [1, 0] if self.world == DP else [self.rank // DP]
        for i in slots:
            inputs[i] = fill(views, self.rank % DP, n, i)
            stats = torch.zeros(EXPERTS // self.world, device="npu", dtype=torch.int32)
            self.y.fill_(float("nan"))
            sync()
            self.issue(stats)
            outputs[i] = snapshot(self.y)
            counters[i] = stats.cpu().tolist()
            check(
                all(c == n * self.world * TOPK // EXPERTS for c in counters[i]),
                "wrong native routes",
            )
        sync()
        for _ in range(args.warmup * SLOTS):
            self.issue()
        rounds = []
        control = []
        for r in range(args.rounds):
            count = repeats(args, n)
            marks = [event() for _ in range(SLOTS * count + 1)]
            for m in marks:
                m.record()
            sync()
            marks[0].record()
            for m in marks[1:]:
                self.issue()
                m.record()
            marks[-1].synchronize()
            control.append(
                [m.elapsed_time(k) for m, k in zip(marks[:-1], marks[1:], strict=True)]
            )
            rounds.append([self.pair(TICKS[(p + r) % 2]) for p in range(count)])
        check(snapshot(self.y) == outputs[slots[-1]], "native changed")
        return dict(
            inputs=inputs,
            outputs=outputs,
            counters=counters,
            rounds=rounds,
            control=control,
        )


def run(args):
    import torch_npu  # noqa: F401

    rank = int(os.environ["LOCAL_RANK"])
    nproc = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(rank)
    native = args.mode.startswith("ep")
    wanted = int(args.mode[2:]) if native else 2 * DP
    check(nproc == wanted, "rank count")
    if not native:
        sys.path.insert(0, str(args.build))
    dg = importlib.import_module("deep_gemm" if native else "afd_deep_gemm")
    ext = Path(dg._C.__file__).resolve()
    if not native:
        check(ext.parent == args.build / "afd_deep_gemm", "wrong extension")
    dist.init_process_group(
        "hccl", device_id=torch.device("npu", rank), timeout=timedelta(seconds=240)
    )
    try:
        dist.all_reduce(torch.ones(1, device="npu"))
        sync()
        bench = (
            ImageSweep(dg, rank, nproc)
            if native
            else SplitSweep(dg, rank, int(args.mode[2:]))
        )
        report = dict(
            mode=args.mode,
            ffn_profile=not native and bench.case.buf.ffn_profile,
            source_order="native" if native else bench.case.buf.source_order,
            combine_transport="native" if native else bench.case.buf.combine_transport,
            rank=rank,
            extension=str(ext),
            weights=bench.weights,
            series={},
        )
        for n in args.rows:
            if rank == 0:
                print("BEGIN", args.mode, n, flush=True)
            data = bench.run_shape(args, n)
            report["series"][n] = data
            path = args.run / f"{args.mode}-{rank}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, separators=(",", ":")))
            tmp.replace(path)
            sync()
            if rank == 0:
                print("MEASURED", args.mode, n, flush=True)
        if native:
            bench.buf.destroy()
        else:
            bench.case.buf.finish()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("ep4", "ep8", "cp1", "cp2", "cp4"))
    parser.add_argument("run", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument(
        "--rows", nargs="+", type=int, default=[128 << i for i in range(10)]
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    opts = parser.parse_args()
    check(
        opts.rounds >= 3
        and opts.pairs >= 4
        and opts.pairs % 4 == 0
        and opts.warmup >= 1,
        "measurement counts",
    )
    check(
        all(
            0 < n <= CAP and n % 64 == 0 and (n <= SAMPLE_ROWS or n % SAMPLE_ROWS == 0)
            for n in opts.rows
        ),
        "shape",
    )
    run(opts)
