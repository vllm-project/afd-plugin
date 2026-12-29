# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""External-event CP4 measurements with completed inputs before FFN and Recv."""

import argparse
import importlib
import json
import math
import os
import statistics
import time
import zipfile
from collections import Counter
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from bench_inputs import check
from compare_equal import (
    DP,
    HIDDEN,
    LAYER,
    SHAPES,
    SLOTS,
    TOPK,
    Case,
    fill,
    report_error,
    sync,
)
from ffn_profile import PipelineReport

WORLD = DP * 2
TICKS = (2_000_000, 6_000_000)
STAGES = ("send", "ffn", "recv")


def event():
    return torch.npu.Event(enable_timing=True)


def stats(data: list[float]) -> dict:
    check(all(math.isfinite(x) and x >= 0 for x in data), "invalid event duration")
    return dict(
        mean=statistics.mean(data),
        p50=statistics.median(data),
        p95=sorted(data)[math.ceil(0.95 * len(data)) - 1],
        minimum=min(data),
        maximum=max(data),
    )


class HostFence:
    """Use torchrun's host store, independent of the HCCL stream."""

    def __init__(self) -> None:
        store = dist.distributed_c10d._get_default_store()
        self.store = dist.PrefixStore("cp4-ready", store)
        self.sequence = 0

    def wait(self) -> None:
        self.sequence += 1
        key = str(self.sequence)
        if self.store.add(key, 1) == WORLD:
            self.store.set(key + "_done", "1")
        else:
            self.store.wait([key + "_done"], timedelta(seconds=180))


class Ready:
    """Own the raw endpoint's complete ticket lifecycle on a single ordered stream."""

    def __init__(self, case: Case, host: HostFence):
        self.case = case
        self.ep = case.buf.endpoint
        self.host = host
        self.a = case.attn
        self.sleep = importlib.import_module("deep_gemm._C").npu_sleep
        self.gens = [0] * SLOTS
        self.serial = 0
        self.pipeline = None
        self.receipts = torch.empty((SLOTS, 5), device="npu", dtype=torch.int32)
        self.tags = [0] * SLOTS
        self.start = event()
        self.marks = [event() for _ in range(SLOTS + 1)]
        self.sleep(0)
        self.start.record()
        for mark in self.marks:
            mark.record()
        torch.npu.synchronize()

    def prepare(self, rows: int) -> None:
        self.rows = rows
        self.outputs = []
        self.refs = []
        self.inputs = []
        if self.a:
            ref = self.case.args.ref
            native = json.loads((ref / f"native{self.case.rank}.json").read_text())
            for slot in range(SLOTS):
                views = tuple(t[:rows] for t in self.ep.inputs(slot))
                sha = fill(views, self.case.rank, rows, slot)
                check(
                    sha == native["samples"][f"{rows}x2"][str(slot)]["input"],
                    "reference hash",
                )
                self.inputs.append(sha)
                self.outputs.append(
                    torch.empty((rows, HIDDEN), device="npu", dtype=torch.bfloat16)
                )
                self.refs.append(
                    torch.load(
                        ref / f"ref-{self.case.rank}-{rows}-{slot}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
        sync()

    def reserve_pipeline(self, calls: int) -> None:
        self.first_serial = self.serial + 1
        if not self.a and self.case.buf.ffn_profile:
            self.pipeline = torch.empty(
                (calls, self.case.dg._C._async_profile_words),
                device="npu",
                dtype=torch.int64,
            )

    def post(self, receipt) -> None:
        self.serial += 1
        row = (
            self.pipeline[self.serial - self.first_serial]
            if self.pipeline is not None
            else None
        )
        self.ep.ffn(self.serial, receipt, row)

    def read_pipeline(self) -> list:
        records = self.pipeline.cpu().tolist()
        check(
            [record[0] for record in records]
            == list(range(self.first_serial, self.serial + 1)),
            "FFN profile serial mismatch",
        )
        return records

    def advance(self, width: int) -> None:
        for slot in range(width):
            self.gens[slot] += 1
            self.tags[slot] = self.case.dg._C._async_ticket(
                self.gens[slot], LAYER, self.rows
            )

    def issue(self, stage: str, index: int, diagnostic: bool = False) -> None:
        if stage == "send":
            self.ep.send(index, self.tags[index])
        elif stage == "recv":
            self.ep.recv(index, self.tags[index], self.outputs[index])
        else:
            self.post(self.receipts[index] if diagnostic else None)

    def validate(self, width: int, receipts: bool = False) -> list:
        if self.a:
            matches = [
                report_error(self.outputs[i].cpu(), self.refs[i]) for i in range(width)
            ]
            check(
                all(x["bits_different"] == 0 for x in matches),
                f"output mismatch {matches}",
            )
            return matches
        if receipts:
            expected = Counter(
                (self.gens[i], i, LAYER, DP * self.rows, self.rows * TOPK)
                for i in range(width)
            )
            seen = self.receipts[:width].cpu().tolist()
            check(Counter(map(tuple, seen)) == expected, f"wrong claims {seen}")
            return seen
        return []

    def staged(self, width: int, ticks: int, diagnostic: bool = False) -> dict:
        self.advance(width)
        record = {}
        for stage in STAGES:
            # No other role runs an NPU kernel during this phase. The store only uses
            # the host. Each participant joins *after* its device has finished.
            if self.a == (stage != "ffn"):
                before = time.monotonic_ns()
                self.start.record()
                self.sleep(ticks)
                self.marks[0].record()
                for i in range(width):
                    self.issue(stage, i, diagnostic)
                    self.marks[i + 1].record()
                submitted = time.monotonic_ns()
                self.marks[width].synchronize()
                done = time.monotonic_ns()
                record[stage] = dict(
                    before=before,
                    submitted=submitted,
                    done=done,
                    sleep_ms=self.start.elapsed_time(self.marks[0]),
                    ms=[
                        self.marks[i].elapsed_time(self.marks[i + 1])
                        for i in range(width)
                    ],
                )
            self.host.wait()
        return record

    def control(self, width: int) -> dict:
        # No barriers in the steady interval. FFN can be posted before a Send
        # and Recv can be posted before all owners finish.
        actions = ("send", "recv") if self.a else ("ffn",)
        names = [k for k in actions for _ in range(width)]
        count = self.case.args.steps // width
        start = event()
        marks = [[event() for _ in names] for _ in range(count)]
        for row in marks:
            for m in row:
                m.record()
        for _ in range(self.case.args.warmup // width):
            self.advance(width)
            for k in actions:
                for i in range(width):
                    self.issue(k, i)
        sync()
        start.record()
        for row in marks:
            self.advance(width)
            for i, k in enumerate(names):
                self.issue(k, i % width)
                row[i].record()
        torch.npu.synchronize()
        result = {k: [] for k in actions}
        prev = start
        for row in marks:
            for name, m in zip(names, row, strict=True):
                result[name].append(prev.elapsed_time(m))
                prev = m
        return dict(ms=result, checks=self.validate(width))

    def measure(self, width: int) -> dict:
        steps, warmup = self.case.args.steps, self.case.args.warmup
        self.reserve_pipeline(2 * warmup + 3 * steps + width)
        sync()
        ctl = self.control(width)
        sync()
        self.staged(width, TICKS[0], diagnostic=True)
        checks = self.validate(width, True)
        sync()
        for _ in range(self.case.args.warmup // width):
            self.staged(width, TICKS[0])
        batches = {str(t): [] for t in TICKS}
        # Interleave and reverse delay order. Equal work per delay and per slot mode.
        for j in range(self.case.args.steps // width):
            for ticks in TICKS if j % 2 == 0 else reversed(TICKS):
                batches[str(ticks)].append(self.staged(width, ticks))
        if self.pipeline is not None:
            records = self.read_pipeline()
            ctl["ffn_pipeline"] = records[warmup : warmup + steps]
            it = iter(records[-2 * steps :])
            for j in range(steps // width):
                for ticks in TICKS if j % 2 == 0 else reversed(TICKS):
                    batches[str(ticks)][j]["ffn_pipeline"] = [
                        next(it) for _ in range(width)
                    ]
        return dict(
            control=ctl,
            initial=checks,
            batches=batches,
            final=self.validate(width),
            inputs=self.inputs,
        )


def worker(args: argparse.Namespace) -> None:
    import torch_npu  # noqa: F401

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dg = importlib.import_module("afd_deep_gemm")
    check(
        Path(dg._C.__file__).resolve().parent
        == Path(__file__).resolve().parent / "afd_deep_gemm",
        "wrong extension",
    )
    dist.init_process_group(
        "hccl", device_id=torch.device("npu", rank), timeout=timedelta(seconds=180)
    )
    try:
        check(
            dist.get_world_size() == WORLD and rank == dist.get_rank(),
            "need one eight-card host",
        )
        host = HostFence()
        dist.all_reduce(torch.ones(1, device="npu"))
        torch.npu.synchronize()
        args.cp = DP
        args.mode = "split"
        case = Case(args, rank, dg)
        bench = Ready(case, host)
        report = dict(
            rank=rank,
            weights=case.record["weights"],
            ffn_profile=case.buf.ffn_profile,
            source_order=case.buf.source_order,
            combine_transport=case.buf.combine_transport,
            extension=dg._C.__file__,
            times={},
        )
        for rows in SHAPES:
            bench.prepare(rows)
            for width in (1, 2):
                key = f"{rows}x{width}"
                if rank == 0:
                    print("BEGIN", key, flush=True)
                report["times"][key] = bench.measure(width)
                (args.run / f"rank{rank}.json").write_text(json.dumps(report))
                sync()
                if rank == 0:
                    print("VERIFIED", key, flush=True)
        # The last stage on each slot has already completed before the host barrier.
        case.buf.finish()
    finally:
        dist.destroy_process_group()


def summary(args: argparse.Namespace) -> None:
    reports = [
        json.loads((args.run / f"rank{i}.json").read_text()) for i in range(WORLD)
    ]
    result = {
        "ffn_profile": reports[0].get("ffn_profile", False),
        "steps": args.steps,
        "warmup": args.warmup,
        "ticks": TICKS,
        "source_order": reports[0].get("source_order", "contiguous"),
        "combine_transport": reports[0].get("combine_transport", "mte"),
        "cases": {},
    }
    pipeline = PipelineReport()
    for rows in SHAPES:
        for width in (1, 2):
            key = f"{rows}x{width}"
            data = [r["times"][key] for r in reports]
            out = {"continuous": {}, "isolated": {}}
            result["cases"][key] = out
            print("CASE", key)
            for kind in ("continuous", *map(str, TICKS)):
                table = out[kind] if kind == "continuous" else {}
                if kind != "continuous":
                    out["isolated"][kind] = table
                    traces = [d["batches"][kind] for d in data]
                    check(
                        all(len(t) == args.steps // width for t in traces),
                        "missing batches",
                    )
                    guard = []
                    for b in range(args.steps // width):
                        # Same host clock. 'done' follows device completion.
                        # 'before' precedes even the delay launch for the next stage.
                        send_done = max(t[b]["send"]["done"] for t in traces[:DP])
                        f_begin = min(t[b]["ffn"]["before"] for t in traces[DP:])
                        f_done = max(t[b]["ffn"]["done"] for t in traces[DP:])
                        recv_begin = min(t[b]["recv"]["before"] for t in traces[:DP])
                        guard.append((f_begin - send_done, recv_begin - f_done))
                    table["guard_min_us"] = [
                        min(g[i] for g in guard) / 1e3 for i in (0, 1)
                    ]
                    check(min(table["guard_min_us"]) >= 0, "dependency overlap")
                if result["ffn_profile"]:
                    for rank, item in enumerate(data[DP:]):
                        batches = (
                            [item["control"]]
                            if kind == "continuous"
                            else item["batches"][kind]
                        )
                        for batch in batches:
                            for record in batch["ffn_pipeline"]:
                                pipeline.add(
                                    record,
                                    mode=kind,
                                    rows_per_A=rows,
                                    slots=width,
                                    f_rank=rank,
                                    source_order=result["source_order"],
                                    combine_transport=result["combine_transport"],
                                )
                for k in STAGES:
                    group = data[DP:] if k == "ffn" else data[:DP]
                    if kind == "continuous":
                        ranks = [r["control"]["ms"][k] for r in group]
                    else:
                        records = [[b[k] for b in r["batches"][kind]] for r in group]
                        ranks = [[x for b in lst for x in b["ms"]] for lst in records]
                    check(all(len(t) == args.steps for t in ranks), "missing events")
                    pooled = [x for t in ranks for x in t]
                    stage = dict(
                        pooled=stats(pooled),
                        rank_means=[statistics.mean(t) for t in ranks],
                        per_call_max=stats(
                            [max(ts) for ts in zip(*ranks, strict=True)]
                        ),
                        by_position=[
                            stats([x for t in ranks for x in t[i::width]])
                            for i in range(width)
                        ],
                    )
                    if kind != "continuous":
                        waits = [b["sleep_ms"] for lst in records for b in lst]
                        stage["delay"] = stats(waits)
                        stage["max_enqueue_ms"] = max(
                            (b["submitted"] - b["before"]) / 1e6
                            for lst in records
                            for b in lst
                        )
                        stage["submitted_within_delay"] = sum(
                            (b["submitted"] - b["before"]) < 1e6 * b["sleep_ms"]
                            for lst in records
                            for b in lst
                        )
                        check(min(waits) > 0, "delay event missing")
                    table[k] = stage
                    print(
                        kind,
                        k,
                        "mean/p50/p95/max_rank_mean_ms",
                        *(round(stage["pooled"][x], 6) for x in ("mean", "p50", "p95")),
                        round(max(stage["rank_means"]), 6),
                    )
    dest = args.run / "ready_summary.json"
    dest.write_text(json.dumps(result, indent=2) + "\n")
    with zipfile.ZipFile(
        args.run / "ready_metrics.zip", "w", zipfile.ZIP_DEFLATED
    ) as out:
        out.write(dest, dest.name)
        if result["ffn_profile"]:
            path = args.run / "ffn_pipeline.csv"
            pipeline.save(path)
            out.write(path, path.name)
        for path in sorted(args.run.glob("rank*.json")):
            out.write(path, path.name)
    print("PASS DP1 CP4 EP4", args.run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("worker", "summary"))
    parser.add_argument("run", type=Path)
    parser.add_argument("ref", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    opts = parser.parse_args()
    check(
        all(n > 0 and n % SLOTS == 0 for n in (opts.steps, opts.warmup)),
        "Use positive even counts",
    )
    if opts.mode == "worker":
        worker(opts)
    else:
        summary(opts)
