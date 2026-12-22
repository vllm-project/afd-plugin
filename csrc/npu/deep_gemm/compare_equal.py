"""Single-layer equal-length DP4/EP4 and 4A4F validation and timing."""

import argparse
import importlib
import json
import math
import os
import statistics
import sys
import time
import zipfile
from collections import Counter
from datetime import timedelta
from pathlib import Path
from types import ModuleType

import torch
import torch.distributed as dist
from bench_inputs import CAPACITY, HIDDEN, INTERMEDIATE, TOPK, check, digest, make_pair

DP, LOCAL, SLOTS, LAYER = 4, 96, 2, 0
EXPERTS = DP * LOCAL
CLAMP, ROUTE_SCALE = 10.0, 1.5
SHAPES = (4096, 128)
ROUTE_SEED = 35000
PAIR = tuple[torch.Tensor, torch.Tensor]


def packed(dg: ModuleType, owner: int, shared: bool) -> tuple[PAIR, PAIR]:
    leading = () if shared else (LOCAL,)
    seed = 24000 if shared else 20000 + owner
    first = make_pair((*leading, 2 * INTERMEDIATE, HIDDEN), seed)
    second = make_pair((*leading, HIDDEN, INTERMEDIATE), seed + 1000)
    # Keep SwiGLU away from saturation on synthetic data. Scales are packed UE8M0.
    for _, sf in (first, second):
        sf.view(torch.uint8).sub_(11 if shared else 8)
    return dg.transform_weights_for_mega_moe(first, second)


def fingerprint(weights: tuple[PAIR, PAIR]) -> str:
    return digest((*weights[0], *weights[1]))


def fill(views: tuple, dp: int, rows: int, slot: int) -> str:
    gen = torch.Generator().manual_seed(ROUTE_SEED + dp * SLOTS + slot)
    # Every 64 tokens cover all experts. Each six-tuple has distinct IDs.
    ids = torch.randperm(EXPERTS, generator=gen)[
        torch.arange(rows * TOPK) % EXPERTS
    ].view(rows, TOPK)
    prob = torch.randn((rows, TOPK), generator=gen).softmax(-1) * ROUTE_SCALE
    x, sf = make_pair((rows, HIDDEN), 22000 + dp * SLOTS + slot)
    sf.view(torch.uint8).sub_(5)
    for dst, src in zip(views, (x, sf, ids, prob), strict=True):
        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
    return digest(views)


def sync() -> None:
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()


def report_error(y: torch.Tensor, ref: torch.Tensor) -> dict:
    check(
        y.shape == ref.shape and y.dtype == ref.dtype == torch.bfloat16,
        "Invalid output",
    )
    a, b = y.double(), ref.double()
    check(bool(torch.isfinite(a).all() and a.any()), "Invalid or empty result")
    check(bool(torch.isfinite(b).all() and b.any()), "Invalid reference")
    bits = int((y.view(torch.int16) != ref.view(torch.int16)).sum())
    if bits == 0:
        return dict(bits_different=0, max_abs=0.0, rel_l2=0.0, cosine=1.0)
    diff = a - b
    return dict(
        bits_different=bits,
        max_abs=float(diff.abs().max()),
        rel_l2=float(diff.norm() / b.norm()),
        cosine=float(
            torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
        ),
    )


class Case:
    def __init__(self, args: argparse.Namespace, rank: int, dg: ModuleType):
        self.args, self.rank, self.dg = args, rank, dg
        self.native = args.mode == "native"
        self.owner = rank % DP
        self.attn = rank < DP
        self.out = args.run / f"{args.mode}{rank}.json"
        self.record = {
            "extension": dg._C.__file__,
            "weights": {},
            "samples": {},
            "timings": {},
        }
        if self.native:
            self.buf = dg.SymmBuffer(
                dist.group.WORLD,
                EXPERTS,
                CAPACITY,
                TOPK,
                HIDDEN,
                INTERMEDIATE,
                num_shared_experts=1,
            )
        else:
            self.buf = dg.AsyncMegaBuffer(dist.group.WORLD, clamp=CLAMP)
        for kind in (
            ("shared", "routed")
            if self.native
            else ("shared",)
            if self.attn
            else ("routed",)
        ):
            w = packed(dg, self.owner, kind == "shared")
            self.record["weights"][kind] = fingerprint(w)
            if self.native:
                if kind == "shared":
                    self.shared = w
                else:
                    self.routed = w
            else:
                self.buf.bind_weights([w])
                old = json.loads((args.ref / f"native{self.owner}.json").read_text())
                check(
                    old["weights"][kind] == self.record["weights"][kind],
                    f"{kind} weights differ rank {rank}",
                )
        self.y = None
        self.gens = [0] * SLOTS
        self.save()

    def save(self) -> None:
        self.out.write_text(json.dumps(self.record, indent=1) + "\n")

    def baseline(self, stats: torch.Tensor | None = None) -> torch.Tensor:
        self.dg.fp8_fp4_mega_moe(
            self.y,
            *self.routed,
            self.buf,
            shared_l1_weights=self.shared[0],
            shared_l2_weights=self.shared[1],
            cumulative_local_expert_recv_stats=stats,
            activation_clamp=CLAMP,
        )
        return self.y

    def validate(self, rows: int, width: int) -> None:
        key = f"{rows}x{width}"
        pairs = {}
        receipts = []
        if not self.attn:
            receipts = torch.empty((DP * width, 5), device="npu", dtype=torch.int32)
        if self.native:
            self.y = torch.empty((rows, HIDDEN), device="npu", dtype=torch.bfloat16)
        if self.rank in (0, DP):
            print("CHECK_START", key, "rank", self.rank, flush=True)
        sync()
        if self.native:
            # Same two input sets, executed serially by the original operator.
            for slot in range(width):
                inputs = tuple(
                    t[:rows]
                    for t in (
                        self.buf.x,
                        self.buf.x_sf,
                        self.buf.topk_idx,
                        self.buf.topk_weights,
                    )
                )
                sha = fill(inputs, self.rank, rows, slot)
                stats = torch.zeros(LOCAL, dtype=torch.int32, device="npu")
                self.y.fill_(float("nan"))
                self.baseline(stats)
                actual = self.y.cpu()
                check(
                    bool(torch.isfinite(actual).all() and actual.any()),
                    "invalid reference",
                )
                check(
                    bool((stats.cpu() == DP * rows * TOPK // EXPERTS).all()),
                    "native counts",
                )
                torch.save(actual, self.args.run / f"ref-{self.rank}-{rows}-{slot}.pt")
                pairs[str(slot)] = {"input": sha, "routes": int(stats.sum().item())}
        elif self.attn:
            pending = []
            reference = json.loads(
                (self.args.ref / f"native{self.rank}.json").read_text()
            )
            for slot in range(width):
                sha = fill(self.buf.acquire(slot, rows), self.rank, rows, slot)
                check(
                    sha == reference["samples"][f"{rows}x{SLOTS}"][str(slot)]["input"],
                    "input mismatch",
                )
                pending.append(self.dg.async_attn_send(self.buf, slot, LAYER))
                pairs[str(slot)] = {"input": sha}
            outputs = [self.dg.async_attn_recv(self.buf, t) for t in pending]
            for slot, y in enumerate(outputs):
                ref = torch.load(
                    self.args.ref / f"ref-{self.rank}-{rows}-{slot}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                pairs[str(slot)].update(report_error(y.cpu(), ref))
        else:
            for r in receipts:
                self.dg.async_mega_ffn(self.buf, r)
            actual = receipts.cpu().tolist()
            expected = Counter(
                (self.gens[s] + 1, dp * SLOTS + s, LAYER, rows, rows * TOPK // DP)
                for s in range(width)
                for dp in range(DP)
            )
            check(
                Counter(map(tuple, actual)) == expected,
                f"wrong receipt F{self.owner}: {actual}, expected {expected}",
            )
            pairs["receipts"] = actual
        self.record["samples"][key] = pairs
        self.save()
        if not self.native:
            print(
                "CHECK",
                key,
                self.rank,
                pairs
                if not self.attn
                else [p["bits_different"] for p in pairs.values()],
                flush=True,
            )
        for slot in range(width):
            self.gens[slot] += 1
        sync()

    def issue(self, rows: int, width: int) -> list:
        if self.native:
            return [self.baseline()]
        if self.attn:
            tickets = []
            for s in range(width):
                # The validated inputs are immutable. Acquiring orders reuse after Recv.
                self.buf.acquire(s, rows)
                tickets.append(self.dg.async_attn_send(self.buf, s, LAYER))
            return [self.dg.async_attn_recv(self.buf, t) for t in tickets]
        for _ in range(DP * width):
            self.dg.async_mega_ffn(self.buf)
        return []

    def time_case(self, rows: int, width: int) -> None:
        key = f"{rows}x{width}"
        steps = self.args.steps // width
        warm = self.args.warmup // width
        events = [torch.npu.Event(enable_timing=True) for _ in range(steps + 1)]
        for _ in range(warm):
            self.issue(rows, width)
        sync()
        start = time.monotonic_ns()
        events[0].record()
        for event in events[1:]:
            last = self.issue(rows, width)
            event.record()
        torch.npu.synchronize()
        end = time.monotonic_ns()
        times = [
            a.elapsed_time(b) / width
            for a, b in zip(events[:-1], events[1:], strict=True)
        ]
        check(all(math.isfinite(t) and t > 0 for t in times), "invalid timing")
        checks = []
        for s, y in enumerate(last):
            ref = torch.load(
                self.args.ref / f"ref-{self.rank}-{rows}-{s}.pt",
                weights_only=True,
                map_location="cpu",
            )
            checks.append(report_error(y.cpu(), ref))
        self.record["timings"][key] = {
            "ms_per_step": times,
            "start_ns": start,
            "end_ns": end,
            "checks": checks,
        }
        self.save()
        for slot in range(width):
            self.gens[slot] += warm + steps
        if self.rank in (0, DP):
            print(
                "TIMED", key, self.rank, "local_ms", statistics.mean(times), flush=True
            )
        sync()


def worker(args: argparse.Namespace) -> None:
    import torch_npu  # noqa: F401

    rank = int(os.environ["LOCAL_RANK"])
    native = args.mode == "native"
    torch.npu.set_device(rank)
    dg = importlib.import_module("deep_gemm" if native else "afd_deep_gemm")
    ext = Path(dg._C.__file__).resolve()
    check(
        ext.is_relative_to(Path(__file__).resolve().parent) != native, "wrong extension"
    )
    check(
        ("afd_deep_gemm._C" if native else "deep_gemm._C") not in sys.modules,
        "mixed modules",
    )
    dist.init_process_group(
        "hccl", device_id=torch.device("npu", rank), timeout=timedelta(seconds=180)
    )
    try:
        check(
            dist.get_world_size() == (DP if native else DP * 2)
            and rank == dist.get_rank(),
            "wrong group",
        )
        dist.all_reduce(torch.ones(1, device="npu"))
        torch.npu.synchronize()
        case = Case(args, rank, dg)
        print("READY", args.mode, rank, flush=True)
        for rows in SHAPES:
            if native:
                case.validate(rows, SLOTS)
                fill(
                    tuple(
                        t[:rows]
                        for t in (
                            case.buf.x,
                            case.buf.x_sf,
                            case.buf.topk_idx,
                            case.buf.topk_weights,
                        )
                    ),
                    rank,
                    rows,
                    0,
                )
                case.time_case(rows, 1)
            else:
                for width in (2, 1) if args.reverse_slots else (1, 2):
                    case.validate(rows, width)
                    case.time_case(rows, width)
        if native:
            case.buf.destroy()
        else:
            case.buf.finish()
        print("DONE", args.mode, rank, flush=True)
    finally:
        dist.destroy_process_group()


def summary(args: argparse.Namespace) -> None:
    reports = {}
    for mode, root, size in (("native", args.ref, DP), ("split", args.run, DP * 2)):
        reports[mode] = [
            json.loads((root / f"{mode}{r}.json").read_text()) for r in range(size)
        ]
    result = {
        "steps": args.steps,
        "warmup": args.warmup,
        "reverse_slots": args.reverse_slots,
        "cases": {},
    }
    errors = 0
    for rows in SHAPES:
        for mode, width in (("native", 1), ("split", 1), ("split", 2)):
            key = f"{rows}x{width}"
            ranks = reports[mode]
            timings = [r["timings"][key] for r in ranks]
            steps = args.steps // width
            check(all(len(x["ms_per_step"]) == steps for x in timings), "step mismatch")
            # Four DP clocks are independent. Take the bottleneck over the full stream,
            # since round N from different asynchronous DPs need not be aligned.
            duration = max(sum(t["ms_per_step"]) for t in timings[:DP]) * width
            wall = (
                max(t["end_ns"] for t in timings) - min(t["start_ns"] for t in timings)
            ) * 1e-6
            times = [ms for r in timings[:DP] for ms in r["ms_per_step"]]
            checks = [c for t in timings[:DP] for c in t["checks"]]
            if mode == "split":
                checks.extend(c for r in ranks[:DP] for c in r["samples"][key].values())
            diff = sum(c["bits_different"] for c in checks)
            errors += diff
            tokens = DP * rows * args.steps
            metrics = dict(
                ms=duration / args.steps,
                p50=statistics.median(times),
                p95=sorted(times)[math.ceil(0.95 * len(times)) - 1],
                tps=tokens * 1000 / duration,
                per_card=tokens * 1000 / duration / len(ranks),
                wall_tps=tokens * 1000 / wall,
                checks=len(checks),
                different=diff,
                max_abs=max(c["max_abs"] for c in checks),
                rel_l2=max(c["rel_l2"] for c in checks),
                # Early logs used FP32 reductions. For equal, finite, nonzero
                # vectors the exact cosine follows from the bit comparison.
                cos_min=min(
                    1.0 if c["bits_different"] == 0 else c["cosine"] for c in checks
                ),
            )
            result["cases"][mode + key] = metrics
            print(mode, key, json.dumps(metrics))
    summary_file = args.run / "equal_summary.json"
    summary_file.write_text(json.dumps(result, indent=2) + "\n")
    with zipfile.ZipFile(
        args.run / "equal_metrics.zip", "w", zipfile.ZIP_DEFLATED
    ) as z:
        z.write(summary_file, summary_file.name)
        for mode, root in (("native", args.ref), ("split", args.run)):
            for i in range(len(reports[mode])):
                path = root / f"{mode}{i}.json"
                z.write(path, f"raw/{path.name}")
    check(errors == 0, "Non-bitwise output; inspect summary.json")
    print(
        "PASS EQUAL 4DP BF16 outputs, input and weight hashes, EP counts and F receipts"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("native", "split", "summary"))
    parser.add_argument("run", type=Path)
    parser.add_argument("ref", type=Path)
    parser.add_argument("--reverse-slots", action="store_true")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    options = parser.parse_args()
    check(
        all(n > 0 and n % SLOTS == 0 for n in (options.steps, options.warmup)),
        "steps and warmup must be positive and even",
    )
    if options.mode == "summary":
        summary(options)
    else:
        worker(options)
