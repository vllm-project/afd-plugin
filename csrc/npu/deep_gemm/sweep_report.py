# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Verify saved sweeps and compute card-nanoseconds per completed TopK route."""

import argparse
import csv
import json
import math
import statistics
import zipfile
from pathlib import Path

from ffn_profile import PipelineReport

ATTN = 4
SLOTS = 2
TOPK = 6
EXPERTS = 384
NS_PER_MS = 1_000_000
TICKS = (2_000_000, 6_000_000)
MAX_SPREAD_PCT = 5.0
MIN_PAIRS = 4
MODE_ORDER = ("ep4", "ep8", "cp4", "cp2", "cp1")


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def load(path):
    runs = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".json"):
                continue
            r = json.loads(z.read(name))
            mode = r["mode"]
            rank = r["rank"]
            check(
                mode in MODE_ORDER and name == f"{mode}-{rank}.json",
                "unexpected report",
            )
            group = runs.setdefault(mode, {})
            check(rank not in group, "duplicate rank")
            group[rank] = r
    for mode, v in runs.items():
        check(set(v) == set(range(4 if mode == "ep4" else 8)), f"missing {mode} ranks")
        check(
            all(r["series"].keys() == v[0]["series"].keys() for r in v.values()),
            "different shapes",
        )
    return runs


def verify(data, mode, rows, base):
    is_sync = mode.startswith("ep")
    group = [r["series"][str(rows)] for r in data]
    refs = [base[i]["series"][str(rows)] for i in range(ATTN)]
    for rank, (r, d) in enumerate(zip(data, group, strict=True)):
        where = f"{mode} {rows} rank{rank}"
        ref = refs[rank % ATTN]
        w = base[rank % ATTN]["weights"]
        if is_sync:
            check(r["weights"]["shared"] == w["shared"], where + " shared")
            if mode == "ep8":
                check(
                    r["weights"]["routed"]
                    == base[rank // 2]["weights"]["halves"][rank % 2],
                    where + " partition",
                )
            slots = ["0", "1"] if mode == "ep4" else [str(rank // ATTN)]
            for s in slots:
                check(d["inputs"][s] == ref["inputs"][s], where + " input")
                check(d["outputs"][s] == ref["outputs"][s], where + " output")
                counts = d["counters"][s]
                expected = rows * TOPK * len(group) // EXPERTS
                check(
                    counts == [expected] * (EXPERTS // len(group)),
                    where + " expert counts",
                )
        elif rank < ATTN:
            check(r["weights"] == w["shared"], where + " shared")
            for i in range(SLOTS):
                check(d["inputs"][i] == ref["inputs"][str(i)], where + " input")
                check(
                    d["initial"][i] == d["final"][i] == ref["outputs"][str(i)],
                    where + " output",
                )
        else:
            check(r["weights"] == w["routed"], where + " experts")
            cp = int(mode[2:])
            dp = ATTN // cp
            for key in ("initial", "final"):
                tickets = d[key]
                check(
                    sorted(t[1] for t in tickets) == list(range(dp * SLOTS)),
                    where + " queue coverage",
                )
                check(
                    all(t[2:] == [0, cp * rows, rows * TOPK // dp] for t in tickets),
                    where + " claims",
                )
                check(
                    sum(t[-1] for t in tickets) == SLOTS * rows * TOPK,
                    where + " route sum",
                )
    return group


def spread(values):
    return 100 * (max(values) - min(values)) / statistics.mean(values)


def collect(group, mode, rows):
    native = mode.startswith("ep")
    denom = rows * TOPK * (len(group) if native else ATTN)
    rounds = len(group[0]["rounds"])
    check(rounds >= 3 and all(len(d["rounds"]) == rounds for d in group), "round count")
    pairs = []
    for r in range(rounds):
        block = [part["rounds"][r] for part in group]
        check(len(block[0]) >= MIN_PAIRS, "too few pairs")
        for i, frame in enumerate(zip(*block, strict=True)):
            ticks = frame[0]["ticks"]
            check(
                ticks in TICKS and all(d["ticks"] == ticks for d in frame),
                "delay order",
            )
            if native:
                stages = dict(native=[d["native"] for d in frame])
            else:
                stages = dict(
                    send=[d["send"] for d in frame[:ATTN]],
                    ffn=[d["ffn"] for d in frame[ATTN:]],
                    recv=[d["recv"] for d in frame[:ATTN]],
                )
            pair = dict(mode=mode, rows=rows, round=r + 1, pair=i + 1, ticks=ticks)
            last = None
            late = 0
            cost = 0
            for k in ("native", "send", "ffn", "recv"):
                part = stages.get(k, [])
                pair[k + "_ms"] = None
                pair[k + "_ns"] = None
                if not part:
                    continue
                guard = (
                    min(d["before"] for d in part) - last if last is not None else None
                )
                check(guard is None or guard >= 0, "predecessor still active")
                if guard is not None:
                    pair[k + "_guard_us"] = guard / 1000
                last = max(d["done"] for d in part)
                for d in part:
                    check(
                        d["before"] <= d["submitted"] <= d["done"],
                        "invalid host timestamps",
                    )
                    check(
                        len(d["ms"]) == SLOTS and all(0 < t < 10000 for t in d["ms"]),
                        "invalid stage time",
                    )
                    check(0 < d["sleep_ms"] < 100, "invalid sleep")
                    late += int(
                        d["submitted"] - d["before"] >= d["sleep_ms"] * NS_PER_MS
                    )
                card_ms = sum(sum(d["ms"]) for d in part) / SLOTS
                pair[k + "_ms"] = card_ms / len(part)
                pair[k + "_ns"] = card_ms * NS_PER_MS / denom
                cost += pair[k + "_ns"]
            pair["card_ns_route"] = cost
            pair["late"] = late
            pairs.append(pair)
    return pairs


def aggregate(group, mode, n, pairs):
    valid = [p for p in pairs if not p["late"]]
    check(valid, f"{mode} {n} no submitted pairs")
    rounds = sorted({p["round"] for p in pairs})

    def avg(items, k="card_ns_route"):
        return statistics.mean(p[k] for p in items)

    byround = []
    controls = []
    for r in rounds:
        series = [p for p in valid if p["round"] == r]
        check(len(series) >= MIN_PAIRS, f"{mode} {n} round {r} too few samples")
        byround.append(avg(series))
        if mode.startswith("ep"):
            ctl = [d["control"][r - 1] for d in group]
            check(
                all(len(c) > 0 and all(0 < v < 10000 for v in c) for c in ctl),
                "invalid control",
            )
            controls.append(
                statistics.mean(map(statistics.mean, ctl)) * NS_PER_MS / (n * TOPK)
            )
    byticks = [avg([p for p in valid if p["ticks"] == t]) for t in TICKS]
    native = mode.startswith("ep")
    src = int(mode[2:]) if native else ATTN
    cost = avg(valid)
    record = dict(
        mode=mode,
        rows=n,
        sources=src,
        tokens=src * n,
        routes=src * n * TOPK,
        ffns_per_F=1 if native else ATTN // int(mode[2:]),
        pairs=len(valid),
        excluded=len(pairs) - len(valid),
        card_ns_route=cost,
        routes_per_card_s=1e9 / cost,
        round_spread_pct=spread(byround),
        delay_diff_pct=spread(byticks),
        p50=statistics.median(p["card_ns_route"] for p in valid),
        p95=sorted(p["card_ns_route"] for p in valid)[math.ceil(0.95 * len(valid)) - 1],
        ns_2ms=byticks[0],
        ns_6ms=byticks[1],
        continuous_ns=statistics.mean(t for d in group for c in d["control"] for t in c)
        * NS_PER_MS
        / (n * TOPK)
        if controls
        else None,
        continuous_spread_pct=spread(controls) if controls else None,
    )
    record["stable"] = max(spread(byround), spread(byticks)) <= MAX_SPREAD_PCT and len(
        valid
    ) >= 0.9 * len(pairs)
    for k in ("native", "send", "ffn", "recv"):
        for field in (k + "_ms", k + "_ns"):
            record[field] = avg(valid, field) if valid[0][field] is not None else None
    return record, [
        dict(
            mode=mode,
            rows=n,
            round=i + 1,
            card_ns_route=t,
            continuous_ns=controls[i] if controls else None,
        )
        for i, t in enumerate(byround)
    ]


def save(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def report(paths, out):
    check(len(set(f.resolve() for f in paths)) == len(paths), "duplicate archive")
    sources = [load(path) for path in paths]
    # Pre-switch archives always used contiguous pulls. Native EP references
    # are independent of the split kernel's source order.
    variants = {
        (
            rank.get("source_order", "contiguous"),
            rank.get("combine_transport", "mte"),
            rank.get("ffn_profile", False),
        )
        for src in sources
        for mode, ranks in src.items()
        if mode.startswith("cp")
        for rank in ranks.values()
    }
    check(
        len(variants) <= 1,
        "mixed DG source orders, Combine transports or FFN profile modes",
    )
    order, transport, profile = next(iter(variants), ("native", "native", False))
    pipeline = PipelineReport()
    print("DG source order", order, "Combine transport", transport)
    references = [src["ep4"] for src in sources if "ep4" in src]
    check(len(references) == 1, "supply a single complete native ep4 reference")
    result, rounds, pairs, separate = [], [], [], []
    for mode in MODE_ORDER:
        sizes = sorted(
            {int(n) for src in sources if mode in src for n in src[mode][0]["series"]}
        )
        if not sizes:
            print("MISSING", mode)
        for n in sizes:
            records = []
            frames = []
            labels = []
            combined = []
            for run, src in enumerate(sources, start=1):
                if mode not in src or str(n) not in src[mode][0]["series"]:
                    continue
                ranks = src[mode]
                group = verify(
                    [ranks[i] for i in range(len(ranks))], mode, n, references[0]
                )
                local = collect(group, mode, n)
                if profile and mode.startswith("cp"):
                    cp = int(mode[2:])
                    per_pair = SLOTS * ATTN // cp
                    for f_rank, data in enumerate(group[ATTN:]):
                        samples = data["ffn_pipeline"]
                        check(
                            len(samples) == per_pair * len(local), "FFN profile count"
                        )
                        for i, record in enumerate(samples):
                            check(
                                record[26:29] == [cp * n, 0, cp], "FFN profile geometry"
                            )
                            if not local[i // per_pair]["late"]:
                                pipeline.add(
                                    record,
                                    mode=mode,
                                    rows_per_A=n,
                                    f_rank=f_rank,
                                    source_order=order,
                                    combine_transport=transport,
                                )
                item, _ = aggregate(group, mode, n, local)
                records.append(item)
                separate.append(dict(run=run, **item))
                for point in local:
                    point["run"] = run
                    point["round"] += len(labels)
                frames.extend(local)
                labels.extend([run] * len(group[0]["rounds"]))
                if not combined:
                    combined = [dict(control=[]) for _ in group]
                for a, b in zip(combined, group, strict=True):
                    a["control"].extend(b.get("control", []))
            val, r = aggregate(combined, mode, n, frames)
            val["run_count"] = len(records)
            val["between_runs_pct"] = spread([v["card_ns_route"] for v in records])
            val["last_run_stable"] = records[-1]["stable"]
            for row, run in zip(r, labels, strict=True):
                row["run"] = run
            result.append(val)
            rounds.extend(r)
            pairs.extend(frames)
    out.mkdir(parents=True, exist_ok=True)
    for records in (result, separate, rounds, pairs):
        for record in records:
            split = record["mode"].startswith("cp")
            record["source_order"] = order if split else "native"
            record["combine_transport"] = transport if split else "native"
            record["ffn_profile"] = split and profile
    if profile:
        pipeline.save(out / "ffn_pipeline.csv")
    save(out / "per_run.csv", separate)
    table = {(r["rows"], r["mode"]): r for r in result}
    matched = []
    for rec in result:
        n = rec["rows"]
        if rec["mode"].startswith("cp"):
            for baseline, size in (("ep4", n), ("ep8", n), ("ep8", n // 2)):
                if (size, baseline) not in table:
                    continue
                ref = table[size, baseline]
                ratio = rec["card_ns_route"] / ref["card_ns_route"]
                sane = 0.1 < ratio < 10
                matched.append(
                    dict(
                        mode=rec["mode"],
                        source_order=order,
                        ffn_profile=profile,
                        combine_transport=transport,
                        rows=n,
                        global_tokens=4 * n,
                        baseline=baseline,
                        baseline_rows=size,
                        baseline_tokens=ref["tokens"],
                        card_ns_route=rec["card_ns_route"],
                        sync_ns_route=ref["card_ns_route"],
                        cost_change_pct=100 * (ratio - 1),
                        efficiency_ratio=1 / ratio,
                        stable=rec["stable"] and ref["stable"] and sane,
                    )
                )
                if not sane:
                    print("CHECK_MAGNITUDE", rec["mode"], n, baseline, size)
    if matched:
        save(out / "comparisons.csv", matched)
    # Hold the work of a single FFN claim fixed as fan-in changes.
    claims = []
    for rec in result:
        if rec["mode"].startswith("cp"):
            cp = int(rec["mode"][2:])
            calls = rec["ffns_per_F"]
            claims.append(
                dict(
                    source_order=order,
                    ffn_profile=profile,
                    combine_transport=transport,
                    input_rows_per_claim=cp * rec["rows"],
                    mode=rec["mode"],
                    rows_per_A=rec["rows"],
                    routes_per_F_per_claim=rec["routes"] // ATTN // calls,
                    rows_per_expert=cp * rec["rows"] * TOPK // EXPERTS,
                    mean_F_ms_per_claim=rec["ffn_ms"] / calls,
                    F_card_ns_route=rec["ffn_ns"],
                    total_card_ns_route=rec["card_ns_route"],
                    stable=rec["stable"],
                )
            )
    if claims:
        save(
            out / "claims.csv", sorted(claims, key=lambda r: r["input_rows_per_claim"])
        )
    save(out / "summary.csv", result)
    save(out / "rounds.csv", rounds)
    save(out / "pairs.csv", pairs)
    print("per source T | card ns/route (* check variation) | order", *MODE_ORDER)
    for n in sorted({r["rows"] for r in result}):
        print(
            n,
            *[
                f"{table[n, k]['card_ns_route']:.3f}"
                + ("" if table[n, k]["stable"] else "*")
                if (n, k) in table
                else "-"
                for k in MODE_ORDER
            ],
        )
    bad = [(v["mode"], v["rows"]) for v in result if not v["stable"]]
    print(
        "cells",
        len(result),
        "pairs",
        len(pairs),
        "late",
        sum(bool(p["late"]) for p in pairs),
        "review",
        bad,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.archives, args.out)
