# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Paired CAM V2 task durations on A/F. Never subtract event timings across devices."""

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path
from statistics import median, quantiles

NAMES = {
    "AfdAsyncDispatchSendV2": "DS",
    "CamAfdFfnPollTimestampV2": "Poll",
    "CamAfdFfnReferenceSchedulerV2": "Scheduler",
    "AfdAsyncDispatchRecvV2": "DR",
}
CASES = ("32-hot", "32-spread", "512-spread", "512-hot")
WARMUP = 20
STEPS = 120


def describe(samples):
    assert len(samples) == 100 and min(samples) > 0
    return {
        "p50": median(samples),
        "p95": quantiles(samples, n=20, method="inclusive")[18],
        "samples": samples,
    }


def parse(path: Path, world: int):
    by_rank = {}
    for csv_path in sorted((path / "prof").glob("op_summary*.csv")):
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["Op Name"] in NAMES]
        if not rows:
            continue
        device = int(rows[0]["Device_id"])
        assert {int(r["Device_id"]) for r in rows} == {device}
        assert len({r["Stream ID"] for r in rows}) == 1
        by_rank.setdefault(device, []).extend(rows)
    assert sorted(by_rank) == list(range(world)), (path, sorted(by_rank))
    out = {case: {} for case in CASES}
    for device, rows in by_rank.items():
        stages = ["DS"] if device < world // 2 else ["Poll", "Scheduler", "DR"]
        rows.sort(key=lambda r: Decimal(r["Task Start Time(us)"].strip()))
        assert [NAMES[r["Op Name"]] for r in rows] == stages * (len(CASES) * STEPS), (
            device,
            len(rows),
        )
        for number, case in enumerate(CASES):
            group = {stage: [] for stage in stages}
            if len(stages) > 1:
                group.update(local=[], span=[])
            for n in range(number * STEPS + WARMUP, (number + 1) * STEPS):
                current = rows[n * len(stages) : (n + 1) * len(stages)]
                values = [float(r["Task Duration(us)"]) for r in current]
                for name, value in zip(stages, values, strict=True):
                    group[name].append(value)
                if len(stages) > 1:
                    group["local"].append(sum(values))
                    gap = Decimal(current[-1]["Task Start Time(us)"].strip()) - Decimal(
                        current[0]["Task Start Time(us)"].strip()
                    )
                    group["span"].append(float(gap) + values[-1])
            out[case][device] = {k: describe(v) for k, v in group.items()}
            out[case][device]["blocks"] = sorted(
                set((NAMES[r["Op Name"]], int(r["Block Num"])) for r in rows)
            )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("ranks", type=int)
    parser.add_argument("arms", nargs="+")
    args = parser.parse_args()
    result = {}
    for arm in args.arms:
        root = args.root / arm
        assert (root / "exit.rc").read_text().strip() == "0", root
        raw_log = (root / "torchrun.log").read_text(errors="replace")
        assert raw_log.count('"event": "ready-perf-pass"') == args.ranks
        assert raw_log.count('"event": "case-pass"') == 4 * args.ranks
        assert (
            raw_log.count('"event": "role_return_checked"')
            == 4 * STEPS * args.ranks // 2
        )
        result[arm] = parse(root, args.ranks)
    report = []
    for case in CASES:
        for arm in args.arms:
            ranks = result[arm][case]
            row = {"case": case, "arm": arm}
            for stage in ("DS", "Poll", "Scheduler", "DR", "local", "span"):
                for q in ("p50", "p95"):
                    v = [d[stage][q] for d in ranks.values() if stage in d]
                    row[stage + "_" + q] = round(median(v), 3)
                    row[stage + "_" + q + "_min"] = round(min(v), 3)
                    row[stage + "_" + q + "_max"] = round(max(v), 3)
            report.append(row)
            print(
                case,
                arm,
                " ".join(f"{k}={v}" for k, v in row.items() if k.endswith("_p50")),
            )
    with (args.root / "metrics.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    (args.root / "samples.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
