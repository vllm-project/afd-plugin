# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Validate and compare the device-task CSVs from two paired CAM launches."""

import argparse
import csv
import json
import re
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median

STAGES = {
    "DS": "AfdAsyncDispatchSend",
    "DR": "AfdAsyncDispatchRecv",
    "CS": "AfdAsyncCombineSend",
    "CR": "AfdAsyncCombineRecv",
}


def read_arm(root, arm):
    if (root / "exit.rc").read_text().strip() != "0":
        raise ValueError(f"{root} did not complete cleanly")
    events = defaultdict(list)
    raw = (root / "runner.log").read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\{"event": "paired_', raw):
        # msprof may join two complete rank objects onto the same stdout line.
        row, _ = decoder.raw_decode(raw, match.start())
        if row["arm"] != arm:
            raise ValueError(f"mixed arms in {root}")
        events[row["event"]].append(row)
    contracts = sorted(events["paired_protocol"], key=lambda row: row["rank"])
    ranks = len(contracts)
    if ranks not in (4, 8) or [row["rank"] for row in contracts] != list(range(ranks)):
        raise ValueError(f"incomplete rank contracts in {root}")
    for event in ("paired_owner", "paired_pass"):
        if sorted(row["rank"] for row in events[event]) != list(range(ranks)):
            raise ValueError(f"missing or duplicate {event} in {root}")

    names = {
        name + ("V2" if arm == "v2" else ""): stage for stage, name in STAGES.items()
    }
    tasks = defaultdict(list)
    for path in sorted(root.glob("op_summary*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                stage = names.get(row["Op Name"])
                if stage:
                    tasks[int(row["Device_id"]), stage].append(row)

    results = {}
    for spec in contracts:
        rank, device = spec["rank"], spec["device"]
        warmup, samples = spec["warmup"], spec["samples"]
        count = 1 + warmup + samples
        progress = sorted(
            (row for row in events["paired_sample"] if row["rank"] == rank),
            key=lambda row: row["iteration"],
        )
        if [row["iteration"] for row in progress] != list(range(count)):
            raise ValueError(f"incomplete iterations for {arm} rank {rank}")
        if [row["iteration"] for row in progress if row["oracle_checked"]] != [
            0,
            count - 1,
        ]:
            raise ValueError(f"missing start or end oracle for {arm} rank {rank}")
        for stage in ("DS", "CR") if rank < ranks // 2 else ("DR", "CS"):
            rows = sorted(
                tasks.pop((device, stage), []),
                key=lambda row: float(row["Task Start Time(us)"]),
            )
            identities = {
                (row["Task Start Time(us)"], row["Stream ID"], row["Task ID"])
                for row in rows
            }
            if len(rows) != count or len(identities) != count:
                raise ValueError(
                    f"expected {count} distinct {arm} tasks on device "
                    f"{device}/{stage}, found {len(rows)}"
                )
            measured = rows[1 + warmup :]
            durations = [float(row["Task Duration(us)"]) for row in measured]
            if min(durations) <= 0:
                raise ValueError(
                    f"non-positive duration for {arm} device {device}/{stage}"
                )
            results[(rank, stage)] = {
                "p50_us": median(durations),
                "p95_us": sorted(durations)[ceil(0.95 * samples) - 1],
                "blocks": sorted({int(row["Block Num"]) for row in measured}),
                "samples_us": durations,
            }
    if tasks:
        raise ValueError(f"uncategorized operator tasks in {root}: {sorted(tasks)}")
    return [
        {key: value for key, value in row.items() if key != "arm"} for row in contracts
    ], results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v1", type=Path)
    parser.add_argument("v2", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    v1_spec, v1 = read_arm(args.v1, "v1")
    v2_spec, v2 = read_arm(args.v2, "v2")
    if v1_spec != v2_spec:
        raise ValueError("V1 and V2 rank, input or sampling contracts differ")
    result = {
        "rank_specs": v1_spec,
        "stages": [
            {"rank": rank, "op": stage, "v1": v1[rank, stage], "v2": v2[rank, stage]}
            for rank, stage in sorted(v1)
        ],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in result["stages"]:
        print(
            row["rank"],
            row["op"],
            *(
                f"{row[arm]['p50_us']:.3f}/{row[arm]['p95_us']:.3f}"
                for arm in ("v1", "v2")
            ),
        )


if __name__ == "__main__":
    main()
