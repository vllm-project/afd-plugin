#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Aggregate per-case JSON results from the phase-3 full-graph matrix.

Reads one or more per-case JSON result files (or a directory of them) and
emits a Markdown summary table plus a machine-readable aggregate JSON.

Evidence classes are strictly separated:
  - ``MOCK/CPU``  : results produced on CPU or with mock kernels. Never
                    labeled NPU verified.
  - ``REAL_NPU``  : results from real-card runs (evidence == "REAL_NPU").

A mock pass can never upgrade itself to NPU verified: the ``verified_npu``
column is only True when evidence is REAL_NPU and status is PASS.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FIELDS = [
    "case",
    "mode",
    "sha256",
    "completion",
    "output_diff",
    "cam_ds_cr_pair",
    "generation_range",
    "window_state",
    "graph_captures",
    "graph_replays",
    "host_per_layer_launch",
    "tpot_ms",
    "throughput_tok_s",
    "status",
]

VALID_STATUS = {"PASS", "FAIL", "NOT_RUN"}
VALID_EVIDENCE = {"MOCK/CPU", "REAL_NPU"}


def classify_evidence(record: dict) -> str:
    ev = str(record.get("evidence", record.get("device", "MOCK/CPU"))).upper()
    if ev in {"REAL_NPU", "NPU"}:
        return "REAL_NPU"
    return "MOCK/CPU"


def normalize(record: dict) -> dict:
    status = str(record.get("status", "NOT_RUN")).upper()
    if status not in VALID_STATUS:
        status = "FAIL"
    out = {f: record.get(f, "n/a") for f in FIELDS}
    out["status"] = status
    out["evidence"] = classify_evidence(record)
    out["verified_npu"] = out["evidence"] == "REAL_NPU" and status == "PASS"
    return out


def load_records(paths: list[str]) -> list[dict]:
    files: list[Path] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            files.extend(sorted(path.glob("*.json")))
        elif path.is_file():
            files.append(path)
        else:
            print(f"warning: {p} does not exist, skipping", file=sys.stderr)
    records = []
    for f in files:
        try:
            data = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(f"warning: cannot parse {f}: {exc}", file=sys.stderr)
            continue
        if isinstance(data, list):
            records.extend(data)
        elif isinstance(data, dict):
            if "results" in data and isinstance(data["results"], list):
                records.extend(data["results"])
            else:
                records.append(data)
    return [normalize(r) for r in records if isinstance(r, dict)]


def markdown_table(records: list[dict]) -> str:
    cols = ["case", "mode", "evidence", "verified_npu", "status",
            "completion", "output_diff", "cam_ds_cr_pair", "generation_range",
            "window_state", "graph_captures", "graph_replays",
            "host_per_layer_launch", "tpot_ms", "throughput_tok_s", "sha256"]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for r in records:
        sha = str(r["sha256"])
        if len(sha) == 64:
            sha = sha[:12] + "…"
        cells = [str(r.get(c, "n/a")) for c in cols[:-1]] + [sha]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def summarize(records: list[dict]) -> dict:
    counts = {"PASS": 0, "FAIL": 0, "NOT_RUN": 0}
    ev_counts = {"MOCK/CPU": 0, "REAL_NPU": 0}
    for r in records:
        counts[r["status"]] += 1
        ev_counts[r["evidence"]] += 1
    return {
        "total": len(records),
        "status_counts": counts,
        "evidence_counts": ev_counts,
        "npu_verified_passes": sum(1 for r in records if r["verified_npu"]),
        "records": records,
    }


def self_test() -> int:
    mock = {"case": "t-mock", "mode": "FULL", "sha256": "0" * 64,
            "status": "PASS", "evidence": "MOCK/CPU", "graph_replays": 10}
    npu = {"case": "t-npu", "mode": "FULL", "sha256": "1" * 64,
           "status": "PASS", "evidence": "REAL_NPU", "graph_replays": 10}
    notrun = {"case": "t-skip", "mode": "FULL", "status": "bogus"}
    records = [normalize(mock), normalize(npu), normalize(notrun)]
    assert records[0]["verified_npu"] is False, "mock pass must not be NPU verified"
    assert records[1]["verified_npu"] is True
    assert records[2]["status"] == "FAIL", "invalid status must degrade to FAIL"
    agg = summarize(records)
    assert agg["npu_verified_passes"] == 1
    assert agg["evidence_counts"]["MOCK/CPU"] == 2
    md = markdown_table(records)
    assert "verified_npu" in md and "t-npu" in md
    json.dumps(agg, indent=2, sort_keys=True)  # must be JSON-serializable
    print("self-test OK: JSON + Markdown generation verified (no NPU needed)")
    print(md)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*",
                        help="per-case JSON result files or directories")
    parser.add_argument("--out-json", help="write aggregate JSON here")
    parser.add_argument("--out-md", help="write Markdown table here")
    parser.add_argument("--self-test", action="store_true",
                        help="verify JSON/Markdown generation without NPU")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    if not args.inputs:
        parser.error("at least one input path or --self-test is required")

    records = load_records(args.inputs)
    agg = summarize(records)
    md = ("# Phase-3 Full-Graph Matrix Summary\n\n"
          "Evidence: REAL_NPU = real-card run; MOCK/CPU = never NPU verified.\n\n"
          + markdown_table(records) + "\n")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(agg, indent=2, sort_keys=True) + "\n")
    if args.out_md:
        Path(args.out_md).write_text(md)
    if not args.out_json and not args.out_md:
        print(md)
        print(json.dumps({k: v for k, v in agg.items() if k != "records"},
                         indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
