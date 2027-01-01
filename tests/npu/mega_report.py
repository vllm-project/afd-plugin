# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Summarize diagnostic or qualified timings from standalone Mega runs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from tests.npu.mega_common import summarize


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument(
        "--reservation", type=Path, help="Require successful matching guard evidence"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_text())
    rounds = [step for step in result["rounds"] if step["phase"] == "timed"]
    config = result["config"]
    world = config["attention_ranks"] + config["ffn_ranks"]
    if not rounds or len(rounds) != config["iterations"]:
        raise ValueError("missing formal timing rounds")
    for step in rounds:
        if [rank["rank"] for rank in step["ranks"]] != list(range(world)):
            raise ValueError("missing or unordered ranks")
    valid = (
        result["status"] == "passed" and result.get("measurement_mode") == "unprofiled"
    )
    qualified = False
    if args.reservation is not None:
        reservation = json.loads(args.reservation.read_text())
        marker = result.get("reservation")
        qualified = (
            valid
            and isinstance(marker, str)
            and bool(marker.strip())
            and reservation.get("status") == "passed"
            and reservation.get("marker") == marker
        )
    lines = [
        "# Mega timing summary",
        "",
        f"- Operator report: `{result['status']}`.",
        f"- Timing classification: **{'qualified' if qualified else 'diagnostic'}**.",
        f"- Qualified for formal timing: **{'yes' if qualified else 'no'}**.",
        f"- Numerical reference: `{result.get('accuracy_reference', 'legacy_fp32')}`; "
        f"relative L2 `{config['relative_l2']}`, peak `{config['peak_error']}`, "
        f"atol `{config['atol']}`.",
        f"- Included rounds: {len(rounds)}, exclusively `phase=timed`.",
        f"- Excluded rounds: {len(result['rounds']) - len(rounds)} (preflight/warmup).",
        "",
        "| Rank | Metric | Samples | Median ms | Mean ms | P95 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    def row(rank: str, metric: str, values: list[float]) -> None:
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError(f"invalid timing in {rank}/{metric}")
        stats = summarize(values)
        lines.append(
            f"| {rank} | {metric} | {stats['count']} | {stats['median_ms']:.3f} | "
            f"{stats['mean_ms']:.3f} | {stats['p95_ms']:.3f} |"
        )

    row(
        "all",
        "max host-to-completion",
        [
            max(rank["host_to_completion_ms"] for rank in step["ranks"])
            for step in rounds
        ],
    )
    for rank in range(world):
        for metric in (
            "atten_send_ms",
            "atten_recv_ms",
            "device_chain_ms",
            "host_to_completion_ms",
        ):
            if metric in rounds[0]["ranks"][rank]:
                row(str(rank), metric, [step["ranks"][rank][metric] for step in rounds])
        if "mega_ffn_calls_ms" in rounds[0]["ranks"][rank]:
            row(
                str(rank),
                "mega_ffn_calls_ms",
                [
                    value
                    for step in rounds
                    for value in step["ranks"][rank]["mega_ffn_calls_ms"]
                ],
            )
    args.output.write_text("\n".join(lines) + "\n")
    print(args.output)
    # Direct runs can still produce a diagnostic report. An explicit request
    # for qualification fails closed on missing, stale or invalid evidence.
    return 0 if qualified or (valid and args.reservation is None) else 1


if __name__ == "__main__":
    raise SystemExit(main())
