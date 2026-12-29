# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Decode DG pipeline records after the run, without an NPU or torch."""

import csv
from collections import defaultdict
from math import ceil

# Offsets in async_mega_ffn.hpp. Timestamps on AIV1 are relative to its loop.
FIELDS = (  # noqa: SIM905 - mirror the four 64-byte regions in device order.
    "step claim_wait setup aic dispatch_wait linear1_wait ring_wait join "
    "blocks pull_begin pull_end push_begin push_end aiv drain "
    "pending_start pending_half pending_end pull_issue push_issue "
    "pull_ring_misses output_misses cq_misses polls "
    "weights source_mask rows layer width reserved0 reserved1 reserved2"
).split()
TIMES = (  # noqa: SIM905 - keep related elapsed times together.
    "claim_wait setup aic dispatch_wait linear1_wait ring_wait join "
    "pull_begin pull_end push_begin push_end aiv drain pull_issue push_issue "
    "weights overlap_window push_tail"
).split()


def decode(record):
    if len(record) != len(FIELDS) or min(record) < 0:
        raise ValueError("Invalid FFN profile record")
    d = dict(zip(FIELDS, record, strict=True))
    if not (
        d["step"]
        and d["aic"]
        and d["polls"]
        and 0 < d["source_mask"] < 16
        and d["source_mask"].bit_count() <= d["width"] <= 8
        and 0 <= d["layer"] < 40
        and d["pull_begin"] <= d["pull_end"] <= d["aiv"]
        and d["push_begin"] <= d["push_end"] <= d["aiv"]
        and d["dispatch_wait"] + d["linear1_wait"] + d["ring_wait"] <= d["aic"]
        and d["pull_issue"] + d["push_issue"] <= d["aiv"]
        and not any(record[29:])
    ):
        raise ValueError(f"Inconsistent FFN counters at step {d['step']}")
    d["overlap_window"] = max(
        0, min(d["pull_end"], d["push_end"]) - max(d["pull_begin"], d["push_begin"])
    )
    d["push_tail"] = d["aiv"] + d["drain"] - d["push_end"] if d["blocks"] else 0
    for sample in ("start", "half", "end"):
        mask = d[f"pending_{sample}"]
        if mask >= 16:
            raise ValueError("Invalid pending A mask")
        d[f"other_{sample}"] = int(bool(mask & ~d["source_mask"]))
    d["new_other_half"] = int(
        bool(d["pending_half"] & ~(d["pending_start"] | d["source_mask"]))
    )
    return d


class PipelineReport:
    """One sample per F claim. Never add times from different engines."""

    def __init__(self):
        self.groups = defaultdict(list)

    def add(self, record, **labels):
        d = decode(record)
        labels.update(width=d["width"], sources=d["source_mask"].bit_count())
        self.groups[tuple(labels.items())].append(d)

    def save(self, path):
        rows = []
        for key, samples in sorted(self.groups.items()):
            n = len(samples)
            row = dict(key, claims=n)
            totals = {k: sum(s[k] for s in samples) for k in samples[0]}
            for k in TIMES:
                row[k + "_cycles"] = round(totals[k] / n, 2)
            for k in ("dispatch_wait", "linear1_wait", "ring_wait"):
                row[k + "_pct"] = round(100 * totals[k] / totals["aic"], 3)
            for k in (
                "pull_ring_misses",
                "output_misses",
                "cq_misses",
                "polls",
                "blocks",
                "rows",
            ):
                row["mean_" + k] = round(totals[k] / n, 2)
            for k in ("other_start", "other_half", "other_end", "new_other_half"):
                row[k + "_pct"] = round(100 * totals[k] / n, 3)
            for k in ("aic", "dispatch_wait", "ring_wait", "push_tail"):
                values = sorted(s[k] for s in samples)
                for pct in (50, 95):
                    row[f"{k}_p{pct}_cycles"] = values[ceil(pct * n / 100) - 1]
            rows.append(row)
        if not rows:
            raise ValueError("No valid DG FFN samples")
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("FFN_PIPELINE", path, "claims", sum(r["claims"] for r in rows))


def add_worker(report, worker, records, phases, **labels):
    """Join device serials to live receipts in original ticket order."""
    tickets = [r for r in worker["receipts"] if r[0]]
    offset = previous = 0
    for width, record in zip(worker["claim_sizes"], records, strict=True):
        end = offset + width
        members = tickets[offset:end]
        mask = sum(1 << a for a in {r[1] // 2 for r in members})
        layer = members[0][2]
        if (
            record[0] <= previous
            or record[25:29] != [mask, sum(r[3] for r in members), layer, width]
            or any(r[2] != layer for r in members)
        ):
            raise ValueError("FFN profile and claim disagree")
        for phase, (lo, hi) in phases.items():
            if (
                not 0 <= lo <= hi <= len(tickets)
                or offset < lo < end
                or offset < hi < end
            ):
                raise ValueError("Invalid FFN profile phase boundary")
            if lo <= offset < hi:
                report.add(
                    record,
                    **labels,
                    phase=phase,
                    f_rank=worker["rank"],
                    layers="0-19" if layer < 20 else "20-39",
                )
        previous, offset = record[0], end
    if offset != len(tickets):
        raise ValueError("Missing FFN claims")
