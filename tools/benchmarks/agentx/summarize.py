#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Summarize AgentX cells for a prefill/decode comparison.

``summarize.py CELL_DIR`` reads a cell written by ``run_agentx.sh`` (``run.env``,
AgentX's ``profile_export_aiperf.json`` and the ``metrics.tsv`` scrape) and
writes ``summary.json`` and ``summary.md`` next to them.

``summarize.py --table CELL_DIR... [--out comparison.md]`` puts several
summarized cells in one table, with the gain of each cell over the native P/D
cell of the same hardware and load point, per decode GPU and per total GPU.

Standard library only, so it runs in any Python 3.9+.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

AGENTX_EXPORT = "profile_export_aiperf.json"
# AgentX metric tag -> (summary key prefix, statistics to keep)
AGENTX_METRICS = {
    "output_token_throughput": ("output_tok_s", ("avg",)),
    "input_token_throughput": ("input_tok_s", ("avg",)),
    "request_throughput": ("request_s", ("avg",)),
    "time_to_first_token": ("ttft_ms", ("avg", "p50", "p95")),
    "inter_token_latency": ("itl_ms", ("avg", "p50", "p95")),
    "input_sequence_length": ("isl", ("avg",)),
    "output_sequence_length": ("osl", ("avg",)),
    "request_count": ("requests", ("avg",)),
    "error_request_count": ("failed_requests", ("avg",)),
}
KV_USAGE = "vllm:kv_cache_usage_perc"
RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting"


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.startswith("#"):
                values[key.strip()] = value.strip()
    return values


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    index = (len(ordered) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def agentx_export(cell: Path) -> dict[str, Any] | None:
    found = (
        sorted((cell / "agentx").rglob(AGENTX_EXPORT))
        if (cell / "agentx").is_dir()
        else []
    )
    if not found:
        return None
    return json.loads(found[0].read_text(encoding="utf-8"))


def window(export: dict[str, Any] | None) -> tuple[float, float]:
    """The measured window as epoch seconds (AgentX writes local time)."""
    if not export:
        return -math.inf, math.inf
    bounds = []
    for key in ("start_time", "end_time"):
        try:
            bounds.append(datetime.fromisoformat(str(export[key])).timestamp())
        except (KeyError, TypeError, ValueError):
            bounds.append(math.inf if key == "end_time" else -math.inf)
    return bounds[0], bounds[1]


def read_scrape(path: Path, start: float, end: float) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        return [row for row in rows if start <= float(row["timestamp"]) <= end]


def per_sample(
    rows: Iterable[dict[str, str]], role: str, metric: str
) -> dict[str, list[float]]:
    """Values of one gauge per scrape timestamp, one per engine."""
    samples: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["role"] == role and row["metric"] == metric:
            samples[row["timestamp"]].append(float(row["value"]))
    return samples


def counter_delta(
    rows: list[dict[str, str]], role: str, prefix: str, label: str = ""
) -> float:
    """Growth of a counter over the window, summed over its series."""
    first: dict[tuple[str, str, str], float] = {}
    last: dict[tuple[str, str, str], float] = {}
    for row in rows:
        if (
            row["role"] != role
            or not row["metric"].startswith(prefix)
            or label not in row["labels"]
        ):
            continue
        key = (row["endpoint"], row["metric"], row["labels"])
        first.setdefault(key, float(row["value"]))
        last[key] = float(row["value"])
    return sum(last[key] - first[key] for key in last)


def scrape_summary(rows: list[dict[str, str]]) -> dict[str, float]:
    out: dict[str, float] = {}
    kv = [
        mean(v) * 100 for _, v in sorted(per_sample(rows, "decode", KV_USAGE).items())
    ]
    running = [sum(v) for _, v in sorted(per_sample(rows, "decode", RUNNING).items())]
    waiting = [sum(v) for _, v in sorted(per_sample(rows, "prefill", WAITING).items())]
    if kv:
        out.update(decode_kv_pct_mean=mean(kv), decode_kv_pct_p95=percentile(kv, 0.95))
    if running:
        out.update(
            decode_running_mean=mean(running),
            decode_running_p95=percentile(running, 0.95),
        )
    if waiting:
        third = max(1, len(waiting) // 3)
        out.update(
            prefill_waiting_mean=mean(waiting),
            prefill_waiting_first_third=mean(waiting[:third]),
            prefill_waiting_last_third=mean(waiting[-third:]),
        )
    for role in ("prefill", "decode"):
        queries = counter_delta(rows, role, "vllm:prefix_cache_queries")
        if queries > 0:
            hits = counter_delta(rows, role, "vllm:prefix_cache_hits")
            out[f"{role}_prefix_hit_pct"] = 100 * hits / queries
    external = counter_delta(
        rows, "decode", "vllm:prompt_tokens_by_source", "external_kv_transfer"
    )
    if external:
        out["decode_external_kv_tokens"] = external
    return out


def summarize(cell: Path) -> dict[str, Any]:
    env = read_env(cell / "run.env")
    export = agentx_export(cell)
    summary: dict[str, Any] = {
        "run_id": cell.name,
        "settings": env,
        "missing": [],
    }
    metrics: dict[str, float] = {}
    if export is None:
        summary["missing"].append(f"agentx/{AGENTX_EXPORT}")
    else:
        for tag, (name, stats) in AGENTX_METRICS.items():
            result = export.get(tag)
            if not isinstance(result, dict):
                summary["missing"].append(tag)
                continue
            for stat in stats:
                if result.get(stat) is not None:
                    key = name if stats == ("avg",) else f"{name}_{stat}"
                    metrics[key] = float(result[stat])
        summary["was_cancelled"] = export.get("was_cancelled")
    start, end = window(export)
    scrape = read_scrape(cell / "metrics.tsv", start, end)
    if not scrape:
        summary["missing"].append("metrics.tsv")
    metrics.update(scrape_summary(scrape))

    decode_gpus = float(env.get("DECODE_GPUS") or "nan")
    prefill_gpus = float(env.get("PREFILL_GPUS") or "nan")
    if "output_tok_s" in metrics:
        metrics["output_tok_s_per_decode_gpu"] = metrics["output_tok_s"] / decode_gpus
        metrics["output_tok_s_per_total_gpu"] = metrics["output_tok_s"] / (
            decode_gpus + prefill_gpus
        )
    if "input_tok_s" in metrics:
        metrics["input_tok_s_per_prefill_gpu"] = metrics["input_tok_s"] / prefill_gpus
    summary["metrics"] = metrics
    return summary


def fmt(value: Any, digits: int = 2) -> str:
    if isinstance(value, float):
        return "—" if math.isnan(value) else f"{value:,.{digits}f}"
    return "—" if value is None else str(value)


CELL_ROWS: list[tuple[str, str | tuple[str, ...]]] = [
    ("Output tok/s per decode GPU", "output_tok_s_per_decode_gpu"),
    ("Output tok/s per total GPU", "output_tok_s_per_total_gpu"),
    ("Output tok/s", "output_tok_s"),
    ("Input tok/s per prefill GPU", "input_tok_s_per_prefill_gpu"),
    ("Requests/s", "request_s"),
    ("TTFT mean / P95 (ms)", ("ttft_ms_avg", "ttft_ms_p95")),
    ("ITL mean / P95 (ms)", ("itl_ms_avg", "itl_ms_p95")),
    ("ISL / OSL mean", ("isl", "osl")),
    ("Decode KV pool mean / P95 (%)", ("decode_kv_pct_mean", "decode_kv_pct_p95")),
    (
        "Effective decode concurrency mean / P95",
        ("decode_running_mean", "decode_running_p95"),
    ),
    (
        "Prefill queue mean / first third / last third",
        (
            "prefill_waiting_mean",
            "prefill_waiting_first_third",
            "prefill_waiting_last_third",
        ),
    ),
    (
        "Prefix hit % prefill / decode",
        ("prefill_prefix_hit_pct", "decode_prefix_hit_pct"),
    ),
    ("Requests / failed", ("requests", "failed_requests")),
]


def value_text(metrics: dict[str, float], key: str | tuple[str, ...]) -> str:
    keys = (key,) if isinstance(key, str) else key
    return " / ".join(fmt(metrics.get(k, math.nan)) for k in keys)


def cell_markdown(summary: dict[str, Any]) -> str:
    env, metrics = summary["settings"], summary["metrics"]
    facts = [
        f"Deployment `{env.get('DEPLOYMENT', '?')}`",
        f"load point `{env.get('LOAD_POINT', '?')}`",
        f"concurrency {env.get('CONCURRENCY', '?')}",
        (
            f"dataset `{env.get('DATASET', '?')}`"
            f" @ `{env.get('DATASET_REVISION', '?')[:12]}`"
        ),
        f"max context {env.get('MAX_CONTEXT_LENGTH', '?')}",
        (
            f"decode / prefill GPUs {env.get('DECODE_GPUS', '?')}"
            f" / {env.get('PREFILL_GPUS', '?')}"
        ),
        env.get("AGENTX_VERSION", "agentx ?"),
    ]
    lines = [
        f"# AgentX cell {summary['run_id']}",
        "",
        ", ".join(facts) + ".",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    lines += [f"| {label} | {value_text(metrics, key)} |" for label, key in CELL_ROWS]
    if summary["missing"]:
        missing = ", ".join(f"`{m}`" for m in summary["missing"])
        lines += ["", f"Missing from the cell: {missing}"]
    return "\n".join(lines) + "\n"


TABLE_COLUMNS = [
    "Cell",
    "Deployment",
    "Conc.",
    "GPUs (P / D)",
    "Out tok/s / decode GPU",
    "Gain vs PD (decode GPU)",
    "Out tok/s / total GPU",
    "Gain vs PD (total GPU)",
    "TTFT mean (s)",
    "ITL mean (ms)",
    "KV mean / P95 (%)",
    "Eff. decode conc.",
    "ISL / OSL",
]


def gain(metrics: dict[str, float], base: dict[str, float], key: str) -> str:
    """Relative gain of a cell over its native P/D baseline."""
    if not base.get(key) or key not in metrics:
        return "—"
    return f"{100 * (metrics[key] / base[key] - 1):+.2f}%"


def table_row(summary: dict[str, Any], base: dict[str, float]) -> list[str]:
    env, m = summary["settings"], summary["metrics"]
    native = env.get("DEPLOYMENT") == "pd-native"
    per_decode, per_total = "output_tok_s_per_decode_gpu", "output_tok_s_per_total_gpu"
    return [
        summary["run_id"],
        env.get("DEPLOYMENT", "?"),
        env.get("CONCURRENCY", "?"),
        f"{env.get('PREFILL_GPUS', '?')} / {env.get('DECODE_GPUS', '?')}",
        fmt(m.get(per_decode, math.nan)),
        "—" if native else gain(m, base, per_decode),
        fmt(m.get(per_total, math.nan)),
        "—" if native else gain(m, base, per_total),
        fmt(m.get("ttft_ms_avg", math.nan) / 1000, 3),
        fmt(m.get("itl_ms_avg", math.nan)),
        value_text(m, ("decode_kv_pct_mean", "decode_kv_pct_p95")),
        fmt(m.get("decode_running_mean", math.nan)),
        value_text(m, ("isl", "osl")),
    ]


def table(cells: list[Path]) -> str:
    summaries = []
    for cell in cells:
        path = cell / "summary.json"
        summaries.append(
            json.loads(path.read_text()) if path.is_file() else summarize(cell)
        )
    baseline: dict[tuple[str, str], dict[str, float]] = {}
    for s in summaries:
        env = s["settings"]
        if env.get("DEPLOYMENT") == "pd-native":
            baseline[(env.get("HW", ""), env.get("LOAD_POINT", ""))] = s["metrics"]
    lines = [
        "| " + " | ".join(TABLE_COLUMNS) + " |",
        "| " + " | ".join(["---"] * len(TABLE_COLUMNS)) + " |",
    ]
    for s in summaries:
        key = (s["settings"].get("HW", ""), s["settings"].get("LOAD_POINT", ""))
        lines.append("| " + " | ".join(table_row(s, baseline.get(key, {}))) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "cells", nargs="+", type=Path, help="cell directories (RESULT_DIR/RUN_ID)"
    )
    parser.add_argument(
        "--table", action="store_true", help="write one table over the cells"
    )
    parser.add_argument("--out", type=Path, help="table file (default: stdout)")
    args = parser.parse_args(argv)
    if args.table:
        text = table(args.cells)
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return 0
    for cell in args.cells:
        summary = summarize(cell)
        (cell / "summary.json").write_text(
            json.dumps(summary, indent=2, default=str) + "\n"
        )
        (cell / "summary.md").write_text(cell_markdown(summary))
        sys.stdout.write(cell_markdown(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
