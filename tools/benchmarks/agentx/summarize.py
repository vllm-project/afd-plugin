#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Summarize AgentX cells for a prefill/decode comparison.

``summarize.py CELL_DIR`` reads a cell written by ``run_agentx.sh``: ``run.env``,
and AgentX's ``profile_export_aiperf.json`` (client side) and
``server_metrics_export.json`` (the engines' ``/metrics``, which AgentX scrapes
over the measured window, warmup excluded). It writes ``summary.json`` and
``summary.md`` next to them. ``run.env``'s ``METRICS_PREFILL`` and
``METRICS_DECODE`` say which scraped endpoint is which role.

``summarize.py --table CELL_DIR... [--out comparison.md]`` puts the
measured cells in one table, one row per cell, so their throughput and
latency can be read side by side.

A cell whose run failed, was cancelled, or never finished keeps its row and
every number it did collect; it is marked incomplete in ``summary.md`` and in
the table's status column. That column also shows the current InferenceX verdict:
a complete cell is ``ok`` only when ``inferencex.py score`` accepted it with the
settings ``run.env`` holds and the AgentX exports the cell has now. A
``summary.json`` made from other settings is not used: the row is computed again.

Standard library only, so it runs in any Python 3.9+.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

AGENTX_EXPORT = "profile_export_aiperf.json"
SERVER_EXPORT = "server_metrics_export.json"
REQUESTS_EXPORT = "profile_export.jsonl"
# Written by inferencex.py, after the summary.
SCORE_DIR = "inferencex"
VALIDATION_FILE = "validation.json"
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
PREFIX_QUERIES = "vllm:prefix_cache_queries"
PREFIX_HITS = "vllm:prefix_cache_hits"
TOKENS_BY_SOURCE = "vllm:prompt_tokens_by_source"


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


def read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def metrics_url(url: str) -> str:
    """An endpoint as AgentX names it: with a scheme and the /metrics path."""
    url = url.strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url if url.endswith("/metrics") else url + "/metrics"


def endpoint_roles(env: dict[str, str]) -> dict[str, str]:
    roles: dict[str, str] = {}
    for role, key in (("prefill", "METRICS_PREFILL"), ("decode", "METRICS_DECODE")):
        for url in env.get(key, "").split():
            roles[metrics_url(url)] = role
    return roles


def role_series(
    export: dict[str, Any],
    roles: dict[str, str],
    role: str,
    name: str,
    **labels: str,
) -> list[dict[str, Any]]:
    """The series of one metric from the endpoints of one role, one per engine
    (and label set). A counter may be exported with or without ``_total``."""
    metrics = export.get("metrics", {})
    metric = metrics.get(name) or metrics.get(name + "_total") or {}
    return [
        series
        for series in metric.get("series", [])
        if roles.get(series.get("endpoint_url", "")) == role
        and all((series.get("labels") or {}).get(k) == v for k, v in labels.items())
    ]


def stat_sum(series: list[dict[str, Any]], stat: str) -> float:
    values = [(s.get("stats") or {}).get(stat) for s in series]
    return sum(v for v in values if v is not None)


def slice_values(
    series: list[dict[str, Any]], combine: Callable[[list[float]], float]
) -> list[float]:
    """One value per timeslice: the slice means of the series, combined.
    AgentX cuts every series at the same slice boundaries."""
    by_start: dict[int, list[float]] = defaultdict(list)
    for s in series:
        for timeslice in s.get("timeslices") or []:
            by_start[timeslice["start_ns"]].append(timeslice["avg"])
    return [combine(by_start[start]) for start in sorted(by_start)]


def server_summary(export: dict[str, Any], roles: dict[str, str]) -> dict[str, float]:
    out: dict[str, float] = {}
    kv = role_series(export, roles, "decode", KV_USAGE)
    if kv:
        out["decode_kv_pct_mean"] = 100 * stat_sum(kv, "avg") / len(kv)
        out["decode_kv_pct_p95"] = 100 * percentile(slice_values(kv, mean), 0.95)
    running = role_series(export, roles, "decode", RUNNING)
    if running:
        out["decode_running_mean"] = stat_sum(running, "avg")
        out["decode_running_p95"] = percentile(slice_values(running, sum), 0.95)
    waiting_series = role_series(export, roles, "prefill", WAITING)
    if waiting_series:
        waiting = slice_values(waiting_series, sum)
        third = max(1, len(waiting) // 3)
        out["prefill_waiting_mean"] = stat_sum(waiting_series, "avg")
        out["prefill_waiting_first_third"] = mean(waiting[:third])
        out["prefill_waiting_last_third"] = mean(waiting[-third:])
    for role in ("prefill", "decode"):
        queries = stat_sum(role_series(export, roles, role, PREFIX_QUERIES), "total")
        if queries > 0:
            hits = stat_sum(role_series(export, roles, role, PREFIX_HITS), "total")
            out[f"{role}_prefix_hit_pct"] = 100 * hits / queries
    prompt = stat_sum(role_series(export, roles, "decode", TOKENS_BY_SOURCE), "total")
    if prompt > 0:
        external = stat_sum(
            role_series(
                export, roles, "decode", TOKENS_BY_SOURCE, source="external_kv_transfer"
            ),
            "total",
        )
        out["decode_kv_transfer_pct"] = 100 * external / prompt
    return out


def incomplete_reasons(env: dict[str, str], summary: dict[str, Any]) -> list[str]:
    """Why a cell's run cannot be read as a complete measurement."""
    if not env:
        return ["no run.env"]
    reasons = []
    if env.get("AGENTX_EXIT") not in (None, "", "0"):
        reasons.append(f"agentx exit {env['AGENTX_EXIT']}")
    if summary.get("was_cancelled"):
        reasons.append("agentx cancelled")
    if not env.get("FINISHED"):
        reasons.append("run did not finish")
    return reasons


def summarize(cell: Path) -> dict[str, Any]:
    env = read_env(cell / "run.env")
    export = read_json(cell / "agentx" / AGENTX_EXPORT)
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
    server = read_json(cell / "agentx" / SERVER_EXPORT)
    roles = endpoint_roles(env)
    if server is None:
        summary["missing"].append(f"agentx/{SERVER_EXPORT}")
    else:
        scraped = set(server.get("summary", {}).get("endpoints_successful", []))
        summary["missing"] += [
            f"metrics of {url}" for url in roles if url not in scraped
        ]
        metrics.update(server_summary(server, roles))

    decode_gpus = float(env.get("DECODE_GPUS") or "nan")
    prefill_gpus = float(env.get("PREFILL_GPUS") or "nan")
    if "output_tok_s" in metrics:
        metrics["output_tok_s_per_decode_gpu"] = metrics["output_tok_s"] / decode_gpus
        metrics["output_tok_s_per_total_gpu"] = metrics["output_tok_s"] / (
            decode_gpus + prefill_gpus
        )
    if "input_tok_s" in metrics and prefill_gpus:
        metrics["input_tok_s_per_prefill_gpu"] = metrics["input_tok_s"] / prefill_gpus
    summary["metrics"] = metrics
    summary["incomplete"] = incomplete_reasons(env, summary)
    return summary


def current_summary(cell: Path) -> dict[str, Any]:
    """The cell's ``summary.json``, or a new summary when there is none or
    ``run.env`` changed since, or is gone: the per-GPU numbers depend on its GPU
    counts."""
    cached = read_json(cell / "summary.json")
    if cached is None or cached["settings"] != read_env(cell / "run.env"):
        return summarize(cell)
    return cached


def write_summary(cell: Path, summary: dict[str, Any]) -> None:
    (cell / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n"
    )
    (cell / "summary.md").write_text(cell_markdown(summary))


def export_digests(cell: Path) -> dict[str, str]:
    """The content of the exports behind the cell's numbers and verdict. Unlike a
    timestamp, it survives copying the cell."""
    exports = (
        cell / "agentx" / n for n in (REQUESTS_EXPORT, AGENTX_EXPORT, SERVER_EXPORT)
    )
    return {
        export.name: hashlib.sha256(export.read_bytes()).hexdigest()
        for export in exports
        if export.is_file()
    }


def changed_since_scoring(cell: Path, validation: dict[str, Any]) -> str | None:
    """What the verdict no longer describes, if anything."""
    if validation.get("settings") != read_env(cell / "run.env"):
        return "run.env"
    if validation.get("exports") != export_digests(cell):
        return "exports"
    return None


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
    ("Decode prompt tokens by KV transfer (%)", "decode_kv_transfer_pct"),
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
        f"max context {env.get('MAX_CONTEXT_LENGTH', '?') or 'uncapped'}",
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
    ]
    if summary.get("incomplete"):
        reasons = ", ".join(summary["incomplete"])
        lines += [
            f"Incomplete: {reasons}. The numbers below are what the run collected.",
            "",
        ]
    lines += ["| Metric | Value |", "| --- | ---: |"]
    lines += [f"| {label} | {value_text(metrics, key)} |" for label, key in CELL_ROWS]
    if summary["missing"]:
        missing = ", ".join(f"`{m}`" for m in summary["missing"])
        lines += ["", f"Missing from the cell: {missing}"]
    return "\n".join(lines) + "\n"


TABLE_COLUMNS = [
    "Cell",
    "Status",
    "Deployment",
    "Conc.",
    "Max context",
    "GPUs (P / D)",
    "Out tok/s / decode GPU",
    "Out tok/s / total GPU",
    "TTFT mean (s)",
    "ITL mean (ms)",
    "KV mean / P95 (%)",
    "Eff. decode conc.",
    "ISL / OSL",
]


def status_text(cell: Path, summary: dict[str, Any]) -> str:
    """`ok`, or what keeps the row from being a complete, valid measurement."""
    reasons = summary.get("incomplete")
    if reasons is None:
        # A summary.json written before the field existed: derive it again.
        reasons = incomplete_reasons(summary["settings"], summary)
    if reasons:
        return f"incomplete ({', '.join(reasons)})"
    # Scoring runs after the summary is written, and can be repeated.
    validation = read_json(cell / SCORE_DIR / VALIDATION_FILE)
    if validation is None:
        return "unscored"
    if changed := changed_since_scoring(cell, validation):
        return f"unscored ({changed} changed since)"
    if not validation["valid"]:
        why = "; ".join(validation["rejected"]) or validation["message"]
        # The validator's message is free text; keep it inside one table cell.
        return f"rejected ({' '.join(why.split())})".replace("|", "\\|")
    return "ok"


def table_row(cell: Path) -> list[str]:
    summary = current_summary(cell)
    env, m = summary["settings"], summary["metrics"]
    per_decode, per_total = "output_tok_s_per_decode_gpu", "output_tok_s_per_total_gpu"
    return [
        summary["run_id"],
        status_text(cell, summary),
        env.get("DEPLOYMENT", "?"),
        env.get("CONCURRENCY", "?"),
        env.get("MAX_CONTEXT_LENGTH", "?") or "uncapped",
        f"{env.get('PREFILL_GPUS', '?')} / {env.get('DECODE_GPUS', '?')}",
        fmt(m.get(per_decode, math.nan)),
        fmt(m.get(per_total, math.nan)),
        fmt(m.get("ttft_ms_avg", math.nan) / 1000, 3),
        fmt(m.get("itl_ms_avg", math.nan)),
        value_text(m, ("decode_kv_pct_mean", "decode_kv_pct_p95")),
        fmt(m.get("decode_running_mean", math.nan)),
        value_text(m, ("isl", "osl")),
    ]


def table(cells: list[Path]) -> str:
    lines = [
        "| " + " | ".join(TABLE_COLUMNS) + " |",
        "| " + " | ".join(["---"] * len(TABLE_COLUMNS)) + " |",
    ]
    lines += ["| " + " | ".join(table_row(cell)) + " |" for cell in cells]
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
        write_summary(cell, summary)
        sys.stdout.write(cell_markdown(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
