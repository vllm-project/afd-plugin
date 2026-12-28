#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""One-click phase-3 performance benchmark matrix (standalone, stdlib only).

Runs the 5 fixed modes (wb_eager, wb_graph, serial_mb, dbo1_mb, dbo2_mb)
against a vLLM server via streaming SSE /v1/completions, measuring:
  - TTFT (P50/P90/P99)
  - TPOT (P50/P90/P99)
  - Total output tokens/s throughput
  - Request success rate

Safety gates:
  - Refuses to emit a FINAL perf verdict unless --correctness-report exists
    and reports PASS.
  - Profiler and diagnostic probes are strictly DISABLED during perf runs
    (profiling only happens in a separate --with-profiler pass).
  - A dedicated warmup phase excludes startup/compile/graph-capture latency.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

MODES = ["wb_eager", "wb_graph", "serial_mb", "dbo1_mb", "dbo2_mb"]

DEFAULT_HOST = "141.61.133.128"
DEFAULT_CONTAINER = "afd_framework_refactor"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1"

# Deterministic prompt set (fixed seed, fixed strings -> reproducible request set).
PROMPTS = [
    "Explain the difference between eager execution and graph capture in LLM inference.",
    "Write a Python function that computes the P50/P90/P99 percentiles of a list.",
    "Describe how micro-batching improves throughput for mixture-of-experts models.",
    "Summarize the role of KV-cache in autoregressive text generation.",
    "Give a brief overview of operator fusion for transformer inference engines.",
    "Explain time-to-first-token and time-per-output-token metrics.",
    "Describe dynamic batching strategies in modern LLM serving systems.",
    "Write pseudocode for a simple continuous-batching scheduler.",
]

SAMPLING = {"temperature": 0.0, "max_tokens": 128, "stream": True,
            "logprobs": 0}


def banner(msg: str) -> None:
    print("=" * 72)
    print(msg)
    print("=" * 72)


def warn(msg: str) -> None:
    print("!" * 72)
    print("WARNING: " + msg)
    print("!" * 72)


# --------------------------------------------------------------------------
# HTTP helpers (stdlib only)
# --------------------------------------------------------------------------

def http_post_json(url: str, body: dict | None, timeout: float = 600.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw) if raw else {}


def http_get(url: str, timeout: float = 30.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw) if raw else {}


def stream_completion(base_url: str, prompt: str, max_tokens: int,
                     timeout: float = 600.0) -> dict:
    """Send one streaming completion; return {ttft, tpot_list, ntok, ok}."""
    body = dict(SAMPLING)
    body["prompt"] = prompt
    body["max_tokens"] = max_tokens
    req = urllib.request.Request(
        base_url + "/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    ttft = None
    tok_times: list[float] = []
    ok = True
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for line in resp:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JsonDecodeError:
                    continue
                # only count chunks that actually produced text
                text = ""
                ch = chunk.get("choices") or []
                if ch:
                    text = ch[0].get("text", "")
                if text:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    else:
                        tok_times.append(now)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"  request failed: {exc}", file=sys.stderr)
        ok = False
    ntok = len(tok_times) + (1 if ttft is not None else 0)
    tpots = [b - a for a, b in zip(tok_times, tok_times[1:])]
    return {"ttft": ttft, "tpots": tpots, "ntok": ntok, "ok": ok}


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    vs = sorted(values)
    k = max(0, min(len(vs) - 1, round(p / 100.0 * (len(vs) - 1))))
    return vs[k]


# --------------------------------------------------------------------------
# Server lifecycle
# --------------------------------------------------------------------------

def docker_exec(container: str, cmd: str, host: str | None) -> list[str]:
    base = ["docker", "exec", container, "bash", "-lc", cmd]
    if host:
        return ["ssh", host] + base
    return base


def wait_ready(base_url: str, timeout: float = 1800.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            http_get(base_url + "/models", timeout=5.0)
            return True
        except Exception:
            time.sleep(5)
    return False


def launch_server(args, mode: str, port: int) -> subprocess.Popen | None:
    """Restart the server per mode with identical model/topology/sampling."""
    if args.no_restart:
        return None  # assume user manages server lifecycle
    flag = {
        "wb_eager": "--enforce-eager",
        "wb_graph": "",  # graph capture enabled by default
        "serial_mb": "--serial-microbatch",
        "dbo1_mb": "--dynamic-batch-override 1 --microbatch",
        "dbo2_mb": "--dynamic-batch-override 2 --microbatch",
    }[mode]
    cmd = (
        f"pkill -f vllm.entrypoints 2>/dev/null; sleep 2; "
        f"python3 -m vllm.entrypoints.openai.api_server "
        f"--model {args.model} --port {port} {flag} "
        f"--disable-log-requests > /tmp/vllm_{mode}.log 2>&1 &"
    )
    subprocess.run(docker_exec(args.container, cmd, args.host), check=False)
    return None


# --------------------------------------------------------------------------
# Warmup + measurement
# --------------------------------------------------------------------------

def warmup(base_url: str, warmup_requests: int) -> None:
    """Warmup phase: excludes startup, compilation and graph-capture latency
    from all measurements."""
    print(f"[warmup] sending {warmup_requests} warmup requests ...")
    for i in range(warmup_requests):
        stream_completion(base_url, PROMPTS[i % len(PROMPTS)], 32)


def run_concurrency(base_url: str, conc: int, n_requests: int) -> dict:
    results: list[dict] = [None] * n_requests  # type: ignore
    t0 = time.perf_counter()
    lock = threading.Lock()
    idx = {"i": 0}

    def worker():
        while True:
            with lock:
                i = idx["i"]
                if i >= n_requests:
                    return
                idx["i"] += 1
            results[i] = stream_completion(base_url, PROMPTS[i % len(PROMPTS)],
                                           SAMPLING["max_tokens"])

    threads = [threading.Thread(target=worker) for _ in range(conc)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    ttfts = [r["ttft"] for r in results if r and r["ttft"] is not None]
    all_tpots: list[float] = []
    total_tok = 0
    n_ok = 0
    for r in results:
        if not r:
            continue
        if r["ok"]:
            n_ok += 1
        total_tok += r["ntok"]
        all_tpots.extend(r["tpots"])

    ms = lambda xs: [x * 1000.0 for x in xs]  # noqa: E731
    return {
        "concurrency": conc,
        "requests": n_requests,
        "success_rate": n_ok / n_requests if n_requests else 0.0,
        "total_output_tokens": total_tok,
        "wall_s": wall,
        "throughput_tok_s": total_tok / wall if wall > 0 else 0.0,
        "ttft_ms": {"p50": pct(ms(ttfts), 50), "p90": pct(ms(ttfts), 90),
                    "p99": pct(ms(ttfts), 99)},
        "tpot_ms": {"p50": pct(ms(all_tpots), 50),
                    "p90": pct(ms(all_tpots), 90),
                    "p99": pct(ms(all_tpots), 99)},
    }


# --------------------------------------------------------------------------
# Profiler pass (separate from perf runs)
# --------------------------------------------------------------------------

def profiler_pass(args, base_url: str, out_dir: Path, mode: str) -> dict:
    print(f"[profiler] profiling mode={mode} (NOT part of perf numbers)")
    try:
        http_post_json(base_url + "/start_profile", None, timeout=60.0)
    except Exception as exc:
        print(f"  /start_profile failed: {exc}", file=sys.stderr)
        return {"error": str(exc)}
    for p in PROMPTS[:4]:
        stream_completion(base_url, p, 64)
    try:
        http_post_json(base_url + "/stop_profile", None, timeout=120.0)
    except Exception as exc:
        print(f"  /stop_profile failed: {exc}", file=sys.stderr)
    return parse_trace_view(out_dir)


def parse_trace_view(out_dir: Path) -> dict:
    """Parse trace_view.json (if present) for A-side Attention vs F-side
    expert/CR overlap ratio."""
    for cand in [out_dir / "trace_view.json",
                 Path("/tmp/trace_view.json")]:
        if not cand.is_file():
            continue
        try:
            events = json.loads(cand.read_text())
        except (OSError, json.JsonDecodeError):
            continue
        if isinstance(events, dict):
            events = events.get("traceEvents", [])
        a_side, f_side, overlap = 0, 0, 0
        intervals_a, intervals_f = [], []
        for e in events:
            name = str(e.get("name", ""))
            ts, dur = e.get("ts"), e.get("dur")
            if ts is None or dur is None:
                continue
            if "attention" in name.lower() or "cam" in name.lower():
                intervals_a.append((ts, ts + dur))
            elif "expert" in name.lower() or "cr_" in name.lower() or "engram" in name.lower():
                intervals_f.append((ts, ts + dur))
        a_side = sum(b - a for a, b in intervals_a)
        f_side = sum(b - a for a, b in intervals_f)
        for fa, fb in intervals_f:
            for aa, ab in intervals_a:
                lo, hi = max(fa, aa), min(fb, ab)
                if hi > lo:
                    overlap += hi - lo
        ratio = overlap / a_side if a_side else None
        return {"trace": str(cand), "a_attention_us": a_side,
                "f_expert_cr_us": f_side, "overlap_us": overlap,
                "overlap_ratio": ratio}
    return {"trace": None, "note": "trace_view.json not found"}


# --------------------------------------------------------------------------
# Correctness safety gate
# --------------------------------------------------------------------------

def check_correctness(report_path: str | None) -> tuple[bool, str]:
    if not report_path or not Path(report_path).is_file():
        return False, f"correctness report missing: {report_path}"
    try:
        data = json.loads(Path(report_path).read_text())
    except (OSError, json.JsonDecodeError) as exc:
        return False, f"cannot parse correctness report: {exc}"
    records = data.get("results", data if isinstance(data, list) else [data])
    statuses = {str(r.get("status", "FAIL")).upper() for r in records
                if isinstance(r, dict)}
    if not statuses or any(s != "PASS" for s in statuses):
        return False, f"correctness report has non-PASS statuses: {statuses}"
    return True, "correctness report PASS"


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def fmt(x, unit="") -> str:
    return "n/a" if x is None else f"{x:.2f}{unit}"


def build_markdown(results: dict, correctness_ok: bool, correctness_msg: str) -> str:
    lines = ["# Phase-3 Perf Benchmark Report", ""]
    if not correctness_ok:
        lines += ["## !!! NOT A FINAL VERDICT !!!", "",
                  f"> WARNING: {correctness_msg}", "",
                  "> Numbers below are PRELIMINARY and must not be used as a "
                  "FINAL perf verdict until the correctness report passes.", ""]
    else:
        lines += [f"Correctness gate: PASS ({correctness_msg})", ""]
    lines += [
        "| mode | conc | success% | tok/s | TTFT P50/P90/P99 (ms) | TPOT P50/P90/P99 (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        for r in results.get("modes", {}).get(mode, []):
            t, tp = r["ttft_ms"], r["tpot_ms"]
            lines.append(
                f"| {mode} | {r['concurrency']} | {r['success_rate']*100:.1f} "
                f"| {r['throughput_tok_s']:.2f} "
                f"| {fmt(t['p50'])}/{fmt(t['p90'])}/{fmt(t['p99'])} "
                f"| {fmt(tp['p50'])}/{fmt(tp['p90'])}/{fmt(tp['p99'])} |")
    prof = results.get("profiler")
    if prof:
        lines += ["", "## Profiler (diagnostic only — excluded from perf numbers)", "",
                  "```json", json.dumps(prof, indent=2), "```"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--container", default=DEFAULT_CONTAINER)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out-dir", default="perf_out")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--concurrencies", default="1,2,4,8")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--requests", type=int, default=40)
    ap.add_argument("--with-profiler", action="store_true",
                    help="run a SEPARATE profiler pass (/start_profile + "
                         "/stop_profile, parse trace_view.json)")
    ap.add_argument("--correctness-report",
                    help="JSON correctness report; FINAL verdict refused if "
                         "missing or FAIL")
    ap.add_argument("--no-restart", action="store_true",
                    help="do not restart the server per mode (user-managed)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    concs = [int(c) for c in args.conciergies.split(",")] if False else \
        [int(c) for c in args.concurrencies.split(",")]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"http://{args.host}:{args.port}"

    banner("Phase-3 Perf Matrix — model=%s modes=%s conc=%s warmup=%d "
           "requests=%d" % (args.model, ",".join(MODES), args.concurrencies,
                            args.warmup, args.requests))
    print("NOTE: profiler and diagnostic probes are DISABLED during perf runs.")

    if args.dry_run:
        print("[dry-run] would run modes:", MODES)
        print("[dry-run] base_url:", base_url)
        print("[dry-run] deterministic prompts:", len(PROMPTS),
              "sampling:", SAMPLING)
        print("[dry-run] warmup=%d requests=%d conc=%s"
              % (args.warmup, args.requests, concs))
        print("[dry-run] OK — no execution performed.")
        return 0

    results: dict = {"model": args.model, "sampling": SAMPLING,
                     "warmup": args.warmup, "modes": {}}

    for mode in MODES:
        banner(f"MODE: {mode}")
        launch_server(args, mode, args.port)
        if not wait_ready(base_url):
            warn(f"server for mode {mode} never became ready; skipping")
            continue
        # warmup excludes startup / compilation / graph-capture latency
        warmup(base_url, args.warmup)
        per_conc = []
        for conc in concs:
            print(f"[{mode}] concurrency={conc} requests={args.requests}")
            r = run_concurrency(base_url, conc, args.requests)
            per_conc.append(r)
            print(f"  tok/s={r['throughput_tok_s']:.2f} "
                  f"success={r['success_rate']*100:.1f}%")
        results["modes"][mode] = per_conc
        if args.with_profiler:
            results.setdefault("profiler", {})[mode] = \
                profiler_pass(args, base_url, out_dir, mode)

    (out_dir / "perf_results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n")

    ok, msg = check_correctness(args.correctness_report)
    md = build_markdown(results, ok, msg)
    (out_dir / "perf_report.md").write_text(md)
    print(md)
    if not ok:
        warn("CORRECTNESS GATE FAILED — the numbers above are NOT a FINAL "
             f"perf verdict. {msg}")
        return 2
    banner("FINAL perf verdict emitted (correctness gate PASS).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
