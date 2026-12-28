#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""One-click phase-3 performance benchmark matrix (standalone, stdlib only).

Runs the 5 fixed modes against a 3-role (PA/DA/FFN) vLLM launcher on 128
(Ascend950PR), via streaming SSE /v1/completions, measuring:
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
  - NO broad pkill: only process groups spawned by this script are terminated.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# Requirement 5 priority order: wb_eager, wb_graph, dbo2_mb finish FIRST.
MODES = ["wb_eager", "wb_graph", "dbo2_mb", "serial_mb", "dbo1_mb"]

# --------------------------------------------------------------------------
# Exact verified 3-role launcher config for 128 (matches launch_128_p3.sh +
# launch_126_p3_mb_matrix.sh). NO invented flags.
# --------------------------------------------------------------------------
REFACTOR_ROOT = "/mnt/share/d00893600/afd_framework_refactor"
W = f"{REFACTOR_ROOT}/work"

HCCL_IF_IP = "141.61.133.128"
VLLM_HOST_IP = "141.61.133.128"
HCCL_SOCKET_IFNAME = "enp34s0f1"
GLOO_SOCKET_IFNAME = "lo"
TP_SOCKET_IFNAME = "lo"

PYTHONPATH = (
    f"/tmp/p3_bind_128:{W}/deps/dsl:{W}/deps/pinned/vllm:"
    f"{W}/deps/pinned/vllm-ascend:{W}/deps/framework:"
    f"{REFACTOR_ROOT}/megakernel/python"
)
AFD_CAM_V2_VENDOR = (
    "/tmp/p3_cam_v2_128/afd_plugin/_cann_ops_custom_v2/vendors/afd-plugin-v2"
)

DEFAULT_DEVICES = {"pa": "0,1", "da": "2,3", "ffn": "4,5,6,7"}
DEFAULT_MODEL = "/tmp/dsv41_4l"
CUDAGRAPH_CAPTURE_SIZES = [1, 2, 4, 8]
CUDAGRAPH_MODE = "FULL_DECODE_ONLY"

# Deterministic prompt set (fixed strings -> reproducible request set).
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

SAMPLING = {"temperature": 0.0, "max_tokens": 128, "stream": True}


def banner(msg: str) -> None:
    print("=" * 72)
    print(msg)
    print("=" * 72)


def warn(msg: str) -> None:
    print("!" * 72)
    print("WARNING: " + msg)
    print("!" * 72, file=sys.stderr)
    print("WARNING: " + msg, file=sys.stderr)
    print("!" * 72, file=sys.stderr)


# --------------------------------------------------------------------------
# Mode flag maps (exact verified flags only)
# --------------------------------------------------------------------------

def mode_flags(mode: str) -> str:
    """Return the exact per-mode CLI flag fragment for the role launchers."""
    if mode == "wb_eager":
        return "--enforce-eager"
    if mode == "wb_graph":
        return ""
    if mode == "dbo2_mb":
        return ("--ubatch-size 2 --enable-dbo "
                "--dbo-decode-token-threshold 2")
    if mode == "dbo1_mb":
        return ("--ubatch-size 2 --no-enable-dbo "
                "--dbo-decode-token-threshold 2")
    if mode == "serial_mb":
        return "--ubatch-size 2 --no-enable-dbo"
    raise ValueError(f"unknown mode: {mode}")


def build_role_cmd(role: str, devices: str, args, mode: str, port: int) -> str:
    """Build the exact launcher command line for one role (pa/da/ffn)."""
    env = (
        f"export HCCL_IF_IP={HCCL_IF_IP}; "
        f"export VLLM_HOST_IP={VLLM_HOST_IP}; "
        f"export HCCL_SOCKET_IFNAME={HCCL_SOCKET_IFNAME}; "
        f"export GLOO_SOCKET_IFNAME={GLOO_SOCKET_IFNAME}; "
        f"export TP_SOCKET_IFNAME={TP_SOCKET_IFNAME}; "
        f"export PYTHONPATH={PYTHONPATH}; "
        f"export AFD_CAM_V2_VENDOR={AFD_CAM_V2_VENDOR}; "
    )
    lf = (f"--load-format {args.load_format}"
          if args.load_format else "")
    eng = "--enable-engram" if args.engram else ""
    role_arg = f"--afd-p3-role {role}"
    dev_arg = f"--device {devices}"
    graph = (
        f"--cudagraph-mode {CUDAGRAPH_MODE} "
        f"--cudagraph-capture-sizes {','.join(map(str, CUDAGRAPH_CAPTURE_SIZES))} "
    )
    log = f"/tmp/p3_perf_{mode}_{role}.log"
    return (
        env
        + f"python3 -m vllm.entrypoints.openai.api_server "
        f"--model {args.model} {lf} {role_arg} {dev_arg} {eng} "
        f"{mode_flags(mode)} {graph if mode != 'wb_eager' else ''}"
        f"--port {port} --disable-log-requests "
        f"> {log} 2>&1"
    )


# --------------------------------------------------------------------------
# Process lifecycle: NO broad pkill. Only kill PGs we spawned (pids.json).
# --------------------------------------------------------------------------

def docker_exec(container: str, cmd: str) -> list[str]:
    return ["docker", "exec", container, "bash", "-lc", cmd]


class ProcRegistry:
    def __init__(self, out_dir: Path):
        self.path = out_dir / "pids.json"
        self.entries: list[dict] = []

    def spawn(self, name: str, cmd: str, container: str) -> subprocess.Popen:
        p = subprocess.Popen(
            docker_exec(container, cmd),
            start_new_session=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.entries.append({"name": name, "pid": p.pid,
                             "pgid": os.getpgid(p.pid)})
        self.path.write_text(json.dumps(self.entries, indent=2) + "\n")
        return p

    def shutdown(self) -> None:
        for e in reversed(self.entries):
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(e["pgid"], sig)
                except (ProcessLookupError, PermissionError):
                    break
                time.sleep(2)
        self.entries = []
        self.path.write_text("[]\n")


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
        base_url + "/v1/completions", data=json.dumps(body).encode(),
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


def wait_for_log_marker(container: str, log: str, marker: str,
                        timeout: float = 1800.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = subprocess.run(
                docker_exec(container, f"grep -q '{marker}' {log} || true"),
                capture_output=True)
            if r.returncode == 0 and not r.stdout:
                pass
            r2 = subprocess.run(
                docker_exec(container, f"grep -c '{marker}' {log} || true"),
                capture_output=True, text=True)
            if r2.stdout.strip().isdigit() and int(r2.stdout.strip()) > 0:
                return True
        except OSError:
            pass
        time.sleep(5)
    return False


def wait_ready(base_url: str, timeout: float = 1800.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            http_get(base_url + "/v1/models", timeout=5.0)
            return True
        except Exception:
            time.sleep(5)
    return False


# --------------------------------------------------------------------------
# 3-role launcher (PA first, wait for "Model loading took", then DA, FFN)
# --------------------------------------------------------------------------

def launch_roles(reg: ProcRegistry, args, mode: str, port: int) -> bool:
    """Launch PA -> wait for model load -> DA -> FFN. Returns True on ok."""
    dev = args.devices
    reg.spawn(f"{mode}_pa", build_role_cmd("pa", dev["pa"], args, mode, port),
              args.container)
    pa_log = f"/tmp/p3_perf_{mode}_pa.log"
    print(f"[launch] waiting for 'Model loading took' in {pa_log} ...")
    if not wait_for_log_marker(args.container, pa_log, "Model loading took"):
        warn(f"PA never finished model loading for mode {mode}")
        return False
    reg.spawn(f"{mode}_da", build_role_cmd("da", dev["da"], args, mode, port),
              args.container)
    reg.spawn(f"{mode}_ffn",
              build_role_cmd("ffn", dev["ffn"], args, mode, port),
              args.container)
    return True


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
    results: list = [None] * n_requests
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

    def ms(xs):
        return [x * 1000.0 for x in xs]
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
# Profiler pass (separate from perf runs; strictly OFF during perf)
# --------------------------------------------------------------------------

def profiler_pass(base_url: str, out_dir: Path, mode: str) -> dict:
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
    """Parse trace for Ascend Hardware CR vs ATTN cross-stream overlap."""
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
        intervals_cr, intervals_attn = [], []
        for e in events:
            name = str(e.get("name", ""))
            cat = str(e.get("cat", ""))
            ts, dur = e.get("ts"), e.get("dur")
            if ts is None or dur is None:
                continue
            if "ascend hardware" not in cat.lower():
                continue
            if "cr" in name.lower():
                intervals_cr.append((ts, ts + dur))
            elif "atten" in name.lower():
                intervals_attn.append((ts, ts + dur))
        cr_us = sum(b - a for a, b in intervals_cr)
        attn_us = sum(b - a for a, b in intervals_attn)
        overlap = 0
        for ca, cb in intervals_cr:
            for aa, ab in intervals_attn:
                lo, hi = max(ca, aa), min(cb, ab)
                if hi > lo:
                    overlap += hi - lo
        ratio = overlap / cr_us if cr_us else None
        return {"trace": str(cand), "ascend_cr_us": cr_us,
                "ascend_attn_us": attn_us, "overlap_us": overlap,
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


NOT_FINAL_BANNER = "WARNING: NOT FINAL (correctness gate not passed)"


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def fmt(x, unit="") -> str:
    return "n/a" if x is None else f"{x:.2f}{unit}"


def build_markdown(results: dict, correctness_ok: bool,
                   correctness_msg: str) -> str:
    lines = ["# Phase-3 Perf Benchmark Report", ""]
    if not correctness_ok:
        lines += [f"## !!! {NOT_FINAL_BANNER} !!!", "",
                  f"> {correctness_msg}", "",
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
# Dry-run plan
# --------------------------------------------------------------------------

def build_plan(args, concs: list[int]) -> dict:
    return {
        "target_host": HCCL_IF_IP,
        "container": args.container,
        "model": args.model,
        "load_format": args.load_format,
        "engram": args.engram,
        "modes_in_priority_order": MODES,
        "devices": args.devices,
        "mode_flags": {m: mode_flags(m) for m in MODES},
        "common": {"mode": 0, "cudagraph_mode": CUDAGRAPH_MODE,
                   "cudagraph_capture_sizes": CUDAGRAPH_CAPTURE_SIZES,
                   "ubatch_size": 2, "dbo_decode_token_threshold": 2},
        "env": {"HCCL_IF_IP": HCCL_IF_IP, "VLLM_HOST_IP": VLLM_HOST_IP,
                "HCCL_SOCKET_IFNAME": HCCL_SOCKET_IFNAME,
                "GLOO_SOCKET_IFNAME": GLOO_SOCKET_IFNAME,
                "TP_SOCKET_IFNAME": TP_SOCKET_IFNAME,
                "PYTHONPATH": PYTHONPATH,
                "AFD_CAM_V2_VENDOR": AFD_CAM_V2_VENDOR},
        "role_commands": {
            m: {role: build_role_cmd(role, args.devices[role], args, m,
                                     args.port)
                for role in ("pa", "da", "ffn")}
            for m in MODES
        },
        "sampling": SAMPLING,
        "concurrencies": concs,
        "warmup": args.warmup,
        "requests_per_conc": args.requests,
        "profiler_off_during_perf": True,
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--container", default="afd_framework_refactor")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="model path (default /tmp/dsv41_4l)")
    ap.add_argument("--load-format", default="dummy",
                    choices=["dummy", "auto"],
                    help="dummy for quick runs, auto for real 40L weights")
    ap.add_argument("--engram", action="store_true")
    ap.add_argument("--devices", default="pa=0,1;da=2,3;ffn=4,5,6,7",
                    help="role=device mapping, roles separated by ';', "
                         "device IDs by ','")
    ap.add_argument("--out-dir", default="perf_out")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--concurrencies", default="1,2,4,8")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--requests", type=int, default=40)
    ap.add_argument("--with-profiler", action="store_true",
                    help="run a SEPARATE profiler pass (/start_profile + "
                         "/stop_profile, compute Ascend Hardware CR vs ATTN "
                         "cross-stream overlap ratio)")
    ap.add_argument("--correctness-report",
                    help="JSON correctness report; FINAL verdict refused if "
                         "missing or FAIL")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    dev = {}
    for part in args.devices.split(";"):
        if not part:
            continue
        k, _, v = part.partition("=")
        if not v:
            raise SystemExit(f"invalid --devices entry: {part!r} "
                             "(expected role=device_ids)")
        dev[k.strip()] = v.strip()
    args.devices = {**DEFAULT_DEVICES, **dev}

    concs = [int(c) for c in args.concurrencies.split(",")]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"http://{VLLM_HOST_IP}:{args.port}"

    banner("Phase-3 Perf Matrix — model=%s modes=%s conc=%s warmup=%d "
           "requests=%d" % (args.model, ",".join(MODES), args.concurrencies,
                            args.warmup, args.requests))
    print("NOTE: profiler and diagnostic probes are DISABLED during perf runs.")

    if args.dry_run:
        plan = build_plan(args, concs)
        (out_dir / "plan.json").write_text(
            json.dumps(plan, indent=2, sort_keys=True) + "\n")
        print(f"[dry-run] wrote {out_dir / 'plan.json'}")
        print("DRY_RUN (NOT VERIFIED / NO PASS)")
        return 0

    results: dict = {"model": args.model, "sampling": SAMPLING,
                     "warmup": args.warmup, "modes": {}}
    reg = ProcRegistry(out_dir)
    try:
        for mode in MODES:
            banner(f"MODE: {mode}")
            if not launch_roles(reg, args, mode, args.port):
                continue
            if not wait_ready(base_url):
                warn(f"server for mode {mode} never became ready; skipping")
                reg.shutdown()
                continue
            warmup(base_url, args.warmup)  # excludes startup/compile/capture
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
                    profiler_pass(base_url, out_dir, mode)
            reg.shutdown()
    finally:
        reg.shutdown()  # kill ONLY our own process groups

    (out_dir / "perf_results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n")

    ok, msg = check_correctness(args.correctness_report)
    if not ok:
        warn(NOT_FINAL_BANNER)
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
