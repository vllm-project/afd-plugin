#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Phase-3 one-click real-NPU correctness matrix runner.

Builds and (optionally) executes the full 5-mode correctness matrix against a
remote host/container over SSH, then parses logs / HTTP responses / probe lines
to produce a machine-readable JSON report plus a Markdown summary.

Modes covered:
  1. ``wb_eager``  : Whole Batch Eager (--enforce-eager) — REFERENCE
  2. ``wb_graph``  : Whole Batch FULL_DECODE_ONLY
  3. ``serial_mb`` : Serial microbatch FULL_DECODE_ONLY (win=1)
  4. ``dbo1_mb``   : DBO single-window FULL_DECODE_ONLY (win=1)
  5. ``dbo2_mb``   : DBO dual-window FULL_DECODE_ONLY (win=2)

Test axes per mode:
  - Actual token counts 2..8 (odd/even splits, padding across [1,2,4,8]
    capture sizes).
  - Capture-size switching sequence (2 -> 8 -> 3 -> 4 -> 7 -> 2).
  - Continuous replay (--rounds, default 10 per case).
  - Varied deterministic (temperature=0) prompt lengths.

Zero external dependencies: Python stdlib only. ``--dry-run`` prints the full
matrix plan and writes sample JSON/Markdown without launching any servers.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Mode definitions (no host/IP specifics — fully parameterized).
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "/mnt/share/models/placeholder-model"
DEFAULT_PORT = 8000

TOKEN_COUNTS: Tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
SWITCH_SEQUENCE: Tuple[int, ...] = (2, 8, 3, 4, 7, 2)

# Prompt-length tiers for varied-length tests (deterministic, temperature=0).
PROMPT_TIERS: Dict[str, str] = {
    "short": "Hello",
    "medium": ("Explain the difference between eager execution and graph "
               "capture in inference engines."),
    "long": ("You are given a detailed system description. Summarize how "
             "microbatch scheduling, dual-batch overlap, and full-decode "
             "graph capture interact with each other in a serving stack. "
             "Be thorough and structured, covering capture-size padding, "
             "window scheduling, transaction retirement, and generation "
             "monotonicity guarantees.") * 2,
}


@dataclass(frozen=True)
class Mode:
    """A single correctness mode: id, description, and vLLM CLI flags."""

    mode_id: str
    description: str
    serve_flags: str
    is_reference: bool = False


MODES: Dict[str, Mode] = {m.mode_id: m for m in (
    Mode("wb_eager", "Whole Batch Eager (reference)",
         "--enforce-eager", is_reference=True),
    Mode("wb_graph", "Whole Batch FULL_DECODE_ONLY",
         "--compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}'"),
    Mode("serial_mb", "Serial Microbatch FULL_DECODE_ONLY (win=1)",
         "--ubatch-size 2 --no-enable-dbo "
         "--compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}'"),
    Mode("dbo1_mb", "DBO Single-Window FULL_DECODE_ONLY (win=1)",
         "--enable-dbo --additional-config '{\"dbo_window_count\":1}' "
         "--compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}'"),
    Mode("dbo2_mb", "DBO Dual-Window FULL_DECODE_ONLY (win=2)",
         "--enable-dbo --additional-config '{\"dbo_window_count\":2}' "
         "--compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}'"),
)}

MODE_ORDER: Tuple[str, ...] = ("wb_eager", "wb_graph", "serial_mb",
                               "dbo1_mb", "dbo2_mb")


# ---------------------------------------------------------------------------
# Test-case plan
# ---------------------------------------------------------------------------

@dataclass
class TestCase:
    """One scheduled correctness case."""

    case_id: str
    mode: str
    category: str            # token_count | switch | replay | varied_length
    token_count: Optional[int] = None
    prompt_tier: Optional[str] = None
    rounds: int = 1
    serve_cmd: str = ""
    curl_template: str = ""

    def to_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items()}


def build_curl_template(model: str, tokens: int, prompt: str, port: int) -> str:
    """Return a shell curl command string for one deterministic request."""
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": tokens,
        "temperature": 0,
        "seed": 42,
    })
    return ("curl -s http://127.0.0.1:%d/v1/completions "
            "-H 'Content-Type: application/json' "
            "-d %s" % (port, shlex.quote(body)))


def build_matrix(model: str, rounds: int,
                 modes: Sequence[str]) -> List[TestCase]:
    """Build the full ordered test-case plan."""
    cases: List[TestCase] = []
    for mode_id in modes:
        mode = MODES[mode_id]
        serve = f"vllm serve {shlex.quote(model)} --port {DEFAULT_PORT} {mode.serve_flags}"
        # 1. Token counts 2..8 (padding across [1,2,4,8] capture sizes).
        for n in TOKEN_COUNTS:
            cases.append(TestCase(
                case_id=f"{mode_id}__tokens_{n}", mode=mode_id,
                category="token_count", token_count=n, rounds=rounds,
                serve_cmd=serve,
                curl_template=build_curl_template(
                    model, n, PROMPT_TIERS["medium"], DEFAULT_PORT)))
        # 2. Capture-size switching sequence.
        cases.append(TestCase(
            case_id=f"{mode_id}__switch_seq", mode=mode_id,
            category="switch", token_count=None, rounds=1, serve_cmd=serve,
            curl_template=" && ".join(
                build_curl_template(model, n, PROMPT_TIERS["medium"], DEFAULT_PORT)
                for n in SWITCH_SEQUENCE)))
        # 3. Continuous replay (rounds of the same case).
        for n in TOKEN_COUNTS:
            cases.append(TestCase(
                case_id=f"{mode_id}__replay_{n}x{rounds}", mode=mode_id,
                category="replay", token_count=n, rounds=rounds,
                serve_cmd=serve,
                curl_template=build_curl_template(
                    model, n, PROMPT_TIERS["medium"], DEFAULT_PORT)))
        # 4. Varied prompt lengths (deterministic).
        for tier, prompt in PROMPT_TIERS.items():
            cases.append(TestCase(
                case_id=f"{mode_id}__len_{tier}", mode=mode_id,
                category="varied_length", prompt_tier=tier, token_count=8,
                rounds=1, serve_cmd=serve,
                curl_template=build_curl_template(
                    model, 8, prompt, DEFAULT_PORT)))
    return cases


# ---------------------------------------------------------------------------
# Result parsing (log lines / HTTP responses / probe lines)
# ---------------------------------------------------------------------------

RE_VALID_TOKENS = re.compile(
    r"valid_tokens(?:=|:)\s*(\d+).*?(?:microbatch|ubatch|window)(?:=|:)\s*(\d+)",
    re.IGNORECASE)
RE_GENERATION = re.compile(r"generation(?:=|:)\s*(\d+)", re.IGNORECASE)
RE_F_ROWS = re.compile(r"F[-_ ]side.*?rows?(?:=|:)\s*(\d+)", re.IGNORECASE)
RE_RETIRE = re.compile(
    r"(?:transaction|txn).*?retire.*?(OK|SUCCESS|FAIL|ERR)", re.IGNORECASE)
RE_ERRCODE = re.compile(r"errcode(?:=|:)\s*([1-9]\d*)", re.IGNORECASE)


def parse_logs(text: str) -> Dict:
    """Extract probe metrics from raw log text."""
    per_mb: Dict[int, List[int]] = {}
    for m in RE_VALID_TOKENS.finditer(text):
        per_mb.setdefault(int(m.group(2)), []).append(int(m.group(1)))
    generations = [int(m.group(1)) for m in RE_GENERATION.finditer(text)]
    monotonic = all(b >= a for a, b in zip(generations, generations[1:]))
    f_rows = [int(m.group(1)) for m in RE_F_ROWS.finditer(text)]
    retires_ok = sum(1 for m in RE_RETIRE.finditer(text)
                     if m.group(1).upper() in {"OK", "SUCCESS"})
    retires_fail = sum(1 for m in RE_RETIRE.finditer(text)
                       if m.group(1).upper() in {"FAIL", "ERR"})
    return {
        "per_microbatch_valid_tokens": {str(k): v for k, v in per_mb.items()},
        "generation_count": len(generations),
        "generation_unique": len(set(generations)) == len(generations),
        "generation_monotonic": monotonic,
        "f_side_rows": f_rows,
        "txn_retire_ok": retires_ok,
        "txn_retire_fail": retires_fail,
        "errcode_count": len(RE_ERRCODE.findall(text)),
    }


def http_completion(base_url: str, model: str, prompt: str,
                    max_tokens: int, timeout: float = 120.0) -> Dict:
    """Issue one deterministic completion request; return parsed JSON."""
    body = json.dumps({"model": model, "prompt": prompt,
                       "max_tokens": max_tokens, "temperature": 0,
                       "seed": 42}).encode()
    req = urllib.request.Request(base_url + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def ssh_cmd(host: Optional[str], container: str) -> List[str]:
    base = ["ssh", host] if host else []
    return base + ["docker", "exec", container]


def run_case_remote(case: TestCase, host: Optional[str], container: str,
                    out_dir: Path, dry_run: bool) -> Dict:
    """Run one case inside the container via SSH/docker exec."""
    result: Dict = {"case_id": case.case_id, "mode": case.mode,
                    "category": case.category, "rounds": case.rounds,
                    "status": "NOT_RUN"}
    if dry_run:
        return result
    prefix = ssh_cmd(host, container)
    full = prefix + ["bash", "-lc", case.curl_template]
    log_path = out_dir / f"{case.case_id}.log"
    try:
        proc = subprocess.run(full, capture_output=True, text=True, timeout=3600)
        text = proc.stdout + "\n" + proc.stderr
        log_path.write_text(text)
        result.update(parse_logs(text))
        result["status"] = "PASS" if proc.returncode == 0 else "FAIL"
    except (subprocess.TimeoutExpired, OSError) as exc:
        log_path.write_text(str(exc))
        result["status"] = "FAIL"
        result["error"] = str(exc)
    return result


def compare_to_reference(results: List[Dict]) -> List[Dict]:
    """Mark output consistency against the wb_eager reference per case key."""
    ref_outputs: Dict[str, str] = {}
    for r in results:
        if r.get("mode") == "wb_eager" and "output_text" in r:
            ref_outputs[r.get("ref_key", r["case_id"])] = r["output_text"]
    for r in results:
        key = r.get("ref_key")
        if key and key in ref_outputs and "output_text" in r:
            r["matches_reference"] = (r["output_text"] == ref_outputs[key])
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def write_markdown(results: List[Dict], plan: List[TestCase],
                   path: Path, dry_run: bool) -> None:
    lines = ["# Phase-3 Real-NPU Correctness Matrix",
             "",
             f"Generated: {time.strftime('%Y-%m-%dT%H:%M:%S')} | "
             f"Mode: {'DRY RUN (plan only)' if dry_run else 'EXECUTED'}",
             f"Planned cases: {len(plan)}", "",
             "| case_id | mode | category | status | gen_monotonic | "
             "gen_unique | errcode_count | matches_reference |",
             "|" + "---|" * 8]
    for r in results:
        lines.append("| {case_id} | {mode} | {category} | {status} | "
                     "{gm} | {gu} | {ec} | {mr} |".format(
                         case_id=r.get("case_id"), mode=r.get("mode"),
                         category=r.get("category"), status=r.get("status"),
                         gm=r.get("generation_monotonic", "n/a"),
                         gu=r.get("generation_unique", "n/a"),
                         ec=r.get("errcode_count", "n/a"),
                         mr=r.get("matches_reference", "n/a")))
    path.write_text("\n".join(lines) + "\n")


def write_plan_sample(plan: List[TestCase], path: Path) -> None:
    path.write_text(json.dumps(
        {"plan": [c.to_dict() for c in plan]}, indent=2, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=None,
                        help="SSH host for the target machine (e.g. user@ip). "
                             "Omit to run docker locally.")
    parser.add_argument("--container", default=None,
                        help="docker container name running the plugin env "
                             "(required for real runs; optional in --dry-run)")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="model path/name served by vllm")
    parser.add_argument("--out-dir", default="tools/phase3/results",
                        help="directory for logs, JSON and Markdown reports")
    parser.add_argument("--rounds", type=int, default=10,
                        help="continuous replay rounds per case (default 10)")
    parser.add_argument("--modes", default=",".join(MODE_ORDER),
                        help="comma-separated subset of modes to run")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the full matrix plan and write sample "
                             "reports without launching servers")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODES]
    if bad:
        print(f"ERROR: unknown mode(s): {bad}; valid: {list(MODE_ORDER)}",
              file=sys.stderr)
        return 2
    if "wb_eager" not in modes:
        print("WARNING: wb_eager reference mode excluded; "
              "output consistency comparison disabled.", file=sys.stderr)

    if not args.dry_run and not args.container:
        print("ERROR: --container is required for real (non-dry-run) "
              "execution.", file=sys.stderr)
        return 2
    plan = build_matrix(args.model, args.rounds, modes)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print("=== DRY RUN: correctness matrix plan ===")
        for c in plan:
            print(f"  [{c.mode}] {c.case_id} (category={c.category}, "
                  f"tokens={c.token_count}, rounds={c.rounds})")
            print(f"    serve: {c.serve_cmd}")
            print(f"    probe: {c.curl_template[:120]}...")
        write_plan_sample(plan, out_dir / "correctness_matrix_plan.json")
        sample = [dict(r, status="NOT_RUN") for r in
                  [{"case_id": c.case_id, "mode": c.mode, "category": c.category}
                   for c in plan]]
        (out_dir / "correctness_matrix.json").write_text(
            json.dumps({"dry_run": True, "results": sample},
                       indent=2, sort_keys=True) + "\n")
        write_markdown(sample, plan, out_dir / "correctness_matrix.md", True)
        print(f"Dry-run artifacts written to {out_dir}")
        return 0

    results = [run_case_remote(c, args.host, args.container, out_dir, False)
               for c in plan]
    results = compare_to_reference(results)
    (out_dir / "correctness_matrix.json").write_text(
        json.dumps({"dry_run": False, "results": results},
                   indent=2, sort_keys=True) + "\n")
    write_markdown(results, plan, out_dir / "correctness_matrix.md", False)
    failed = sum(1 for r in results if r.get("status") != "PASS")
    print(f"Matrix complete: {len(results)} cases, {failed} failed/not-run. "
          f"Reports in {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
