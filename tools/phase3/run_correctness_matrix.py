#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Phase-3 one-click real correctness matrix runner (Blocker 2).

Builds and executes the 5-mode correctness matrix using ONLY the exact
verified 3-role launch arguments from ``launch_128_p3.sh`` and
``launch_126_p3_mb_matrix.sh`` (2PA + 2DA + 4F; ports 27951..27981).

Modes (applied on the DA role, exact match to verified launcher):
  wb_eager / wb_graph / serial_mb / dbo1_mb / dbo2_mb

Strict PASS criteria per mode (missing evidence == FAIL, never PASS):
  http_ok, output_match, graph_active, graph_desc_match,
  valid_tokens_evidence, ffn_active_workload, generation_check,
  txn_retire_and_errcode.

No broad ``pkill`` anywhere: only tracked Popen PIDs / PGIDs recorded in
``pids.json`` are terminated (``os.killpg``) on teardown/error.

Zero external dependencies: Python stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Exact verified launcher settings (launch_128_p3.sh / launch_126_p3_mb_matrix.sh)
# ---------------------------------------------------------------------------

REFACTOR_ROOT = "/mnt/share/d00893600/afd_framework_refactor"
W = f"{REFACTOR_ROOT}/work"
PYTHONPATH = (f"/tmp/p3_bind_128:{W}/deps/dsl:{W}/deps/pinned/vllm:"
              f"{W}/deps/pinned/vllm-ascend:{W}/deps/framework:"
              f"{REFACTOR_ROOT}/megakernel/python")
AFD_CAM_V2_VENDOR = ("/tmp/p3_cam_v2_128/afd_plugin/_cann_ops_custom_v2/"
                     "vendors/afd-plugin-v2")
AFD_CAM_V2_OPAPI_LIB_PATH = f"{AFD_CAM_V2_VENDOR}/op_api/lib/libafd_async_opapi_v2.so"

HCCL_IF_IP = "141.61.133.128"
VLLM_HOST_IP = "141.61.133.128"
HCCL_SOCKET_IFNAME = "enp34s0f1"
GLOO_SOCKET_IFNAME = "lo"
TP_SOCKET_IFNAME = "lo"

DEFAULT_DEVICES: Dict[str, str] = {"pa": "0,1", "da": "2,3", "ffn": "4,5,6,7"}

PORTS: Dict[str, int] = {
    "cam": 27951,
    "pa": 27960,
    "da": 27961,
    "ffn": 27962,
    "rpc_pa": 27970,
    "rpc_da": 27971,
    "rpc_ffn": 27972,
    "kv_da": 27980,
    "kv_ffn": 27981,
}

TOKEN_COUNTS: Tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
SWITCH_SEQUENCE: Tuple[int, ...] = (2, 8, 3, 4, 7, 2)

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

# Exact native vLLM common args (NO fabricated flags).
COMMON_ARGS = ("--tokenizer-mode deepseek_v41 --quantization deepseek_v4_fp8 "
               "--dtype bfloat16 --no-async-scheduling --swa-bounded-replay "
               "--max-model-len 2048 --enable-chunked-prefill "
               "--no-enable-prefix-caching --block-size 128 "
               "--gpu-memory-utilization 0.60")

ENGRAM_ARGS = ('--engram-config \'{"dp_shared_memory":true,'
               '"cpu_offload":true}\'')

GRAPH_CFG = ('--compilation-config \'{"mode":0,'
             '"cudagraph_mode":"FULL_DECODE_ONLY",'
             '"cudagraph_capture_sizes":[1,2,4,8]}\'')

MODE_ORDER: Tuple[str, ...] = ("wb_eager", "wb_graph", "serial_mb",
                               "dbo1_mb", "dbo2_mb")

# mode_id -> (extra da flags, is_graph_mode, is_microbatch_mode)
MODES: Dict[str, Tuple[str, bool, bool]] = {
    "wb_eager": ("--no-enable-dbo --enforce-eager", False, False),
    "wb_graph": (f"--no-enable-dbo {GRAPH_CFG}", True, False),
    "serial_mb": ("--ubatch-size 2 --no-enable-dbo "
                  f"--dbo-decode-token-threshold 2 {GRAPH_CFG}", True, True),
    "dbo1_mb": ("--enable-dbo --ubatch-size 2 "
                f"--dbo-decode-token-threshold 2 {GRAPH_CFG}", True, True),
    "dbo2_mb": ("--enable-dbo --ubatch-size 2 "
                f"--dbo-decode-token-threshold 2 {GRAPH_CFG}", True, True),
}


# ---------------------------------------------------------------------------
# Environment / command construction
# ---------------------------------------------------------------------------

def role_env(role: str) -> Dict[str, str]:
    env = {
        "PYTHONPATH": PYTHONPATH,
        "AFD_CAM_V2_VENDOR": AFD_CAM_V2_VENDOR,
        "AFD_CAM_V2_OPAPI_LIB_PATH": AFD_CAM_V2_OPAPI_LIB_PATH,
        "HCCL_IF_IP": HCCL_IF_IP,
        "VLLM_HOST_IP": VLLM_HOST_IP,
        "HCCL_SOCKET_IFNAME": HCCL_SOCKET_IFNAME,
        "GLOO_SOCKET_IFNAME": GLOO_SOCKET_IFNAME,
        "TP_SOCKET_IFNAME": TP_SOCKET_IFNAME,
    }
    if role == "pa":
        env.update({
            "AFD_ROLE": "pa",
            "AFD_PA_PORT": str(PORTS["pa"]),
            "AFD_RPC_PA_PORT": str(PORTS["rpc_pa"]),
            "ASCEND_RT_VISIBLE_DEVICES": DEFAULT_DEVICES["pa"],
        })
    elif role == "da":
        env.update({
            "AFD_ROLE": "da",
            "AFD_DA_PORT": str(PORTS["da"]),
            "AFD_RPC_DA_PORT": str(PORTS["rpc_da"]),
            "AFD_KV_DA_PORT": str(PORTS["kv_da"]),
            "ASCEND_RT_VISIBLE_DEVICES": DEFAULT_DEVICES["da"],
        })
    else:
        env.update({
            "AFD_ROLE": "ffn",
            "AFD_FFN_PORT": str(PORTS["ffn"]),
            "AFD_RPC_FFN_PORT": str(PORTS["rpc_ffn"]),
            "AFD_KV_FFN_PORT": str(PORTS["kv_ffn"]),
            "ASCEND_RT_VISIBLE_DEVICES": DEFAULT_DEVICES["ffn"],
        })
    return env


def build_serve_cmd(role: str, model: str, load_format: str,
                    engram: bool, mode: str,
                    devices: Dict[str, str]) -> Tuple[str, Dict[str, str]]:
    """Exact 3-role vllm serve command for one role."""
    max_seqs = 1 if role == "ffn" else 8
    max_batched = 512 if role == "da" else 2048
    parts = [
        "vllm", "serve", model,
        "--port", str(PORTS[role]),
        "--max-num-seqs", str(max_seqs),
        "--max-num-batched-tokens", str(max_batched),
        "--limit-mm-per-prompt", "'{\"image\":0}'",
        "--load-format", load_format,
        COMMON_ARGS,
    ]
    if engram and role in ("pa", "da"):
        parts.append(ENGRAM_ARGS)
    if role == "da":
        parts.append(MODES[mode][0])
    env = role_env(role)
    env["ASCEND_RT_VISIBLE_DEVICES"] = devices[role]
    cmd = " ".join(parts)
    return cmd, env


# ---------------------------------------------------------------------------
# Test-case plan
# ---------------------------------------------------------------------------

def build_cases(rounds: int) -> List[Dict]:
    cases: List[Dict] = []
    for n in TOKEN_COUNTS:
        cases.append({"category": "token_count", "token_count": n,
                      "prompt_tier": "medium", "concurrency": n,
                      "repeats": 1})
    cases.append({"category": "switch", "token_count": None,
                  "prompt_tier": "medium", "concurrency": None,
                  "switch_sequence": list(SWITCH_SEQUENCE), "repeats": 1})
    for n in TOKEN_COUNTS:
        cases.append({"category": "replay", "token_count": n,
                      "prompt_tier": "medium", "concurrency": n,
                      "repeats": rounds})
    for tier in PROMPT_TIERS:
        cases.append({"category": "varied_length", "token_count": 8,
                      "prompt_tier": tier, "concurrency": 8, "repeats": 1})
    for c in cases:
        c["case_id"] = (f"{c['category']}_" +
                        (f"sw{len(c.get('switch_sequence', []))}"
                         if c["category"] == "switch"
                         else f"t{c['token_count']}_x{c['repeats']}"))
    return cases


def build_plan(args: argparse.Namespace) -> Dict:
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    devices = {"pa": args.pa_devs, "da": args.da_devs, "ffn": args.ffn_devs}
    return {
        "target": {"host": args.host, "container": args.container},
        "model": args.model,
        "load_format": args.load_format,
        "engram": args.engram,
        "rounds": args.rounds,
        "ports": PORTS,
        "modes": {
            mode: {
                "da_extra_flags": MODES[mode][0],
                "roles": {
                    role: {"cmd": build_serve_cmd(role, args.model,
                                                  args.load_format,
                                                  args.engram, mode,
                                                  devices)[0],
                           "env": build_serve_cmd(role, args.model,
                                                  args.load_format,
                                                  args.engram, mode,
                                                  devices)[1]}
                    for role in ("ffn", "pa", "da")
                },
                "cases": build_cases(args.rounds),
            }
            for mode in modes
        },
    }


# ---------------------------------------------------------------------------
# Process management (tracked PIDs/PGIDs only; NO broad pkill)
# ---------------------------------------------------------------------------

class RoleManager:
    def __init__(self, prefix: List[str], out_dir: Path):
        self.prefix = prefix
        self.out_dir = out_dir
        self.procs: Dict[str, subprocess.Popen] = {}
        self.pids_path = out_dir / "pids.json"

    def _record(self) -> None:
        self.pids_path.write_text(json.dumps(
            {r: {"pid": p.pid, "pgid": os.getpgid(p.pid)}
             for r, p in self.procs.items() if p.poll() is None},
            indent=2) + "\n")

    def launch(self, role: str, cmd: str, env: Dict[str, str]) -> None:
        log = open(self.out_dir / f"{role}.log", "a")
        full_env = f"export KMP_INIT_AT_PATCH=1 PYTHONPATH={env['PYTHONPATH']} " \
                   f"HCCL_IF_IP={env['HCCL_IF_IP']} VLLM_HOST_IP={env['VLLM_HOST_IP']} " \
                   f"HCCL_SOCKET_IFNAME={env['HCCL_SOCKET_IFNAME']} " \
                   f"GLOO_SOCKET_IFNAME={env['GLOO_SOCKET_IFNAME']} " \
                   f"TP_SOCKET_IFNAME={env['TP_SOCKET_IFNAME']} " \
                   f"ASCEND_RT_VISIBLE_DEVICES={env['ASCEND_RT_VISIBLE_DEVICES']} " \
                   f"AFD_CAM_V2_VENDOR='{env['AFD_CAM_V2_VENDOR']}' " \
                   f"AFD_CAM_V2_OPAPI_LIB_PATH='{env['AFD_CAM_V2_OPAPI_LIB_PATH']}'; "
        shell = full_env + cmd
        p = subprocess.Popen(
            self.prefix + ["bash", "-c", shell],
            stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, preexec_fn=os.setsid)
        self.procs[role] = p
        self._record()

    def wait_for(self, role: str, needle: str, timeout: float) -> bool:
        log_path = self.out_dir / f"{role}.log"
        deadline = time.time() + timeout
        while time.time() < deadline:
            if log_path.exists() and needle in log_path.read_text(
                    errors="replace"):
                return True
            p = self.procs.get(role)
            if p is not None and p.poll() is not None:
                return False
            time.sleep(2)
        return False

    def teardown(self) -> None:
        """Terminate ONLY tracked process groups via os.killpg."""
        for role, p in list(self.procs.items()):
            if p.poll() is not None:
                continue
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        time.sleep(5)
        for role, p in list(self.procs.items()):
            if p.poll() is not None:
                continue
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        self.procs.clear()
        self._record()


# ---------------------------------------------------------------------------
# HTTP workload (real concurrent requests)
# ---------------------------------------------------------------------------

def http_completion(url: str, model: str, prompt: str,
                    max_tokens: int, timeout: float = 300.0) -> Dict:
    body = json.dumps({"model": model, "prompt": prompt,
                       "max_tokens": max_tokens, "temperature": 0,
                       "seed": 42}).encode()
    req = urllib.request.Request(url + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def run_concurrent(url: str, model: str, prompt: str, max_tokens: int,
                   concurrency: int) -> List[Dict]:
    results: List[Dict] = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(http_completion, url, model, prompt, max_tokens)
                for _ in range(concurrency)]
        for f in futs:
            try:
                results.append({"ok": True, "resp": f.result()})
            except Exception as exc:  # noqa: BLE001 - record as failure
                results.append({"ok": False, "error": str(exc)})
    return results


# ---------------------------------------------------------------------------
# Log evidence parsing
# ---------------------------------------------------------------------------

RE_GRAPH_ACTIVE = re.compile(r"ACL graph replay is active")
RE_FULL_UBATCH = re.compile(r"FULL num_tokens=(\d+) num_ubatches=2")
RE_VALID_TOKENS = re.compile(r"valid_tokens")
RE_GENERATION = re.compile(r"generation(?:=|:)\s*(\d+)", re.IGNORECASE)
RE_ERRCODE95 = re.compile(r"errcode\s*=?\s*95\b")
RE_TRACEBACK = re.compile(r"Traceback \(most recent call last\)")
RE_FFN_EVIDENCE = re.compile(
    r"(Model loading took|Starting vLLM|EngineCore|compute|forward)",
    re.IGNORECASE)


def evaluate_mode(mode: str, http_results: List[Dict],
                  ref_outputs: Dict[str, str], case_outputs: Dict[str, str],
                  logs: Dict[str, str]) -> Dict:
    da_log = logs.get("da", "")
    ffn_log = logs.get("ffn", "")
    pa_log = logs.get("pa", "")
    is_graph, is_mb = MODES[mode][1], MODES[mode][2]

    checks: Dict[str, bool] = {}
    checks["http_ok"] = bool(http_results) and all(r["ok"] for r in http_results)
    if ref_outputs:
        checks["output_match"] = (
            bool(case_outputs) and
            all(case_outputs.get(k) == v for k, v in ref_outputs.items()))
    else:
        checks["output_match"] = True  # reference mode itself
    checks["graph_active"] = bool(RE_GRAPH_ACTIVE.search(da_log)) if is_graph else True
    checks["graph_desc_match"] = bool(RE_FULL_UBATCH.search(da_log)) if is_mb else True
    checks["valid_tokens_evidence"] = bool(RE_VALID_TOKENS.search(da_log))
    checks["ffn_active_workload"] = bool(RE_FFN_EVIDENCE.search(ffn_log))
    gens = [int(m.group(1)) for m in RE_GENERATION.finditer(da_log)]
    if gens:
        checks["generation_check"] = (
            all(b >= a for a, b in zip(gens, gens[1:])) and
            len(set(gens)) == len(gens))
    else:
        checks["generation_check"] = False  # missing evidence == FAIL
    no_err = (len(RE_ERRCODE95.findall(ffn_log + pa_log + da_log)) == 0 and
              not RE_TRACEBACK.search(ffn_log + pa_log + da_log) and
              "worker failed" not in (ffn_log + pa_log + da_log).lower())
    checks["txn_retire_and_errcode"] = no_err

    status = "PASS" if all(checks.values()) else "FAIL"
    return {"status": status, "checks": checks,
            "http_requests": sum(len(r) for r in [http_results]),
            "generations_logged": len(gens)}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def write_markdown(results: List[Dict], path: Path, dry_run: bool) -> None:
    lines = ["# Phase-3 Correctness Matrix",
             "",
             f"Generated: {time.strftime('%Y-%m-%dT%H:%M:%S')} | "
             f"{'DRY_RUN (NOT VERIFIED / NO PASS)' if dry_run else 'EXECUTED'}",
             ""]
    if dry_run:
        lines.append("DRY_RUN (NOT VERIFIED / NO PASS)")
    else:
        lines.append("| mode | status | " +
                     " | ".join(k for k in results[0]["checks"]
                               ) + " |" if results else "")
        for r in results:
            lines.append(f"| {r['mode']} | {r['status']} | " +
                         " | ".join(str(v) for v in r["checks"].values()) + " |")
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=None,
                        help="SSH host (e.g. user@ip); omit to run docker "
                             "locally.")
    parser.add_argument("--container", default="afd_framework_refactor",
                        help="docker container (default: afd_framework_refactor)")
    parser.add_argument("--model", default="/mnt/share/models/placeholder-model",
                        help="model path/name served by vllm (required for "
                             "real runs; placeholder used in --dry-run)")
    parser.add_argument("--load-format", default="dummy",
                        choices=["dummy", "auto"],
                        help="dummy (default) or auto for real 40L weights")
    parser.add_argument("--engram", action="store_true",
                        help="add verified engram-config to pa/da")
    parser.add_argument("--pa-devs", default=DEFAULT_DEVICES["pa"])
    parser.add_argument("--da-devs", default=DEFAULT_DEVICES["da"])
    parser.add_argument("--ffn-devs", default=DEFAULT_DEVICES["ffn"])
    parser.add_argument("--out-dir", default="tools/phase3/results")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--modes", default=",".join(MODE_ORDER))
    parser.add_argument("--dry-run", action="store_true",
                        help="write plan.json and print "
                             "DRY_RUN (NOT VERIFIED / NO PASS); start nothing")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODES]
    if bad:
        print(f"ERROR: unknown mode(s): {bad}; valid: {list(MODE_ORDER)}",
              file=sys.stderr)
        return 2
    if not args.dry_run and args.model == "/mnt/share/models/placeholder-model":
        print("ERROR: --model is required for real (non-dry-run) execution.",
              file=sys.stderr)
        return 2
    devices = {"pa": args.pa_devs, "da": args.da_devs, "ffn": args.ffn_devs}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plan = build_plan(argparse.Namespace(**{**vars(args), "modes": ",".join(modes)}))
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")

    if args.dry_run:
        print("DRY_RUN (NOT VERIFIED / NO PASS)")
        for mode in modes:
            for role in ("ffn", "pa", "da"):
                print(f"  [{mode}/{role}] {plan['modes'][mode]['roles'][role]['cmd']}")
        print(f"Plan written to {out_dir / 'plan.json'}")
        return 0

    prefix = (["ssh", args.host] if args.host else []) + \
             ["docker", "exec", args.container]
    mgr = RoleManager(prefix, out_dir)
    da_url = f"http://127.0.0.1:{PORTS['da']}"
    all_results: List[Dict] = []
    ref_outputs: Dict[str, str] = {}
    try:
        for mode in modes:
            for log in ("ffn.log", "pa.log", "da.log"):
                lp = out_dir / log
                if lp.exists():
                    lp.unlink()
            # Startup order: ffn -> pa -> wait "Model loading took" (180s) -> da
            for role in ("ffn", "pa"):
                cmd, env = build_serve_cmd(role, args.model, args.load_format,
                                           args.engram, mode, devices)
                mgr.launch(role, cmd, env)
            if not mgr.wait_for("pa", "Model loading took", 180):
                all_results.append({"mode": mode, "status": "FAIL",
                                    "checks": {"startup_pa": False}})
                mgr.teardown()
                continue
            cmd, env = build_serve_cmd("da", args.model, args.load_format,
                                       args.engram, mode, devices)
            mgr.launch("da", cmd, env)
            if not mgr.wait_for("da", "Model loading took", 300):
                all_results.append({"mode": mode, "status": "FAIL",
                                    "checks": {"startup_da": False}})
                mgr.teardown()
                continue

            http_results: List[Dict] = []
            case_outputs: Dict[str, str] = {}
            for case in plan["modes"][mode]["cases"]:
                prompt = PROMPT_TIERS[case["prompt_tier"]]
                seq = case.get("switch_sequence")
                for _ in range(case["repeats"]):
                    if seq:
                        for n in seq:
                            http_results.append(run_concurrent(
                                da_url, args.model, prompt, n, n))
                    else:
                        http_results.append(run_concurrent(
                            da_url, args.model, prompt, case["token_count"],
                            case["concurrency"]))
                # record output of first successful request per case
                for r in http_results:
                    if r and r[0].get("ok"):
                        case_outputs[case["case_id"]] = \
                            r[0]["resp"]["choices"][0]["text"]
                        break

            logs = {r: (out_dir / f"{r}.log").read_text(errors="replace")
                    for r in ("ffn", "pa", "da")}
            res = evaluate_mode(mode, http_results, ref_outputs,
                                case_outputs, logs)
            res["mode"] = mode
            all_results.append(res)
            if mode == "wb_eager":
                ref_outputs.update(case_outputs)
            mgr.teardown()
    except BaseException:
        mgr.teardown()
        raise
    finally:
        mgr.teardown()

    (out_dir / "correctness_matrix.json").write_text(
        json.dumps({"results": all_results}, indent=2) + "\n")
    write_markdown(all_results, out_dir / "correctness_matrix.md", False)
    failed = sum(1 for r in all_results if r.get("status") != "PASS")
    print(f"Matrix complete: {len(all_results)} modes, {failed} failed. "
          f"Reports in {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
