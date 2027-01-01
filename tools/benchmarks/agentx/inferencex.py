#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Score AgentX cells with InferenceX's own code, and export them for its dashboard.

``inferencex.py fetch --source DIR`` downloads the InferenceX source at
``INFERENCEX_COMMIT`` (Apache-2.0) and keeps its ``infx`` package and LICENSE in
DIR; none of it is stored in this repository. ``check --source DIR CELL``
verifies that DIR holds that commit and that the cell's ``run.env`` can be scored.

``inferencex.py score --source DIR CELL...`` runs InferenceX's scorer
(``process_agentic_result``) and validator (``validate_agentic_result``) on cells
written by ``run_agentx.sh``. Each cell gets ``inferencex/result.json``, the
aggregate InferenceX publishes per point, and ``inferencex/validation.json``. Its
``summary.json`` and ``summary.md`` are written again from the same exports. The exit
status is 1 when a cell cannot be scored or is not valid.

``inferencex.py preview --out DIR --run-id N --label NAME CELL...`` writes
``DIR/N.json``, the file InferenceX's dashboard reads in local preview mode; see
InferenceX-app-readme.md.

Standard library only; needs Python 3.11+, as InferenceX's code does.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

from summarize import (
    AGENTX_EXPORT,
    REQUESTS_EXPORT,
    SCORE_DIR,
    VALIDATION_FILE,
    changed_since_scoring,
    export_digests,
    incomplete_reasons,
    read_env,
    summarize,
    write_summary,
)

INFERENCEX_COMMIT = "a7d5629ba49b5cf54ba25c3c1b8c49046ebeea09"
SOURCE_URL = "https://codeload.github.com/SemiAnalysisAI/InferenceX/tar.gz/"
PACKAGE_DIR = "inferencex-e2e"  # holds the `infx` package
COMMIT_FILE = "COMMIT"
DOWNLOAD_TIMEOUT_S = 120
# InferenceX's limit for a valid AgentX point (infx/bench/agentic/run.py).
FAILED_REQUEST_THRESHOLD = "0.10"
# The only AgentX exports the scorer and validator read.
SCORER_INPUTS = (REQUESTS_EXPORT, AGENTX_EXPORT)
RESULT_FILE = "result.json"
# The scorer looks up the replayed traces in the HF cache.
INHERITED_ENV = ("PATH", "HOME", "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")

REQUIRED_SETTINGS = (
    "CONCURRENCY",
    "DECODE_GPUS",
    "DEPLOYMENT",
    "FRAMEWORK",
    "HW",
    "MODEL_PREFIX",
    "PRECISION",
    "SERVED_MODEL_NAME",
    "SERVER_IMAGE",
    "SPEC_DECODING",
)
# Points of one curve differ in concurrency only.
CURVE_SETTINGS = (
    *(key for key in REQUIRED_SETTINGS if key != "CONCURRENCY"),
    *("PRESET", "DATASET", "DATASET_REVISION", "MAX_CONTEXT_LENGTH", "RANDOM_SEED"),
    *("BENCHMARK_DURATION", "WARMUP_REQUESTS_PER_LANE", "AGENTX_VERSION", "EXTRA_ARGS"),
    *("PREFILL_GPUS", "PREFILL_INSTANCES", "PREFILL_TP", "PREFILL_EP"),
    *("DECODE_INSTANCES", "DECODE_TP", "DECODE_EP"),
)


class CellError(Exception):
    """A cell or a source tree that cannot be used, with the reason."""


def fetch(source: Path) -> None:
    """Put the pinned ``infx`` package and LICENSE in ``source``."""
    if source.exists():
        check(source)
        return
    source.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=source.parent) as scratch:
        archive = Path(scratch) / "inferencex.tar.gz"
        with (
            urllib.request.urlopen(
                SOURCE_URL + INFERENCEX_COMMIT, timeout=DOWNLOAD_TIMEOUT_S
            ) as response,
            archive.open("wb") as sink,
        ):
            shutil.copyfileobj(response, sink)
        tree = Path(scratch) / "tree"
        extract(archive, tree)
        (tree / COMMIT_FILE).write_text(INFERENCEX_COMMIT + "\n")
        tree.rename(source)


def extract(archive: Path, tree: Path) -> None:
    """Extract the regular files of ``infx`` (without its tests) and the LICENSE."""
    with tarfile.open(archive) as tar:
        if (tar.pax_headers or {}).get("comment") != INFERENCEX_COMMIT:
            raise CellError(f"the downloaded archive is not {INFERENCEX_COMMIT}")
        for member in tar:
            path = PurePosixPath(*PurePosixPath(member.name).parts[1:])
            wanted = path.parts[:2] == (PACKAGE_DIR, "infx") and "tests" not in (
                path.parts
            )
            if not member.isfile() or ".." in path.parts:
                continue
            if not wanted and str(path) != "LICENSE":
                continue
            content = tar.extractfile(member)
            assert content is not None  # a regular file
            target = tree / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content.read())


def check(source: Path) -> None:
    commit = source / COMMIT_FILE
    found = commit.read_text().strip() if commit.is_file() else "nothing"
    if found != INFERENCEX_COMMIT:
        raise CellError(
            f"{source} holds {found}, not InferenceX {INFERENCEX_COMMIT};"
            " remove it and run `inferencex.py fetch`"
        )


def whole(settings: dict[str, str], key: str, default: int, minimum: int = 0) -> int:
    value = settings.get(key) or str(default)
    if not value.isdecimal() or int(value) < minimum:
        raise CellError(
            f"{key} must be a whole number of at least {minimum}, got {value!r}"
        )
    return int(value)


def pool_env(settings: dict[str, str], role: str) -> dict[str, str]:
    """One pool as the scorer reads it. TP defaults to 1 and EP to the instance's
    GPUs, the DPn/EPn shape of the shipped configs."""
    instances = whole(settings, f"{role}_INSTANCES", 1, minimum=1)
    total = whole(settings, f"{role}_GPUS", 0, minimum=1)
    if total % instances:
        raise CellError(f"{role}_GPUS={total} is not {instances} equal instances")
    per_instance = total // instances
    tp = whole(settings, f"{role}_TP", 1, minimum=1)
    ep = whole(settings, f"{role}_EP", per_instance, minimum=1)
    return {
        f"{role}_NUM_WORKERS": str(instances),
        f"{role}_GPUS_PER_WORKER": str(per_instance),
        f"{role}_TP": str(tp),
        f"{role}_EP": str(ep),
        f"{role}_DP_ATTN": "true" if tp < per_instance else "false",
    }


def scorer_env(settings: dict[str, str]) -> dict[str, str]:
    """``run.env`` settings as the variables InferenceX's scorer reads."""
    for key in REQUIRED_SETTINGS:
        if not settings.get(key):
            raise CellError(f"{key} is not set")
    deployment = settings["DEPLOYMENT"]
    disaggregated = deployment.startswith("pd-") or settings.get("METRICS_PREFILL")
    if disaggregated and not whole(settings, "PREFILL_GPUS", 0):
        raise CellError(f"{deployment} has a prefill role and needs PREFILL_GPUS")
    if deployment == "pd-afd" and not settings.get("DECODE_EP"):
        raise CellError("pd-afd needs DECODE_EP, its FFN rank count per instance")
    decode = pool_env(settings, "DECODE")
    env = {
        "RUNNER_TYPE": settings["HW"],
        "CONC": settings["CONCURRENCY"],
        "IMAGE": settings["SERVER_IMAGE"],
        "MODEL": settings["SERVED_MODEL_NAME"],
        "MODEL_PREFIX": settings["MODEL_PREFIX"],
        "FRAMEWORK": settings["FRAMEWORK"],
        "PRECISION": settings["PRECISION"],
        "SPEC_DECODING": settings["SPEC_DECODING"],
        "KV_OFFLOADING": "none",
    }
    if whole(settings, "PREFILL_GPUS", 0):
        env |= {"IS_MULTINODE": "true", "DISAGG": "true"}
        env |= pool_env(settings, "PREFILL") | decode
    else:
        env |= {
            "IS_MULTINODE": "false",
            "DISAGG": "false",
            "GPU_COUNT": settings["DECODE_GPUS"],
            "TP": decode["DECODE_TP"],
            "EP_SIZE": decode["DECODE_EP"],
            "DP_ATTENTION": decode["DECODE_DP_ATTN"],
        }
    return env


def charted_itl(latency: dict[str, Any]) -> Any:
    """The P90 inter-token latency whose inverse the dashboard plots: over the full
    response when the export has it, else (older exports) AgentX's ITL."""
    full_response = latency.get("full_response_itl") or {}
    measured = any(key != "std" for key in full_response)
    return (full_response if measured else latency.get("itl") or {}).get("p90")


def rejections(result: dict[str, Any], export: dict[str, Any]) -> list[str]:
    """What InferenceX's validator does not check: AgentX's own verdict, and that
    the per-request records and the aggregate describe the same requests."""
    reasons = []
    metadata = export.get("metadata") or {}
    if metadata.get("submission_valid") is False:
        why = ", ".join(metadata.get("submission_invalid_reasons") or ["no reason"])
        reasons.append(f"AgentX marked the run invalid: {why}")
    scored = result["num_requests_successful"]
    counted = (export.get("request_count") or {}).get("avg")
    if scored != counted:
        reasons.append(f"{scored} requests scored, AgentX counted {counted}")
    metrics = result.get("request_metrics", {})
    itl = charted_itl(metrics.get("latency", {}))
    if not isinstance(itl, int | float) or not math.isfinite(itl) or itl <= 0:
        reasons.append("no P90 interactivity")
    if not metrics.get("throughput", {}).get("per_gpu", {}).get("total_tput_tps"):
        reasons.append("no token throughput per GPU")
    return reasons


def clear(cell: Path) -> None:
    """Drop the cell's previous score, so that none outlives a failed re-score."""
    for name in (RESULT_FILE, VALIDATION_FILE):
        (cell / SCORE_DIR / name).unlink(missing_ok=True)


def score(cell: Path, source: Path) -> bool:
    """Score and validate one cell; whether InferenceX accepts it."""
    out = cell / SCORE_DIR
    clear(cell)
    settings = read_env(cell / "run.env")
    env = scorer_env(settings)
    env |= {key: os.environ[key] for key in INHERITED_ENV if key in os.environ}
    env |= {
        "PYTHONPATH": str((source / PACKAGE_DIR).resolve()),
        "PYTHONSAFEPATH": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    scorer = [sys.executable, "-m", "infx.results.agentic.process_agentic_result"]
    validator = [sys.executable, "-m", "infx.results.agentic.validate_agentic_result"]
    with tempfile.TemporaryDirectory() as scratch:
        # Only links to the two inputs: the scorer rewrites the hosts in
        # server_metrics_export.*, which summarize.py maps to roles.
        artifacts = Path(scratch) / "aiperf_artifacts"
        artifacts.mkdir()
        for name in SCORER_INPUTS:
            source_file = (cell / "agentx" / name).resolve()
            if not source_file.is_file():
                raise CellError(f"{source_file} is missing")
            (artifacts / name).symlink_to(source_file)
        # After the check above: a cell that lost an export keeps its old numbers.
        exports = export_digests(cell)
        write_summary(cell, summarize(cell))
        env |= {
            "RESULT_DIR": scratch,
            "AGENTIC_OUTPUT_DIR": scratch,
            "RESULT_FILENAME": "scored",
        }
        subprocess.run(scorer, env=env, check=True)
        validation = subprocess.run(
            [
                *validator,
                str(artifacts),
                "--failed-request-threshold",
                FAILED_REQUEST_THRESHOLD,
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        result = json.loads((Path(scratch) / "scored.json").read_text())
        export = json.loads((artifacts / AGENTX_EXPORT).read_text())
    message = (validation.stdout + validation.stderr).strip()
    print(message)
    rejected = incomplete_reasons(settings, export) + rejections(result, export)
    if rejected:
        print(f"{cell} is not valid: {'; '.join(rejected)}")
    out.mkdir(exist_ok=True)
    valid = validation.returncode == 0 and not rejected
    (out / RESULT_FILE).write_text(json.dumps(result, indent=2) + "\n")
    (out / VALIDATION_FILE).write_text(
        json.dumps(
            {
                "valid": valid,
                "message": message,
                "rejected": rejected,
                "failed_request_threshold": float(FAILED_REQUEST_THRESHOLD),
                "inferencex_commit": INFERENCEX_COMMIT,
                "settings": settings,
                "exports": exports,
            },
            indent=2,
        )
        + "\n"
    )
    return valid


def preview(cells: list[Path], out: Path, run_id: int, label: str) -> Path:
    """Write the cells as one run of the dashboard's local preview.

    The dashboard keys an overlay by the run's URL and labels it with the run's
    branch, so the URL carries the run id and the branch is ``label``, with the
    context cap of a capped curve.
    """
    rows = []
    started = []
    curve: dict[str, str] = {}
    for cell in cells:
        result = cell / SCORE_DIR / RESULT_FILE
        if not result.is_file():
            raise CellError(f"{cell} is not scored; run `inferencex.py score` first")
        validation = json.loads((cell / SCORE_DIR / VALIDATION_FILE).read_text())
        if not validation["valid"]:
            reasons = [*validation["rejected"], validation["message"]]
            raise CellError(f"{cell} is not a valid point: {'; '.join(reasons)}")
        if changed := changed_since_scoring(cell, validation):
            raise CellError(
                f"{cell} is not what was scored: {changed} changed since;"
                " run `inferencex.py score` again"
            )
        settings = read_env(cell / "run.env")
        rows.append(json.loads(result.read_text()))
        started.append(settings["STARTED"])
        point = {key: settings.get(key, "") for key in CURVE_SETTINGS}
        point["INFERENCEX_COMMIT"] = validation["inferencex_commit"]
        curve = curve or point
        differs = [key for key in point if point[key] != curve[key]]
        if differs:
            raise CellError(
                f"{cell} is not on {cells[0]}'s curve: {', '.join(differs)}"
            )
    if curve["MAX_CONTEXT_LENGTH"]:
        label += f" (max context {curve['MAX_CONTEXT_LENGTH']})"
    document = {
        "run": {
            "id": run_id,
            "name": label,
            "head_branch": label,
            "head_sha": "",
            "created_at": min(started),
            "html_url": f"https://local.invalid/actions/runs/{run_id}",
            "conclusion": "success",
            "status": "completed",
        },
        "benchmarks": rows,
        "evaluations": [],
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{run_id}.json"
    path.write_text(json.dumps(document, indent=2) + "\n")
    return path


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "check", "score"):
        commands.add_parser(name).add_argument("--source", type=Path, required=True)
    commands.choices["check"].add_argument("cell", type=Path, help="RESULT_DIR/RUN_ID")
    command = commands.choices["score"]
    command.add_argument("cells", nargs="+", type=Path, help="RESULT_DIR/RUN_ID")
    command = commands.add_parser("preview")
    command.add_argument("cells", nargs="+", type=Path, help="scored cells of a curve")
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--run-id", type=int, required=True)
    command.add_argument("--label", required=True, help="name of the curve")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "fetch":
            fetch(args.source)
            print(f"InferenceX {INFERENCEX_COMMIT} in {args.source}")
        elif args.command == "check":
            check(args.source)
            scorer_env(read_env(args.cell / "run.env"))
        elif args.command == "score":
            for cell in args.cells:
                clear(cell)
            check(args.source)
            valid = [score(cell, args.source) for cell in args.cells]
            return 0 if all(valid) else 1
        else:
            print(preview(args.cells, args.out, args.run_id, args.label))
    except (
        CellError,
        OSError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"inferencex: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
