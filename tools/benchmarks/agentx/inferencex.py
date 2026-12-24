#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Score AgentX cells with InferenceX's own code, and export them for its dashboard.

``inferencex.py fetch --source DIR`` downloads the InferenceX source at
``INFERENCEX_COMMIT`` (Apache-2.0) and keeps its ``infx`` package and LICENSE in
DIR; none of it is stored in this repository. ``check --source DIR`` verifies
that DIR holds that commit.

``inferencex.py score --source DIR CELL...`` runs InferenceX's scorer
(``process_agentic_result``) and validator (``validate_agentic_result``) on cells
written by ``run_agentx.sh``. Each cell gets ``inferencex/result.json``, the
aggregate InferenceX publishes per point, and ``inferencex/validation.json``. The
exit status is 1 when a cell cannot be scored or is not valid.

``inferencex.py preview --out DIR --run-id N --label NAME CELL...`` writes
``DIR/N.json``, the file InferenceX's dashboard reads in local preview mode; see
InferenceX-app-readme.md.

Standard library only; needs Python 3.11+, as InferenceX's code does.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

from summarize import AGENTX_EXPORT, incomplete_reasons, read_env

INFERENCEX_COMMIT = "a7d5629ba49b5cf54ba25c3c1b8c49046ebeea09"
SOURCE_URL = "https://codeload.github.com/SemiAnalysisAI/InferenceX/tar.gz/"
PACKAGE_DIR = "inferencex-e2e"  # holds the `infx` package
COMMIT_FILE = "COMMIT"
DOWNLOAD_TIMEOUT_S = 120
# InferenceX's limit for a valid AgentX point (infx/bench/agentic/run.py).
FAILED_REQUEST_THRESHOLD = "0.10"
# The only AgentX exports the scorer and validator read.
SCORER_INPUTS = ("profile_export.jsonl", AGENTX_EXPORT)
RESULT_FILE = "result.json"
VALIDATION_FILE = "validation.json"
# The scorer looks up the replayed traces in the HF cache.
INHERITED_ENV = ("PATH", "HOME", "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")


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
        if tar.pax_headers.get("comment") != INFERENCEX_COMMIT:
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


def gpus(settings: dict[str, str], role: str) -> int:
    value = settings.get(f"{role}_GPUS") or "0"
    if not value.isdecimal():
        raise CellError(f"{role}_GPUS must be a whole number, got {value!r}")
    return int(value)


def pool_env(settings: dict[str, str], role: str) -> dict[str, str]:
    """One pool as the scorer reads it. TP defaults to 1 and EP to the instance's
    GPUs, the DPn/EPn shape of the shipped configs."""
    instances = int(settings.get(f"{role}_INSTANCES") or 1)
    total = gpus(settings, role)
    if instances < 1 or total % instances:
        raise CellError(f"{role}_GPUS={total} is not {instances} equal instances")
    per_instance = total // instances
    tp = settings.get(f"{role}_TP") or "1"
    return {
        f"{role}_NUM_WORKERS": str(instances),
        f"{role}_GPUS_PER_WORKER": str(per_instance),
        f"{role}_TP": tp,
        f"{role}_EP": settings.get(f"{role}_EP") or str(per_instance),
        f"{role}_DP_ATTN": "true" if int(tp) < per_instance else "false",
    }


def scorer_env(settings: dict[str, str]) -> dict[str, str]:
    """``run.env`` settings as the variables InferenceX's scorer reads."""
    for key in ("CONCURRENCY", "DECODE_GPUS", "HW", "MODEL_PREFIX", "PRECISION"):
        if not settings.get(key):
            raise CellError(f"run.env has no {key}; pass --set {key}=...")
    decode = pool_env(settings, "DECODE")
    env = {
        "RUNNER_TYPE": settings["HW"],
        "CONC": settings["CONCURRENCY"],
        "IMAGE": settings.get("SERVER_IMAGE", ""),
        "MODEL": settings.get("SERVED_MODEL_NAME", ""),
        "MODEL_PREFIX": settings["MODEL_PREFIX"],
        "FRAMEWORK": settings.get("FRAMEWORK") or "vllm",
        "PRECISION": settings["PRECISION"],
        "SPEC_DECODING": settings.get("SPEC_DECODING") or "none",
        "KV_OFFLOADING": "none",
    }
    if gpus(settings, "PREFILL"):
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


def score(cell: Path, source: Path, overrides: dict[str, str]) -> bool:
    """Score and validate one cell; whether InferenceX accepts it."""
    settings = read_env(cell / "run.env") | overrides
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
            export = (cell / "agentx" / name).resolve()
            if not export.is_file():
                raise CellError(f"{export} is missing")
            (artifacts / name).symlink_to(export)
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
    incomplete = incomplete_reasons(settings, export)
    if incomplete:
        print(f"{cell} is incomplete: {', '.join(incomplete)}")
    out = cell / "inferencex"
    out.mkdir(exist_ok=True)
    valid = validation.returncode == 0 and not incomplete
    (out / RESULT_FILE).write_text(json.dumps(result, indent=2) + "\n")
    (out / VALIDATION_FILE).write_text(
        json.dumps(
            {
                "valid": valid,
                "message": message,
                "incomplete": incomplete,
                "failed_request_threshold": float(FAILED_REQUEST_THRESHOLD),
                "inferencex_commit": INFERENCEX_COMMIT,
            },
            indent=2,
        )
        + "\n"
    )
    return valid


def preview(cells: list[Path], out: Path, run_id: int, label: str) -> Path:
    """Write the cells as one run of the dashboard's local preview.

    The dashboard keys an overlay by the run's URL and labels it with the run's
    branch, so the URL carries the run id and the branch is ``label``.
    """
    rows = []
    started = []
    for cell in cells:
        result = cell / "inferencex" / RESULT_FILE
        if not result.is_file():
            raise CellError(f"{cell} is not scored; run `inferencex.py score` first")
        validation = json.loads((cell / "inferencex" / VALIDATION_FILE).read_text())
        if not validation["valid"]:
            reasons = [*validation["incomplete"], validation["message"]]
            raise CellError(f"{cell} is not a valid point: {'; '.join(reasons)}")
        rows.append(json.loads(result.read_text()))
        started.append(read_env(cell / "run.env")["STARTED"])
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


def setting(text: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    if not sep or not re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    return key, value


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "check", "score"):
        commands.add_parser(name).add_argument("--source", type=Path, required=True)
    command = commands.choices["score"]
    command.add_argument("cells", nargs="+", type=Path, help="RESULT_DIR/RUN_ID")
    command.add_argument(
        "--set",
        action="append",
        default=[],
        type=setting,
        metavar="KEY=VALUE",
        help="a run.env setting to add or replace, e.g. for a cell of an older harness",
    )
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
        elif args.command == "score":
            check(args.source)
            valid = [score(cell, args.source, dict(args.set)) for cell in args.cells]
            return 0 if all(valid) else 1
        else:
            print(preview(args.cells, args.out, args.run_id, args.label))
    except (CellError, OSError, subprocess.CalledProcessError) as error:
        print(f"inferencex: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
