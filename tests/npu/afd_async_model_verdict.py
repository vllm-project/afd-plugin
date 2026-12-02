# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Verify the evidence from one completed Flash 4A4F model run."""

import argparse
import json
from pathlib import Path

from afd_plugin.compat.npu.afd_async_mxfp_stack import AFD_ASYNC_MXFP_STACK
from tests.e2e.models.deepseek_v4_flash.completions import (
    CompletionTask,
    validate_response,
)
from tests.e2e.models.deepseek_v4_flash.config import DSV4_ASYNC_CAM_A5_SCENARIO


def verify_model_run(
    path: Path, expected_sources: dict[str, str], wheel_commit: str | None = None
) -> None:
    records = [path] if path.is_file() else list(path.rglob("run.json"))
    if len(records) != 1 or records[0].name != "run.json":
        raise ValueError(f"Expected one run.json under {path}; found {len(records)}")
    record = json.loads(records[0].read_text(encoding="utf-8"))
    directory = records[0].parent
    if record["case_id"] != DSV4_ASYNC_CAM_A5_SCENARIO:
        raise ValueError(f"Unexpected model scenario {record['case_id']}")
    if (
        record["execution"]["status"] != "passed"
        or record["cleanup"]["status"] != "passed"
        or record["acceptance_passed"] is not True
    ):
        raise ValueError(
            f"Run {record['run_id']} failed: {record['execution']}, {record['cleanup']}"
        )
    if record["shutdown"]["status"] != "graceful":
        raise ValueError(f"Eight-rank shutdown was {record['shutdown']['status']}")
    for name in ("shutdown-ranks.json", "mxfp4-numerics.json"):
        evidence = json.loads((directory / name).read_text(encoding="utf-8"))
        if evidence["passed"] is not True:
            raise ValueError(f"Board gate failed: {name}")
    runtime = json.loads(
        (directory / "afd_async-runtime.json").read_text(encoding="utf-8")
    )
    if runtime["source_commits"] != expected_sources:
        raise ValueError(f"Framework provenance mismatch: {runtime['source_commits']}")
    if wheel_commit:
        revision = runtime["packages"]["vllm-afd-plugin"].partition("+g")[2]
        if not revision or not wheel_commit.startswith(revision):
            raise ValueError(f"Plugin wheel revision mismatch: expected {wheel_commit}")
    (evaluation,) = (
        phase for phase in record["phases"] if phase["name"] == "evaluation"
    )
    result = evaluation["result"]
    ranks = {
        "attention": list(range(4)),
        "ffn": list(range(4, 8)),
        "mxfp4": list(range(4, 8)),
    }
    task = CompletionTask()
    if (
        evaluation["status"] != "passed"
        or result["answer_checked"] is not True
        or result["request_count"] != task.num_requests
        or result["afd_async"] != ranks
    ):
        raise ValueError(f"Incomplete eight-device evaluation: {result}")
    completions = directory / "evaluation" / "completions.json"
    if not completions.is_file():
        completions = (
            directory / "completions.json"
        )  # Layout of the archived board runs.
    rows = json.loads(completions.read_text(encoding="utf-8"))
    if sorted(row["index"] for row in rows) != list(range(task.num_requests)):
        raise ValueError("Missing or duplicated completion indices")
    for row in rows:
        expected = str(task.first_operand + row["index"] + task.second_operand)
        if row["status_code"] != 200 or "error" in row:
            raise ValueError(
                f"Request {row['index']} failed: {row.get('error', row['status_code'])}"
            )
        validate_response(row["response"], check_answer=True)
        if row["response"]["choices"][0]["message"]["content"].strip() != expected:
            raise ValueError(f"Request {row['index']} did not return {expected}")
    if max(row["started_at"] for row in rows) >= min(
        row["finished_at"] for row in rows
    ):
        raise ValueError("The completion requests did not overlap")
    print(
        f"{record['run_id']} passed: 4A4F, {len(rows)} correct concurrent answers, "
        "cleanup passed"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, help="one model run directory or its run.json"
    )
    parser.add_argument(
        "--wheel-commit", help="expected source commit of the installed plugin wheel"
    )
    args = parser.parse_args()
    try:
        verify_model_run(args.path, dict(AFD_ASYNC_MXFP_STACK), args.wheel_commit)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"Model evidence failed: {exc}\n")
