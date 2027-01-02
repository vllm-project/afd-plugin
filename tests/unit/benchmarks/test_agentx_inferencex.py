# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AgentX cells are scored and exported only when their settings and data agree."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

AGENTX = Path(__file__).resolve().parents[3] / "tools" / "benchmarks" / "agentx"
sys.path.insert(0, str(AGENTX))

import inferencex  # noqa: E402
import summarize  # noqa: E402

SETTINGS = {
    "CONCURRENCY": "64",
    "DATASET": "full",
    "DECODE_EP": "4",
    "DECODE_GPUS": "8",
    "DEPLOYMENT": "pd-afd",
    "FINISHED": "2026-01-01T01:00:00Z",
    "AGENTX_EXIT": "0",
    "FRAMEWORK": "vllm",
    "HW": "gb200",
    "MODEL_PREFIX": "glm5.3",
    "PRECISION": "fp8",
    "PREFILL_GPUS": "16",
    "PREFILL_INSTANCES": "2",
    "SERVED_MODEL_NAME": "glm-5.3",
    "SERVER_IMAGE": "image:tag",
    "SPEC_DECODING": "mtp",
    "STARTED": "2026-01-01T00:00:00Z",
}

RESULT: dict[str, Any] = {
    "num_requests_successful": 100,
    "request_metrics": {
        "latency": {"itl": {"p90": 0.02}},
        "throughput": {"per_gpu": {"total_tput_tps": 3000.0}},
    },
}


def write_cell(cell: Path, export: dict | None = None, **settings: str) -> Path:
    (cell / "agentx").mkdir(parents=True)
    values = SETTINGS | settings
    (cell / "run.env").write_text("".join(f"{k}={v}\n" for k, v in values.items()))
    (cell / "agentx" / "profile_export.jsonl").write_text("{}\n")
    (cell / "agentx" / inferencex.AGENTX_EXPORT).write_text(
        json.dumps({"request_count": {"avg": 100.0}} | (export or {}))
    )
    return cell


@pytest.fixture
def scorer(monkeypatch: pytest.MonkeyPatch) -> None:
    """InferenceX's scorer and validator, accepting 100 requests."""

    def run(command, *, env, **_kwargs):
        if command[2].endswith("process_agentic_result"):
            scored = Path(env["RESULT_DIR"]) / "scored.json"
            scored.write_text(json.dumps(RESULT))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(inferencex.subprocess, "run", run)


def test_scorer_env_describes_the_deployment():
    env = inferencex.scorer_env(SETTINGS)
    assert (env["PREFILL_NUM_WORKERS"], env["PREFILL_GPUS_PER_WORKER"]) == ("2", "8")
    assert (env["DECODE_EP"], env["DECODE_DP_ATTN"]) == ("4", "true")
    assert (env["SPEC_DECODING"], env["IMAGE"]) == ("mtp", "image:tag")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("PREFILL_INSTANCES", "two"),
        ("PREFILL_INSTANCES", "3"),
        ("PREFILL_GPUS", ""),
        ("DECODE_TP", "x"),
        ("DECODE_TP", "0"),
        ("DECODE_EP", "0"),
        ("DECODE_GPUS", "0"),
        ("DECODE_INSTANCES", "0"),
        ("PREFILL_GPUS", "0"),
        ("PREFILL_TP", "0"),
        ("PREFILL_EP", "0"),
        ("DECODE_EP", ""),
        ("SPEC_DECODING", ""),
        ("SERVER_IMAGE", ""),
    ],
)
def test_bad_settings_are_rejected(key: str, value: str):
    with pytest.raises(inferencex.CellError, match=key.removesuffix("_INSTANCES")):
        inferencex.scorer_env(SETTINGS | {key: value})


@pytest.mark.parametrize(
    "export",
    [
        {"request_count": {"avg": 500.0}},
        {"request_count": None},
        {"metadata": {"submission_valid": False}},
    ],
)
def test_inconsistent_exports_are_not_valid(scorer, tmp_path: Path, export: dict):
    cell = write_cell(tmp_path / "cell", export)
    assert not inferencex.score(cell, tmp_path)
    with pytest.raises(inferencex.CellError, match="not a valid point"):
        inferencex.preview([cell], tmp_path, 1, "label")


def test_a_result_without_the_charted_metrics_is_rejected():
    export = {"request_count": {"avg": 100.0}}
    assert inferencex.rejections(RESULT, export) == []
    assert len(inferencex.rejections(RESULT | {"request_metrics": {}}, export)) == 2


@pytest.mark.parametrize(
    ("latency", "charted"),
    [
        ({"full_response_itl": {"p90": 0.02}, "itl": {"p90": 0.0}}, True),
        ({"full_response_itl": {"p90": 0.0}, "itl": {"p90": 0.02}}, False),
        ({"full_response_itl": {}, "itl": {"p90": 0.02}}, True),
        ({"itl": {"p90": float("nan")}}, False),
        ({"intvty": {"p90": 50.0}}, False),
    ],
)
def test_p90_is_the_one_the_dashboard_plots(latency: dict, charted: bool):
    metrics = {**RESULT["request_metrics"], "latency": latency}
    reasons = inferencex.rejections(
        RESULT | {"request_metrics": metrics}, {"request_count": {"avg": 100.0}}
    )
    assert reasons == ([] if charted else ["no P90 interactivity"])


def test_zero_decode_gpus_fail_the_check_before_the_replay(tmp_path: Path, capsys):
    source = tmp_path / "source"
    source.mkdir()
    (source / inferencex.COMMIT_FILE).write_text(inferencex.INFERENCEX_COMMIT)
    aggregated = {"DEPLOYMENT": "agg", "PREFILL_GPUS": "0", "PREFILL_INSTANCES": ""}
    good = write_cell(tmp_path / "good", None, **aggregated)
    zero = write_cell(tmp_path / "zero", None, **aggregated, DECODE_GPUS="0")
    assert inferencex.main(["check", "--source", str(source), str(good)]) == 0
    assert inferencex.main(["check", "--source", str(source), str(zero)]) == 1
    assert "DECODE_GPUS" in capsys.readouterr().err


def test_aggregated_serving_is_explicit(tmp_path: Path):
    settings = {"DEPLOYMENT": "agg", "PREFILL_GPUS": "0", "PREFILL_INSTANCES": ""}
    assert inferencex.scorer_env(SETTINGS | settings)["DISAGG"] == "false"
    with pytest.raises(inferencex.CellError, match="PREFILL_GPUS"):
        inferencex.scorer_env(SETTINGS | settings | {"METRICS_PREFILL": "http://p"})
    export = {"input_token_throughput": {"avg": 10.0}}
    summary = summarize.summarize(write_cell(tmp_path / "agg", export, **settings))
    assert "input_tok_s_per_prefill_gpu" not in summary["metrics"]


def test_failed_rescore_leaves_no_result(scorer, tmp_path: Path):
    cell = write_cell(tmp_path / "cell")
    assert inferencex.score(cell, tmp_path)
    (cell / "agentx" / "profile_export.jsonl").unlink()
    with pytest.raises(inferencex.CellError, match="missing"):
        inferencex.score(cell, tmp_path)
    with pytest.raises(inferencex.CellError, match="not scored"):
        inferencex.preview([cell], tmp_path, 1, "label")


def test_failed_source_check_leaves_no_verdict(scorer, tmp_path: Path):
    cells = [write_cell(tmp_path / name) for name in ("a", "b")]
    for cell in cells:
        assert inferencex.score(cell, tmp_path)
    missing = str(tmp_path / "missing")
    assert inferencex.main(["score", "--source", missing, *map(str, cells)]) == 1
    for cell in cells:
        with pytest.raises(inferencex.CellError, match="not scored"):
            inferencex.preview([cell], tmp_path, 1, "label")


def test_changed_settings_need_a_new_score(scorer, tmp_path: Path):
    cell = write_cell(tmp_path / "cell")
    assert inferencex.score(cell, tmp_path)
    with (cell / "run.env").open("a") as run_env:
        run_env.write("DECODE_GPUS=4\n")
    with pytest.raises(inferencex.CellError, match="not what was scored"):
        inferencex.preview([cell], tmp_path, 1, "label")
    assert inferencex.score(cell, tmp_path)
    inferencex.preview([cell], tmp_path, 1, "label")


def test_table_shows_the_current_verdict(scorer, tmp_path: Path):
    def status(cell: Path) -> str:
        return summarize.table([cell]).splitlines()[2].split(" | ")[1]

    cell = write_cell(tmp_path / "cell")
    assert summarize.main([str(cell)]) == 0  # cached before scoring, as in a run
    assert status(cell) == "unscored"
    assert inferencex.score(cell, tmp_path)
    assert status(cell) == "ok"
    export = cell / "agentx" / inferencex.AGENTX_EXPORT
    export.write_text(json.dumps({"request_count": {"avg": 500.0}}))
    assert not inferencex.score(cell, tmp_path)
    assert status(cell) == "rejected (100 requests scored, AgentX counted 500.0)"
    export.unlink()
    with pytest.raises(inferencex.CellError, match="missing"):
        inferencex.score(cell, tmp_path)
    assert status(cell) == "unscored"
    stopped = write_cell(tmp_path / "stopped", AGENTX_EXIT="1")
    assert not inferencex.score(stopped, tmp_path)
    assert status(stopped) == "incomplete (agentx exit 1)"


@pytest.mark.parametrize("lose", [Path.unlink, lambda run_env: run_env.write_text("")])
def test_table_does_not_accept_a_cell_without_its_settings(
    scorer, tmp_path: Path, lose: Callable[[Path], object]
):
    cell = write_cell(tmp_path / "cell")
    assert summarize.main([str(cell)]) == 0  # cached before scoring, as in a run
    assert inferencex.score(cell, tmp_path)
    assert " | ok | " in summarize.table([cell])
    lose(cell / "run.env")
    assert " | incomplete (no run.env) | " in summarize.table([cell])


def test_table_follows_corrected_settings(scorer, tmp_path: Path):
    def row(cell: Path) -> dict[str, str]:
        header, _, values = summarize.table([cell]).splitlines()
        return dict(zip(header.split(" | "), values.split(" | "), strict=True))

    def shown(cell: Path) -> tuple[str, ...]:
        columns = ("Status", "GPUs (P / D)", "Out tok/s / decode GPU")
        return tuple(row(cell)[column] for column in columns)

    export = {"output_token_throughput": {"avg": 8000.0}}
    cell = write_cell(tmp_path / "cell", export, DECODE_GPUS="8")
    assert summarize.main([str(cell)]) == 0  # cached before scoring, as in a run
    assert inferencex.score(cell, tmp_path)
    assert shown(cell) == ("ok", "16 / 8", "1,000.00")
    with (cell / "run.env").open("a") as run_env:
        run_env.write("DECODE_GPUS=4\n")
    changed = "unscored (run.env changed since)"
    assert shown(cell) == (changed, "16 / 4", "2,000.00")
    assert inferencex.score(cell, tmp_path)
    assert shown(cell) == ("ok", "16 / 4", "2,000.00")
    cached = json.loads((cell / "summary.json").read_text())
    assert cached["metrics"]["output_tok_s_per_decode_gpu"] == 2000.0
    assert "decode / prefill GPUs 4 / 16" in (cell / "summary.md").read_text()


def test_rescore_follows_repaired_exports(scorer, tmp_path: Path):
    cell = write_cell(tmp_path / "cell", {"request_count": {"avg": 60.0}})
    assert summarize.main([str(cell)]) == 0  # cached before scoring, as in a run
    assert not inferencex.score(cell, tmp_path)
    export = cell / "agentx" / inferencex.AGENTX_EXPORT
    requests, throughput = {"avg": 100.0}, {"avg": 8000.0}
    export.write_text(
        json.dumps({"request_count": requests, "output_token_throughput": throughput})
    )
    assert inferencex.score(cell, tmp_path)  # run.env is unchanged
    row = summarize.table([cell])
    assert " | ok | " in row
    assert " | 1,000.00 | " in row
    cached = json.loads((cell / "summary.json").read_text())
    assert cached["metrics"]["requests"] == 100.0
    assert "| 1,000.00 |" in (cell / "summary.md").read_text()
    export.unlink()
    with pytest.raises(inferencex.CellError, match="missing"):
        inferencex.score(cell, tmp_path)
    assert json.loads((cell / "summary.json").read_text()) == cached


@pytest.mark.parametrize(
    "name",
    [summarize.REQUESTS_EXPORT, summarize.AGENTX_EXPORT, summarize.SERVER_EXPORT],
)
def test_changed_exports_need_a_new_score(scorer, tmp_path: Path, name: str):
    cell = write_cell(tmp_path / "cell")
    export = cell / "agentx" / name
    if not export.exists():
        export.write_text("{}")
    assert inferencex.score(cell, tmp_path)
    assert " | ok | " in summarize.table([cell])
    export.write_text(export.read_text() + "\n")
    assert summarize.main([str(cell)]) == 0  # new numbers, but the old verdict
    assert " | unscored (exports changed since) | " in summarize.table([cell])
    with pytest.raises(inferencex.CellError, match="exports changed since"):
        inferencex.preview([cell], tmp_path, 1, "label")
    assert inferencex.score(cell, tmp_path)
    assert " | ok | " in summarize.table([cell])
    inferencex.preview([cell], tmp_path, 1, "label")


def test_truncated_export_is_reported(scorer, tmp_path: Path, capsys):
    source = tmp_path / "source"
    source.mkdir()
    (source / inferencex.COMMIT_FILE).write_text(inferencex.INFERENCEX_COMMIT)
    cell = write_cell(tmp_path / "cell")
    assert inferencex.score(cell, source)
    (cell / "agentx" / inferencex.AGENTX_EXPORT).write_text('{"request_count": {')
    assert inferencex.main(["score", "--source", str(source), str(cell)]) == 1
    assert capsys.readouterr().err.startswith("inferencex: ")
    assert " | unscored | " in summarize.table([cell])


def test_preview_takes_one_curve(scorer, tmp_path: Path):
    first = write_cell(tmp_path / "a")
    second = write_cell(tmp_path / "b", CONCURRENCY="96")
    other = write_cell(tmp_path / "c", DATASET="256k")
    for cell in (first, second, other):
        assert inferencex.score(cell, tmp_path)
    document = json.loads(
        inferencex.preview([first, second], tmp_path, 1, "label").read_text()
    )
    assert len(document["benchmarks"]) == 2
    with pytest.raises(inferencex.CellError, match="DATASET"):
        inferencex.preview([first, other], tmp_path, 1, "label")


def test_capped_cells_get_their_own_labelled_curve(scorer, tmp_path: Path):
    full = write_cell(tmp_path / "full", MAX_CONTEXT_LENGTH="")
    capped = write_cell(tmp_path / "capped", MAX_CONTEXT_LENGTH="262144")
    for cell in (full, capped):
        assert inferencex.score(cell, tmp_path)
    with pytest.raises(inferencex.CellError, match="MAX_CONTEXT_LENGTH"):
        inferencex.preview([full, capped], tmp_path, 1, "AFD")
    labels = [
        json.loads(inferencex.preview([cell], tmp_path, 1, "AFD").read_text())["run"][
            "head_branch"
        ]
        for cell in (full, capped)
    ]
    assert labels == ["AFD", "AFD (max context 262144)"]
    header, _, *rows = summarize.table([full, capped]).splitlines()
    column = header.split(" | ").index("Max context")
    assert [row.split(" | ")[column] for row in rows] == ["uncapped", "262144"]


def dry_run(**settings: str) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": os.environ["PATH"],
        "CONFIG": str(AGENTX / "configs" / "pd-low.env"),
        "HW": "gb200",
        "URL": "http://proxy",
        "TOKENIZER": "/model",
        "DRY_RUN": "1",
    }
    return subprocess.run(
        ["bash", str(AGENTX / "run_agentx.sh")],
        env=env | settings,
        capture_output=True,
        text=True,
    )


def test_empty_variables_take_the_defaults():
    done = dry_run(
        PRESET="inferencex-fast", DATASET="", PREFILL_GPUS="", CONCURRENCY=""
    )
    assert done.returncode == 0, done.stderr
    assert "--public-dataset semianalysis_cc_traces_weka_062126 " in done.stdout
    assert "--concurrency 32 " in done.stdout
    assert "--max-context-length" not in done.stdout


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({}, "set PRESET"),
        ({"PRESET": "inferencex-fast", "PREFILL_INSTANCES": "2"}, "PREFILL_GPUS"),
    ],
)
def test_runs_without_the_required_settings_stop(settings: dict, message: str):
    done = dry_run(**settings)
    assert done.returncode == 1
    assert message in done.stderr


def test_context_cap_reaches_agentx_and_the_run_id():
    done = dry_run(PRESET="inferencex-fast", MAX_CONTEXT_LENGTH="262144")
    assert "--max-context-length 262144 " in done.stdout
    assert "gb200-pd-native-low-ctx262144-" in done.stdout
    bad = dry_run(PRESET="inferencex-fast", MAX_CONTEXT_LENGTH="256k")
    assert "MAX_CONTEXT_LENGTH must be" in bad.stderr
