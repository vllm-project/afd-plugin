# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host checks of the speculative-decoding counters; no hardware."""

import json

import pytest

from tests.e2e.case import CaseEnvironment
from tests.e2e.checks import speculative
from tests.e2e.checks.speculative import (
    ACCEPTED_TOKENS_METRIC,
    DRAFTED_TOKENS_METRIC,
    SpeculativeTask,
)
from tests.e2e.models.glm_5_3 import cases as glm_cases


def _metrics(drafted, accepted) -> str:
    """vLLM's /metrics text; a position in each list, or a dict key, is an engine."""
    return "\n".join(
        [f"# TYPE {DRAFTED_TOKENS_METRIC} counter"]
        + [
            f'{name}{{engine="{engine}",model_name="m"}} {value}'
            for name, values in (
                (DRAFTED_TOKENS_METRIC, drafted),
                # Its per-position sibling shares the prefix and must not count.
                ("vllm:spec_decode_num_accepted_tokens_per_pos_total", (999.0, 999.0)),
                (ACCEPTED_TOKENS_METRIC, accepted),
            )
            for engine, value in (
                values.items() if isinstance(values, dict) else enumerate(values)
            )
        ]
    )


class _Task:
    def resolve(self, environment):
        return self, ("inner reason",)

    def execute(self, **kwargs):
        return {"accuracy": 0.9}


def _run(monkeypatch, tmp_path, before, after, minimum_acceptance=0.0):
    snapshots = iter((before, after))
    monkeypatch.setattr(speculative, "read_metrics", lambda url: next(snapshots))
    task, reasons = SpeculativeTask(
        _Task(), engines=2, minimum_acceptance=minimum_acceptance
    ).resolve({})
    assert reasons == ("inner reason",)
    return task.execute(
        base_url="http://host", model_name="m", checkpoint="c", output_path=tmp_path
    )


def test_counters_are_measured_over_the_task(monkeypatch, tmp_path):
    result = _run(
        monkeypatch,
        tmp_path,
        _metrics((30.0, 0.0), (20.0, 0.0)),
        _metrics((90.0, 3.0), (65.0, 3.0)),
    )

    assert result == {
        "accuracy": 0.9,
        "speculative_tokens": {
            "0": {"drafted": 60.0, "accepted": 45.0},
            "1": {"drafted": 3.0, "accepted": 3.0},
        },
    }


@pytest.mark.parametrize(
    ("drafted", "accepted", "error"),
    [
        ((90.0, 90.0), (60.0, 20.0), "0 < accepted <= drafted"),
        ((30.0, 90.0), (60.0, 60.0), "0 < accepted <= drafted"),
        ((90.0, 90.0), (60.0, 81.0), "0 < accepted <= drafted"),
        ((90.0, 90.0), (60.0,), "must cover 2 engines"),
        ((), (60.0, 60.0), "must cover 2 engines"),
        ({0: 90.0, 2: 90.0}, {0: 60.0, 2: 60.0}, "must cover 2 engines"),
        ((90.0, 90.0), (60.0, "NaN"), "not finite"),
        (("+Inf", 90.0), (60.0, 60.0), "not finite"),
    ],
    ids=[
        "every-draft-rejected",
        "nothing-drafted",
        "accepted-above-drafted",
        "missing-engine",
        "missing-counter",
        "other-engine-in-both-counters",
        "nan",
        "inf",
    ],
)
def test_a_task_without_live_speculation_fails(
    monkeypatch, tmp_path, drafted, accepted, error
):
    """Why: accuracy passes even when the target rejects every draft."""
    before = _metrics((30.0, 30.0), (20.0, 20.0))
    with pytest.raises(RuntimeError, match=error):
        _run(monkeypatch, tmp_path, before, _metrics(drafted, accepted))
    # The raw counters remain for diagnosis.
    assert json.loads((tmp_path / "speculative.json").read_text())["before"]


def test_every_engine_must_reach_the_minimum_acceptance(monkeypatch, tmp_path):
    """Why: a broken drafter still gets a few of its drafts accepted."""
    before = _metrics((0.0, 0.0), (0.0, 0.0))
    after = _metrics((50.0, 50.0), (30.0, 9.0))
    _run(monkeypatch, tmp_path, before, after, minimum_acceptance=0.1)
    with pytest.raises(RuntimeError, match="accepted less than 20%"):
        _run(monkeypatch, tmp_path, before, after, minimum_acceptance=0.2)


@pytest.mark.parametrize("case_id", glm_cases.SCENARIOS)
def test_glm_mtp_cases_check_every_attention_engine(tmp_path, case_id):
    environment = CaseEnvironment(
        model="/models/glm",
        vllm_bin="vllm",
        device_backend="gpu",
        devices=tuple(map(str, range(glm_cases.GPU_COUNT))),
        output_path=tmp_path,
    )
    case = glm_cases.build_case(case_id, environment)
    task = case.phases[0].task
    speculates = any(
        arg.startswith("--speculative-config")
        for arg in case.deployment.attention.vllm_args
    )
    assert isinstance(task, SpeculativeTask) == speculates == ("-mtp-" in case_id)
    if speculates:
        assert task.engines == case.deployment.attention.dp
