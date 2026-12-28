# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Require live speculative decoding on every engine during a task.

Accuracy and graph evidence can pass while the target rejects every draft, so
this reads vLLM's per-engine counters before and after the task.
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from tests.e2e.case import JsonValue, Task

DRAFTED_TOKENS_METRIC = "vllm:spec_decode_num_draft_tokens_total"
ACCEPTED_TOKENS_METRIC = "vllm:spec_decode_num_accepted_tokens_total"
METRICS_TIMEOUT_S = 30


def read_metrics(base_url: str) -> str:
    with urllib.request.urlopen(
        f"{base_url}/metrics", timeout=METRICS_TIMEOUT_S
    ) as response:
        return response.read().decode()


def engine_counters(metrics: str, name: str, engines: int) -> dict[str, float]:
    """Return one counter per engine; reject missing engines and bad values."""
    counters: dict[str, float] = {}
    for line in metrics.splitlines():
        if not line.startswith(name + "{"):
            continue
        match = re.search(r'[{,]engine="([^"]+)"', line)
        if match is None:
            raise RuntimeError(f"{name} has no engine label: {line}")
        counters[match[1]] = float(line.rsplit(" ", 1)[1])
    if set(counters) != {str(engine) for engine in range(engines)}:
        raise RuntimeError(f"{name} must cover {engines} engines, got {counters}")
    if not all(math.isfinite(value) for value in counters.values()):
        raise RuntimeError(f"{name} is not finite on every engine: {counters}")
    return counters


def speculative_token_deltas(
    before: str, after: str, engines: int, minimum_acceptance: float = 0.0
) -> dict[str, dict[str, float]]:
    """Return drafted and accepted tokens per engine between two snapshots.

    Every engine must draft and accept at least one token, accept no more than
    it drafted, and accept at least the ``minimum_acceptance`` share of it.
    There is no throughput threshold.
    """
    deltas: dict[str, dict[str, float]] = {str(engine): {} for engine in range(engines)}
    for key, name in (
        ("drafted", DRAFTED_TOKENS_METRIC),
        ("accepted", ACCEPTED_TOKENS_METRIC),
    ):
        previous = engine_counters(before, name, engines)
        current = engine_counters(after, name, engines)
        for engine, delta in deltas.items():
            delta[key] = current[engine] - previous[engine]
    if not all(0 < item["accepted"] <= item["drafted"] for item in deltas.values()):
        raise RuntimeError(
            "speculative decoding needs 0 < accepted <= drafted tokens on every "
            f"engine: {deltas}"
        )
    if any(
        item["accepted"] < minimum_acceptance * item["drafted"]
        for item in deltas.values()
    ):
        raise RuntimeError(
            f"an engine accepted less than {minimum_acceptance:.0%} of its draft "
            f"tokens: {deltas}"
        )
    return deltas


@dataclass(frozen=True)
class SpeculativeTask:
    """Run ``task`` and require speculative decoding on all ``engines``.

    ``engines`` is the DP size of the role that serves the API, and
    ``minimum_acceptance`` the share of its drafts each engine must accept.
    """

    task: Task
    engines: int
    minimum_acceptance: float = 0.0

    def resolve(
        self, environment: Mapping[str, str]
    ) -> tuple[SpeculativeTask, tuple[str, ...]]:
        task, reasons = self.task.resolve(environment)
        return replace(self, task=task), reasons

    def execute(
        self, *, base_url: str, model_name: str, checkpoint: str, output_path: Path
    ) -> dict[str, JsonValue]:
        before = read_metrics(base_url)
        result = self.task.execute(
            base_url=base_url,
            model_name=model_name,
            checkpoint=checkpoint,
            output_path=output_path,
        )
        after = read_metrics(base_url)
        # Keep the raw counters, so a failed check can be diagnosed.
        names = (DRAFTED_TOKENS_METRIC, ACCEPTED_TOKENS_METRIC)
        raw = {
            name: [line for line in text.splitlines() if line.startswith(names)]
            for name, text in (("before", before), ("after", after))
        }
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / "speculative.json").write_text(json.dumps(raw, indent=2) + "\n")
        deltas = speculative_token_deltas(
            before, after, self.engines, self.minimum_acceptance
        )
        return {**result, "speculative_tokens": {**deltas}}
