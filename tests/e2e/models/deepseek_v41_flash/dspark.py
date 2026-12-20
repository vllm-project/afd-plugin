# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DSpark acceptance of the CUDA V4.1 case, from vLLM's per-engine counters."""

from __future__ import annotations

import math
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tests.e2e.case import JsonValue
from tests.e2e.models.deepseek_v4_flash.dspark_eager import metric_totals

METRICS_FILE = "metrics.txt"
METRICS_TIMEOUT_S = 30
DRAFT_TOKENS_METRIC = "vllm:spec_decode_num_draft_tokens_total"
ACCEPTED_TOKENS_METRIC = "vllm:spec_decode_num_accepted_tokens_total"


def dspark_acceptance(
    metrics: str, engines: int, minimum_acceptance: float
) -> dict[str, JsonValue]:
    """Each Attention engine's share of kept draft tokens, from /metrics text.

    Raises unless both counters cover the same ``engines`` engines, every
    drafted count is finite and above zero, every accepted count is finite and
    between zero and the drafted count, and every share reaches the minimum.
    """
    drafted = metric_totals(metrics, DRAFT_TOKENS_METRIC)
    accepted = metric_totals(metrics, ACCEPTED_TOKENS_METRIC)
    if len(drafted) != engines or set(accepted) != set(drafted):
        raise RuntimeError(
            f"DSpark counters of {engines} engines expected, got drafted "
            f"{drafted} and accepted {accepted}"
        )
    acceptance: dict[str, JsonValue] = {}
    for engine, tokens in sorted(drafted.items()):
        kept = accepted[engine]
        if not (math.isfinite(tokens) and tokens > 0):
            raise RuntimeError(f"Attention engine {engine} drafted {tokens} tokens")
        if not (math.isfinite(kept) and 0 <= kept <= tokens):
            raise RuntimeError(
                f"Attention engine {engine} accepted {kept} of its {tokens} "
                "draft tokens"
            )
        share = kept / tokens
        if share < minimum_acceptance:
            raise RuntimeError(
                f"Attention engine {engine} kept {share:.3f} of its "
                f"{tokens:.0f} draft tokens, below {minimum_acceptance}"
            )
        acceptance[engine] = share
    return {
        "draft_tokens": dict(drafted),
        "accepted_tokens": dict(accepted),
        "acceptance": acceptance,
    }


@dataclass(frozen=True)
class DSparkAcceptanceTask:
    """Every Attention engine drafted tokens and kept a share of them.

    vLLM counts from server start, so this phase runs last and covers the
    requests of every earlier phase. A rank whose drafter missed its experts
    still drafts, but its drafts are rejected.
    """

    engines: int
    minimum_acceptance: float

    def resolve(
        self, environment: Mapping[str, str]
    ) -> tuple[DSparkAcceptanceTask, tuple[str, ...]]:
        del environment
        return self, ()

    def execute(
        self, *, base_url: str, model_name: str, checkpoint: str, output_path: Path
    ) -> dict[str, JsonValue]:
        del model_name, checkpoint
        with urllib.request.urlopen(
            f"{base_url}/metrics", timeout=METRICS_TIMEOUT_S
        ) as response:
            metrics = response.read().decode()
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / METRICS_FILE).write_text(metrics)
        return dspark_acceptance(metrics, self.engines, self.minimum_acceptance)
