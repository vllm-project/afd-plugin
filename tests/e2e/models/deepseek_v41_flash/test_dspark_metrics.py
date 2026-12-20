# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host check of the DSpark case's draft-token counters; no hardware."""

import pytest

from tests.e2e.models.deepseek_v41_flash.dspark import (
    ACCEPTED_TOKENS_METRIC,
    DRAFT_TOKENS_METRIC,
    dspark_acceptance,
)

MINIMUM_ACCEPTANCE = 0.2


def _metrics(drafted: dict[str, str], accepted: dict[str, str]) -> str:
    """vLLM's /metrics text with the two DSpark counters of each engine."""
    lines = []
    for name, counts in (
        (DRAFT_TOKENS_METRIC, drafted),
        (ACCEPTED_TOKENS_METRIC, accepted),
    ):
        lines.append(f"# TYPE {name} counter")
        lines += [
            f'{name}{{engine="{engine}",model_name="m"}} {count}'
            for engine, count in counts.items()
        ]
    return "\n".join(lines)


def test_every_attention_engine_kept_its_share_of_drafts():
    result = dspark_acceptance(
        _metrics({"0": "615.0", "1": "100.0"}, {"0": "615.0", "1": "20.0"}),
        2,
        MINIMUM_ACCEPTANCE,
    )

    assert result["acceptance"] == {"0": 1.0, "1": 0.2}


@pytest.mark.parametrize(
    "drafted,accepted,reason",
    [
        ({"0": "615.0", "1": "100.0"}, {"0": "317.0", "1": "19.0"}, "below"),
        ({"0": "615.0", "1": "100.0"}, {"0": "317.0", "1": "NaN"}, "accepted"),
        ({"0": "615.0", "1": "100.0"}, {"0": "317.0", "1": "+Inf"}, "accepted"),
        ({"0": "615.0", "1": "100.0"}, {"0": "317.0", "1": "101.0"}, "accepted"),
        ({"0": "615.0", "1": "100.0"}, {"0": "317.0", "1": "-1.0"}, "accepted"),
        ({"0": "615.0", "1": "0.0"}, {"0": "317.0", "1": "0.0"}, "drafted"),
        ({"0": "615.0", "1": "NaN"}, {"0": "317.0", "1": "50.0"}, "drafted"),
        ({"0": "615.0", "1": "+Inf"}, {"0": "317.0", "1": "50.0"}, "drafted"),
        ({"0": "615.0", "1": "-100.0"}, {"0": "317.0", "1": "-50.0"}, "drafted"),
        ({"0": "615.0", "1": "100.0"}, {"0": "317.0"}, "DSpark counters"),
        ({"0": "615.0", "1": "100.0"}, {"0": "317.0", "2": "50.0"}, "DSpark counters"),
        ({"0": "615.0"}, {"0": "317.0"}, "DSpark counters"),
    ],
    ids=[
        "below-minimum",
        "accepted-nan",
        "accepted-inf",
        "accepted-above-drafted",
        "accepted-negative",
        "drafted-zero",
        "drafted-nan",
        "drafted-inf",
        "drafted-negative",
        "accepted-engine-missing",
        "accepted-other-engine",
        "engine-missing",
    ],
)
def test_a_bad_or_missing_counter_fails(drafted, accepted, reason):
    """Why: the phase is evidence of acceptance only when each engine has a
    finite drafted count above zero and a finite accepted count within it."""
    with pytest.raises(RuntimeError, match=reason):
        dspark_acceptance(_metrics(drafted, accepted), 2, MINIMUM_ACCEPTANCE)
