# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host check of the MTP case's accepted-draft counters; no hardware."""

import pytest

from tests.e2e.models.gemma4.cases import (
    MTP_ACCEPTED_TOKENS_METRIC,
    mtp_accepted_tokens,
)


def _metrics(*counts: str) -> str:
    """vLLM's /metrics text with one accepted-token counter per engine."""
    return "\n".join(
        [f"# TYPE {MTP_ACCEPTED_TOKENS_METRIC} counter"]
        + [
            f'{MTP_ACCEPTED_TOKENS_METRIC}{{engine="{engine}",model_name="m"}} {count}'
            for engine, count in enumerate(counts)
        ]
    )


def test_every_attention_engine_accepted_drafts():
    accepted = mtp_accepted_tokens(_metrics("2169.0", "2506.0"), 2)

    assert accepted == {"0": 2169.0, "1": 2506.0}


@pytest.mark.parametrize(
    "counts",
    [
        ("2169.0", "0.0"),
        ("2169.0", "NaN"),
        ("2169.0", "+Inf"),
        ("2169.0", "-1.0"),
        ("2169.0",),
    ],
    ids=["zero", "nan", "inf", "negative", "missing-engine"],
)
def test_a_bad_or_missing_counter_fails(counts):
    """Why: only a finite count above zero on every engine shows that each
    Attention engine accepted drafts."""
    with pytest.raises(RuntimeError, match="not accepted on every Attention engine"):
        mtp_accepted_tokens(_metrics(*counts), 2)
