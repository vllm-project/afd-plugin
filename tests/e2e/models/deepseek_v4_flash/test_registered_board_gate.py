# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU regressions for the registered-buffer device acceptance verdicts."""

import json

import pytest

torch = pytest.importorskip("torch")
gate = pytest.importorskip("tests.e2e.models.deepseek_v4_flash.registered_board_gate")


@pytest.mark.parametrize(
    "failure", [None, "forced", "missing_release", "live_pid", "late"]
)
def test_shutdown_requires_all_rank_releases_and_exits(tmp_path, monkeypatch, failure):
    for rank in range(8):
        row = {
            "rank": rank,
            "pid": 100 + rank,
            "role": "attention" if rank < 4 else "ffn",
            "start_ticks": str(rank),
            "monotonic": 2.0,
        }
        (tmp_path / f"registered-{rank}.json").write_text(json.dumps(row))
        if failure != "missing_release" or rank != 7:
            row["monotonic"] = 20.0 if failure == "late" and rank == 7 else 10.5
            (tmp_path / f"released-{rank}.json").write_text(json.dumps(row))
    ticks = iter((11.0, 13.0))
    monkeypatch.setattr(gate.time, "monotonic", lambda: next(ticks, 13.0))
    monkeypatch.setattr(gate.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        gate,
        "process_start",
        lambda pid: "7" if failure == "live_pid" and pid == 107 else None,
    )
    status = "forced" if failure == "forced" else "graceful"
    result = gate.check_shutdown(tmp_path, status, 10.0, 2.0)
    assert result["passed"] is (failure is None)


@pytest.mark.parametrize("fault", [None, "pad", "weight", "unmixed", "missing"])
def test_routed_numerics_requires_values_and_fixture_coverage(tmp_path, fault):
    # Small hidden width; the shard split and the group/row coverage stay real.
    for rank in gate.FFN_RANKS:
        torch.save(torch.ones(2, gate.ROWS, 3), tmp_path / f"reference-{rank}.pt")
        gate.write_record(
            tmp_path / f"slices-{rank}.json",
            {
                "valid_rows": 5,
                "expected_valid_rows": 4 if fault == "missing" else 5,
                "uneven_experts": True,
                "mixed_layer_slice": fault != "unmixed",
            },
        )
    for rank in gate.SOURCE_RANKS:
        x = torch.full((33, 3), 4.0, dtype=torch.bfloat16)
        if rank % 2 and fault != "pad":
            x[-1] = 0
        if rank == 0 and fault == "weight":
            x[0, 0] = 3
        torch.save(x, tmp_path / f"combined-{rank}.pt")
    result = gate.check_numerics(tmp_path)
    assert result["passed"] is (fault is None)
    if fault == "weight":
        assert result["max_abs"] == 1.0
