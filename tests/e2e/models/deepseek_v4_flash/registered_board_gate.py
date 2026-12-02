# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Pure host checks for the opt-in eight-die registered CAM qualification."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

ATOL = 1.0 / 64
RTOL = 1.0 / 64
ROWS = 65
SOURCE_RANKS = range(4)
FFN_RANKS = range(4, 8)


def write_record(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def process_start(pid: int) -> str | None:
    # /proc/stat's command field can contain spaces and parentheses.
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return fields[19]  # field 22, start time in clock ticks


def check_shutdown(directory: Path, status: str, started: float, grace: float) -> dict:
    deadline = started + grace
    ranks = {}
    for rank in range(8):

        def load(event, rank=rank):
            path = directory / f"{event}-{rank}.json"
            return json.loads(path.read_text()) if path.is_file() else {}

        registered = load("registered")
        released = load("released")
        pid = registered.get("pid")
        identity = registered.get("start_ticks")
        role = "attention" if rank in SOURCE_RANKS else "ffn"
        matches = all(
            r.get("rank") == rank and r.get("role") == role
            for r in (registered, released)
        ) and (released.get("pid"), released.get("start_ticks")) == (pid, identity)
        closed_at = released.get("monotonic")
        in_time = (
            isinstance(closed_at, (float, int)) and started <= closed_at <= deadline
        )
        ranks[str(rank)] = {
            "role": role,
            "pid": pid,
            "start_ticks": identity,
            "owner_and_group_released": bool(pid and identity and matches and in_time),
            "release_seconds": closed_at - started if closed_at is not None else None,
            "exited_within_grace": False,
        }
    # Observe disappearance while still inside the declared grace period.
    while time.monotonic() <= deadline:
        pending = False
        for row in ranks.values():
            if row["pid"] and row["start_ticks"] and not row["exited_within_grace"]:
                row["exited_within_grace"] = (
                    process_start(row["pid"]) != row["start_ticks"]
                )
                pending |= not row["exited_within_grace"]
        if not pending or status != "graceful":
            break
        time.sleep(0.05)
    pids = {row["pid"] for row in ranks.values() if row["pid"]}
    return {
        "status": status,
        "grace_seconds": grace,
        "ranks": ranks,
        "passed": status == "graceful"
        and len(pids) == 8
        and all(
            r["owner_and_group_released"] and r["exited_within_grace"]
            for r in ranks.values()
        ),
    }


def check_numerics(directory: Path) -> dict:
    partials = [
        torch.load(
            directory / f"reference-{rank}.pt", map_location="cpu", weights_only=True
        )
        for rank in FFN_RANKS
    ]
    # Reconstruct the router-weighted result exclusively from native checkpoint MLPs.
    expected = torch.stack(partials).sum(0).to(torch.bfloat16)
    if (
        expected.ndim != 3
        or expected.shape[:2] != (2, ROWS)
        or not torch.isfinite(expected).all()
        or not expected.any()
    ):
        raise ValueError("Invalid native MXFP4 reference")
    ranks = {}
    max_errors: list[float] = []
    for rank in SOURCE_RANKS:
        dp, tp = divmod(rank, 2)
        actual = torch.load(
            directory / f"combined-{rank}.pt", map_location="cpu", weights_only=True
        )
        shard = (ROWS + 1) // 2
        valid = min(shard, ROWS - tp * shard)
        target = torch.zeros((shard, expected.size(-1)), dtype=torch.bfloat16)
        target[:valid].copy_(expected[dp, tp * shard : tp * shard + valid])
        if actual.shape != target.shape or actual.dtype != target.dtype:
            raise ValueError(f"Invalid CombineRecv output on rank {rank}")
        error = (actual.float() - target.float()).abs()
        finite = bool(torch.isfinite(error).all())
        max_abs = float(error.max()) if finite else None
        if max_abs is not None:
            max_errors.append(max_abs)
        ranks[str(rank)] = {
            "valid": valid,
            "physical": shard,
            "finite": finite,
            "max_abs": max_abs,
            "max_rel_with_atol_floor": float(
                (error / target.float().abs().clamp_min(ATOL)).max()
            )
            if finite
            else None,
            "passed": finite
            and bool((error <= ATOL + RTOL * target.float().abs()).all())
            and not bool(actual[valid:].any()),
        }
    work = [json.loads((directory / f"slices-{r}.json").read_text()) for r in FFN_RANKS]
    coverage = all(
        w["valid_rows"] == w["expected_valid_rows"] and w["uneven_experts"]
        for w in work
    ) and any(w["mixed_layer_slice"] for w in work)
    return {
        "atol": ATOL,
        "rtol": RTOL,
        "rows_per_dp": ROWS,
        "source_ranks": ranks,
        "ffn_work": work,
        "max_abs": max(max_errors) if len(max_errors) == len(SOURCE_RANKS) else None,
        "passed": coverage and all(r["passed"] for r in ranks.values()),
    }
