# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Online shape checks for the two DSV4.1 Flash DBO stages."""

from __future__ import annotations

import asyncio
import json
import random
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from tests.e2e.case import JsonValue
from tests.e2e.models.deepseek_v41_flash.config import (
    DSV41_ATTENTION_RANKS,
    DSV41_FFN_RANKS,
)

BATCH_TOKENS = 16384
CHUNK_TOKENS = 131072
SINGLE_TOKENS = 4096
WINDOW = 128
DECODER_START = 20
LAYERS = 40
LARGE_BATCH = 64
MERGE_LIMIT = 4
DBO_SLOTS = 2
REQUESTS_PER_DP = 384
SEED = 41017


def _check_replay(steps: list[dict], length: int) -> None:
    # An exact multiple of MBT leaves every non-final chunk outside the
    # trailing window. Only the last slot of the final chunk sends decoder rows.
    chunk = min(BATCH_TOKENS, length)
    if [s["scheduled"] for s in steps] != [[chunk]] * (length // chunk):
        raise RuntimeError("unexpected single-request scheduling, see steps/")
    encoder = [[layer, chunk // 2] for layer in range(DECODER_START)]
    decoder = [[layer, WINDOW] for layer in range(DECODER_START, LAYERS)]
    for index, step in enumerate(steps):
        tail = decoder if index == len(steps) - 1 else []
        if step["sends"] != [encoder, encoder + tail]:
            raise RuntimeError(f"unexpected DBO sends in chunk {index}, see steps/")


@dataclass(frozen=True)
class PrefillTask:
    scenario: Literal["variable", "variable-merge", "empty-decoder", "chunked"]

    def resolve(
        self, environment: Mapping[str, str]
    ) -> tuple[PrefillTask, tuple[str, ...]]:
        del environment
        return self, ()

    def execute(
        self, *, base_url: str, model_name: str, checkpoint: str, output_path: Path
    ) -> dict[str, JsonValue]:
        del checkpoint
        # Only live traffic after service readiness may contribute evidence.
        directory = output_path / "steps"
        directory.mkdir(parents=True)
        variable = self.scenario in ("variable", "variable-merge")
        length = CHUNK_TOKENS if self.scenario == "chunked" else SINGLE_TOKENS
        rng = random.Random(SEED)
        batches = (
            [
                [rng.randint(32, 160) for _ in range(REQUESTS_PER_DP)]
                for _ in range(DSV41_ATTENTION_RANKS)
            ]
            if variable
            else [[length]]
        )
        (output_path / "lengths.json").write_text(json.dumps(batches))

        async def submit() -> None:
            import httpx

            async with httpx.AsyncClient(timeout=900) as client:
                await asyncio.gather(
                    *(
                        self._complete(client, base_url, model_name, rank, sizes)
                        for rank, sizes in enumerate(batches)
                    )
                )

        asyncio.run(submit())
        peak = 0
        for rank, sizes in enumerate(batches):
            lines = (directory / f"dp{rank}.jsonl").read_text().splitlines()
            steps = [json.loads(line) for line in lines]
            if sum(sum(s["scheduled"]) for s in steps) != sum(sizes):
                raise RuntimeError(
                    f"DP{rank} did not schedule the entire prompt workload"
                )
            if not variable:
                _check_replay(steps, length)
            for step in steps:
                scheduled = step["scheduled"]
                if len(set(scheduled)) > 1 and all(step["sends"]):
                    peak = max(peak, len(scheduled))
        if variable and peak <= LARGE_BATCH:
            raise RuntimeError(f"largest mixed-length DBO batch was only {peak}")
        return {"requests": sum(map(len, batches)), "largest_mixed_batch": peak}

    def validate_after_shutdown(
        self, output_path: Path, result: dict[str, JsonValue]
    ) -> None:
        if self.scenario == "variable-merge":
            result["merge_observed"] = check_merge(output_path / "steps")
            if not result["merge_observed"]:
                raise RuntimeError("no live same-layer merge observed")

    @staticmethod
    async def _complete(
        client, base_url: str, model_name: str, rank: int, sizes: list[int]
    ) -> None:
        rng = random.Random(SEED + rank)
        prompts = [rng.choices(range(100, 30000), k=n) for n in sizes]
        response = await client.post(
            f"{base_url}/v1/completions",
            headers={"X-data-parallel-rank": str(rank)},
            json={
                "model": model_name,
                "prompt": prompts,
                "temperature": 0,
                "max_tokens": 1,
                "ignore_eos": True,
                "return_token_ids": True,
                "add_special_tokens": False,
            },
        )
        response.raise_for_status()
        result = response.json()
        choices = sorted(result["choices"], key=lambda c: c["index"])
        if len(choices) != len(prompts) or result["usage"]["prompt_tokens"] != sum(
            sizes
        ):
            raise RuntimeError(f"DP{rank} returned incomplete results")
        for i, choice in enumerate(choices):
            if (
                choice["index"] != i
                or choice["prompt_token_ids"] != prompts[i]
                or len(choice["token_ids"]) != 1
                or choice["finish_reason"] != "length"
            ):
                raise RuntimeError(
                    f"DP{rank} completion {i} does not match its request"
                )


def check_merge(directory: Path) -> bool:
    """Match every live ticket once per FFN owner, independent of claim order."""
    expected = {}
    for dp in range(DSV41_ATTENTION_RANKS):
        for line in (directory / f"dp{dp}.jsonl").read_text().splitlines():
            for slot, tickets in enumerate(json.loads(line)["tickets"]):
                for generation, layer, rows in tickets:
                    key = (dp * DBO_SLOTS + slot, generation)
                    if key in expected:
                        raise RuntimeError(f"duplicate Attention ticket {key}")
                    expected[key] = (layer, rows)

    summary = {}
    merged = False
    for owner in range(DSV41_FFN_RANKS):
        remaining = expected.copy()
        widths: Counter[int] = Counter()
        dp_widths: Counter[int] = Counter()
        dual_slot = 0
        for claim in json.loads((directory / f"ffn{owner}.json").read_text()):
            sources = []
            for generation, lane, layer, rows, _routes in claim:
                key = (lane, generation)
                if key not in expected:  # startup, dummy, idle or unused record
                    continue
                if remaining.pop(key, None) != (layer, rows):
                    raise RuntimeError(f"F{owner} duplicate or mismatched ticket {key}")
                sources.append(lane // DBO_SLOTS)
            if not sources:
                continue
            members = [r for r in claim if r[0]]
            if len(members) > MERGE_LIMIT or len({r[2] for r in members}) != 1:
                raise RuntimeError(f"F{owner} invalid same-layer claim {members}")
            merged |= len(sources) > 1
            widths[len(sources)] += 1
            dp_widths[len(set(sources))] += 1
            dual_slot += len(sources) > len(set(sources))
        if remaining:
            raise RuntimeError(f"F{owner} missed {len(remaining)} live tickets")
        summary[owner] = dict(width=widths, dp_width=dp_widths, dual_slot=dual_slot)
    (directory / "merge.json").write_text(json.dumps(summary, indent=2))
    return merged
