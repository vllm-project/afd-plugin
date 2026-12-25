# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Repeated chat traffic for the DeepSeek-V4.1 AFD watch case."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tests.e2e.case import JsonValue

WATCH_ROUNDS = 3
WATCH_REQUESTS_PER_ROUND = 4
WATCH_MAX_TOKENS = 128
WATCH_TIMEOUT_S = 300.0
WATCH_FIRST_OPERAND = 12
WATCH_SECOND_OPERAND = 7


@dataclass(frozen=True)
class WatchTask:
    """Send several short rounds and require every answer to stay non-empty.

    This is deliberately a liveness/plumbing oracle, not an accuracy oracle:
    the model's chat response includes reasoning, so exact-match checking is
    covered by the separate GSM8K tasks rather than by this watch case.
    """

    rounds: int = WATCH_ROUNDS
    requests_per_round: int = WATCH_REQUESTS_PER_ROUND
    max_tokens: int = WATCH_MAX_TOKENS
    timeout_s: float = WATCH_TIMEOUT_S

    def resolve(
        self, environment: Mapping[str, str]
    ) -> tuple[WatchTask, tuple[str, ...]]:
        del environment
        return self, ()

    def execute(
        self, *, base_url: str, model_name: str, checkpoint: str, output_path: Path
    ) -> dict[str, JsonValue]:
        del checkpoint
        # Case declarations are imported during collection; load the client only
        # when the runner executes this task.
        import httpx

        url = f"{base_url}/v1/chat/completions"
        records: list[dict[str, JsonValue]] = []

        async def one_request(round_index: int, index: int) -> None:
            prompt = (
                f"Compute {WATCH_FIRST_OPERAND + index} + "
                f"{WATCH_SECOND_OPERAND}. Reply with just the number."
            )
            record: dict[str, JsonValue] = {
                "round": round_index,
                "index": index,
                "prompt": prompt,
            }
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    response = await client.post(
                        url,
                        json={
                            "model": model_name,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.0,
                            "max_tokens": self.max_tokens,
                            "chat_template_kwargs": {"thinking": False},
                        },
                    )
                record["status_code"] = response.status_code
                response.raise_for_status()
                payload = response.json()
                content = payload["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError("empty chat content")
                record["content"] = content
            except (
                httpx.HTTPError,
                KeyError,
                IndexError,
                TypeError,
                ValueError,
                RuntimeError,
            ) as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                records.append(record)

        async def run_rounds() -> None:
            for round_index in range(self.rounds):
                await asyncio.gather(
                    *(
                        one_request(round_index, index)
                        for index in range(self.requests_per_round)
                    )
                )
                answered = sum(
                    1
                    for record in records
                    if record["round"] == round_index and "error" not in record
                )
                print(
                    f"watch round {round_index}: "
                    f"{answered}/{self.requests_per_round} answered",
                )

        output_path.mkdir(parents=True, exist_ok=True)
        requests_path = output_path / "requests.json"
        try:
            asyncio.run(run_rounds())
        finally:
            # Keep the per-request diagnostics even when a round raises. The
            # phase output path is a directory shared with the MRV2 evidence.
            requests_path.write_text(
                json.dumps(records, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        errors = [
            f"round {record['round']} request {record['index']}: {record['error']}"
            for record in records
            if "error" in record
        ]
        if errors:
            raise RuntimeError("watch requests failed:\n" + "\n".join(errors))
        return {
            "rounds": self.rounds,
            "requests_per_round": self.requests_per_round,
            "requests": len(records),
        }
