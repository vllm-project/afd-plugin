# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Cancellable concurrent acceptance with per-request diagnostics."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from tests.e2e.case import JsonValue
from tests.e2e.models.deepseek_v4_flash.config import (
    DSV4_COMPLETION_MAX_TOKENS,
    DSV4_CONCURRENT_REQUESTS,
    DSV4_PROMPT_FIRST_OPERAND,
    DSV4_PROMPT_SECOND_OPERAND,
    DSV4_REQUEST_TIMEOUT_S,
)

COMPLETIONS_FILE = "completions.json"
# A finished run of the native control whose token logprobs a comparing case
# checks its own against; see CompletionTask.logprob_tolerance.
NATIVE_REFERENCE_ENV = "AFD_GPU_DSV4_E2E_NATIVE_REFERENCE"


def evaluate_completions(
    *,
    url: str,
    model: str,
    output_path: Path,
    check_answer: bool = True,
    answer_repetitions: int = 1,
    first_request_index: int = 0,
    num_requests: int = DSV4_CONCURRENT_REQUESTS,
    max_tokens: int = DSV4_COMPLETION_MAX_TOKENS,
    timeout_s: float = DSV4_REQUEST_TIMEOUT_S,
    first_operand: int = DSV4_PROMPT_FIRST_OPERAND,
    second_operand: int = DSV4_PROMPT_SECOND_OPERAND,
    top_logprobs: int = 0,
    prompt_prefix: str = "",
) -> None:
    """Run one batch of ten concurrent requests and check every response.

    ``check_answer`` requires the content to be exactly the expected sum and the
    generation to finish with ``stop``, which is what the asynchronous case
    answers. A profile whose host does not return reliable answers yet passes
    ``check_answer=False``: the ten requests must still be served together and
    each must return a nonempty answer that finished, which is the plumbing this
    smoke case exists to cover. The exact check stays on for every host that has
    it. CUDA replay qualification uses successive rounds of the same prompt
    shape with different operands, so reusing stale Hash-router IDs cannot be
    hidden by sending the same request again. Repeating the requested answer
    exercises live decode after the answer's first token, rather than only
    checking a one-token answer computed by the eager prefill. A positive
    ``top_logprobs`` also records that many candidate logprobs per generated
    token, for ``logprob_parity``.
    """
    # Case declarations are imported during collection; load the client only
    # when the runner executes this task.
    import httpx

    results: list[dict] = [
        {
            "index": index,
            "prompt": (
                f"{prompt_prefix}Compute {first_operand + index} + "
                f"{second_operand}. "
                + (
                    "Reply with just the number."
                    if answer_repetitions == 1
                    else f"Reply with the result repeated {answer_repetitions} times, "
                    "separated by single spaces and nothing else."
                )
            ),
            "error": "Request cancelled before completion",
        }
        for index in range(first_request_index, first_request_index + num_requests)
    ]

    async def request(client: httpx.AsyncClient, item: dict) -> None:
        item["started_at"] = time.monotonic()
        try:
            response = await client.post(
                url,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": item["prompt"]}],
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "chat_template_kwargs": {"thinking": False},
                    **(
                        {"logprobs": True, "top_logprobs": top_logprobs}
                        if top_logprobs
                        else {}
                    ),
                },
            )
            item["status_code"] = response.status_code
            # Keep even non-JSON error bodies for diagnosing a failed server.
            item["response_body"] = response.text
            response.raise_for_status()
            item["response"] = response.json()
            validate_response(item["response"], check_answer=check_answer)
            expected = first_operand + item["index"] + second_operand
            expected_content = " ".join([str(expected)] * answer_repetitions)
            content = item["response"]["choices"][0]["message"]["content"].strip()
            if check_answer and content != expected_content:
                raise RuntimeError(
                    f"wrong answer: expected {expected_content!r}, got {content!r}"
                )
            del item["error"]
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            item["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            item["finished_at"] = time.monotonic()

    async def run_requests() -> None:
        # All requests are scheduled before yielding. Async socket operations
        # cancel immediately, so SIGTERM can reach the runner's service cleanup
        # without waiting for a thread blocked in a 300-second HTTP read.
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            await asyncio.gather(*(request(client, item) for item in results))

    try:
        asyncio.run(run_requests())
    finally:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))

    errors = [
        f"Request {item['index']}: {item['error']}"
        for item in results
        if "error" in item
    ]
    if errors:
        raise RuntimeError("Concurrent completions failed:\n" + "\n".join(errors))
    # Scheduling together is insufficient: retain timings and require every
    # request to start before the first one finishes.
    if max(item["started_at"] for item in results) >= min(
        item["finished_at"] for item in results
    ):
        raise RuntimeError("The completion requests did not overlap")
    for item in results:
        content = item["response"]["choices"][0]["message"]["content"]
        print(f"Request {item['index'] + 1}: {item['prompt']} -> {content}")
    print(f"Concurrent completions: {len(results)}/{num_requests} passed")


def logprob_parity(reference: Path, target: Path) -> tuple[float, float]:
    """Candidate overlap and mean logprob gap of two runs of the same requests.

    Both runs passed the exact-answer check, so they generated the same text.
    Each generated token carries its top candidates. The overlap is the share
    of the reference's candidates that the target lists at the same position;
    the gap is the logprob difference over those shared candidates, so it says
    nothing about a candidate that only one run lists. Both are means over all
    positions, not extremes: between two native runs one token can share fewer
    than half of its candidates, and one unlikely candidate can differ by
    several units.
    """
    overlaps: list[float] = []
    gaps: list[float] = []
    for old, new in zip(
        json.loads(reference.read_text()), json.loads(target.read_text()), strict=True
    ):
        old_tokens = old["response"]["choices"][0]["logprobs"]["content"]
        new_tokens = new["response"]["choices"][0]["logprobs"]["content"]
        if [item["token"] for item in old_tokens] != [
            item["token"] for item in new_tokens
        ]:
            raise RuntimeError(
                f"Request {new['index']}: generated tokens differ from the reference"
            )
        for old_token, new_token in zip(old_tokens, new_tokens, strict=True):
            candidates = {
                item["token"]: item["logprob"] for item in old_token["top_logprobs"]
            }
            shared = [
                abs(item["logprob"] - candidates[item["token"]])
                for item in new_token["top_logprobs"]
                if item["token"] in candidates
            ]
            overlaps.append(len(shared) / len(old_token["top_logprobs"]))
            gaps.extend(shared)
    return (
        sum(overlaps) / len(overlaps),
        sum(gaps) / len(gaps) if gaps else math.inf,
    )


@dataclass(frozen=True)
class CompletionTask:
    """The model's concurrent answer/plumbing contract, with recorded workload."""

    check_answer: bool = True
    answer_repetitions: int = 1
    first_request_index: int = 0
    num_requests: int = DSV4_CONCURRENT_REQUESTS
    max_tokens: int = DSV4_COMPLETION_MAX_TOKENS
    timeout_s: float = DSV4_REQUEST_TIMEOUT_S
    first_operand: int = DSV4_PROMPT_FIRST_OPERAND
    second_operand: int = DSV4_PROMPT_SECOND_OPERAND
    top_logprobs: int = 0
    # Limits against the native control's run of this phase, which
    # NATIVE_REFERENCE_ENV names: the largest mean logprob gap, and the
    # smallest share of the control's candidates that this run must list too.
    # A tolerance of None: no comparison.
    logprob_tolerance: float | None = None
    candidate_overlap: float = 0.0
    native_reference: str | None = None
    prompt_prefix: str = ""

    def resolve(
        self, environment: Mapping[str, str]
    ) -> tuple[CompletionTask, tuple[str, ...]]:
        if self.logprob_tolerance is None:
            return self, ()
        reference = environment.get(NATIVE_REFERENCE_ENV)
        if reference is None:
            return self, (
                f"{NATIVE_REFERENCE_ENV} is unset: token logprobs are not "
                "compared with the native control",
            )
        return replace(self, native_reference=reference), ()

    def execute(
        self, *, base_url: str, model_name: str, checkpoint: str, output_path: Path
    ) -> dict[str, JsonValue]:
        evaluate_completions(
            url=f"{base_url}/v1/chat/completions",
            model=model_name,
            output_path=output_path / COMPLETIONS_FILE,
            check_answer=self.check_answer,
            answer_repetitions=self.answer_repetitions,
            first_request_index=self.first_request_index,
            num_requests=self.num_requests,
            max_tokens=self.max_tokens,
            timeout_s=self.timeout_s,
            first_operand=self.first_operand,
            second_operand=self.second_operand,
            top_logprobs=self.top_logprobs,
            prompt_prefix=self.prompt_prefix,
        )
        result: dict[str, JsonValue] = {
            "request_count": self.num_requests,
            "answer_checked": self.check_answer,
        }
        if self.native_reference is not None and self.logprob_tolerance is not None:
            # The control ran this phase under the same name.
            overlap, gap = logprob_parity(
                Path(self.native_reference) / output_path.name / COMPLETIONS_FILE,
                output_path / COMPLETIONS_FILE,
            )
            if overlap < self.candidate_overlap:
                raise RuntimeError(
                    f"only {overlap:.3f} of the native control's candidates are "
                    f"listed too, below {self.candidate_overlap}"
                )
            if gap > self.logprob_tolerance:
                raise RuntimeError(
                    "token logprobs differ from the native control by "
                    f"{gap:.3f} on average, above {self.logprob_tolerance}"
                )
            result["candidate_overlap"] = overlap
            result["mean_logprob_gap"] = gap
        return result


def validate_response(result: dict, *, check_answer: bool = True) -> None:
    choices = result.get("choices") if isinstance(result, dict) else None
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError("must return one choice")
    choice = choices[0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise RuntimeError("returned an invalid message")
    content = choice["message"].get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("returned empty content")
    finish_reason = choice.get("finish_reason")
    if not check_answer:
        # A profile that does not check the answer still requires the request to
        # have finished; anything without a terminal reason did not.
        if not isinstance(finish_reason, str) or not finish_reason:
            raise RuntimeError("did not finish normally")
        return
    if finish_reason != "stop":
        raise RuntimeError("did not finish normally")
