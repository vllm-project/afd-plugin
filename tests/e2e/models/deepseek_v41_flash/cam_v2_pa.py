# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Freeze and replay the V4.1 PA workload against a local completion server."""

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from tokenizers import Tokenizer

STAGGER_DELAYS_MS = (65, 180, 380, 590)
STAGGER_REPEATS = 2
STAGGER_OUTPUT_TOKENS = 10
SWITCH_LENGTHS = (128, 8192, 512, 16384, 1024, 4096, 2048, 32768)
DEFAULT_LONG_PROMPT_TOKENS = 4096


def freeze(model: Path, long_prompt_tokens: int | None = None) -> dict:
    if long_prompt_tokens is None:
        long_prompt_tokens = DEFAULT_LONG_PROMPT_TOKENS
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    texts = [
        (
            " the silver train left the quiet valley before dawn"
            " and carried fresh apples over the stone bridge to the old market"
        ),
        (
            " a red bicycle leaned against the old garden wall"
            " while the children played in the bright summer sunshine"
        ),
        (
            " the green boat crossed the narrow river after lunch"
            " and returned with fresh oranges for the village school"
        ),
        (
            " a small brown dog ran through the open field"
            " and stopped beside the wooden gate near the quiet road"
        ),
    ]
    cases = {}
    for dp in (0, 1):
        records = dict(zip("AB", texts[dp * 2 : dp * 2 + 2], strict=True))
        prefix = encode(
            "Read these two records.\n"
            + "\n".join(k + ":" + v for k, v in records.items())
            + "\n"
        )
        for tag, n, key in (
            ("long", long_prompt_tokens, "A"),
            ("copy-a", 128, "A"),
            ("copy-b", 128, "B"),
            ("load", 5120 if dp == 0 else 1536, "A"),
            ("inflight", 15360, "B"),
        ):
            tail = (
                f"\nCopy record {key} verbatim. Use its exact words and spacing."
                f"\n{key}:"
            )
            suffix = encode(tail)
            expected = encode(tail + records[key])
            assert expected[: len(suffix)] == suffix
            if n < len(prefix) + len(suffix):
                raise ValueError(f"{n} tokens cannot fit the records and instruction")
            filler = encode(" More background information follows." * n)
            prompt = prefix + filler[: n - len(prefix) - len(suffix)] + suffix
            assert len(prompt) == n
            cases[f"dp{dp}-{tag}"] = dict(
                dp=dp, prompt=prompt, expected=expected[len(suffix) : len(suffix) + 16]
            )
    return cases


def _complete(url: str, dp: int, payload: dict) -> dict:
    req = Request(
        url.rstrip("/") + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-data-parallel-rank": str(dp)},
    )
    try:
        with urlopen(req, timeout=300) as resp:
            return json.load(resp)
    except HTTPError as exc:
        raise RuntimeError(
            f"{url} DP{dp} HTTP {exc.code}: {exc.read()[:512]!r}"
        ) from exc


def replay(
    url: str,
    model: str,
    inputs: dict,
    mode: str,
    *,
    decode_url: str | None = None,
    delays_ms: tuple[int, ...] = STAGGER_DELAYS_MS,
    repeats: int = STAGGER_REPEATS,
) -> dict:
    def send(name, *, submitted: Future[float] | None = None, length: int = 0):
        case = inputs[name]
        n = {"copy": 16, "stagger": STAGGER_OUTPUT_TOKENS}.get(mode, 1)
        prompt = case["prompt"]
        if length:
            prompt = (prompt * math.ceil(length / len(prompt)))[:length]
        payload = dict(
            model=model,
            prompt=prompt,
            max_tokens=n,
            temperature=0,
            seed=697,
            return_token_ids=True,
        )
        if n > 1:
            payload["logprobs"] = 1
        start = time.perf_counter()
        if submitted is not None:
            submitted.set_result(start)
        transfer = {}
        if decode_url:
            prefill = dict(
                payload,
                max_tokens=1,
                min_tokens=1,
                kv_transfer_params={
                    "do_remote_decode": True,
                    "do_remote_prefill": False,
                },
            )
            prefill.pop("logprobs", None)
            producer = _complete(url, case["dp"], prefill)
            meta = producer.get("kv_transfer_params") or {}
            blocks = meta.get("remote_block_ids") or []
            if not meta.get("do_remote_prefill") or not any(blocks):
                raise ValueError(f"{name} returned no transferable KV blocks")
            transfer = dict(
                pa_id=producer["id"],
                pa_dp=case["dp"],
                pa_engine=meta["remote_engine_id"],
                pa_request_id=meta["remote_request_id"],
                pa_blocks=sum(map(len, blocks)),
                pa_seconds=time.perf_counter() - start,
            )
            # Mooncake truncates the V4.1 producer prompt. DA receives the
            # original prompt and samples the first actual completion token.
            payload["kv_transfer_params"] = meta
        result = _complete(decode_url or url, case["dp"], payload)
        finish = time.perf_counter()
        choice = result["choices"][0]
        ids = choice["token_ids"]
        scores = (choice.get("logprobs") or {}).get("token_logprobs")
        if n > 1 and (
            not scores
            or len(scores) != len(ids)
            or not all(math.isfinite(score) for score in scores)
        ):
            raise ValueError(f"{name} returned missing or nonfinite log probabilities")
        if result["usage"]["prompt_tokens"] != len(prompt):
            raise ValueError(f"{name} prompt changed: {result['usage']}")
        gold = [] if length else case["expected"][:n]
        return dict(
            name=name,
            **transfer,
            request_id=result["id"],
            finish_reason=choice["finish_reason"],
            start_s=start,
            seconds=finish - start,
            prompt_tokens=len(prompt),
            text=choice["text"],
            ids=ids,
            expected=gold,
            matching=sum(a == b for a, b in zip(ids, gold, strict=False)),
            scores=scores,
        )

    def send_after_b(dp: int, submitted: Future[float], delay: int):
        # Anchor the delay to this DP's client submission, never to completion.
        target = submitted.result(timeout=30) + delay / 1000
        time.sleep(max(0.0, target - time.perf_counter()))
        return send(f"dp{dp}-copy-a")

    gaps = []
    results: list[dict] = []
    start = time.perf_counter()
    if mode == "stagger":
        with ThreadPoolExecutor(max_workers=4) as pool:
            for repeat in range(repeats):
                for delay in delays_ms:
                    pairs = []
                    for dp in (0, 1):
                        submitted: Future[float] = Future()
                        b = pool.submit(send, f"dp{dp}-copy-b", submitted=submitted)
                        a = pool.submit(send_after_b, dp, submitted, delay)
                        pairs.append((b, a))
                    for dp, (b, a) in enumerate(pairs):
                        first, second = b.result(), a.result()
                        actual = 1000 * (second["start_s"] - first["start_s"])
                        if actual <= 0:
                            raise ValueError("Expected B to precede A on each DP")
                        gaps.append(
                            dict(
                                dp=dp,
                                repeat=repeat,
                                requested_ms=delay,
                                actual_ms=actual,
                                b_id=first["request_id"],
                                a_id=second["request_id"],
                            )
                        )
                        results.extend((first, second))
    elif mode == "switch":
        with ThreadPoolExecutor(max_workers=2) as pool:
            for length in SWITCH_LENGTHS:
                jobs = [
                    pool.submit(send, f"dp{dp}-load", length=length) for dp in (0, 1)
                ]
                results.extend(job.result() for job in jobs)
    else:
        for names in _request_groups(mode):
            with ThreadPoolExecutor(max_workers=len(names)) as pool:
                results.extend(pool.map(send, names))
    seconds = time.perf_counter() - start
    total = sum(r["prompt_tokens"] for r in results)
    starts = [r["start_s"] for r in results]
    return dict(
        mode=mode,
        submission_gaps=gaps,
        seconds=seconds,
        launch_spread_ms=1000 * (max(starts) - min(starts)) if mode == "load" else None,
        requests=len(results),
        tokens=total,
        input_tps=total / seconds,
        expected_tokens=len(results)
        if mode == "switch"
        else sum(len(r["expected"]) for r in results),
        matching=sum(r["matching"] for r in results),
        generated=sum(len(r["ids"]) for r in results),
        results=results,
    )


def _request_groups(mode: str) -> list[list[str]]:
    if mode == "load":
        groups = [["dp0-load", "dp1-load"] * 10]
    elif mode == "inflight":
        groups = [["dp0-inflight"]]
    else:
        groups = [
            ["dp0-long", "dp1-long"],
            [f"dp{d}-copy-{r}" for d in (0, 1) for r in "ab"],
        ]
    return groups


def _delays(value: str) -> tuple[int, ...]:
    delays = tuple(int(t) for t in value.split(","))
    if not all(d > 0 for d in delays):
        raise argparse.ArgumentTypeError("delays must be positive milliseconds")
    return delays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument(
        "--long-prompt-tokens",
        type=int,
        help="Length of each long copy prompt when freezing inputs (default 4096)",
    )
    parser.add_argument("--performance-only", action="store_true")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--decode-url", help="Forward PA's Mooncake KV metadata to DA")
    parser.add_argument(
        "--decode-log", type=Path, help="Check each Mooncake read in DA's INFO log"
    )
    parser.add_argument("--model", default="dsv41-flash")
    parser.add_argument(
        "--mode",
        choices=["freeze", "copy", "load", "inflight", "stagger", "switch"],
        required=True,
    )
    parser.add_argument(
        "--delays-ms", type=_delays, help="Stagger B before A, e.g. 65,180,380,590"
    )
    parser.add_argument("--repeats", type=int, help="Number of stagger sweeps")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.decode_log and not args.decode_url:
        parser.error("--decode-log requires --decode-url")
    if args.long_prompt_tokens is not None and args.mode != "freeze":
        parser.error("--long-prompt-tokens requires --mode freeze")
    if args.mode != "stagger" and (
        args.delays_ms is not None or args.repeats is not None
    ):
        parser.error("--delays-ms and --repeats require --mode stagger")
    if args.repeats is not None and args.repeats <= 0:
        parser.error("--repeats must be positive")
    if args.performance_only and args.mode not in ("load", "switch"):
        parser.error("Only load and switch support --performance-only")
    if args.mode == "switch" and not args.performance_only:
        parser.error("Shape switching uses synthetic prompts, pass --performance-only")
    if args.mode == "freeze":
        if not args.model_path:
            parser.error("freeze needs --model-path")
        cases = freeze(args.model_path, args.long_prompt_tokens)
        args.cases.write_text(json.dumps(cases) + "\n")
        return
    if not args.output:
        parser.error("replay needs --output")
    data = args.cases.read_bytes()
    result = replay(
        args.url,
        args.model,
        json.loads(data),
        args.mode,
        decode_url=args.decode_url,
        delays_ms=args.delays_ms or STAGGER_DELAYS_MS,
        repeats=args.repeats or STAGGER_REPEATS,
    )
    result["performance_only"] = args.performance_only
    result["cases_sha256"] = hashlib.sha256(data).hexdigest()
    if args.decode_log:
        # A failed read may still produce HTTP 200 and a KV hit counter.
        transfers = set()
        with args.decode_log.open(errors="replace") as log:
            for line in log:
                _, marker, detail = line.partition("KV cache transfer for request ")
                if marker and " took " in detail:
                    transfers.add(detail.partition(" took ")[0])
        requested = {row["pa_request_id"] for row in result["results"]}
        result["kv_reads"] = len(transfers & requested)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "results"})
    if len({r["request_id"] for r in result["results"]}) != result["requests"]:
        raise SystemExit("Duplicate request ID")
    if args.decode_log and result["kv_reads"] != result["requests"]:
        raise SystemExit("Each request needs a distinct successful Mooncake read")
    if any(
        len(r["ids"]) != (1 if args.mode == "switch" else len(r["expected"]))
        for r in result["results"]
    ):
        raise SystemExit("Unexpected response length, inspect per-request results")
    if not args.performance_only and result["matching"] != result["expected_tokens"]:
        raise SystemExit("Generated tokens differ from frozen reference")


if __name__ == "__main__":
    main()
