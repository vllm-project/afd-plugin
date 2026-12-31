# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Stable local scenarios. Only the child process resolves hardware settings."""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import httpx

from tests.e2e.cancellation import cancellable_run
from tests.e2e.case import CaseEnvironment
from tests.e2e.environment import parse_case_environment
from tests.e2e.recovery.config import DP_PORT_OFFSET, FFN_RANKS, Profile
from tests.e2e.recovery.recovery import Services, save


@dataclass(frozen=True)
class Stage:
    profile: Profile
    replacements: tuple[tuple[str, ...], ...] = ()
    stream_last: bool = False
    online_first: bool = False


DECODE = "FULL_DECODE_ONLY"


def streaming(profile: Profile) -> Stage:
    return Stage(profile, (("F1",),), stream_last=True)


SCENARIOS = (
    ("push-dbo", (streaming(Profile("tp1", dbo=True, ffn_graph=True)),)),
    (
        "push-sp",
        (
            streaming(
                Profile("tp2", tp=2, sp=True, attention_graph=DECODE, ffn_graph=True)
            ),
        ),
    ),
    ("push-async", (streaming(Profile("tp1", async_scheduling=True)),)),
    (
        "push-dspark",
        (
            streaming(
                Profile("tp1", dspark=True, attention_graph=DECODE, ffn_graph=True)
            ),
        ),
    ),
    (
        "cold-start",
        (
            Stage(
                Profile("global", global_dp=True, recovery=False, weight_filter=True)
            ),
            Stage(Profile("filter-on", recovery=False, weight_filter=True)),
            Stage(Profile("filter-off", recovery=False, weight_filter=False)),
        ),
    ),
    (
        "push-eager",
        (
            Stage(
                Profile("tp1"), (("A1",), ("F1",)), stream_last=True, online_first=True
            ),
            Stage(Profile("tp2", tp=2), (("A1", "F1"),)),
        ),
    ),
    ("pull-eager", (Stage(Profile("tp1", pull=True), (("A1",),)),)),
    (
        "push-graph",
        (
            Stage(Profile("tp1", attention_graph="FULL", ffn_graph=True), (("F1",),)),
            Stage(
                Profile(
                    "tp2", tp=2, attention_graph="FULL_DECODE_ONLY", ffn_graph=True
                ),
                (("A0",), ("F1",)),
                True,
            ),
        ),
    ),
)
IDS = tuple(name for name, _ in SCENARIOS)


def describe(stages: tuple[Stage, ...], env: CaseEnvironment) -> list[dict]:
    required = max(FFN_RANKS + s.profile.attention_ranks for s in stages)
    if env.device_backend != "npu" or len(env.devices) not in (
        required,
        max(8, required),
    ):
        raise ValueError(f"Expected {required} NPUs or {max(8, required)} allocated")
    if not math.isfinite(env.startup_timeout) or env.startup_timeout <= 0:
        raise ValueError("Invalid startup timeout")
    if not all(d.isascii() and d.isdecimal() and str(int(d)) == d for d in env.devices):
        raise ValueError("Use nonnegative decimal device IDs without leading zeros")
    records = []
    for stage in stages:
        profile = stage.profile
        if (profile.global_dp and profile.recovery) or (
            stage.replacements and not profile.recovery
        ):
            raise ValueError(
                "Recovery requires opted-in, independently numbered services"
            )
        slots = profile.layout(env)
        ports = [port for s in slots for port in (s.port, s.port + DP_PORT_OFFSET)]
        ports.extend(range(env.afd_port, env.afd_port + 1 + len(stage.replacements)))
        if len(ports) != len(set(ports)) or min(ports) < 1 or max(ports) > 65535:
            raise ValueError(f"Conflicting or invalid ports: {ports}")
        for slot in slots:
            if tuple(sorted(slot.devices, key=int)) != slot.devices:
                raise ValueError(f"{slot.name} needs ascending DIE IDs")
        records.append(
            {
                **asdict(stage),
                "slots": [asdict(slot) for slot in slots],
                "commands": [
                    profile.command(env, slot, env.afd_port) for slot in slots
                ],
            }
        )
    return records


async def execute(stage: Stage, services: Services, record: dict) -> dict:
    env = services.env
    path = services.path / "cold"
    path.mkdir(parents=True)
    async with httpx.AsyncClient(trust_env=False) as client:
        services.start(tuple(services.slots), path, env.afd_port)
        before = await services.ready(
            client, path, time.monotonic() + env.startup_timeout
        )
        print("Ready; checking cold baseline", flush=True)
        baseline = await services.answers(client, path)
        print(f"Baseline: {sum(map(len, baseline.values()))} completions", flush=True)
        if services.identities() != before:
            raise AssertionError("Service restarted during cold requests")
        for index, victims in enumerate(stage.replacements, 1):
            path = services.path / f"{index}-{'-'.join(victims)}"
            streaming = stage.stream_last and index == len(stage.replacements)
            online = stage.online_first and index == 1
            before = await services.replace(
                client,
                before,
                victims,
                path,
                env.afd_port + index,
                streaming,
                online_baseline={"A0": baseline["A0"]} if online else None,
            )
            if await services.answers(client, path) != baseline:
                raise AssertionError(f"Output changed after replacing {victims}")
            if services.identities() != before:
                raise AssertionError("Service restarted during verification requests")
            print(
                f"{victims}: tokens, text, finish reasons and identities matched",
                flush=True,
            )
            record["completed"].append(victims)
        return baseline


def run(
    scenario: str, stages: tuple[Stage, ...], env: CaseEnvironment, preview: bool
) -> None:
    config = describe(stages, env)
    if preview:
        print(json.dumps(config, indent=2))
        return
    if not (Path(env.model) / "config.json").is_file():
        raise ValueError("Expected a local model directory")
    env.output_path.mkdir(parents=True, exist_ok=False)
    report: dict = {
        "case_id": scenario,
        "configuration": config,
        "acceptance_passed": False,
    }
    reference = None
    try:
        for stage, record in zip(stages, config, strict=True):
            print(f"{scenario}: {stage.profile} -> {env.output_path}", flush=True)
            services = Services(env, stage.profile, uuid4().hex)
            record.update(completed=[], cleanup=services.cleanup)
            with cancellable_run(services.close):
                answers = asyncio.run(execute(stage, services, record))
                if stage.profile.global_dp:
                    reference = answers["A"]
                elif reference is not None and answers != {
                    "A0": reference,
                    "A1": reference,
                }:
                    raise AssertionError(f"{stage.profile.name} differs from global DP")
            record["status"] = "passed"
        report["acceptance_passed"] = True
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save(env.output_path / "run.json", report)


if __name__ == "__main__":
    scenario, env, preview = parse_case_environment(IDS)
    run(scenario, dict(SCENARIOS)[scenario], env, preview)
