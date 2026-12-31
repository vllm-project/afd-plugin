# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Own each service generation and exercise the public recovery protocol."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx

from tests.e2e.case import NPU_ASYNC_TERMINATION_TIMEOUT_S, CaseEnvironment
from tests.e2e.process_utils import (
    close_process_identities,
    find_processes_matching_environment,
    kill_processes_matching_environment,
    process_group_is_alive,
    terminate_process_groups,
)
from tests.e2e.recovery.config import (
    DP_PORT_OFFSET,
    GRAPH_BUCKETS,
    MODEL_NAME,
    Profile,
    Slot,
)

POLL_INTERVAL = 0.5
REAP_TIMEOUT = 30
REQUEST_TIMEOUT = 180
STREAM_TIMEOUT = 120
PROMPT = "17 + 25 ="
REQUEST = {
    "model": MODEL_NAME,
    "prompt": PROMPT,
    "max_tokens": 32,
    "temperature": 0,
    "seed": 7,
    "return_token_ids": True,
}


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def require(response: httpx.Response, code: int, body: dict | str) -> None:
    data = response.json()
    if isinstance(body, str):
        data = data.get("error", {}).get("message") or data.get("detail")
    if response.status_code != code or data != body:
        raise AssertionError(
            f"{response.request.url}: expected {code} {body}, "
            f"got {response.status_code} {response.text}"
        )


def group_members(leader: int) -> dict[int, tuple[int, str]]:
    # Linux /proc/<pid>/stat fields 5, 6 and 22 are pgid, sid and starttime.
    members = {}
    for directory in Path("/proc").glob("[0-9]*"):
        try:
            stat = (directory / "stat").read_text().rsplit(")", 1)[1].split()
            if stat[0] == "Z" or int(stat[3]) != leader:
                continue
            if int(stat[2]) != leader:
                raise RuntimeError(f"{directory} left process group {leader}")
            title = (
                (directory / "cmdline")
                .read_bytes()
                .split(b"\0", 1)[0]
                .decode(errors="replace")
            )
            members[int(directory.name)] = (int(stat[19]), title)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return members


def identity(process: subprocess.Popen, slot: Slot) -> dict:
    if sys.platform != "linux":
        raise RuntimeError("Process group tracking requires Linux")
    pid = process.pid
    if (
        process.poll() is not None
        or pid <= 1
        or os.getpgid(pid) != pid
        or os.getsid(pid) != pid
    ):
        raise RuntimeError(f"{slot.name} lost its private process group {pid}")
    members = group_members(pid)
    engines = {
        p: start for p, (start, title) in members.items() if "::EngineCore" in title
    }
    if len(engines) != slot.dp:
        raise RuntimeError(f"{slot.name} cannot identify EngineCores: {members}")
    workers = engines
    if slot.tp > 1:
        workers = {
            p: start for p, (start, title) in members.items() if "::Worker" in title
        }
        if len(workers) != len(slot.devices):
            raise RuntimeError(f"{slot.name} cannot identify TP workers: {members}")
    return {"leader": [pid, members[pid][0]], "engines": engines, "workers": workers}


class Services:
    def __init__(self, env: CaseEnvironment, profile: Profile, run_id: str):
        self.env = env
        self.profile = profile
        self.path = env.output_path / profile.name
        self.slots = {s.name: s for s in profile.layout(env)}
        self.marker = {"AFD_E2E_RUN_ID": run_id}
        self.processes: dict[str, subprocess.Popen] = {}
        self.generations: dict[str, str] = {}
        self.cleanup: dict = {}

    def url(self, name: str, path: str) -> str:
        return f"http://{self.env.api_host}:{self.slots[name].port}{path}"

    def start(
        self, names: tuple[str, ...], path: Path, port: int, change: str | None = None
    ) -> None:
        # Check the entire port allocation before launching any rank.
        addresses = [(self.env.afd_host, port)] if not change else []
        for name in names:
            api = self.slots[name].port
            addresses.extend([(self.env.api_host, api), ("", api + DP_PORT_OFFSET)])
        for address in addresses:
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(address)
        for name in names:
            slot = self.slots[name]
            command = self.profile.command(self.env, slot, port, change)
            generation = f"{name}-{change or 'cold'}"
            settings = self.profile.environment(self.env, slot)
            settings.update(self.marker, AFD_E2E_PROCESS_ROLE=generation)
            save(
                path / f"{name}.launch.json",
                {
                    "command": command,
                    "devices": slot.devices,
                    "plugins": settings["VLLM_PLUGINS"],
                    "task_queue": settings["TASK_QUEUE_ENABLE"],
                },
            )
            print(
                f"Starting {generation} devices={slot.devices} log={path / name}.log",
                flush=True,
            )
            self.generations[name] = generation
            with (path / f"{name}.log").open("w") as log:
                self.processes[name] = subprocess.Popen(
                    command,
                    env=settings,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )

    def identities(self) -> dict:
        return {
            name: identity(p, self.slots[name]) for name, p in self.processes.items()
        }

    def close(self) -> None:
        # Only FFN receivers have the existing Async CAM shutdown exception.
        ffn = [
            p.pid
            for name, p in self.processes.items()
            if not self.slots[name].attention
        ]
        forced: list[int] = []
        errors = terminate_process_groups(
            [p for p in self.processes.values() if p.poll() is None],
            termination_timeout_s=NPU_ASYNC_TERMINATION_TIMEOUT_S,
            poll_interval_s=POLL_INTERVAL,
            reap_timeout_s=REAP_TIMEOUT,
            deferred_sigkill_pgids=ffn,
            forced_pgids_out=forced,
        )
        # Also catch reparented workers, including a partial launch on interruption.
        for name, generation in self.generations.items():
            killed: list[int] = []
            errors.extend(
                kill_processes_matching_environment(
                    {**self.marker, "AFD_E2E_PROCESS_ROLE": generation},
                    timeout_s=REAP_TIMEOUT,
                    poll_interval_s=POLL_INTERVAL,
                    process_name=name,
                    killed_pids_out=killed,
                )
            )
            if killed and self.slots[name].attention:
                errors.append(f"Forced Attention shutdown: {killed}")
            forced.extend(killed)
        errors.extend(
            f"FFN process group {pgid} still alive"
            for pgid in ffn
            if process_group_is_alive(pgid)
        )
        self.cleanup.update(forced=forced, errors=errors)
        print(f"Cleanup: {self.cleanup}", flush=True)
        if errors:
            raise RuntimeError("; ".join(errors))

    async def ready(
        self,
        client: httpx.AsyncClient,
        path: Path,
        deadline: float,
        change: str | None = None,
    ) -> dict:
        query = f"/afd/changes/{change or uuid4()}"
        pending = set(self.slots)
        statuses: dict = {}
        while pending:
            for name, proc in self.processes.items():
                if proc.poll() is not None:
                    raise RuntimeError(f"{name} exited: {proc.returncode}")
            for name in sorted(pending):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Waiting for {sorted(pending)}: {statuses}")
                try:
                    if not change:
                        health = await client.get(self.url(name, "/health"))
                        if health.status_code != 200:
                            continue
                    reply = await client.get(self.url(name, query))
                except httpx.TransportError:
                    continue
                statuses[name] = reply.json()
                save(path / "status.json", statuses)
                if change:
                    if reply.status_code in (404, 503):
                        continue
                    if reply.status_code == 200 and statuses[name] == {
                        "change_id": change,
                        "status": "pending",
                    }:
                        continue
                    require(reply, 200, {"change_id": change, "status": "ready"})
                else:
                    require(
                        reply,
                        404,
                        "Unknown AFD change" if self.profile.recovery else "Not Found",
                    )
                pending.remove(name)
                print(f"{name} ready; pending={sorted(pending)}", flush=True)
            if pending:
                await asyncio.sleep(POLL_INTERVAL)
        if time.monotonic() >= deadline:
            raise TimeoutError("Readiness deadline expired")
        result = self.identities()
        save(path / "processes.json", result)
        return result

    async def answers(
        self, client: httpx.AsyncClient, path: Path, *, only: str | None = None
    ) -> dict:
        results = {}
        for name, slot in self.slots.items():
            if only is not None and name != only:
                continue
            (await client.get(self.url(name, "/health"))).raise_for_status()
            if not slot.attention:
                continue
            outputs = []
            for size in (
                GRAPH_BUCKETS
                if self.profile.attention_graph
                or self.profile.ffn_graph
                or self.profile.async_scheduling
                or self.profile.dbo
                else (1,)
            ):
                body = REQUEST if size == 1 else {**REQUEST, "prompt": [PROMPT] * size}
                response = await client.post(
                    self.url(name, "/v1/completions"),
                    json=body,
                    timeout=REQUEST_TIMEOUT,
                )
                (path / f"{name}.{size}.json").write_text(response.text)
                response.raise_for_status()
                choices = sorted(
                    response.json()["choices"], key=lambda item: item["index"]
                )
                if [item["index"] for item in choices] != list(range(size)):
                    raise AssertionError(f"{name} incomplete batch: {size}")
                for choice in choices:
                    if (
                        not choice["token_ids"]
                        or not choice["text"].strip()
                        or choice["finish_reason"] not in ("stop", "length")
                    ):
                        raise AssertionError(f"{name} incomplete completion: {choice}")
                    outputs.append(
                        (choice["text"], choice["token_ids"], choice["finish_reason"])
                    )
            results[name] = outputs
        return results

    async def stream(
        self,
        client: httpx.AsyncClient,
        name: str,
        first: asyncio.Event,
        path: Path,
        index: int,
    ) -> None:
        payload = dict(REQUEST, stream=True, ignore_eos=True, max_tokens=2048)
        async with client.stream(
            "POST",
            self.url(name, "/v1/completions"),
            json=payload,
            timeout=STREAM_TIMEOUT,
        ) as response:
            response.raise_for_status()
            reason = None
            with (path / f"{name}-{index}.sse").open("w") as log:
                async for line in response.aiter_lines():
                    log.write(line + "\n")
                    if not line.startswith("data: "):
                        continue
                    if line == "data: [DONE]":
                        if reason == "abort":
                            return
                        break
                    for choice in json.loads(line[6:])["choices"]:
                        if choice.get("token_ids") or choice.get("text"):
                            if reason == "abort":
                                raise AssertionError(f"{name}: output after abort")
                            first.set()
                        reason = choice.get("finish_reason") or reason
        raise AssertionError(f"{name}: expected abort and [DONE], got {reason}")

    async def notify(
        self, client: httpx.AsyncClient, name: str, payload: dict, deadline: float
    ) -> None:
        endpoint = self.url(name, "/afd/topology")
        change = payload["change_id"]
        pending = {"change_id": change, "status": "pending"}
        while time.monotonic() < deadline:
            try:
                reply = await client.post(endpoint, json=payload)
                if reply.status_code != 503:
                    require(reply, 202, pending)
                    break
            except httpx.TransportError:
                pass
            await asyncio.sleep(POLL_INTERVAL)
        else:
            raise TimeoutError(f"{name} submission unconfirmed")
        require(await client.post(endpoint, json=payload), 202, pending)
        require(
            await client.get(self.url(name, f"/afd/changes/{change}")), 200, pending
        )
        conflict = {
            **payload,
            "target": {**payload["target"], "port": self.env.afd_port},
        }
        if (await client.post(endpoint, json=conflict)).status_code != 409:
            raise AssertionError(f"{name} accepted conflicting assignment")
        if self.slots[name].attention and payload.get("pause", True):
            require(
                await client.post(self.url(name, "/v1/completions"), json=REQUEST),
                503,
                "AFD service paused",
            )

    async def inject(
        self, victims: tuple[str, ...], before: dict, deadline: float
    ) -> None:
        if sys.platform != "linux":
            raise RuntimeError("Fault injection requires Linux")
        if self.identities() != before:
            raise RuntimeError("Process identity changed before injection")
        # Check all victims before sending the first signal. Keep leaders
        # unreaped until signalled so their process-group IDs cannot be reused.
        for name in victims:
            os.killpg(self.processes[name].pid, signal.SIGKILL)
        for name in victims:
            proc = self.processes[name]
            while proc.poll() is None or process_group_is_alive(proc.pid):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Old {name} still alive")
                await asyncio.sleep(POLL_INTERVAL)
            if proc.returncode != -signal.SIGKILL:
                raise RuntimeError(f"Unexpected {name} exit: {proc.returncode}")
            remaining = find_processes_matching_environment(
                {**self.marker, "AFD_E2E_PROCESS_ROLE": self.generations[name]}
            )
            if remaining:
                close_process_identities(remaining)
                raise RuntimeError(f"{name} still has detached workers")
            del self.processes[name]
            del self.generations[name]

    async def replace(
        self,
        client: httpx.AsyncClient,
        before: dict,
        victims: tuple[str, ...],
        path: Path,
        port: int,
        streaming: bool,
        *,
        online_baseline: dict | None = None,
    ) -> dict:
        path.mkdir()
        change = str(uuid4())
        targets: dict[str, dict] = {
            name: {
                "change_id": change,
                "target": self.profile.target(slot, self.env.afd_host, port),
            }
            for name, slot in self.slots.items()
        }
        if online_baseline is not None:
            for name in self.processes.keys() - set(victims):
                targets[name]["pause"] = False
        save(path / "targets.json", targets)
        save(path / "before.json", before)
        with socket.socket() as check:
            check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            check.bind((self.env.afd_host, port))
        streams: list[asyncio.Task[None]] = []
        try:
            if streaming or online_baseline is not None:
                concurrency = (
                    4 if self.profile.dbo or self.profile.async_scheduling else 1
                )
                sources = [
                    (name, index, asyncio.Event())
                    for name, slot in self.slots.items()
                    if slot.attention and name not in victims
                    for index in range(concurrency)
                ]
                events = [event for _, _, event in sources]
                streams = [
                    asyncio.create_task(self.stream(client, name, event, path, index))
                    for name, index, event in sources
                ]
                await asyncio.wait_for(
                    asyncio.gather(*(event.wait() for event in events)), STREAM_TIMEOUT
                )
                for task in streams:
                    if task.done():
                        task.result()
                        raise RuntimeError("Generation ended before injection")
                print(f"{len(streams)} live streams with first tokens", flush=True)
            started = time.monotonic()
            deadline = started + self.profile.timeout
            print(f"Injecting {victims} change={change}", flush=True)
            await self.inject(victims, before, deadline)
            survivors = tuple(self.processes)
            await asyncio.gather(
                *(self.notify(client, n, targets[n], deadline) for n in survivors)
            )
            print(f"Survivors notified: {survivors}; starting replacements", flush=True)
            self.start(victims, path, port, change)
            if online_baseline is not None:
                # A new request after notification cannot be a buffered SSE
                # token. The old stream must still be live at its completion.
                pending = path / "pending"
                pending.mkdir()
                if await self.answers(client, pending, only="A0") != online_baseline:
                    raise AssertionError("A0 output changed during online preparation")
                status = await client.get(self.url("A0", f"/afd/changes/{change}"))
                save(pending / "status.json", status.json())
                require(status, 200, {"change_id": change, "status": "pending"})
                if any(task.done() for task in streams):
                    raise AssertionError("Old stream ended during online preparation")
            if streams:
                timeout = (
                    deadline - time.monotonic()
                    if online_baseline is not None
                    else STREAM_TIMEOUT
                )
                await asyncio.wait_for(asyncio.gather(*streams), timeout)
            after = await self.ready(client, path, deadline, change)
            elapsed = time.monotonic() - started
            save(path / "elapsed.json", {"seconds": elapsed})
            print(f"All services ready after {elapsed:.3f}s", flush=True)
        finally:
            for task in streams:
                task.cancel()
            await asyncio.gather(*streams, return_exceptions=True)
        for name in survivors:
            require(
                await client.post(self.url(name, "/afd/topology"), json=targets[name]),
                200,
                {"change_id": change, "status": "ready"},
            )
            if before[name] != after[name]:
                raise AssertionError(f"Survivor restarted: {name}")
        for name in victims:
            old, new = before[name], after[name]
            if old["leader"] == new["leader"] or any(
                old[key].items() & new[key].items() for key in ("engines", "workers")
            ):
                raise AssertionError(f"Incomplete replacement: {name}")
        return after
