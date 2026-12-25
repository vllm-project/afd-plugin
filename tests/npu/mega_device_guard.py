# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Run one qualification command inside an agreed, monitored NPU reservation.

Locks coordinate cooperating users on the same host/mount. Hardware isolation
requires the operator to reserve the whole shared communication domain. Unknown
process IDs, unavailable telemetry and foreign jobs invalidate the run.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import signal
import subprocess
import time
import uuid
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from pathlib import Path


def ids(value: str) -> list[str]:
    result = value.split(",")
    if (
        not result
        or any(not item.isdigit() or str(int(item)) != item for item in result)
        or len(set(result)) != len(result)
    ):
        raise argparse.ArgumentTypeError(
            "use distinct comma-separated physical NPU IDs"
        )
    return result


def process_ids(text: str) -> set[int]:
    labeled = re.findall(r"Process id\s*:\s*(\d+)", text, flags=re.I)
    if labeled:
        return {int(pid) for pid in labeled}
    if re.search(r"no (?:running )?process(?:es)?(?: found)?", text, flags=re.I):
        return set()
    # Recognize the documented npu-smi process table as well as proc-mem's
    # labeled output. Refuse unfamiliar output instead of treating it as idle.
    if re.search(r"Process id", text, flags=re.I):
        rows = re.findall(r"^\s*\|\s*\d+\s*\|?\s+\d+\s*\|?\s+(\d+)\s", text, flags=re.M)
        if rows:
            return {int(pid) for pid in rows}
    raise RuntimeError(
        "cannot parse npu-smi process inventory; "
        "run outside the container or update the parser"
    )


def owned_processes(marker: str) -> tuple[set[int], set[int]]:
    """Return local PIDs and their host/namespace aliases, retaining no env data."""
    local, aliases = set(), set()
    expected = f"AFD_MEGA_RESERVED_RUN={marker}".encode()
    for directory in Path("/proc").iterdir():
        if not directory.name.isdigit():
            continue
        try:
            if expected not in (directory / "environ").read_bytes().split(b"\0"):
                continue
            pid = int(directory.name)
            local.add(pid)
            aliases.add(pid)
            status = (directory / "status").read_text()
            match = re.search(r"^NSpid:\s*(.*)$", status, flags=re.M)
            if match:
                aliases.update(int(value) for value in match[1].split())
        except (OSError, ValueError):
            continue
    return local, aliases


def process_identity(root: Path, pid: int) -> tuple[int, str]:
    # /proc/PID/stat field 22 is the start time. The command in parentheses
    # can contain spaces or parentheses, so split after its final ')'.
    fields = (root / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[19]), fields[0]


@dataclass
class Ownership:
    marker: str
    root: Path
    exit_grace: float
    # PID -> (start ticks, last observation while alive). Never allow a new
    # process merely because its numeric PID belonged to a previous worker.
    known: dict[int, tuple[int, float]] = field(default_factory=dict)

    def refresh(self) -> None:
        expected = f"AFD_MEGA_RESERVED_RUN={self.marker}".encode()
        for directory in self.root.iterdir():
            if not directory.name.isdigit():
                continue
            pid = int(directory.name)
            try:
                identity, state = process_identity(self.root, pid)
                if state == "Z":
                    continue
                if expected not in (directory / "environ").read_bytes().split(b"\0"):
                    continue
                if process_identity(self.root, pid)[0] == identity:
                    self.known[pid] = (identity, time.monotonic())
            except (OSError, ValueError, IndexError):
                continue

    def classify(self, pid: int) -> str:
        previous = self.known.get(pid)
        try:
            identity, state = process_identity(self.root, pid)
        except FileNotFoundError:
            if previous and time.monotonic() - previous[1] <= self.exit_grace:
                return "exited_owned"
            return "unmapped_or_expired"
        except (OSError, ValueError, IndexError):
            return "unreadable_identity"
        if previous:
            if identity != previous[0]:
                return "pid_reused"
            if state == "Z":
                return "exited_owned"
            return "owned"
        return "foreign_or_unmapped"

    def live_owned(self) -> list[int]:
        return [pid for pid in self.known if self.classify(pid) == "owned"]


def snapshot(cards: list[str], ownership: Ownership) -> dict:
    inventories: dict[str, str] = {}
    states: dict[str, dict[int, str]] = {}
    errors: list[str] = []
    ownership.refresh()
    for card in cards:
        # Remember ownership before a query can race with worker exit; also
        # discover workers created during the query. Keep evidence on failure.
        try:
            result = subprocess.run(
                ["npu-smi", "info", "-t", "proc-mem", "-i", card],
                text=True,
                capture_output=True,
                check=False,
                timeout=10,
            )
            inventories[card] = result.stdout
            if result.returncode:
                raise RuntimeError(f"npu-smi exit {result.returncode}: {result.stderr}")
            ownership.refresh()
            states[card] = {
                pid: ownership.classify(pid) for pid in process_ids(result.stdout)
            }
            bad = {
                pid: state
                for pid, state in states[card].items()
                if state not in ("owned", "exited_owned")
            }
            if bad:
                errors.append(f"reserved NPU {card} has unverified processes: {bad}")
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            errors.append(f"NPU {card}: {error}")
    return {
        "inventory": inventories,
        "process_status": states,
        "ownership_start_ticks": {
            pid: value[0] for pid, value in ownership.known.items()
        },
        "errors": errors,
    }


def terminate(process: subprocess.Popen, marker: str) -> None:
    for signum in (signal.SIGTERM, signal.SIGKILL):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signum)
        local, _ = owned_processes(marker)
        for pid in local:
            with suppress(ProcessLookupError):
                os.kill(pid, signum)
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=5)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", required=True, type=ids)
    parser.add_argument(
        "--reserve",
        required=True,
        type=ids,
        help="all NPUs in the reserved communication domain, including idle ones",
    )
    parser.add_argument(
        "--reservation",
        required=True,
        help="identifier of the exclusive time window agreed with other users",
    )
    parser.add_argument(
        "--lock-dir", type=Path, default=Path("/tmp/afd-npu-reservations")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=7200)
    parser.add_argument(
        "--proc-root",
        type=Path,
        default=Path("/proc"),
        help="procfs whose directory PIDs match npu-smi; e.g. read-only /host/proc",
    )
    parser.add_argument(
        "--drain-timeout",
        type=float,
        default=30,
        help="bounded wait for owned workers and device records after command exit",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if (
        not command
        or not set(args.devices) <= set(args.reserve)
        or not math.isfinite(args.timeout_seconds)
        or args.timeout_seconds <= 0
        or not math.isfinite(args.drain_timeout)
        or args.drain_timeout <= 0
    ):
        parser.error(
            "provide a command, positive timeout and reserve every selected device"
        )
    if not Path("/proc/self/status").is_file():
        parser.error("requires Linux with visible process identities")
    if not (args.proc_root / "self" / "stat").is_file():
        parser.error("--proc-root must expose procfs process identities")
    args.output.mkdir(parents=True, exist_ok=False)
    marker = uuid.uuid4().hex
    report = {
        "status": "invalid",
        "reservation": args.reservation,
        "devices": args.devices,
        "reserved": args.reserve,
        "command": command,
        "marker": marker,
        "poll_interval_s": 0.5,
        "proc_root": str(args.proc_root),
        "drain_timeout_s": args.drain_timeout,
    }
    process = None
    started = time.monotonic()
    stack = ExitStack()

    def interrupted(signum: int, frame: object) -> None:
        raise KeyboardInterrupt(f"signal {signum}")

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        args.lock_dir.mkdir(parents=True, exist_ok=True)
        for card in sorted(args.reserve, key=int):
            handle = stack.enter_context((args.lock_dir / f"npu-{card}.lock").open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ownership = Ownership(marker, args.proc_root, args.drain_timeout)
        env = os.environ | {
            "ASCEND_RT_VISIBLE_DEVICES": ",".join(args.devices),
            "AFD_E2E_DEVICES": ",".join(args.devices),
            "AFD_MEGA_RESERVED_RUN": marker,
        }
        with (
            (args.output / "command.log").open("w") as log,
            (args.output / "inventory.jsonl").open("w") as telemetry,
        ):

            def observe() -> dict:
                sample = snapshot(args.reserve, ownership)
                sample["elapsed_s"] = time.monotonic() - started
                report["last_snapshot"] = sample
                telemetry.write(json.dumps(sample) + "\n")
                telemetry.flush()
                if sample["errors"]:
                    raise RuntimeError("; ".join(sample["errors"]))
                return sample

            report["initial_inventory"] = observe()["inventory"]
            process = subprocess.Popen(
                command,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            drain_deadline = None
            while True:
                code = process.poll()
                if code is not None and drain_deadline is None:
                    drain_deadline = time.monotonic() + args.drain_timeout
                    report["returncode"] = code
                sample = observe()
                if code is not None:
                    if (
                        not any(sample["process_status"].values())
                        and not ownership.live_owned()
                    ):
                        report["final_inventory"] = sample["inventory"]
                        report["status"] = "passed" if code == 0 else "failed"
                        break
                    if (
                        drain_deadline is not None
                        and time.monotonic() >= drain_deadline
                    ):
                        raise RuntimeError("owned workers or NPU records did not drain")
                if time.monotonic() - started > args.timeout_seconds:
                    raise TimeoutError("qualification exceeded its reserved timeout")
                time.sleep(0.5)
    except (Exception, KeyboardInterrupt) as error:
        report["status"] = "invalid"
        report["error"] = f"{type(error).__name__}: {error}"
        if process is not None:
            terminate(process, marker)
    finally:
        stack.close()
        signal.signal(signal.SIGTERM, previous)
        report["elapsed_s"] = time.monotonic() - started
        (args.output / "reservation.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
