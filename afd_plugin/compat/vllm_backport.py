# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Apply upstream vLLM changes to an installed copy of the pinned vLLM release.

A backport is a directory under ``backports/`` with one patch per upstream pull
request and a manifest of file hashes. It is applied when an environment is
built, before vLLM is imported:

    python -m afd_plugin.compat.vllm_backport apply mistral5

This module uses only the standard library and never imports vLLM.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from enum import Enum
from pathlib import Path
from typing import Final, TypedDict

BACKPORTS_DIR: Final = Path(__file__).with_name("backports")


class FileHashes(TypedDict):
    """SHA-256 of a file on each side of the backport; None if it is absent."""

    before: str | None
    after: str | None


class PatchSource(TypedDict):
    file: str
    pull_request: str
    commit: str


class Manifest(TypedDict):
    vllm_version: str
    patches: list[PatchSource]
    files: dict[str, FileHashes]


class BackportState(Enum):
    APPLIED = "applied"
    NOT_APPLIED = "not applied"
    # Some file matches neither side: another vLLM version or a local edit.
    MISMATCH = "mismatch"


def available_backports() -> list[str]:
    return sorted(path.parent.name for path in BACKPORTS_DIR.glob("*/manifest.json"))


def load_manifest(name: str) -> Manifest:
    manifest: Manifest = json.loads(
        (BACKPORTS_DIR / name / "manifest.json").read_text()
    )
    return manifest


def installed_site_dir() -> Path:
    """Return the directory that holds the ``vllm`` package of this Python."""
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("vLLM is not installed in this Python environment")
    return Path(spec.submodule_search_locations[0]).parent


def _file_hash(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mismatches(site_dir: Path, files: dict[str, FileHashes], side: str) -> list[str]:
    return [
        path
        for path, hashes in files.items()
        if _file_hash(site_dir / path)
        != (hashes["after"] if side == "after" else hashes["before"])
    ]


def backport_state(name: str, site_dir: Path) -> BackportState:
    files = load_manifest(name)["files"]
    if not _mismatches(site_dir, files, "after"):
        return BackportState.APPLIED
    if not _mismatches(site_dir, files, "before"):
        return BackportState.NOT_APPLIED
    return BackportState.MISMATCH


def _switch(name: str, site_dir: Path, *, reverse: bool) -> None:
    """Move the installed files from one side of the backport to the other.

    The patches run on a temporary copy. The installation is written only after
    every resulting file matches the manifest.
    """
    manifest = load_manifest(name)
    files = manifest["files"]
    source, target = ("after", "before") if reverse else ("before", "after")
    if changed := _mismatches(site_dir, files, source):
        raise RuntimeError(
            f"{name}: vLLM in {site_dir} is not an unmodified "
            f"{manifest['vllm_version']} on the '{source}' side of the backport; "
            f"unexpected files: {', '.join(changed)}"
        )

    with tempfile.TemporaryDirectory() as temporary:
        staged = Path(temporary)
        for path in files:
            if (site_dir / path).is_file():
                (staged / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(site_dir / path, staged / path)
        patches = manifest["patches"]
        for patch in reversed(patches) if reverse else patches:
            command = ["patch", "-p1", "--batch", "--fuzz=0", "--silent"]
            if reverse:
                command.append("--reverse")
            with (BACKPORTS_DIR / name / patch["file"]).open("rb") as stream:
                subprocess.run(command, cwd=staged, stdin=stream, check=True)
        if changed := _mismatches(staged, files, target):
            raise RuntimeError(f"{name}: wrong patch result for {', '.join(changed)}")

        for path in files:
            if (staged / path).is_file():
                (site_dir / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(staged / path, site_dir / path)
            else:
                (site_dir / path).unlink()


def apply_backport(name: str, site_dir: Path) -> None:
    if backport_state(name, site_dir) is not BackportState.APPLIED:
        _switch(name, site_dir, reverse=False)


def revert_backport(name: str, site_dir: Path) -> None:
    if backport_state(name, site_dir) is not BackportState.NOT_APPLIED:
        _switch(name, site_dir, reverse=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("apply", "check", "revert"))
    parser.add_argument("name", choices=available_backports())
    parser.add_argument(
        "--site-dir",
        type=Path,
        help="directory holding the vllm package (default: this Python's vLLM)",
    )
    args = parser.parse_args(argv)
    site_dir = args.site_dir or installed_site_dir()
    if args.action == "apply":
        apply_backport(args.name, site_dir)
    elif args.action == "revert":
        revert_backport(args.name, site_dir)
    state = backport_state(args.name, site_dir)
    print(f"{args.name}: {state.value} ({site_dir / 'vllm'})")
    if args.action == "check":
        return 0 if state is BackportState.APPLIED else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
