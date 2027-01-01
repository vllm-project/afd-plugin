# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Apply upstream vLLM changes to an installed copy of the pinned vLLM release.

A backport is a directory under ``backports/`` with one patch per upstream pull
request and a manifest of file hashes. Apply it to a CUDA environment while no
vLLM process uses it:

    python -m afd_plugin.compat.vllm_backport apply mistral5

``revert`` is best effort: always do a fresh vLLM install after it.

This module never imports vLLM. Only `apply` imports PyTorch, to check its build.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from enum import Enum
from pathlib import Path
from typing import Final, TypedDict

BACKPORTS_DIR: Final = Path(__file__).with_name("backports")
# Next to the vllm package: the original of every file a backport changed.
ORIGINALS_DIR: Final = ".afd_vllm_backport"
# CUDA wheels have no suffix for the default CUDA version, else +cuNNN.
CUDA_BUILD: Final = re.compile(r"(cu\d+|precompiled)?")
REVERT_WARNING: Final = (
    "WARNING: revert is a best-effort action. "
    "Always do a fresh vLLM install after a revert."
)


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
    # Every file matches one side, but not all the same one: an interrupted run,
    # or vLLM was reinstalled over the backport. Apply and revert both fix it.
    INCOMPLETE = "incomplete"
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


def _hash(content: bytes | None) -> str | None:
    return None if content is None else hashlib.sha256(content).hexdigest()


def _read(site_dir: Path, path: str) -> bytes | None:
    """Return a file's content, or None if the path is free.

    Links are rejected at every level because writing would leave the package.
    """
    target = site_dir
    parts = Path(path).parts
    for depth, part in enumerate(parts, start=1):
        target /= part
        try:
            mode = target.lstat().st_mode
        except FileNotFoundError:
            return None
        if depth < len(parts) and not stat.S_ISDIR(mode):
            raise RuntimeError(f"{target} is not a regular directory")
        if depth == len(parts) and not stat.S_ISREG(mode):
            raise RuntimeError(f"{target} is not a regular file")
    return target.read_bytes()


def _write(site_dir: Path, path: str, content: bytes | None) -> None:
    """Replace or delete one file in a single step.

    The new content gets its own inode: package managers hardlink files between
    environments, so writing in place would change the other environments too.
    """
    target = site_dir / path
    if content is None:
        target.unlink(missing_ok=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else 0o644
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=".afd-")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
        os.chmod(temporary, mode)
        os.replace(temporary, target)
    except BaseException:
        os.unlink(temporary)
        raise


def _read_all(
    site_dir: Path, files: Mapping[str, FileHashes]
) -> dict[str, bytes | None]:
    return {path: _read(site_dir, path) for path in files}


def _state(
    files: Mapping[str, FileHashes], contents: Mapping[str, bytes | None]
) -> BackportState:
    hashes = {path: _hash(content) for path, content in contents.items()}
    if all(hashes[path] == sides["after"] for path, sides in files.items()):
        return BackportState.APPLIED
    if all(hashes[path] == sides["before"] for path, sides in files.items()):
        return BackportState.NOT_APPLIED
    if all(hashes[path] in sides.values() for path, sides in files.items()):
        return BackportState.INCOMPLETE
    return BackportState.MISMATCH


def backport_state(name: str, site_dir: Path) -> BackportState:
    files = load_manifest(name)["files"]
    return _state(files, _read_all(site_dir, files))


def _originals(
    name: str, site_dir: Path, contents: Mapping[str, bytes | None]
) -> dict[str, bytes | None]:
    """Return every file as released, from the package or the saved originals."""
    manifest = load_manifest(name)
    originals: dict[str, bytes | None] = {}
    unexpected = []
    for path, sides in manifest["files"].items():
        content = contents[path]
        if _hash(content) not in sides.values():
            unexpected.append(path)
        elif sides["before"] is None:
            content = None
        elif _hash(content) != sides["before"]:
            content = _read(site_dir, f"{ORIGINALS_DIR}/{name}/{path}")
            if _hash(content) != sides["before"]:
                raise RuntimeError(
                    f"{name}: no saved original of {path}; reinstall vLLM "
                    f"{manifest['vllm_version']}"
                )
        originals[path] = content
    if unexpected:
        raise RuntimeError(
            f"{name}: vLLM in {site_dir} is not an unmodified "
            f"{manifest['vllm_version']}; unexpected files: {', '.join(unexpected)}"
        )
    return originals


def _saved_originals(name: str, site_dir: Path) -> list[str]:
    """Return the saved originals this tool wrote; `_read` rejects links."""
    saved = {
        f"{ORIGINALS_DIR}/{name}/{path}": sides["before"]
        for path, sides in load_manifest(name)["files"].items()
        if sides["before"] is not None
    }
    return [
        path for path, before in saved.items() if _hash(_read(site_dir, path)) == before
    ]


def _remove_originals(name: str, site_dir: Path) -> None:
    """Delete only the saved originals, then the directories left empty."""
    for path in _saved_originals(name, site_dir):
        _write(site_dir, path, None)
    parents = {
        parent
        for path in load_manifest(name)["files"]
        for parent in Path(ORIGINALS_DIR, name, path).parents
        if parent != Path(".")
    }
    for parent in sorted(parents, key=lambda item: len(item.parts), reverse=True):
        with suppress(OSError):  # Missing, or holds a file that is not ours.
            (site_dir / parent).rmdir()


def _patched(
    name: str, originals: Mapping[str, bytes | None]
) -> dict[str, bytes | None]:
    """Run the patches on a temporary copy and return the checked result."""
    manifest = load_manifest(name)
    with tempfile.TemporaryDirectory() as temporary:
        staged = Path(temporary)
        for path, content in originals.items():
            if content is not None:
                _write(staged, path, content)
        for patch in manifest["patches"]:
            with (BACKPORTS_DIR / name / patch["file"]).open("rb") as stream:
                subprocess.run(
                    ["patch", "-p1", "--batch", "--fuzz=0", "--silent"],
                    cwd=staged,
                    stdin=stream,
                    check=True,
                )
        result = _read_all(staged, manifest["files"])
    if _state(manifest["files"], result) is not BackportState.APPLIED:
        raise RuntimeError(f"{name}: the patches gave an unexpected result")
    return result


def _install(
    site_dir: Path,
    current: Mapping[str, bytes | None],
    wanted: Mapping[str, bytes | None],
) -> None:
    """Write the changed files, and put the current ones back on any failure."""
    if any(_read(site_dir, path) != content for path, content in current.items()):
        raise RuntimeError(f"vLLM in {site_dir} changed during the operation")
    changed = [path for path in wanted if wanted[path] != current[path]]
    try:
        for path in changed:
            _write(site_dir, path, wanted[path])
    except BaseException:
        for path in changed:
            _write(site_dir, path, current[path])
        raise


@contextmanager
def _locked(site_dir: Path) -> Iterator[None]:
    """Let one process at a time change this installation."""
    descriptor = os.open(site_dir, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def apply_backport(name: str, site_dir: Path) -> None:
    files = load_manifest(name)["files"]
    with _locked(site_dir):
        current = _read_all(site_dir, files)
        if _state(files, current) is BackportState.APPLIED:
            return
        originals = _originals(name, site_dir, current)
        wanted = _patched(name, originals)
        # Saved first, so that a killed run can still be completed or reverted.
        for path, content in originals.items():
            saved = f"{ORIGINALS_DIR}/{name}/{path}"
            if content is not None and _read(site_dir, saved) != content:
                _write(site_dir, saved, content)
        _install(site_dir, current, wanted)


def revert_backport(name: str, site_dir: Path) -> None:
    files = load_manifest(name)["files"]
    with _locked(site_dir):
        current = _read_all(site_dir, files)
        _saved_originals(name, site_dir)  # Reject links before any write.
        if _state(files, current) is not BackportState.NOT_APPLIED:
            _install(site_dir, current, _originals(name, site_dir, current))
        _remove_originals(name, site_dir)


def _torch_cuda_version() -> str | None:
    """Return the CUDA version PyTorch was built for, without using a GPU."""
    import torch

    return torch.version.cuda


def _check_environment(name: str) -> None:
    """Accept only the CUDA build of the release the backport was made for."""
    if importlib.util.find_spec("torch_npu") is not None:
        raise RuntimeError(f"{name}: backports are for CUDA environments, not NPU")
    expected = load_manifest(name)["vllm_version"]
    installed = importlib.metadata.version("vllm")
    release, _, build = installed.partition("+")
    if release != expected:
        raise RuntimeError(f"{name}: needs vLLM {expected}, found {installed}")
    if not CUDA_BUILD.fullmatch(build) or _torch_cuda_version() is None:
        raise RuntimeError(f"{name}: needs a CUDA build of vLLM, found {installed}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("apply", "check", "revert"))
    parser.add_argument("name", choices=available_backports())
    args = parser.parse_args(argv)
    site_dir = installed_site_dir()
    wanted = BackportState.APPLIED
    if args.action == "apply":
        _check_environment(args.name)
        apply_backport(args.name, site_dir)
    elif args.action == "revert":
        # Printed first, so that it also shows if the revert fails.
        print(REVERT_WARNING, file=sys.stderr)
        revert_backport(args.name, site_dir)
        wanted = BackportState.NOT_APPLIED
    state = backport_state(args.name, site_dir)
    print(f"{args.name}: {state.value} ({site_dir / 'vllm'})")
    return 0 if state is wanted else 1


if __name__ == "__main__":
    sys.exit(main())
