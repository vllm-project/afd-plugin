# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Backports change only the vLLM files they were made for."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

from afd_plugin.compat import vllm_backport
from afd_plugin.compat.vllm import TARGET_VLLM_VERSION
from afd_plugin.compat.vllm_backport import BackportState

ORIGINAL = {"vllm/config.py": "a = 1\n"}
PATCHED = {"vllm/config.py": "a = 2\n", "vllm/models/new.py": "b = 1\n"}
PATCH = """\
diff --git a/vllm/config.py b/vllm/config.py
--- a/vllm/config.py
+++ b/vllm/config.py
@@ -1 +1 @@
-a = 1
+a = 2
diff --git a/vllm/models/new.py b/vllm/models/new.py
new file mode 100644
--- /dev/null
+++ b/vllm/models/new.py
@@ -0,0 +1 @@
+b = 1
"""


def _sha256(text: str | None) -> str | None:
    return None if text is None else hashlib.sha256(text.encode()).hexdigest()


def _tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): path.read_text()
        for path in root.rglob("*")
        if path.is_file()
    }


def _package(site_dir: Path) -> dict[str, str]:
    """The vLLM files, without the originals the tool keeps next to them."""
    return {
        path: text for path, text in _tree(site_dir).items() if path.startswith("vllm/")
    }


@pytest.fixture
def site_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install a one-file vLLM and a backport that edits it and adds a file."""
    backport = tmp_path / "backports" / "example"
    backport.mkdir(parents=True)
    (backport / "0001.patch").write_text(PATCH)
    (backport / "manifest.json").write_text(
        json.dumps(
            {
                "vllm_version": TARGET_VLLM_VERSION,
                "patches": [{"file": "0001.patch", "pull_request": "", "commit": ""}],
                "files": {
                    path: {
                        "before": _sha256(ORIGINAL.get(path)),
                        "after": _sha256(PATCHED[path]),
                    }
                    for path in PATCHED
                },
            }
        )
    )
    monkeypatch.setattr(vllm_backport, "BACKPORTS_DIR", backport.parent)
    site = tmp_path / "site"
    (site / "vllm").mkdir(parents=True)
    (site / "vllm/config.py").write_text(ORIGINAL["vllm/config.py"])
    return site


def test_apply_and_revert_round_trip(site_dir):
    for _ in range(2):  # The second pass checks that repeating is harmless.
        vllm_backport.apply_backport("example", site_dir)
        assert _package(site_dir) == PATCHED
    for _ in range(2):
        vllm_backport.revert_backport("example", site_dir)
        assert _tree(site_dir) == ORIGINAL


def test_unexpected_file_stops_before_any_write(site_dir):
    # Same context as the patch expects, so only the hash check can reject it.
    (site_dir / "vllm/config.py").write_text("a = 1\nlocal_edit = True\n")
    before = _tree(site_dir)

    with pytest.raises(RuntimeError, match="unexpected files: vllm/config.py"):
        vllm_backport.apply_backport("example", site_dir)
    assert _tree(site_dir) == before


def test_hardlinked_environment_is_not_changed(site_dir, tmp_path):
    other = tmp_path / "other"
    shutil.copytree(site_dir, other, copy_function=os.link)

    vllm_backport.apply_backport("example", site_dir)
    assert _tree(other) == ORIGINAL
    vllm_backport.revert_backport("example", site_dir)
    assert _tree(other) == ORIGINAL


@pytest.mark.parametrize("kind", ["directory", "dangling link", "linked parent"])
def test_occupied_destination_stops_before_any_write(site_dir, tmp_path, kind):
    new_file = site_dir / "vllm/models/new.py"
    outside = tmp_path / "outside"
    if kind == "directory":
        new_file.mkdir(parents=True)
    elif kind == "dangling link":
        new_file.parent.mkdir()
        new_file.symlink_to(outside)
    else:
        outside.mkdir()
        new_file.parent.symlink_to(outside)

    with pytest.raises(RuntimeError, match="is not a regular"):
        vllm_backport.apply_backport("example", site_dir)
    assert _tree(site_dir) == ORIGINAL
    assert not outside.exists() or not any(outside.iterdir())


@pytest.mark.parametrize("action", ["apply", "revert"])
@pytest.mark.parametrize("killed", [False, True], ids=["error", "killed"])
def test_failure_after_the_first_write(site_dir, monkeypatch, action, killed):
    """An error rolls back; after a kill, either command finishes the job."""
    if action == "revert":
        vllm_backport.apply_backport("example", site_dir)
    before = _package(site_dir)
    write = vllm_backport._write
    package_writes = 0

    def failing_write(root, path, content):
        nonlocal package_writes
        if root == site_dir and path.startswith("vllm/"):
            package_writes += 1
            # A killed process does not get to roll back either.
            if package_writes == 2 or (killed and package_writes > 2):
                raise OSError("disk full")
        write(root, path, content)

    run = getattr(vllm_backport, f"{action}_backport")
    with monkeypatch.context() as patched, pytest.raises(OSError, match="disk full"):
        patched.setattr(vllm_backport, "_write", failing_write)
        run("example", site_dir)

    if not killed:
        assert _package(site_dir) == before
        return
    assert vllm_backport.backport_state("example", site_dir) is BackportState.INCOMPLETE
    interrupted = shutil.copytree(site_dir, site_dir.with_name("interrupted"))
    vllm_backport.apply_backport("example", site_dir)
    assert _package(site_dir) == PATCHED
    vllm_backport.revert_backport("example", interrupted)
    assert _package(interrupted) == ORIGINAL


def test_reinstalled_vllm_can_be_patched_again(site_dir):
    vllm_backport.apply_backport("example", site_dir)
    # A wheel reinstall restores its own files and leaves the added one.
    (site_dir / "vllm/config.py").write_text(ORIGINAL["vllm/config.py"])

    assert vllm_backport.backport_state("example", site_dir) is BackportState.INCOMPLETE
    vllm_backport.apply_backport("example", site_dir)
    assert _package(site_dir) == PATCHED


@pytest.mark.parametrize("state", ["stock", "applied", "reinstalled"])
@pytest.mark.parametrize("linked", ["", "/example", "/example/vllm"])
def test_revert_never_deletes_outside_the_installation(
    site_dir, tmp_path, state, linked
):
    if state != "stock":
        vllm_backport.apply_backport("example", site_dir)
    if state == "reinstalled":
        (site_dir / "vllm/config.py").write_text(ORIGINAL["vllm/config.py"])
    link = site_dir / f"{vllm_backport.ORIGINALS_DIR}{linked}"
    outside = tmp_path / "outside"
    if link.exists():
        link.rename(outside)
    else:
        outside.mkdir()
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside)
    for extra in ("mine.txt", "example/mine.txt", "example/vllm/mine.txt"):
        (outside / extra).parent.mkdir(parents=True, exist_ok=True)
        (outside / extra).write_text("keep")
    external, package = _tree(outside), _package(site_dir)

    with pytest.raises(RuntimeError, match="is not a regular directory"):
        vllm_backport.revert_backport("example", site_dir)
    assert _tree(outside) == external
    assert _package(site_dir) == package


def test_revert_keeps_files_it_did_not_save(site_dir):
    vllm_backport.apply_backport("example", site_dir)
    mine = site_dir / vllm_backport.ORIGINALS_DIR / "example/mine.txt"
    mine.write_text("keep")
    vllm_backport.revert_backport("example", site_dir)
    assert _package(site_dir) == ORIGINAL
    assert mine.read_text() == "keep"
    mine.unlink()
    vllm_backport.revert_backport("example", site_dir)
    assert not (site_dir / vllm_backport.ORIGINALS_DIR).exists()


@pytest.mark.parametrize(
    ("build", "torch_cuda", "accepted"),
    [
        ("", "13.0", True),
        ("+cu129", "12.9", True),
        ("+precompiled", "13.0", True),
        ("", None, False),
        ("+cpu", "13.0", False),
        ("+rocm721", None, False),
        ("+empty", "13.0", False),
        ("+xpu", None, False),
    ],
)
def test_only_cuda_builds_are_accepted(
    site_dir, monkeypatch, build, torch_cuda, accepted
):
    monkeypatch.setattr(
        importlib.metadata, "version", lambda _: TARGET_VLLM_VERSION + build
    )
    monkeypatch.setattr(vllm_backport, "_torch_cuda_version", lambda: torch_cuda)
    if accepted:
        vllm_backport._check_environment("example")
        return
    with pytest.raises(RuntimeError, match="needs a CUDA build"):
        vllm_backport._check_environment("example")


@pytest.mark.parametrize(
    ("version", "npu", "message"),
    [("0.0.1", False, "needs vLLM"), (TARGET_VLLM_VERSION, True, "not NPU")],
)
def test_cli_rejects_other_environments(site_dir, monkeypatch, version, npu, message):
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(vllm_backport, "installed_site_dir", lambda: site_dir)
    monkeypatch.setattr(importlib.metadata, "version", lambda _: version)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda module: npu or None if module == "torch_npu" else find_spec(module),
    )
    with pytest.raises(RuntimeError, match=message):
        vllm_backport.main(["apply", "example"])
    assert _tree(site_dir) == ORIGINAL


@pytest.mark.parametrize("fails", [False, True])
def test_cli_revert_recommends_a_fresh_install(site_dir, monkeypatch, capsys, fails):
    vllm_backport.apply_backport("example", site_dir)
    monkeypatch.setattr(vllm_backport, "installed_site_dir", lambda: site_dir)
    if fails:
        (site_dir / "vllm/config.py").write_text("local_edit = True\n")
        with pytest.raises(RuntimeError, match="unexpected files"):
            vllm_backport.main(["revert", "example"])
    else:
        assert vllm_backport.main(["revert", "example"]) == 0
        assert _package(site_dir) == ORIGINAL
    assert vllm_backport.REVERT_WARNING in capsys.readouterr().err


@pytest.mark.parametrize("name", vllm_backport.available_backports())
def test_backport_targets_the_pinned_release(name):
    assert vllm_backport.load_manifest(name)["vllm_version"] == TARGET_VLLM_VERSION


@pytest.mark.parametrize("name", vllm_backport.available_backports())
def test_backport_round_trips_on_the_installed_vllm(name, tmp_path):
    if importlib.util.find_spec("vllm") is None:
        pytest.skip("requires an installed vLLM")
    installed = vllm_backport.installed_site_dir()
    files = vllm_backport.load_manifest(name)["files"]
    saved = f"{vllm_backport.ORIGINALS_DIR}/{name}"
    for path in [*files, *(f"{saved}/{path}" for path in files)]:
        if (installed / path).is_file():
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(installed / path, tmp_path / path)

    vllm_backport.revert_backport(name, tmp_path)
    assert vllm_backport.backport_state(name, tmp_path) is BackportState.NOT_APPLIED
    vllm_backport.apply_backport(name, tmp_path)
    assert vllm_backport.backport_state(name, tmp_path) is BackportState.APPLIED
