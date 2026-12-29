# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Backports change only the vLLM files they were made for."""

from __future__ import annotations

import hashlib
import importlib.util
import json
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
        assert _tree(site_dir) == PATCHED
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


@pytest.mark.parametrize("name", vllm_backport.available_backports())
def test_backport_targets_the_pinned_release(name):
    assert vllm_backport.load_manifest(name)["vllm_version"] == TARGET_VLLM_VERSION


@pytest.mark.parametrize("name", vllm_backport.available_backports())
def test_backport_round_trips_on_the_installed_vllm(name, tmp_path):
    if importlib.util.find_spec("vllm") is None:
        pytest.skip("requires an installed vLLM")
    installed = vllm_backport.installed_site_dir()
    files = vllm_backport.load_manifest(name)["files"]
    for path in files:
        if (installed / path).is_file():
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(installed / path, tmp_path / path)

    vllm_backport.revert_backport(name, tmp_path)
    assert vllm_backport.backport_state(name, tmp_path) is BackportState.NOT_APPLIED
    vllm_backport.apply_backport(name, tmp_path)
    assert vllm_backport.backport_state(name, tmp_path) is BackportState.APPLIED
