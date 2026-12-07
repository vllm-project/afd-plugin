# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU-only contract checks for repository documentation and design metadata."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from tools.pre_commit import check_docs


def _write(root: Path, rel_path: str, content: str) -> None:
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _module_frontmatter(
    *,
    status: str = "draft",
    owners: tuple[str, ...] = ("@alice",),
    primary: tuple[str, ...] = ("afd_plugin/mod.py",),
    validation: tuple[str, ...] = ("tests/unit/test_mod.py",),
) -> str:
    owners_block = "\n".join(f'  - "{o}"' for o in owners)
    primary_val = (
        " []" if not primary else "\n" + "\n".join(f'  - "{p}"' for p in primary)
    )
    val_val = (
        " []" if not validation else "\n" + "\n".join(f'  - "{v}"' for v in validation)
    )
    return (
        "---\n"
        "title: Sample module\n"
        "kind: module\n"
        f"status: {status}\n"
        "owners:\n"
        f"{owners_block}\n"
        f"primary_code_paths:{primary_val}\n"
        "related_code_paths: []\n"
        "depends_on: []\n"
        f"validation_paths:{val_val}\n"
        "upstream_refs:\n"
        '  - "vLLM 0.34.0"\n'
        "verified_platform_refs:\n"
        '  - "CPU unit"\n'
        "last_reviewed: 2026-12-07\n"
        "---\n\n"
    )


def test_markdown_links_and_anchors_are_valid() -> None:
    assert check_docs.check_markdown_links() == []


def test_non_hidden_docs_are_reachable_from_readme_with_h1() -> None:
    assert check_docs.check_doc_navigation_and_headings() == []


def test_design_docs_have_valid_frontmatter_and_status_discipline() -> None:
    assert check_docs.check_design_frontmatter_and_status() == []


def test_module_design_ownership_covers_production_tree_and_matches_index() -> None:
    assert check_docs.check_module_ownership() == []


def test_module_design_validation_paths_exist_and_cover_unit_tests() -> None:
    assert check_docs.check_validation_paths() == []


def test_module_design_owners_align_with_codeowners() -> None:
    assert check_docs.check_codeowners_alignment() == []


def test_check_markdown_links_detects_broken_link_and_anchor(tmp_path: Path) -> None:
    _write(tmp_path, "README.md", "# Root\n\n[ok](a.md#missing)\n[bad](gone.md)\n")
    _write(tmp_path, "a.md", "# Real heading\n")
    errors = check_docs.check_markdown_links(tmp_path)
    assert any("broken anchor 'a.md#missing'" in err for err in errors)
    assert any("broken link 'gone.md'" in err for err in errors)


def test_check_navigation_detects_orphan_and_missing_h1(tmp_path: Path) -> None:
    _write(tmp_path, "README.md", "# Root\n")
    _write(tmp_path, "docs/orphan.md", "## Not an H1\n")
    errors = check_docs.check_doc_navigation_and_headings(tmp_path)
    assert any("docs/orphan.md: missing top-level H1" in err for err in errors)
    assert any("docs/orphan.md: not reachable from README.md" in err for err in errors)


def test_check_design_contracts_detect_draft_rfc_and_codeowners_gap(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "afd_plugin/mod.py", "")
    _write(tmp_path, "afd_plugin/unowned.py", "")
    _write(tmp_path, "tests/unit/test_mod.py", "")
    _write(tmp_path, "tests/unit/test_uncovered.py", "")
    _write(tmp_path, ".github/CODEOWNERS", "* @alice\n/afd_plugin/ @alice @bob\n")
    _write(
        tmp_path,
        "docs/design/module/index.md",
        _module_frontmatter(status="normative", primary=(), validation=())
        + "# Index\n\n| [Mod](mod.md) | `afd_plugin/mod.py` |\n",
    )
    _write(
        tmp_path,
        "docs/design/module/mod.md",
        _module_frontmatter(status="draft", owners=("@alice",))
        + "# Mod\n\nThis draft MUST fail RFC check.\n",
    )

    assert any(
        "RFC contract keywords" in err
        for err in check_docs.check_design_frontmatter_and_status(tmp_path)
    )
    assert any(
        "afd_plugin/unowned.py: production file has no primary_code_paths owner" in err
        for err in check_docs.check_module_ownership(tmp_path)
    )
    assert any(
        "tests/unit/test_uncovered.py: unit test not covered" in err
        for err in check_docs.check_validation_paths(tmp_path)
    )
    assert any(
        "missing CODEOWNERS owner @bob" in err
        for err in check_docs.check_codeowners_alignment(tmp_path)
    )


def test_git_ls_files_preserves_special_filenames_and_respects_gitignore(
    tmp_path: Path,
) -> None:
    if shutil.which("git") is None:
        pytest.skip("git executable not available")

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    special_doc = "docs/guide \u00e9t\u00e9.md"
    leading_space_doc = " leading.md"
    _write(tmp_path, ".gitignore", "ignored_dir/\n")
    _write(tmp_path, "README.md", "# Root\n")
    _write(tmp_path, special_doc, "# Special\n\n[broken](missing.md)\n")
    _write(tmp_path, leading_space_doc, "# Leading\n\n[broken](absent.md)\n")
    _write(tmp_path, "docs/untracked.md", "# Untracked\n")
    _write(tmp_path, "ignored_dir/ignored.md", "# Ignored\n\n[broken](nope.md)\n")
    subprocess.run(
        ["git", "add", "--", ".gitignore", "README.md", special_doc, leading_space_doc],
        cwd=tmp_path,
        check=True,
    )

    errors = check_docs.check_markdown_links(tmp_path)
    assert any(f"{special_doc}: broken link 'missing.md'" in err for err in errors)
    assert any(f"{leading_space_doc}: broken link 'absent.md'" in err for err in errors)
    assert not any("ignored_dir/ignored.md" in err for err in errors)
    assert any(
        "docs/untracked.md: not reachable from README.md" in err
        for err in check_docs.check_doc_navigation_and_headings(tmp_path)
    )
