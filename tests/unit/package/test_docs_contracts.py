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
    primary: tuple[str, ...] | str = ("afd_plugin/mod.py",),
    validation: tuple[str, ...] | str = ("tests/unit/test_mod.py",),
    title: str = "Sample module",
    last_reviewed: str = "2026-12-07",
    extra_lines: str = "",
) -> str:
    owners_block = "\n".join(f'  - "{o}"' for o in owners)
    if isinstance(primary, str):
        primary_val = f" {primary}" if primary else ""
    elif not primary:
        primary_val = " []"
    else:
        primary_val = "\n" + "\n".join(f'  - "{p}"' for p in primary)
    if isinstance(validation, str):
        val_val = f" {validation}" if validation else ""
    elif not validation:
        val_val = " []"
    else:
        val_val = "\n" + "\n".join(f'  - "{v}"' for v in validation)
    return (
        "---\n"
        f"title: {title}\n"
        "kind: module\n"
        f"status: {status}\n"
        "owners:\n"
        f"{owners_block}\n"
        f"primary_code_paths:{primary_val}\n"
        "related_code_paths: []  # inline comment allowed\n"
        "depends_on: []\n"
        f"validation_paths:{val_val}\n"
        "upstream_refs:\n"
        '  - "vLLM 0.36.0"\n'
        "verified_platform_refs:\n"
        '  - "CPU unit"\n'
        f"last_reviewed: {last_reviewed}\n"
        f"{extra_lines}"
        "---\n\n"
    )


def _pipeline_yaml(commands: tuple[str, ...], *, extra_step_lines: str = "") -> str:
    body = "\n".join(f"      - {cmd}" for cmd in commands)
    return f"steps:\n  - label: E2E\n{extra_step_lines}    commands:\n{body}\n"


def _write_ci_e2e_fixture(
    root: Path,
    *,
    ready_yaml: str,
    merge_yaml: str,
    weekly_yaml: str,
    readme_text: str,
    test_files: tuple[str, ...] = ("tests/e2e/models/demo/test_demo.py",),
) -> None:
    for rel in test_files:
        _write(root, rel, "")
    _write(root, ".buildkite/cuda/test-ready.yml", ready_yaml)
    _write(root, ".buildkite/cuda/test-merge.yml", merge_yaml)
    _write(root, ".buildkite/cuda/test-weekly.yml", weekly_yaml)
    _write(root, "tests/e2e/README.md", readme_text)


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


def test_top_level_backend_guides_are_linked_in_docs_readme() -> None:
    assert check_docs.check_top_level_guide_visibility() == []


def test_compat_patch_modules_are_linked_in_compatibility_doc() -> None:
    assert check_docs.check_patch_inventory() == []


def test_code_doc_references_resolve_to_existing_docs_and_anchors() -> None:
    assert check_docs.check_code_doc_references() == []


def test_ci_e2e_node_ids_stay_in_sync_across_buildkite_and_readme() -> None:
    assert check_docs.check_ci_e2e_node_id_parity() == []


def test_check_markdown_links_detects_broken_and_commented_anchors(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "README.md",
        "# Root\n\n[ok](a.md#missing)\n[hidden](a.md#commented)\n[bad](gone.md)\n",
    )
    _write(tmp_path, "a.md", "# Real heading\n\n<!--\n## Commented\n-->\n")
    errors = check_docs.check_markdown_links(tmp_path)
    assert any("broken anchor 'a.md#missing'" in err for err in errors)
    assert any("broken anchor 'a.md#commented'" in err for err in errors)
    assert any("broken link 'gone.md'" in err for err in errors)


def test_check_navigation_rejects_fake_html_links_and_accepts_single_quoted_anchor(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "README.md",
        "# Root\n\n"
        "<a href='docs/valid_html.md'>Valid</a>\n"
        '<span data-href="docs/data_href.md">Fake</span>\n'
        '<a-link href="docs/custom_tag.md">Fake</a-link>\n'
        """<a title='see href="docs/title_attr.md"'>Fake</a>\n""",
    )
    _write(tmp_path, "docs/valid_html.md", "# Valid HTML link\n")
    _write(tmp_path, "docs/data_href.md", "# Data href\n")
    _write(tmp_path, "docs/custom_tag.md", "# Custom tag\n")
    _write(tmp_path, "docs/title_attr.md", "# Title attr\n")
    _write(tmp_path, "docs/orphan.md", "## Not an H1\n")

    errors = check_docs.check_doc_navigation_and_headings(tmp_path)
    assert any("docs/orphan.md: missing top-level H1" in err for err in errors)
    assert any("docs/orphan.md: not reachable from README.md" in err for err in errors)
    assert any("docs/data_href.md: not reachable" in err for err in errors)
    assert any("docs/custom_tag.md: not reachable" in err for err in errors)
    assert any("docs/title_attr.md: not reachable" in err for err in errors)
    assert not any("docs/valid_html.md" in err for err in errors)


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


def test_check_normative_rfc_keywords_handles_code_spans_escapes_and_headings(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "docs/design/module/index.md",
        _module_frontmatter(status="normative", primary=(), validation=())
        + "# Index\n\n"
        "Outside invariants MUST fail.\n\n"
        "An author `<!--` MUST end with `-->`.\n\n"
        "See `a\nb`. Clients MUST use `c`.\n\n"
        "Escaped \\`MUST\\` stays visible.\n\n"
        "<!--\n```\n-->\n\n"
        "After commented fence MUST fail.\n\n"
        "Multiline code `x\nMUST stay masked\ny` ends here.\n\n"
        "## Workers MUST preserve ordering\n\n"
        "## Governance invariants\n\n"
        "- `INDEX-INV-001`: Inside invariant MUST pass.\n"
        "  Continuation SHOULD also pass.\n"
        "  * Unrelated indented bullet SHOULD fail.\n",
    )

    errors = check_docs.check_design_frontmatter_and_status(tmp_path)
    assert len(errors) == 7
    assert any("Outside invariants MUST fail." in err for err in errors)
    assert any("An author `<!--` MUST end with `-->`." in err for err in errors)
    assert any("Clients MUST use `c`." in err for err in errors)
    assert any(repr("Escaped \\`MUST\\` stays visible.") in err for err in errors)
    assert any("After commented fence MUST fail." in err for err in errors)
    assert any("Workers MUST preserve ordering" in err for err in errors)
    assert any("Unrelated indented bullet SHOULD fail." in err for err in errors)
    assert not any("MUST stay masked" in err for err in errors)
    assert not any("INDEX-INV-001" in err for err in errors)
    assert not any("Continuation SHOULD also pass." in err for err in errors)


def test_check_normative_rfc_keywords_rejects_indented_heading_after_invariant(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "docs/design/module/index.md",
        _module_frontmatter(status="normative", primary=(), validation=())
        + "# Index\n\n"
        "## Governance invariants\n\n"
        "- `INDEX-INV-001`: Valid invariant MUST pass.\n"
        " ### Indented heading MUST fail\n",
    )

    errors = check_docs.check_design_frontmatter_and_status(tmp_path)
    assert any("Indented heading MUST fail" in err for err in errors)
    assert not any("INDEX-INV-001" in err for err in errors)


def test_check_design_frontmatter_ignores_frontmatter_comment_links_for_backend_docs(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "docs/design/module/index.md",
        _module_frontmatter(
            status="normative",
            primary=(),
            validation=(),
            extra_lines="# [Hidden](../gpu/deep.md)\n",
        )
        + "# Index\n",
    )
    _write(
        tmp_path,
        "docs/design/gpu/deep.md",
        _module_frontmatter(status="draft", primary=(), validation=()).replace(
            "kind: module", "kind: design"
        )
        + "# Deep\n\nEscaped \\`SHOULD\\` fails draft too.\n",
    )

    errors = check_docs.check_design_frontmatter_and_status(tmp_path)
    assert any("not linked from docs/design/module/index.md" in err for err in errors)
    assert any("draft doc uses RFC contract keywords" in err for err in errors)


def test_check_index_validation_paths_enforces_rules_without_covering_unit_tests(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "afd_plugin/mod.py", "")
    _write(tmp_path, "tests/unit/test_mod.py", "")
    _write(
        tmp_path,
        "docs/design/module/index.md",
        _module_frontmatter(
            status="normative",
            primary=(),
            validation='["tests/unit/test_mod.py", "tests/unit/missing.py", '
            '"tests/unit/missing.py", "tests/unit/** ",]',
        )
        + "# Index\n",
    )
    _write(
        tmp_path,
        "docs/design/module/mod.md",
        _module_frontmatter(status="draft", validation=()) + "# Mod\n",
    )

    errors = check_docs.check_validation_paths(tmp_path)
    assert any(
        "docs/design/module/index.md: dead validation_paths pattern "
        "'tests/unit/missing.py'" in err
        for err in errors
    )
    assert any(
        "docs/design/module/index.md: duplicate validation_paths entry "
        "'tests/unit/missing.py'" in err
        for err in errors
    )
    assert any(
        "docs/design/module/index.md: dead validation_paths pattern "
        "'tests/unit/** '" in err
        for err in errors
    )
    assert any("tests/unit/test_mod.py: unit test not covered" in err for err in errors)


@pytest.mark.parametrize(
    ("primary", "title", "validation", "last_reviewed", "extra_lines", "expected"),
    [
        ("", "Sample", (), "2026-12-07", "", "key 'primary_code_paths' must be a list"),
        ((), "{x: y}", (), "2026-12-07", "", "key 'title' must be a string scalar"),
        ((), "Sample", "tests/unit/a.py", "2026-12-07", "", "'validation_paths'"),
        ((), "Sample", (), "2026-12-07", 'validation_paths: ["a.py"]\n', "duplicate"),
        ((), "Sample", (), "2026-12-07", 'extra_bad: "unterminated\n', "invalid YAML"),
        ((), "Sample", (), "2027-02-30", "", "invalid last_reviewed date"),
        ((), "Sample", (), '"2027-01-01\\n"', "", "invalid last_reviewed date"),
    ],
)
def test_check_design_frontmatter_rejects_invalid_yaml_types_and_dates(
    tmp_path: Path,
    primary: tuple[str, ...] | str,
    title: str,
    validation: tuple[str, ...] | str,
    last_reviewed: str,
    extra_lines: str,
    expected: str,
) -> None:
    _write(
        tmp_path,
        "docs/design/module/index.md",
        _module_frontmatter(
            status="normative",
            primary=primary,
            title=title,
            validation=validation,
            last_reviewed=last_reviewed,
            extra_lines=extra_lines,
        )
        + "# Index\n",
    )

    errors = check_docs.check_design_frontmatter_and_status(tmp_path)
    assert any(expected in err for err in errors)


def test_check_top_level_guides_ignores_html_comments_images_and_fake_tags(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "docs/README.md",
        "# Docs\n\n"
        "[Shown](gpu/SHOWN.md)\n"
        "\\[Escaped](npu/ESCAPED.md)\n"
        "[Phantom](npu/PHANTOM.md\\) (example)\n"
        "<!-- [Commented](npu/COMMENTED.md) -->\n"
        "![Image](npu/IMAGE_ONLY.md)\n"
        '<span data-href="npu/DATA_HREF.md">Not a link</span>\n'
        '<a-link href="npu/CUSTOM_TAG.md">Not a link</a-link>\n',
    )
    _write(tmp_path, "docs/gpu/SHOWN.md", "# Shown\n")
    _write(tmp_path, "docs/npu/ESCAPED.md", "# Escaped\n")
    _write(tmp_path, "docs/npu/PHANTOM.md", "# Phantom\n")
    _write(tmp_path, "docs/npu/COMMENTED.md", "# Commented\n")
    _write(tmp_path, "docs/npu/IMAGE_ONLY.md", "# Image Only\n")
    _write(tmp_path, "docs/npu/DATA_HREF.md", "# Data Href\n")
    _write(tmp_path, "docs/npu/CUSTOM_TAG.md", "# Custom Tag\n")

    errors = check_docs.check_top_level_guide_visibility(tmp_path)
    assert any("docs/npu/ESCAPED.md" in err for err in errors)
    assert any("docs/npu/PHANTOM.md" in err for err in errors)
    assert any("docs/npu/COMMENTED.md" in err for err in errors)
    assert any("docs/npu/IMAGE_ONLY.md" in err for err in errors)
    assert any("docs/npu/DATA_HREF.md" in err for err in errors)
    assert any("docs/npu/CUSTOM_TAG.md" in err for err in errors)
    assert not any("docs/gpu/SHOWN.md" in err for err in errors)


def test_check_patch_inventory_ignores_html_comments_and_flags_missing_patch(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "docs/design/module/compatibility_and_patches.md",
        "# Patches\n\n"
        "[ok](../../../afd_plugin/compat/patches/ok.py)\n"
        "<!-- [hidden](../../../afd_plugin/compat/patches/npu/hidden.py) -->\n",
    )
    _write(tmp_path, "afd_plugin/compat/patches/__init__.py", "")
    _write(tmp_path, "afd_plugin/compat/patches/ok.py", "")
    _write(tmp_path, "afd_plugin/compat/patches/npu/hidden.py", "")

    errors = check_docs.check_patch_inventory(tmp_path)
    assert any("afd_plugin/compat/patches/npu/hidden.py" in err for err in errors)
    assert not any("afd_plugin/compat/patches/ok.py" in err for err in errors)


def test_check_code_doc_references_validates_github_slugs_comments_and_fragments(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "docs/gpu/GUIDE.md",
        "# Guide\n\n"
        "## Graph + DBO\n\n"
        "## `--moe-backend`\n\n"
        "## Modes\n\n"
        "<!--\n## Commented Heading\n-->\n",
    )
    _write(
        tmp_path,
        "afd_plugin/mod.py",
        '"""See docs/gpu/GUIDE.md#graph--dbo, docs/gpu/GUIDE.md#--moe-backend, '
        "docs/gpu/GUIDE.md#modes. Broken: docs/gpu/GUIDE.md#modes.v2, "
        "docs/gpu/GUIDE.md#modes,v2, and docs/gpu/GUIDE.md#commented-heading." + "\n",
    )
    _write(tmp_path, "csrc/npu/op.cpp", "// See docs/npu/GONE.md for layout.\n")

    errors = check_docs.check_code_doc_references(tmp_path)
    assert any(
        "broken code doc anchor 'docs/gpu/GUIDE.md#modes.v2'" in err for err in errors
    )
    assert any(
        "broken code doc anchor 'docs/gpu/GUIDE.md#modes,v2'" in err for err in errors
    )
    assert any(
        "broken code doc anchor 'docs/gpu/GUIDE.md#commented-heading'" in err
        for err in errors
    )
    assert any("broken code doc reference 'docs/npu/GONE.md'" in err for err in errors)
    assert not any("graph--dbo" in err for err in errors)
    assert not any("--moe-backend" in err for err in errors)
    assert not any("#modes'" in err for err in errors)


def test_check_ci_e2e_node_id_parity_accepts_merge_keys_class_unparam_and_inline_code(
    tmp_path: Path,
) -> None:
    node_param = "tests/e2e/models/demo/test_demo.py::test_pr[a]"
    node_unparam = "tests/e2e/models/demo/test_demo.py::test_smoke"
    node_cls = "tests/e2e/models/demo/test_demo.py::TestSuite::test_weekly"

    ready = (
        "defaults: &defaults\n"
        "  timeout_in_minutes: 60\n"
        "gpu: &gpu\n"
        "  <<: *defaults\n"
        "  timeout_in_minutes: 80\n"
        "steps:\n"
        "  - label: Unit\n"
        "    commands:\n"
        "      - \"pytest -sv -m 'not gpu' --ignore=tests/e2e/models/ tests/unit\"\n"
        "  - label: E2E\n"
        "    <<: *gpu\n"
        "    commands:\n"
        f'      - "pytest -sv {node_param} {node_unparam}"\n'
    )
    weekly = _pipeline_yaml((f'"pytest -sv {node_cls}"',))
    readme = (
        "# E2E\n\n"
        "## PR and merge gates\n\n"
        "```bash\n"
        "export AFD_E2E_BACKEND\n"
        "AFD_E2E_BACKEND=gpu\n"
        f'python -m pytest -q -s "{node_param}" "{node_unparam}"\n'
        "```\n\n"
        "Note multiline `inline\n<!--` before the next heading.\n\n"
        "### Weekly GSM8K\n\n"
        "```bash\n"
        "export AFD_E2E_BACKEND=gpu\n"
        f'python -m pytest -q -s "{node_cls}"\n'
        "```\n"
    )
    _write_ci_e2e_fixture(
        tmp_path,
        ready_yaml=ready,
        merge_yaml=ready,
        weekly_yaml=weekly,
        readme_text=readme,
    )

    assert check_docs.check_ci_e2e_node_id_parity(tmp_path) == []


def _build_ci_e2e_mutation_files(
    mutation: str,
) -> tuple[str, str, str, str]:
    node_a = "tests/e2e/models/demo/test_demo.py::test_pr[a]"
    node_b = "tests/e2e/models/demo/test_demo.py::test_pr[b]"
    node_missing = "tests/e2e/models/demo/test_missing.py::test_smoke"
    node_cls = "tests/e2e/models/demo/test_demo.py::TestSuite::test_weekly"
    node_cls_other = "tests/e2e/models/demo/test_demo.py::TestSuite::test_other"

    ready_cmd = f'>-\n        pytest -sv\n        "{node_a}"\n        "{node_b}"'
    merge_cmds: tuple[str, ...] = (ready_cmd,)
    merge_extra = ""
    merge_top_env = ""
    weekly_cmd = f'"pytest -sv {node_cls}"'
    pr_env_line = "export AFD_E2E_BACKEND=gpu"
    pr_readme_cmd = f'python -m pytest -q -s \\\n  "{node_a}" \\\n  "{node_b}"'
    weekly_readme_cmd = f'python -m pytest -q -s "{node_cls}"'

    if mutation == "folded_comment":
        merge_cmds = (
            f'>-\n        pytest -sv\n        "{node_a}" # Control\n        "{node_b}"',
        )
    elif mutation == "deselect_flag":
        merge_cmds = (
            f'>-\n        pytest -sv\n        "{node_a}"\n'
            f'        --deselect "{node_b}"',
        )
    elif mutation == "deselect_prefix":
        merge_cmds = (
            f'>-\n        pytest -sv\n        "{node_a}"\n        "{node_b}"\n'
            '        --deselect="tests/e2e/models/"',
        )
    elif mutation == "bare_r_flag":
        merge_cmds = (f'"pytest -sv -r {node_a} {node_b}"',)
    elif mutation == "o_addopts":
        merge_cmds = (f"\"pytest -sv -o 'addopts=-k a' {node_a} {node_b}\"",)
    elif mutation == "pytest_addopts_env":
        merge_cmds = (f"\"PYTEST_ADDOPTS='-k a' pytest -sv {node_a} {node_b}\"",)
    elif mutation == "step_export_pytest_addopts":
        merge_cmds = ("\"export PYTEST_ADDOPTS='-k a'\"", ready_cmd)
    elif mutation == "yaml_env_pytest_addopts":
        merge_top_env = "env:\n  PYTEST_ADDOPTS: '-k a'\n"
    elif mutation == "or_gated_pytest":
        merge_cmds = (f'"true || pytest -sv {node_a} {node_b}"',)
    elif mutation == "trailing_or_true":
        merge_cmds = (f'"pytest -sv {node_a} {node_b} || true"',)
    elif mutation == "multiline_or_pytest":
        merge_cmds = (f"|\n        true ||\n          pytest -sv {node_a} {node_b}",)
    elif mutation == "python_version_flag":
        merge_cmds = (f'"python -V -m pytest -sv {node_a} {node_b}"',)
    elif mutation == "export_unexport":
        pr_env_line = "export AFD_E2E_BACKEND=gpu\nexport -n AFD_E2E_BACKEND"
    elif mutation == "recursive_yaml_merge":
        merge_extra = "    <<: &self_ref\n      <<: *self_ref\n"
    elif mutation == "allowed_value_flag_consumes_node":
        merge_cmds = (f'"pytest -sv --basetemp {node_a} {node_b}"',)
    elif mutation == "k_filter":
        merge_cmds = (f"\"pytest -sv -k 'not b' {node_a} {node_b}\"",)
    elif mutation == "unknown_value_flag":
        merge_cmds = (f'"pytest -sv --junit-prefix {node_a} {node_b}"',)
    elif mutation == "collect_only":
        merge_cmds = (f'"pytest -sv --collect-only {node_a} {node_b}"',)
    elif mutation == "inline_merge_dup_key":
        merge_extra = "    <<: {skip: true, skip: false, timeout_in_minutes: 80}\n"
    elif mutation == "echo_semicolon":
        merge_cmds = (f"\"echo ';' pytest -sv {node_a} {node_b}\"",)
    elif mutation == "heredoc_pytest":
        merge_cmds = (
            f"|\n        cat <<EOF\n        pytest -sv {node_a} {node_b}\n        EOF",
        )
    elif mutation == "skip_true_step":
        merge_extra = "    skip: true\n"
    elif mutation == "echo_in_yaml":
        merge_cmds = (f'"echo -sv {node_a} {node_b}"',)
    elif mutation == "echo_in_readme":
        pr_readme_cmd = f'echo pytest -q -s "{node_a}" "{node_b}"'
    elif mutation == "commented_readme":
        pr_readme_cmd = f'python -m pytest -q -s \\\n  "{node_a}" \\\n  # "{node_b}"'
    elif mutation == "commented_gpu_env":
        pr_env_line = "# export AFD_E2E_BACKEND=gpu"
    elif mutation == "unexported_gpu_env":
        pr_env_line = "AFD_E2E_BACKEND=gpu"
    elif mutation == "env_unset_gpu":
        pr_readme_cmd = (
            f'env -u AFD_E2E_BACKEND python -m pytest -q -s "{node_a}" "{node_b}"'
        )
    elif mutation == "npu_env_with_gpu_comment":
        pr_env_line = "export AFD_E2E_BACKEND=npu # AFD_E2E_BACKEND=gpu"
    elif mutation == "missing_unparam_file":
        ready_cmd = f'"pytest -sv {node_a} {node_missing}"'
        merge_cmds = (ready_cmd,)
        pr_readme_cmd = f'python -m pytest -q -s "{node_a}" "{node_missing}"'
    elif mutation == "class_selector_drift":
        weekly_readme_cmd = f'python -m pytest -q -s "{node_cls_other}"'

    pr_block = f"```bash\n{pr_env_line}\n{pr_readme_cmd}\n```"
    weekly_block = f"```bash\n{weekly_readme_cmd}\n```"
    if mutation == "html_commented_pr_block":
        pr_block = f"<!--\n{pr_block}\n-->"
    elif mutation == "html_commented_weekly_block":
        weekly_block = f"<!--\n{weekly_block}\n-->"

    readme_text = (
        "# E2E\n\n"
        "## PR and merge gates\n\n"
        f"{pr_block}\n\n"
        "### Weekly GSM8K\n\n"
        f"{weekly_block}\n"
    )
    return (
        _pipeline_yaml((ready_cmd,)),
        merge_top_env + _pipeline_yaml(merge_cmds, extra_step_lines=merge_extra),
        _pipeline_yaml((weekly_cmd,)),
        readme_text,
    )


@pytest.mark.parametrize(
    ("mutation", "expected_fragments"),
    [
        ("folded_comment", ("test-merge.yml: E2E node IDs diverge",)),
        (
            "deselect_flag",
            (
                "selection-altering pytest option '--deselect'",
                "test-merge.yml: E2E node IDs diverge",
            ),
        ),
        (
            "deselect_prefix",
            (
                "selection-altering pytest option '--deselect=",
                "test-merge.yml: no pytest E2E node IDs found",
            ),
        ),
        ("bare_r_flag", ("unsupported or selection-altering pytest option '-r'",)),
        ("o_addopts", ("unsupported or selection-altering pytest option '-o'",)),
        ("pytest_addopts_env", ("PYTEST_ADDOPTS is not allowed",)),
        ("step_export_pytest_addopts", ("PYTEST_ADDOPTS is not allowed",)),
        ("yaml_env_pytest_addopts", ("PYTEST_ADDOPTS is not allowed",)),
        ("or_gated_pytest", ("must not be gated by shell control operator '||'",)),
        ("trailing_or_true", ("must not be gated by shell control operator '||'",)),
        ("multiline_or_pytest", ("must not be gated by shell control operator '||'",)),
        ("python_version_flag", ("test-merge.yml: no pytest E2E node IDs found",)),
        ("export_unexport", ("GPU PR/merge gate E2E node IDs diverge",)),
        ("recursive_yaml_merge", ("found recursive merge cycle",)),
        (
            "allowed_value_flag_consumes_node",
            ("test-merge.yml: E2E node IDs diverge",),
        ),
        ("k_filter", ("unsupported or selection-altering pytest option '-k'",)),
        (
            "unknown_value_flag",
            ("unsupported or selection-altering pytest option '--junit-prefix'",),
        ),
        (
            "collect_only",
            ("unsupported or selection-altering pytest option '--collect-only'",),
        ),
        ("inline_merge_dup_key", ("found duplicate key 'skip'",)),
        ("echo_semicolon", ("test-merge.yml: no pytest E2E node IDs found",)),
        ("heredoc_pytest", ("test-merge.yml: no pytest E2E node IDs found",)),
        ("skip_true_step", ("test-merge.yml: no pytest E2E node IDs found",)),
        ("echo_in_yaml", ("test-merge.yml: no pytest E2E node IDs found",)),
        ("echo_in_readme", ("GPU PR/merge gate E2E node IDs diverge",)),
        ("commented_readme", ("GPU PR/merge gate E2E node IDs diverge",)),
        ("commented_gpu_env", ("GPU PR/merge gate E2E node IDs diverge",)),
        ("unexported_gpu_env", ("GPU PR/merge gate E2E node IDs diverge",)),
        ("env_unset_gpu", ("GPU PR/merge gate E2E node IDs diverge",)),
        ("npu_env_with_gpu_comment", ("GPU PR/merge gate E2E node IDs diverge",)),
        ("html_commented_pr_block", ("GPU PR/merge gate E2E node IDs diverge",)),
        ("html_commented_weekly_block", ("Weekly GSM8K E2E node IDs diverge",)),
        ("missing_unparam_file", ("tests/e2e/models/demo/test_missing.py",)),
        ("class_selector_drift", ("Weekly GSM8K E2E node IDs diverge",)),
    ],
)
def test_check_ci_e2e_node_id_parity_catches_pipeline_and_readme_mutations(
    tmp_path: Path,
    mutation: str,
    expected_fragments: tuple[str, ...],
) -> None:
    ready_yaml, merge_yaml, weekly_yaml, readme_text = _build_ci_e2e_mutation_files(
        mutation
    )
    _write_ci_e2e_fixture(
        tmp_path,
        ready_yaml=ready_yaml,
        merge_yaml=merge_yaml,
        weekly_yaml=weekly_yaml,
        readme_text=readme_text,
    )

    errors = check_docs.check_ci_e2e_node_id_parity(tmp_path)
    for expected in expected_fragments:
        assert any(expected in err for err in errors)
