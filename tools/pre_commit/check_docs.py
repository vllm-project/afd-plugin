#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Validate repository documentation links, navigation, and design contracts."""

from __future__ import annotations

import contextlib
import fnmatch
import os
import re
import subprocess
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "_cann_ops_custom",
        "build",
        "dist",
        "venv",
    }
)
_EXTERNAL_SCHEMES = (
    "http://",
    "https://",
    "mailto:",
    "conversation://",
    "file://",
)
_NON_USER_ROOT_DOCS = frozenset({"CLAUDE.md"})
_PACKAGING_PROD_FILES = ("setup.py", "MANIFEST.in", "pyproject.toml")
_REQUIRED_FRONTMATTER_KEYS = (
    "title",
    "kind",
    "status",
    "owners",
    "primary_code_paths",
    "related_code_paths",
    "depends_on",
    "validation_paths",
    "upstream_refs",
    "verified_platform_refs",
    "last_reviewed",
)
_VALID_DESIGN_STATUSES = frozenset({"draft", "normative"})
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_LINK_RE = re.compile(r'\[[^\]]*\]\(([^)]+)\)|href="([^"]+)"|src="([^"]+)"')
_RFC_KEYWORD_RE = re.compile(r"\b(?:MUST NOT|MUST|SHOULD NOT|SHOULD)\b")
_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n?", re.S)
_FRONTMATTER_KEY_RE = re.compile(r"^([a-zA-Z0-9_]+):\s*(.*)$")
_BRACE_RE = re.compile(r"\{([^}]+)\}")


@dataclass(frozen=True)
class DesignDoc:
    rel_path: str
    path: Path
    scalars: dict[str, str]
    lists: dict[str, list[str]]
    body: str


@dataclass(frozen=True)
class CodeownersRule:
    pattern: str
    owners: tuple[str, ...]


def _normalize(path: str) -> str:
    return path.replace("\\", "/")


def _list_repo_files(root: Path = ROOT) -> set[str]:
    """Return POSIX relative paths for tracked and untracked non-ignored files."""
    if (root / ".git").exists():
        result = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            files: set[str] = set()
            for raw in result.stdout.split(b"\x00"):
                if not raw:
                    continue
                rel = _normalize(os.fsdecode(raw))
                if (root / rel).is_file():
                    files.add(rel)
            return files

    fallback: set[str] = set()
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(
            part in _EXCLUDED_DIRS or part.endswith(".egg-info")
            for part in rel_parts[:-1]
        ):
            continue
        fallback.add(path.relative_to(root).as_posix())
    return fallback


def _strip_fenced_blocks(text: str) -> str:
    lines: list[str] = []
    active_char = ""
    active_len = 0
    for line in text.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            token = fence_match.group(1)
            if not active_char:
                active_char = token[0]
                active_len = len(token)
                continue
            if token[0] == active_char and len(token) >= active_len:
                active_char = ""
                active_len = 0
                continue
        if not active_char:
            lines.append(line)
    return "\n".join(lines)


def _heading_slugs(path: Path) -> set[str]:
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    body = _strip_fenced_blocks(path.read_text(encoding="utf-8", errors="replace"))
    for line in body.splitlines():
        match = _HEADING_RE.match(line)
        if not match:
            continue
        heading = match.group(1).strip()
        heading = re.sub(r"`([^`]+)`", r"\1", heading)
        heading = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading)
        slug = re.sub(r"[^\w\s-]", "", heading.lower())
        slug = re.sub(r"\s+", "-", slug).strip("-")
        if slug in counts:
            counts[slug] += 1
            slugs.add(f"{slug}-{counts[slug]}")
        else:
            counts[slug] = 0
            slugs.add(slug)
    return slugs


def _iter_relative_links(text: str) -> list[str]:
    cleaned = _INLINE_CODE_RE.sub("", _strip_fenced_blocks(text))
    links: list[str] = []
    for match in _LINK_RE.finditer(cleaned):
        raw = (match.group(1) or match.group(2) or match.group(3) or "").strip()
        if not raw:
            continue
        target = raw.split()[0]
        if target.startswith(_EXTERNAL_SCHEMES):
            continue
        links.append(target)
    return links


def _parse_design_doc(root: Path, rel_path: str) -> DesignDoc | None:
    path = root / rel_path
    text = path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return None
    scalars: dict[str, str] = {}
    lists: dict[str, list[str]] = {}
    current_list_key: str | None = None
    for line in match.group(1).splitlines():
        if not line.strip():
            continue
        key_match = _FRONTMATTER_KEY_RE.match(line)
        if key_match:
            key = key_match.group(1)
            value = key_match.group(2).strip()
            if value == "[]":
                lists[key] = []
                current_list_key = None
            elif value:
                scalars[key] = value.strip('"').strip("'")
                current_list_key = None
            else:
                lists[key] = []
                current_list_key = key
        elif current_list_key is not None and line.strip().startswith("- "):
            item = line.strip()[2:].strip().strip('"').strip("'")
            lists[current_list_key].append(item)
    return DesignDoc(
        rel_path=rel_path,
        path=path,
        scalars=scalars,
        lists=lists,
        body=text[match.end() :],
    )


def _load_design_docs(
    root: Path,
    repo_files: set[str],
) -> tuple[list[DesignDoc], list[str]]:
    docs: list[DesignDoc] = []
    errors: list[str] = []
    design_files = sorted(
        f for f in repo_files if f.startswith("docs/design/") and f.endswith(".md")
    )
    for rel in design_files:
        parsed = _parse_design_doc(root, rel)
        if parsed is None:
            errors.append(f"{rel}: missing YAML frontmatter")
            continue
        docs.append(parsed)
    return docs, errors


def _expand_braces(pattern: str) -> list[str]:
    match = _BRACE_RE.search(pattern)
    if not match:
        return [pattern]
    expanded: list[str] = []
    for option in match.group(1).split(","):
        candidate = pattern[: match.start()] + option + pattern[match.end() :]
        expanded.extend(_expand_braces(candidate))
    return expanded


def _match_patterns(files: set[str], patterns: list[str]) -> set[str]:
    matched: set[str] = set()
    for raw_pattern in patterns:
        for pattern in _expand_braces(raw_pattern):
            if "**" in pattern:
                regex = (
                    re.escape(pattern)
                    .replace(r"\*\*/", "(?:.*/)?")
                    .replace(r"\*\*", ".*")
                    .replace(r"\*", "[^/]*")
                )
                compiled = re.compile(regex)
                for candidate in files:
                    if compiled.fullmatch(candidate):
                        matched.add(candidate)
            else:
                for candidate in files:
                    if fnmatch.fnmatch(candidate, pattern):
                        matched.add(candidate)
    return matched


def _parse_codeowners(path: Path) -> list[CodeownersRule]:
    rules: list[CodeownersRule] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        rules.append(CodeownersRule(pattern=parts[0], owners=tuple(parts[1:])))
    return rules


def _codeowners_rule_matches(pattern: str, rel_path: str) -> bool:
    if pattern == "*":
        return True
    anchored = pattern.startswith("/")
    trimmed = pattern[1:] if anchored else pattern
    if trimmed.endswith("/"):
        prefix = trimmed
        if anchored:
            return rel_path.startswith(prefix)
        return rel_path.startswith(prefix) or f"/{prefix}" in f"/{rel_path}"
    if anchored:
        return fnmatch.fnmatch(rel_path, trimmed)
    if "/" in trimmed:
        return fnmatch.fnmatch(rel_path, trimmed)
    return fnmatch.fnmatch(Path(rel_path).name, trimmed) or fnmatch.fnmatch(
        rel_path, trimmed
    )


def _codeowners_for_path(rules: list[CodeownersRule], rel_path: str) -> tuple[str, ...]:
    matched: tuple[str, ...] = ()
    for rule in rules:
        if _codeowners_rule_matches(rule.pattern, rel_path):
            matched = rule.owners
    return matched


def check_markdown_links(root: Path = ROOT) -> list[str]:
    """Verify every relative link and heading anchor across all Markdown files."""
    repo_files = _list_repo_files(root)
    md_files = sorted(f for f in repo_files if f.endswith(".md"))
    slug_cache: dict[Path, set[str]] = {}
    errors: list[str] = []

    def get_slugs(target_path: Path) -> set[str]:
        if target_path not in slug_cache:
            slug_cache[target_path] = _heading_slugs(target_path)
        return slug_cache[target_path]

    for rel in md_files:
        src = root / rel
        text = src.read_text(encoding="utf-8", errors="replace")
        for raw_link in _iter_relative_links(text):
            if raw_link.startswith("#"):
                anchor = raw_link[1:]
                if anchor and anchor not in get_slugs(src):
                    errors.append(f"{rel}: broken local anchor {raw_link!r}")
                continue
            path_part, _, anchor = raw_link.partition("#")
            if not path_part:
                continue
            target = (src.parent / path_part).resolve()
            if not target.exists():
                errors.append(f"{rel}: broken link {raw_link!r}")
                continue
            if (
                anchor
                and target.is_file()
                and target.suffix == ".md"
                and anchor not in get_slugs(target)
            ):
                errors.append(f"{rel}: broken anchor {raw_link!r}")
    return errors


def check_doc_navigation_and_headings(root: Path = ROOT) -> list[str]:
    """Verify non-hidden docs are reachable from README.md and start with an H1."""
    repo_files = _list_repo_files(root)
    user_docs = sorted(
        f
        for f in repo_files
        if f.endswith(".md")
        and not Path(f).parts[0].startswith(".")
        and f not in _NON_USER_ROOT_DOCS
    )
    user_doc_set = set(user_docs)
    adjacency: dict[str, set[str]] = {rel: set() for rel in user_docs}
    errors: list[str] = []

    for rel in user_docs:
        src = root / rel
        text = src.read_text(encoding="utf-8", errors="replace")
        body = _FRONTMATTER_RE.sub("", text, count=1).lstrip()
        first_line = body.splitlines()[0] if body.splitlines() else ""
        if not first_line.startswith("# ") and not first_line.startswith("<p "):
            errors.append(f"{rel}: missing top-level H1 heading")

        for raw_link in _iter_relative_links(text):
            path_part = raw_link.split("#", maxsplit=1)[0]
            if not path_part:
                continue
            target = (src.parent / path_part).resolve()
            if not (target.is_file() and target.suffix == ".md"):
                continue
            try:
                rel_target = target.relative_to(root.resolve()).as_posix()
            except ValueError:
                continue
            if rel_target in user_doc_set:
                adjacency[rel].add(rel_target)

    visited: set[str] = set()
    queue: deque[str] = deque(["README.md"])
    while queue:
        current = queue.popleft()
        if current in visited:
            continue
        visited.add(current)
        for neighbor in sorted(adjacency.get(current, ())):
            if neighbor not in visited:
                queue.append(neighbor)

    for rel in user_docs:
        if rel not in visited:
            errors.append(f"{rel}: not reachable from README.md")
    return errors


def check_design_frontmatter_and_status(root: Path = ROOT) -> list[str]:
    """Verify design doc frontmatter schema, depends_on targets, and status rules."""
    repo_files = _list_repo_files(root)
    docs, errors = _load_design_docs(root, repo_files)
    index_path = root / "docs/design/module/index.md"
    if not index_path.is_file():
        return ["docs/design/module/index.md: file missing"]
    index_links = set(_iter_relative_links(index_path.read_text(encoding="utf-8")))
    index_dir = index_path.parent.resolve()
    linked_from_index: set[str] = set()
    for raw_link in index_links:
        path_part = raw_link.split("#", maxsplit=1)[0]
        if not path_part:
            continue
        resolved = (index_dir / path_part).resolve()
        if resolved.exists():
            with contextlib.suppress(ValueError):
                linked_from_index.add(resolved.relative_to(root.resolve()).as_posix())

    for doc in docs:
        all_keys = set(doc.scalars) | set(doc.lists)
        missing_keys = [k for k in _REQUIRED_FRONTMATTER_KEYS if k not in all_keys]
        if missing_keys:
            errors.append(f"{doc.rel_path}: missing frontmatter keys {missing_keys}")

        status = doc.scalars.get("status", "")
        if status not in _VALID_DESIGN_STATUSES:
            errors.append(f"{doc.rel_path}: invalid status {status!r}")

        expected_kind = (
            "module" if doc.rel_path.startswith("docs/design/module/") else "design"
        )
        kind = doc.scalars.get("kind", "")
        if kind != expected_kind:
            errors.append(
                f"{doc.rel_path}: expected kind {expected_kind!r}, got {kind!r}"
            )

        last_reviewed = doc.scalars.get("last_reviewed", "")
        if not _DATE_RE.match(last_reviewed):
            errors.append(
                f"{doc.rel_path}: invalid last_reviewed date {last_reviewed!r}"
            )

        owners = doc.lists.get("owners", [])
        if not owners or any(not owner.startswith("@") for owner in owners):
            errors.append(f"{doc.rel_path}: owners must be non-empty @handles")

        for dep in doc.lists.get("depends_on", []):
            dep_path = (doc.path.parent / dep).resolve()
            if not dep_path.is_file():
                errors.append(f"{doc.rel_path}: broken depends_on {dep!r}")

        if expected_kind == "design":
            if doc.lists.get("primary_code_paths", []):
                errors.append(
                    f"{doc.rel_path}: backend design doc must keep "
                    "primary_code_paths empty"
                )
            if doc.rel_path not in linked_from_index:
                errors.append(
                    f"{doc.rel_path}: backend design doc is not linked from "
                    "docs/design/module/index.md"
                )

        if status == "draft":
            body_text = _INLINE_CODE_RE.sub("", _strip_fenced_blocks(doc.body))
            if _RFC_KEYWORD_RE.search(body_text):
                errors.append(
                    f"{doc.rel_path}: draft doc uses RFC contract keywords "
                    "(MUST/SHOULD) outside code spans"
                )
    return errors


def check_module_ownership(root: Path = ROOT) -> list[str]:
    """Verify unique production ownership and index.md routing table parity."""
    repo_files = _list_repo_files(root)
    docs, errors = _load_design_docs(root, repo_files)
    prod_files = {
        f
        for f in repo_files
        if (f.startswith("afd_plugin/") and f.endswith(".py"))
        or f.startswith("csrc/")
        or f in _PACKAGING_PROD_FILES
    }

    owners_by_file: dict[str, list[str]] = {}
    module_docs = [
        doc
        for doc in docs
        if doc.rel_path.startswith("docs/design/module/")
        and doc.path.name != "index.md"
    ]

    for doc in docs:
        if doc.path.name == "index.md":
            continue
        for key in ("primary_code_paths", "related_code_paths"):
            for pattern in doc.lists.get(key, []):
                matched = _match_patterns(repo_files, [pattern])
                if not matched:
                    errors.append(f"{doc.rel_path}: dead {key} pattern {pattern!r}")
                if key == "primary_code_paths":
                    for file_path in matched:
                        owners_by_file.setdefault(file_path, []).append(doc.rel_path)

    for file_path, owners in sorted(owners_by_file.items()):
        if len(owners) > 1:
            errors.append(f"{file_path}: owned by multiple design docs {owners}")

    for file_path in sorted(prod_files - set(owners_by_file)):
        errors.append(f"{file_path}: production file has no primary_code_paths owner")

    index_path = root / "docs/design/module/index.md"
    if not index_path.is_file():
        errors.append("docs/design/module/index.md: file missing")
        return errors
    index_text = index_path.read_text(encoding="utf-8")
    for doc in module_docs:
        if doc.path.name == "e2e_testing.md":
            continue
        row_match = re.search(
            rf"\[[^\]]+\]\({re.escape(doc.path.name)}\)\s*\|\s*(.+?)\s*\|",
            index_text,
        )
        if not row_match:
            errors.append(
                f"docs/design/module/index.md: missing routing row for {doc.path.name}"
            )
            continue
        table_paths = set(re.findall(r"`([^`]+)`", row_match.group(1)))
        frontmatter_paths = set(doc.lists.get("primary_code_paths", []))
        if frontmatter_paths != table_paths:
            errors.append(
                f"docs/design/module/index.md: routing mismatch for "
                f"{doc.path.name} (frontmatter-only="
                f"{sorted(frontmatter_paths - table_paths)}, "
                f"index-only={sorted(table_paths - frontmatter_paths)})"
            )
    return errors


def check_validation_paths(root: Path = ROOT) -> list[str]:
    """Verify validation_paths exist, have no duplicates, and cover unit tests."""
    repo_files = _list_repo_files(root)
    docs, errors = _load_design_docs(root, repo_files)
    unit_tests = {
        f
        for f in repo_files
        if f.startswith("tests/unit/")
        and Path(f).name.startswith("test_")
        and f.endswith(".py")
    }
    covered_unit_tests: set[str] = set()

    for doc in docs:
        if doc.path.name == "index.md":
            continue
        patterns = doc.lists.get("validation_paths", [])
        seen: set[str] = set()
        for pattern in patterns:
            if pattern in seen:
                errors.append(
                    f"{doc.rel_path}: duplicate validation_paths entry {pattern!r}"
                )
            seen.add(pattern)
            matched = _match_patterns(repo_files, [pattern])
            if not matched:
                errors.append(
                    f"{doc.rel_path}: dead validation_paths pattern {pattern!r}"
                )
            if doc.rel_path.startswith("docs/design/module/"):
                covered_unit_tests |= matched & unit_tests

    for test_path in sorted(unit_tests - covered_unit_tests):
        errors.append(
            f"{test_path}: unit test not covered by any docs/design/module/ "
            "validation_paths entry"
        )
    return errors


def check_codeowners_alignment(root: Path = ROOT) -> list[str]:
    """Verify every CODEOWNERS owner for primary_code_paths appears in doc owners."""
    repo_files = _list_repo_files(root)
    docs, errors = _load_design_docs(root, repo_files)
    codeowners_path = root / ".github/CODEOWNERS"
    if not codeowners_path.is_file():
        return [f"{codeowners_path}: file missing"]
    rules = _parse_codeowners(codeowners_path)

    for doc in docs:
        if (
            not doc.rel_path.startswith("docs/design/module/")
            or doc.path.name == "index.md"
        ):
            continue
        doc_owners = set(doc.lists.get("owners", []))
        primary_files = _match_patterns(
            repo_files,
            doc.lists.get("primary_code_paths", []),
        )
        missing_by_owner: dict[str, str] = {}
        for file_path in sorted(primary_files):
            for owner in _codeowners_for_path(rules, file_path):
                if owner not in doc_owners and owner not in missing_by_owner:
                    missing_by_owner[owner] = file_path
        for owner, sample_file in sorted(missing_by_owner.items()):
            errors.append(
                f"{doc.rel_path}: missing CODEOWNERS owner {owner} "
                f"(required by {sample_file})"
            )
    return errors


def run_all_checks(root: Path = ROOT) -> list[str]:
    """Run all documentation and design-contract checks."""
    checks = (
        check_markdown_links,
        check_doc_navigation_and_headings,
        check_design_frontmatter_and_status,
        check_module_ownership,
        check_validation_paths,
        check_codeowners_alignment,
    )
    errors: list[str] = []
    for check in checks:
        errors.extend(check(root))
    return errors


def main() -> int:
    errors = run_all_checks(ROOT)
    if not errors:
        return 0
    for error in errors:
        sys.stderr.write(f"docs-check: {error}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
