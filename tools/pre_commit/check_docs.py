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
from collections.abc import Hashable
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import yaml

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
_SCALAR_FRONTMATTER_KEYS = frozenset({"title", "kind", "status", "last_reviewed"})
_LIST_FRONTMATTER_KEYS = frozenset(
    {
        "owners",
        "primary_code_paths",
        "related_code_paths",
        "depends_on",
        "validation_paths",
        "upstream_refs",
        "verified_platform_refs",
        "related_issues",
    }
)
_VALID_DESIGN_STATUSES = frozenset({"draft", "normative"})
_INVARIANT_HEADINGS = frozenset(
    {"invariants", "normative invariants", "governance invariants"}
)
_TOP_LEVEL_GUIDE_PREFIXES = ("docs/gpu/", "docs/npu/")
_DOCS_INDEX_REL = "docs/README.md"
_PATCH_DIR_PREFIX = "afd_plugin/compat/patches/"
_COMPAT_PATCHES_DOC = "docs/design/module/compatibility_and_patches.md"
_CODE_DOC_REF_DIRS = ("afd_plugin/", "csrc/")
_CODE_DOC_REF_EXTENSIONS = frozenset({".py", ".cpp", ".h", ".hpp", ".cu"})
_CI_READY_PIPELINE = ".buildkite/cuda/test-ready.yml"
_CI_MERGE_PIPELINE = ".buildkite/cuda/test-merge.yml"
_CI_WEEKLY_PIPELINE = ".buildkite/cuda/test-weekly.yml"
_E2E_README = "tests/e2e/README.md"
_E2E_PR_GATE_SECTION = "PR and merge gates"
_E2E_WEEKLY_SECTION = "Weekly GSM8K"
_GPU_BACKEND_ENV_KEY = "AFD_E2E_BACKEND"
_GPU_BACKEND_ENV_VALUE = "gpu"
_PYTEST_ADDOPTS_ENV_KEY = "PYTEST_ADDOPTS"
_ASCII_PUNCTUATION = frozenset(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~""")
_ESCAPED_SYNTAX_CHARS = frozenset("`<>[]()!")
_ESCAPE_SENTINEL = "\x00"
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.*)$")
_RFC_KEYWORD_RE = re.compile(r"\b(?:MUST NOT|MUST|SHOULD NOT|SHOULD)\b")
_INVARIANT_BULLET_RE = re.compile(r"^\s*[-*+]\s+`[A-Z0-9]+-INV-\d+`")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_CODE_DOC_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])docs/[A-Za-z0-9_./-]+\.md(?:#[^\s\"'`)>\]]+)?"
)
_CI_E2E_NODE_ID_RE = re.compile(
    r"^tests/e2e/models/[A-Za-z0-9_./-]+\.py(?:::[A-Za-z0-9_]+)+(?:\[[^\]]+\])?$"
)
_ENV_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_SHELL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PYTHON_BIN_RE = re.compile(r"^python(?:3(?:\.\d+)?)?$")
_ALLOWED_PYTHON_NOARG_FLAGS = frozenset(
    {"-B", "-E", "-I", "-O", "-OO", "-s", "-S", "-u"}
)
_ALLOWED_PYTHON_VALUE_FLAGS = frozenset({"-W", "-X"})
_ALLOWED_PYTEST_SHORT_FLAGS = frozenset("qsvx")
_ALLOWED_PYTEST_LONG_NOARG_FLAGS = frozenset(
    {"--verbose", "--quiet", "--no-header", "--no-summary"}
)
_ALLOWED_PYTEST_VALUE_FLAGS = frozenset(
    {
        "--basetemp",
        "--capture",
        "--color",
        "--durations",
        "--junitxml",
        "--log-cli-level",
        "--log-format",
        "--log-level",
        "--rootdir",
        "--show-capture",
        "--tb",
        "--verbosity",
    }
)
_NON_POSITIONAL_PYTEST_FLAGS = frozenset(
    {
        "-c",
        "-k",
        "-m",
        "-n",
        "-o",
        "-p",
        "-r",
        "-W",
        "--basetemp",
        "--capture",
        "--color",
        "--confcutdir",
        "--deselect",
        "--durations",
        "--ignore",
        "--ignore-glob",
        "--import-mode",
        "--junit-prefix",
        "--junitxml",
        "--log-cli-level",
        "--log-format",
        "--log-level",
        "--maxfail",
        "--override-ini",
        "--rootdir",
        "--show-capture",
        "--tb",
        "--verbosity",
    }
)
_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n?", re.S)
_BRACE_RE = re.compile(r"\{([^}]+)\}")


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate explicit keys while preserving merges."""

    def __init__(self, stream: Any) -> None:
        super().__init__(stream)
        self._validated_nodes: set[int] = set()
        self._active_nodes: set[int] = set()

    def _validate_mapping_node(
        self,
        node: yaml.MappingNode,
        *,
        deep: bool,
    ) -> None:
        node_id = id(node)
        if node_id in self._validated_nodes:
            return
        if node_id in self._active_nodes:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found recursive merge cycle",
            )
        self._active_nodes.add(node_id)
        try:
            seen_keys: set[Hashable] = set()
            seen_merge = False
            for key_node, value_node in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    if seen_merge:
                        raise yaml.constructor.ConstructorError(
                            "while constructing a mapping",
                            node.start_mark,
                            "found duplicate merge key '<<'",
                            key_node.start_mark,
                        )
                    seen_merge = True
                    if isinstance(value_node, yaml.MappingNode):
                        self._validate_mapping_node(value_node, deep=deep)
                    elif isinstance(value_node, yaml.SequenceNode):
                        for sub_node in value_node.value:
                            if isinstance(sub_node, yaml.MappingNode):
                                self._validate_mapping_node(sub_node, deep=deep)
                    continue
                key = self.construct_object(key_node, deep=deep)
                if not isinstance(key, Hashable):
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        "found unhashable key",
                        key_node.start_mark,
                    )
                if key in seen_keys:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        f"found duplicate key {key!r}",
                        key_node.start_mark,
                    )
                seen_keys.add(key)
        finally:
            self._active_nodes.remove(node_id)
        self._validated_nodes.add(node_id)

    def construct_mapping(
        self,
        node: yaml.MappingNode,
        deep: bool = False,
    ) -> dict[Hashable, Any]:
        self._validate_mapping_node(node, deep=deep)
        return super().construct_mapping(node, deep=deep)


class _FrontmatterLoader(_UniqueKeySafeLoader):
    """SafeLoader for design frontmatter that keeps ISO dates as strings."""


_FrontmatterLoader.yaml_implicit_resolvers = {
    key: [
        (tag, regexp)
        for tag, regexp in resolvers
        if tag != "tag:yaml.org,2002:timestamp"
    ]
    for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


class _HtmlLinkExtractor(HTMLParser):
    """Extract genuine HTML ``<a href>`` and ``<img src>`` targets."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.all_links: list[str] = []
        self.navigable_links: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        lower_tag = tag.lower()
        attr_map = {name.lower(): val for name, val in attrs if val is not None}
        if lower_tag == "a":
            href = attr_map.get("href", "").strip()
            if href:
                self.all_links.append(href)
                self.navigable_links.append(href)
        elif lower_tag == "img":
            src = attr_map.get("src", "").strip()
            if src:
                self.all_links.append(src)


@dataclass(frozen=True)
class DesignDoc:
    rel_path: str
    path: Path
    scalars: dict[str, str]
    lists: dict[str, list[str]]
    body: str
    parse_errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class CodeownersRule:
    pattern: str
    owners: tuple[str, ...]


@dataclass(frozen=True)
class _FencedBlock:
    start_line: int
    content: str


@dataclass(frozen=True)
class _ScannedMarkdown:
    """Line-aligned masked views and visible fenced blocks of a Markdown doc."""

    comment_stripped_lines: tuple[str, ...]
    prose_only_lines: tuple[str, ...]
    fenced_blocks: tuple[_FencedBlock, ...]


@dataclass(frozen=True)
class _ShellCommand:
    tokens: tuple[str, ...]
    preceding_op: str | None
    trailing_op: str | None


@dataclass(frozen=True)
class _BuildkiteStep:
    commands: tuple[str, ...]
    env: dict[str, str]


def _normalize(path: str) -> str:
    return path.replace("\\", "/")


def _is_valid_iso_date(value: str) -> bool:
    if not _DATE_RE.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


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


def _find_closing_backticks_in_paragraph(
    lines: list[str],
    start_line: int,
    start_col: int,
    ticks: int,
) -> tuple[int, int] | None:
    """Locate matching exact run of *ticks* backticks within the same paragraph."""
    delim = "`" * ticks
    line_idx = start_line
    col = start_col
    while line_idx < len(lines):
        line = lines[line_idx]
        if line_idx > start_line and (not line.strip() or _FENCE_RE.match(line)):
            return None
        pos = col
        n = len(line)
        while pos < n:
            found = line.find(delim, pos)
            if found == -1:
                break
            before_ok = found == 0 or line[found - 1] != "`"
            after_idx = found + ticks
            after_ok = after_idx == n or line[after_idx] != "`"
            if before_ok and after_ok:
                return line_idx, found
            pos = found + 1
        line_idx += 1
        col = 0
    return None


def _scan_markdown(text: str) -> _ScannedMarkdown:
    """Single block-and-inline pass over Markdown for comments, fences, and code.

    - YAML frontmatter is masked first.
    - Fenced code blocks open only outside HTML comments and outside inline code
      spans; fences inside ``<!-- ... -->`` are ignored as commented text.
    - HTML comments open only outside fenced code blocks and outside inline code
      spans (including multiline code spans).
    - Escaped Markdown syntax punctuation outside code spans is replaced with
      ``_ESCAPE_SENTINEL`` in ``prose_only_lines`` so it cannot fabricate links
      or code spans.
    """
    raw_lines = text.splitlines()
    if not raw_lines:
        return _ScannedMarkdown((), (), ())

    normalized = "\n".join(raw_lines)
    start_idx = 0
    fm_match = _FRONTMATTER_RE.match(normalized)
    if fm_match:
        start_idx = fm_match.group(0).count("\n")
        if not fm_match.group(0).endswith("\n"):
            start_idx += 1

    comment_lines: list[str] = [""] * start_idx
    prose_lines: list[str] = [""] * start_idx
    fenced_blocks: list[_FencedBlock] = []

    active_fence_char = ""
    active_fence_len = 0
    fence_start_line = 0
    fence_buf: list[str] = []
    in_comment = False
    code_end: tuple[int, int, int] | None = None  # (end_line, end_col, ticks)

    for line_idx in range(start_idx, len(raw_lines)):
        line = raw_lines[line_idx]

        if active_fence_char:
            fence_match = _FENCE_RE.match(line)
            if (
                fence_match
                and fence_match.group(1)[0] == active_fence_char
                and len(fence_match.group(1)) >= active_fence_len
                and not line[fence_match.end() :].strip()
            ):
                fenced_blocks.append(
                    _FencedBlock(
                        start_line=fence_start_line,
                        content="\n".join(fence_buf),
                    )
                )
                fence_buf = []
                active_fence_char = ""
                active_fence_len = 0
            else:
                fence_buf.append(line)
            comment_lines.append("")
            prose_lines.append("")
            continue

        if not in_comment and code_end is None:
            fence_match = _FENCE_RE.match(line)
            if fence_match:
                token = fence_match.group(1)
                active_fence_char = token[0]
                active_fence_len = len(token)
                fence_start_line = line_idx
                fence_buf = []
                comment_lines.append("")
                prose_lines.append("")
                continue

        comment_chars: list[str] = []
        prose_chars: list[str] = []
        i = 0
        n = len(line)
        while i < n:
            if code_end is not None:
                end_line, end_col, ticks = code_end
                if line_idx < end_line:
                    comment_chars.append(line[i:])
                    prose_chars.append(" " * (n - i))
                    break
                close_end = end_col + ticks
                comment_chars.append(line[i:close_end])
                prose_chars.append(" " * (close_end - i))
                i = close_end
                code_end = None
                continue

            if in_comment:
                end_idx = line.find("-->", i)
                if end_idx == -1:
                    break
                in_comment = False
                i = end_idx + 3
                continue

            ch = line[i]
            if ch == "\\" and i + 1 < n and line[i + 1] in _ASCII_PUNCTUATION:
                nxt = line[i + 1]
                comment_chars.append(ch)
                comment_chars.append(nxt)
                prose_chars.append(
                    _ESCAPE_SENTINEL if nxt in _ESCAPED_SYNTAX_CHARS else nxt
                )
                i += 2
                continue

            if ch == "`":
                j = i
                while j < n and line[j] == "`":
                    j += 1
                ticks = j - i
                found = _find_closing_backticks_in_paragraph(
                    raw_lines, line_idx, j, ticks
                )
                if found is not None:
                    end_line, end_col = found
                    if end_line == line_idx:
                        close_end = end_col + ticks
                        comment_chars.append(line[i:close_end])
                        prose_chars.append(" " * (close_end - i))
                        i = close_end
                    else:
                        comment_chars.append(line[i:])
                        prose_chars.append(" " * (n - i))
                        code_end = (end_line, end_col, ticks)
                        break
                    continue
                comment_chars.append("`" * ticks)
                prose_chars.append(" " * ticks)
                i = j
                continue

            if line.startswith("<!--", i):
                end_idx = line.find("-->", i + 4)
                if end_idx == -1:
                    in_comment = True
                    break
                i = end_idx + 3
                continue

            comment_chars.append(ch)
            prose_chars.append(ch)
            i += 1

        comment_lines.append("".join(comment_chars))
        prose_lines.append("".join(prose_chars))

    return _ScannedMarkdown(
        comment_stripped_lines=tuple(comment_lines),
        prose_only_lines=tuple(prose_lines),
        fenced_blocks=tuple(fenced_blocks),
    )


def _heading_slugs(path: Path) -> set[str]:
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    scanned = _scan_markdown(path.read_text(encoding="utf-8", errors="replace"))
    for line in scanned.comment_stripped_lines:
        match = _HEADING_RE.match(line)
        if not match:
            continue
        heading = match.group(2).strip()
        heading = re.sub(r"`([^`]+)`", r"\1", heading)
        heading = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading)
        slug = re.sub(r"[^\w\s-]", "", heading.lower())
        slug = re.sub(r"\s", "-", slug)
        if slug in counts:
            counts[slug] += 1
            slugs.add(f"{slug}-{counts[slug]}")
        else:
            counts[slug] = 0
            slugs.add(slug)
    return slugs


def _extract_visible_fenced_blocks_in_section(
    text: str,
    heading: str,
    *,
    include_subsections: bool = False,
) -> list[str]:
    """Return visible fenced code blocks inside the named Markdown section."""
    target = heading.strip().lower()
    scanned = _scan_markdown(text)
    section_start: int | None = None
    section_end = len(scanned.comment_stripped_lines)
    target_level = 0

    for line_idx, visible_line in enumerate(scanned.comment_stripped_lines):
        heading_match = _HEADING_RE.match(visible_line)
        if not heading_match:
            continue
        level = len(heading_match.group(1))
        title = heading_match.group(2).strip().lower()
        if section_start is None and title == target:
            section_start = line_idx
            target_level = level
        elif section_start is not None and (
            not include_subsections or level <= target_level
        ):
            section_end = line_idx
            break

    if section_start is None:
        return []
    return [
        block.content
        for block in scanned.fenced_blocks
        if section_start < block.start_line < section_end
    ]


def _find_normative_rfc_violations(body: str) -> list[str]:
    """Return lines in a normative doc using RFC keywords outside invariant blocks."""
    scanned = _scan_markdown(body)
    in_invariant_section = False
    in_invariant_bullet = False
    violations: list[str] = []

    for visible_line, prose_line in zip(
        scanned.comment_stripped_lines, scanned.prose_only_lines, strict=True
    ):
        heading_match = _HEADING_RE.match(visible_line)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip().lower()
            in_invariant_bullet = False
            if level <= 2:
                in_invariant_section = level == 2 and title in _INVARIANT_HEADINGS
            if _RFC_KEYWORD_RE.search(prose_line):
                violations.append(visible_line.strip())
            continue

        stripped = visible_line.strip()
        if not stripped:
            in_invariant_bullet = False
            continue

        if in_invariant_section:
            if _INVARIANT_BULLET_RE.match(visible_line):
                in_invariant_bullet = True
            elif _LIST_ITEM_RE.match(visible_line) or not visible_line[:1].isspace():
                in_invariant_bullet = False

        if _RFC_KEYWORD_RE.search(prose_line) and not (
            in_invariant_section and in_invariant_bullet
        ):
            violations.append(stripped)
    return violations


def _iter_inline_md_links(prose: str, *, navigable_only: bool) -> list[str]:
    """Extract inline Markdown link/image destinations with balanced parentheses."""
    targets: list[str] = []
    i = 0
    n = len(prose)
    while i < n:
        bracket = prose.find("[", i)
        if bracket == -1:
            break
        is_image = bracket > 0 and prose[bracket - 1] == "!"
        # Find matching unescaped closing ']' on the same paragraph.
        depth = 1
        j = bracket + 1
        close_bracket = -1
        while j < n:
            if prose[j] == "\n" and j + 1 < n and prose[j + 1] == "\n":
                break
            if prose[j] == "[":
                depth += 1
            elif prose[j] == "]":
                depth -= 1
                if depth == 0:
                    close_bracket = j
                    break
            j += 1
        if (
            close_bracket == -1
            or close_bracket + 1 >= n
            or prose[close_bracket + 1] != "("
        ):
            i = bracket + 1
            continue

        # Parse destination + optional title inside balanced '(...)'.
        pos = close_bracket + 2
        while pos < n and prose[pos] in (" ", "\t"):
            pos += 1
        if pos >= n:
            break

        dest: str | None = None
        if prose[pos] == "<":
            end_angle = prose.find(">", pos + 1)
            if end_angle != -1 and "\n" not in prose[pos:end_angle]:
                dest = prose[pos + 1 : end_angle]
                pos = end_angle + 1
        else:
            dest_start = pos
            paren_depth = 0
            while pos < n:
                ch = prose[pos]
                if ch in (" ", "\t", "\n"):
                    break
                if ch == "(":
                    paren_depth += 1
                elif ch == ")":
                    if paren_depth == 0:
                        break
                    paren_depth -= 1
                pos += 1
            if paren_depth == 0:
                dest = prose[dest_start:pos]

        if dest is None:
            i = close_bracket + 1
            continue

        # Skip optional whitespace and optional quoted/parenthesized title before ')'.
        while pos < n and prose[pos] in (" ", "\t", "\n"):
            pos += 1
        valid_close = False
        if pos < n and prose[pos] == ")":
            valid_close = True
            pos += 1
        elif pos < n and prose[pos] in ('"', "'", "("):
            title_close = ")" if prose[pos] == "(" else prose[pos]
            pos += 1
            while pos < n and prose[pos] != title_close:
                pos += 1
            if pos < n and prose[pos] == title_close:
                pos += 1
                while pos < n and prose[pos] in (" ", "\t", "\n"):
                    pos += 1
                if pos < n and prose[pos] == ")":
                    valid_close = True
                    pos += 1

        if valid_close and dest and _ESCAPE_SENTINEL not in dest:
            if not (navigable_only and is_image):
                targets.append(dest)
            i = pos
        else:
            i = close_bracket + 1
    return targets


def _extract_links(text: str, *, navigable_only: bool) -> list[str]:
    """Extract relative links from prose-only Markdown and genuine HTML tags."""
    prose = "\n".join(_scan_markdown(text).prose_only_lines)
    raw_targets = _iter_inline_md_links(prose, navigable_only=navigable_only)

    parser = _HtmlLinkExtractor()
    parser.feed(prose)
    parser.close()
    raw_targets.extend(parser.navigable_links if navigable_only else parser.all_links)

    links: list[str] = []
    for raw in raw_targets:
        cleaned = raw.strip()
        if not cleaned or _ESCAPE_SENTINEL in cleaned:
            continue
        target = cleaned.split()[0]
        if target.startswith(_EXTERNAL_SCHEMES):
            continue
        links.append(target)
    return links


def _iter_relative_links(text: str) -> list[str]:
    return _extract_links(text, navigable_only=False)


def _iter_navigable_links(text: str) -> list[str]:
    """Return relative hyperlinks, excluding frontmatter, comments, and images."""
    return _extract_links(text, navigable_only=True)


def _parse_design_doc(root: Path, rel_path: str) -> DesignDoc | None:
    path = root / rel_path
    text = path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return None
    body = text[match.end() :]
    try:
        raw_data = yaml.load(match.group(1), Loader=_FrontmatterLoader)
    except yaml.YAMLError as exc:
        return DesignDoc(
            rel_path=rel_path,
            path=path,
            scalars={},
            lists={},
            body=body,
            parse_errors=(f"{rel_path}: invalid YAML frontmatter ({exc})",),
        )
    if not isinstance(raw_data, dict):
        return DesignDoc(
            rel_path=rel_path,
            path=path,
            scalars={},
            lists={},
            body=body,
            parse_errors=(f"{rel_path}: YAML frontmatter must be a mapping",),
        )

    scalars: dict[str, str] = {}
    lists: dict[str, list[str]] = {}
    parse_errors: list[str] = []
    for key, value in raw_data.items():
        if not isinstance(key, str):
            parse_errors.append(
                f"{rel_path}: frontmatter keys must be strings, got {key!r}"
            )
            continue
        if key in _LIST_FRONTMATTER_KEYS:
            if not isinstance(value, list) or not all(
                isinstance(item, str) for item in value
            ):
                parse_errors.append(
                    f"{rel_path}: frontmatter key {key!r} must be a list of strings"
                )
            else:
                lists[key] = value
        elif key in _SCALAR_FRONTMATTER_KEYS:
            if not isinstance(value, str):
                parse_errors.append(
                    f"{rel_path}: frontmatter key {key!r} must be a string scalar"
                )
            else:
                scalars[key] = value
        elif isinstance(value, list):
            if all(isinstance(item, str) for item in value):
                lists[key] = value
            else:
                parse_errors.append(
                    f"{rel_path}: frontmatter key {key!r} list must contain strings"
                )
        elif isinstance(value, str):
            scalars[key] = value
        else:
            parse_errors.append(
                f"{rel_path}: unsupported value type for frontmatter key {key!r}"
            )

    return DesignDoc(
        rel_path=rel_path,
        path=path,
        scalars=scalars,
        lists=lists,
        body=body,
        parse_errors=tuple(parse_errors),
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
        errors.extend(parsed.parse_errors)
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

        for raw_link in _iter_navigable_links(text):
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
    index_links = set(_iter_navigable_links(index_path.read_text(encoding="utf-8")))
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
        if not _is_valid_iso_date(last_reviewed):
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
            prose_text = "\n".join(_scan_markdown(doc.body).prose_only_lines)
            if _RFC_KEYWORD_RE.search(prose_text):
                errors.append(
                    f"{doc.rel_path}: draft doc uses RFC contract keywords "
                    "(MUST/SHOULD) outside code spans"
                )
        elif status == "normative":
            for violation in _find_normative_rfc_violations(doc.body):
                errors.append(
                    f"{doc.rel_path}: normative doc uses RFC contract keywords "
                    f"outside identified invariant blocks ({violation!r})"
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
            if (
                doc.rel_path.startswith("docs/design/module/")
                and doc.path.name != "index.md"
            ):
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


def check_top_level_guide_visibility(root: Path = ROOT) -> list[str]:
    """Verify every docs/{gpu,npu}/*.md guide is linked directly in docs/README.md."""
    repo_files = _list_repo_files(root)
    docs_index = root / _DOCS_INDEX_REL
    if not docs_index.is_file():
        return [f"{_DOCS_INDEX_REL}: file missing"]

    resolved_root = root.resolve()
    linked_files: set[str] = set()
    for raw_link in _iter_navigable_links(docs_index.read_text(encoding="utf-8")):
        path_part = raw_link.split("#", maxsplit=1)[0]
        if not path_part:
            continue
        target = (docs_index.parent / path_part).resolve()
        if target.is_file():
            with contextlib.suppress(ValueError):
                linked_files.add(target.relative_to(resolved_root).as_posix())

    guides = sorted(
        f
        for f in repo_files
        if f.endswith(".md")
        and any(f.startswith(prefix) for prefix in _TOP_LEVEL_GUIDE_PREFIXES)
        and len(Path(f).parts) == 3
    )
    errors: list[str] = []
    for guide in guides:
        if guide not in linked_files:
            errors.append(
                f"{guide}: backend user guide is not linked directly from "
                f"{_DOCS_INDEX_REL}"
            )
    return errors


def check_patch_inventory(root: Path = ROOT) -> list[str]:
    """Verify every patch module under afd_plugin/compat/patches/ is documented."""
    repo_files = _list_repo_files(root)
    compat_doc = root / _COMPAT_PATCHES_DOC
    if not compat_doc.is_file():
        return [f"{_COMPAT_PATCHES_DOC}: file missing"]

    resolved_root = root.resolve()
    linked_files: set[str] = set()
    for raw_link in _iter_navigable_links(compat_doc.read_text(encoding="utf-8")):
        path_part = raw_link.split("#", maxsplit=1)[0]
        if not path_part:
            continue
        target = (compat_doc.parent / path_part).resolve()
        if target.is_file():
            with contextlib.suppress(ValueError):
                linked_files.add(target.relative_to(resolved_root).as_posix())

    patch_modules = sorted(
        f
        for f in repo_files
        if f.startswith(_PATCH_DIR_PREFIX)
        and f.endswith(".py")
        and Path(f).name != "__init__.py"
    )
    errors: list[str] = []
    for patch_file in patch_modules:
        if patch_file not in linked_files:
            errors.append(
                f"{patch_file}: patch module is not linked in {_COMPAT_PATCHES_DOC}"
            )
    return errors


def check_code_doc_references(root: Path = ROOT) -> list[str]:
    """Verify explicit docs/.../*.md references in Python and C/C++ sources exist."""
    repo_files = _list_repo_files(root)
    source_files = sorted(
        f
        for f in repo_files
        if any(f.startswith(prefix) for prefix in _CODE_DOC_REF_DIRS)
        and Path(f).suffix in _CODE_DOC_REF_EXTENSIONS
    )
    slug_cache: dict[Path, set[str]] = {}
    errors: list[str] = []

    def get_slugs(target_path: Path) -> set[str]:
        if target_path not in slug_cache:
            slug_cache[target_path] = _heading_slugs(target_path)
        return slug_cache[target_path]

    for rel in source_files:
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        for match in _CODE_DOC_REF_RE.finditer(text):
            raw_ref = match.group(0)
            ref = raw_ref.rstrip(".,;:!?") if "#" in raw_ref else raw_ref
            path_part, sep, anchor = ref.partition("#")
            target = root / path_part
            if not target.is_file():
                errors.append(f"{rel}: broken code doc reference {ref!r}")
                continue
            if sep and (not anchor or anchor not in get_slugs(target)):
                errors.append(f"{rel}: broken code doc anchor {ref!r}")
    return errors


def _split_shell_commands(text: str) -> list[_ShellCommand]:
    """Parse POSIX shell text into command lists while preserving control operators."""
    commands: list[_ShellCommand] = []
    current_cmd: list[str] = []
    current_word: list[str] = []
    word_active = False
    in_single = False
    in_double = False
    pending_heredocs: list[tuple[str, bool]] = []
    expect_heredoc_delim: bool | None = None
    preceding_op: str | None = None

    def flush_word() -> None:
        nonlocal word_active, expect_heredoc_delim
        if not word_active:
            return
        word = "".join(current_word)
        current_word.clear()
        word_active = False
        if expect_heredoc_delim is not None:
            pending_heredocs.append((word, expect_heredoc_delim))
            expect_heredoc_delim = None
        else:
            current_cmd.append(word)

    def flush_cmd(trailing_op: str | None) -> None:
        nonlocal preceding_op
        flush_word()
        if current_cmd:
            commands.append(
                _ShellCommand(
                    tokens=tuple(current_cmd),
                    preceding_op=preceding_op,
                    trailing_op=trailing_op,
                )
            )
            current_cmd.clear()
            preceding_op = trailing_op
        elif trailing_op == ";":
            preceding_op = ";"
        elif trailing_op == "\n" and preceding_op not in ("||", "&&", "|"):
            preceding_op = "\n"

    source = text.replace("\r\n", "\n")
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]

        if in_single:
            if ch == "'":
                in_single = False
            else:
                current_word.append(ch)
            i += 1
            continue

        if in_double:
            if ch == "\\":
                if i + 1 < n and source[i + 1] == "\n":
                    i += 2
                    continue
                if i + 1 < n and source[i + 1] in ('"', "\\", "$", "`"):
                    current_word.append(source[i + 1])
                    i += 2
                    continue
                current_word.append(ch)
                i += 1
                continue
            if ch == '"':
                in_double = False
            else:
                current_word.append(ch)
            i += 1
            continue

        if ch == "\\":
            if i + 1 < n and source[i + 1] == "\n":
                i += 2
                continue
            if i + 1 < n:
                current_word.append(source[i + 1])
                word_active = True
                i += 2
                continue
            i += 1
            continue

        if ch == "'":
            in_single = True
            word_active = True
            i += 1
            continue

        if ch == '"':
            in_double = True
            word_active = True
            i += 1
            continue

        if ch == "#" and not word_active:
            nl = source.find("\n", i)
            i = n if nl == -1 else nl
            continue

        if ch in (" ", "\t"):
            flush_word()
            i += 1
            continue

        if ch == "\n":
            flush_cmd("\n")
            i += 1
            while pending_heredocs and i < n:
                delim, strip_tabs = pending_heredocs.pop(0)
                while i < n:
                    nl = source.find("\n", i)
                    end = n if nl == -1 else nl
                    line_val = source[i:end]
                    i = n if nl == -1 else nl + 1
                    candidate = line_val.lstrip("\t") if strip_tabs else line_val
                    if candidate == delim:
                        break
            continue

        if ch == "<" and i + 1 < n and source[i + 1] == "<":
            if i + 2 < n and source[i + 2] == "<":
                flush_word()
                i += 3
                continue
            flush_word()
            strip_tabs = i + 2 < n and source[i + 2] == "-"
            expect_heredoc_delim = strip_tabs
            i += 3 if strip_tabs else 2
            continue

        if ch in (";", "|", "&"):
            if ch in ("|", "&") and i + 1 < n and source[i + 1] == ch:
                op = ch * 2
                i += 2
            else:
                op = ch
                i += 1
            flush_cmd(op)
            continue

        current_word.append(ch)
        word_active = True
        i += 1

    flush_cmd(None)
    return commands


def _parse_pytest_command(
    tokens: tuple[str, ...],
) -> tuple[list[str], dict[str, str], set[str], bool] | None:
    """Return ``(pytest_args, inline_env, unset_env, clear_env)`` for pytest."""
    inline_env: dict[str, str] = {}
    unset_env: set[str] = set()
    clear_env = False
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        env_match = _ENV_ASSIGN_RE.match(tok)
        if env_match:
            key = env_match.group(1)
            inline_env[key] = env_match.group(2)
            unset_env.discard(key)
            idx += 1
            continue
        if tok == "exec":
            idx += 1
            continue
        if tok == "env":
            idx += 1
            while idx < n:
                arg = tokens[idx]
                arg_env = _ENV_ASSIGN_RE.match(arg)
                if arg in ("-i", "--ignore-environment"):
                    clear_env = True
                    inline_env.clear()
                    unset_env.clear()
                    idx += 1
                elif arg_env:
                    key = arg_env.group(1)
                    inline_env[key] = arg_env.group(2)
                    unset_env.discard(key)
                    idx += 1
                elif arg == "-u":
                    if idx + 1 < n:
                        key = tokens[idx + 1]
                        inline_env.pop(key, None)
                        unset_env.add(key)
                    idx += 2
                elif arg.startswith("--unset="):
                    key = arg.split("=", maxsplit=1)[1]
                    inline_env.pop(key, None)
                    unset_env.add(key)
                    idx += 1
                else:
                    break
            continue
        if tok == "timeout":
            idx += 1
            while idx < n and tokens[idx].startswith("-"):
                flag = tokens[idx]
                idx += 2 if flag in ("-s", "-k") else 1
            if idx < n:
                idx += 1
            continue
        break

    if idx >= n:
        return None

    cmd_name = Path(tokens[idx]).name
    if cmd_name == "pytest":
        return list(tokens[idx + 1 :]), inline_env, unset_env, clear_env
    if _PYTHON_BIN_RE.match(cmd_name):
        j = idx + 1
        while j < n and tokens[j].startswith("-"):
            flag = tokens[j]
            if flag == "-m":
                if j + 1 < n and tokens[j + 1] == "pytest":
                    return list(tokens[j + 2 :]), inline_env, unset_env, clear_env
                return None
            if flag in _ALLOWED_PYTHON_NOARG_FLAGS:
                j += 1
                continue
            if flag in _ALLOWED_PYTHON_VALUE_FLAGS:
                j += 2
                continue
            return None
    return None


def _has_positional_e2e_target(args: list[str]) -> bool:
    """Return True when *args* includes an E2E model positional target."""
    positional_only = False
    idx = 0
    n = len(args)
    while idx < n:
        arg = args[idx]
        if positional_only:
            if _CI_E2E_NODE_ID_RE.fullmatch(arg):
                return True
            idx += 1
            continue
        if arg == "--":
            positional_only = True
            idx += 1
            continue
        if arg in _NON_POSITIONAL_PYTEST_FLAGS:
            idx += 2
            continue
        if arg.startswith("-"):
            idx += 1
            continue
        if _CI_E2E_NODE_ID_RE.fullmatch(arg):
            return True
        idx += 1
    return False


def _select_node_ids_from_pytest_args(
    args: list[str],
    source_label: str,
) -> tuple[list[str], list[str]]:
    """Extract CI E2E positional node IDs and reject selection-altering flags."""
    if not _has_positional_e2e_target(args):
        return [], []

    selected: list[str] = []
    deselected: list[str] = []
    errors: list[str] = []
    positional_only = False
    idx = 0
    n = len(args)

    while idx < n:
        arg = args[idx]
        if positional_only:
            if _CI_E2E_NODE_ID_RE.fullmatch(arg):
                selected.append(arg)
            idx += 1
            continue
        if arg == "--":
            positional_only = True
            idx += 1
            continue
        if arg == "--deselect":
            errors.append(
                f"{source_label}: selection-altering pytest option '--deselect' "
                "is not allowed in CI E2E commands"
            )
            if idx + 1 < n:
                deselected.append(args[idx + 1])
            idx += 2
            continue
        if arg.startswith("--deselect="):
            errors.append(
                f"{source_label}: selection-altering pytest option {arg!r} "
                "is not allowed in CI E2E commands"
            )
            deselected.append(arg.split("=", maxsplit=1)[1])
            idx += 1
            continue
        if arg in _ALLOWED_PYTEST_VALUE_FLAGS:
            idx += 2
            continue
        if arg.startswith("--") and "=" in arg:
            opt_name = arg.split("=", maxsplit=1)[0]
            if opt_name in _ALLOWED_PYTEST_VALUE_FLAGS:
                idx += 1
                continue
        if arg in _ALLOWED_PYTEST_LONG_NOARG_FLAGS:
            idx += 1
            continue
        if arg.startswith("-r") and len(arg) > 2:
            idx += 1
            continue
        if (
            arg.startswith("-")
            and not arg.startswith("--")
            and len(arg) >= 2
            and all(ch in _ALLOWED_PYTEST_SHORT_FLAGS for ch in arg[1:])
        ):
            idx += 1
            continue
        if arg.startswith("-"):
            errors.append(
                f"{source_label}: unsupported or selection-altering pytest option "
                f"{arg!r} in CI E2E command"
            )
            if arg in _NON_POSITIONAL_PYTEST_FLAGS:
                idx += 2
            else:
                idx += 1
            continue
        if _CI_E2E_NODE_ID_RE.fullmatch(arg):
            selected.append(arg)
        idx += 1

    if deselected:
        selected = [
            node_id
            for node_id in selected
            if not any(node_id.startswith(prefix) for prefix in deselected)
        ]
    return selected, errors


def _extract_e2e_node_ids_from_shell(
    text: str,
    source_label: str,
    *,
    required_env: tuple[str, str] | None = None,
    initial_exported_env: dict[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Extract executable pytest E2E node IDs and option errors from shell text."""
    var_values: dict[str, str] = (
        dict(initial_exported_env) if initial_exported_env else {}
    )
    exported_names: set[str] = set(var_values)
    node_ids: list[str] = []
    errors: list[str] = []

    for cmd in _split_shell_commands(text):
        tokens = cmd.tokens
        if tokens[0] == "export":
            unexport = False
            parsing_opts = True
            for arg in tokens[1:]:
                if parsing_opts and arg == "--":
                    parsing_opts = False
                    continue
                if parsing_opts and arg.startswith("-"):
                    if arg == "-n":
                        unexport = True
                    continue
                parsing_opts = False
                assign = _ENV_ASSIGN_RE.match(arg)
                if assign:
                    key, val = assign.group(1), assign.group(2)
                    var_values[key] = val
                    if unexport:
                        exported_names.discard(key)
                    else:
                        exported_names.add(key)
                elif _SHELL_IDENT_RE.fullmatch(arg):
                    if unexport:
                        exported_names.discard(arg)
                    else:
                        exported_names.add(arg)
            continue

        if tokens[0] == "unset":
            for arg in tokens[1:]:
                if arg in ("-v", "--"):
                    continue
                var_values.pop(arg, None)
                exported_names.discard(arg)
            continue

        if all(_ENV_ASSIGN_RE.match(tok) for tok in tokens):
            for tok in tokens:
                assign = _ENV_ASSIGN_RE.match(tok)
                if assign:
                    var_values[assign.group(1)] = assign.group(2)
            continue

        parsed = _parse_pytest_command(tokens)
        if parsed is None:
            continue
        pytest_args, inline_env, unset_env, clear_env = parsed
        if not _has_positional_e2e_target(pytest_args):
            continue

        if cmd.preceding_op in ("||", "&&", "|", "&") or cmd.trailing_op in (
            "||",
            "&&",
            "|",
            "&",
        ):
            bad_op = (
                cmd.preceding_op
                if cmd.preceding_op in ("||", "&&", "|", "&")
                else cmd.trailing_op
            )
            errors.append(
                f"{source_label}: CI E2E pytest command must not be gated by shell "
                f"control operator {bad_op!r}"
            )
            continue

        effective_env = (
            {}
            if clear_env
            else {k: var_values[k] for k in exported_names if k in var_values}
        )
        for key in unset_env:
            effective_env.pop(key, None)
        effective_env.update(inline_env)

        if effective_env.get(_PYTEST_ADDOPTS_ENV_KEY):
            errors.append(
                f"{source_label}: {_PYTEST_ADDOPTS_ENV_KEY} is not allowed in "
                "CI E2E commands"
            )
            continue

        if required_env is not None:
            req_key, req_val = required_env
            if effective_env.get(req_key) != req_val:
                continue

        selected, cmd_errors = _select_node_ids_from_pytest_args(
            pytest_args, source_label
        )
        node_ids.extend(selected)
        errors.extend(cmd_errors)
    return node_ids, errors


def _is_step_disabled(step: dict[str, Any]) -> bool:
    skip_val = step.get("skip")
    if skip_val is not None and skip_val is not False and skip_val != "":
        return True
    if_val = step.get("if")
    return if_val is False or (
        isinstance(if_val, str) and if_val.strip().lower() == "false"
    )


def _merge_yaml_env(
    base_env: dict[str, str],
    raw_env: object,
    rel: str,
    errors: list[str],
) -> dict[str, str]:
    if raw_env is None:
        return dict(base_env)
    if not isinstance(raw_env, dict):
        errors.append(f"{rel}: expected mapping for 'env', got {raw_env!r}")
        return dict(base_env)
    merged = dict(base_env)
    for key, val in raw_env.items():
        if not isinstance(key, str):
            continue
        if val is None:
            merged.pop(key, None)
        else:
            merged[key] = str(val)
    return merged


def _collect_buildkite_steps(
    steps: object,
    rel: str,
    inherited_env: dict[str, str],
    collected: list[_BuildkiteStep],
    errors: list[str],
) -> None:
    if not isinstance(steps, list):
        errors.append(f"{rel}: expected 'steps' list in Buildkite pipeline")
        return
    for step in steps:
        if not isinstance(step, dict):
            continue
        if _is_step_disabled(step):
            continue
        step_env = _merge_yaml_env(inherited_env, step.get("env"), rel, errors)
        nested = step.get("steps")
        if nested is not None:
            _collect_buildkite_steps(nested, rel, step_env, collected, errors)
        step_commands: list[str] = []
        for field in ("command", "commands"):
            val = step.get(field)
            if val is None:
                continue
            if isinstance(val, str):
                step_commands.append(val)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, str):
                        step_commands.append(item)
                    else:
                        errors.append(
                            f"{rel}: non-string entry in step {field!r}: {item!r}"
                        )
            else:
                errors.append(f"{rel}: unexpected type for step {field!r}: {val!r}")
        if step_commands:
            collected.append(
                _BuildkiteStep(commands=tuple(step_commands), env=step_env)
            )


def _extract_pipeline_e2e_node_ids(path: Path, rel: str) -> tuple[list[str], list[str]]:
    """Parse Buildkite YAML and extract executable pytest E2E node IDs."""
    try:
        doc = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeySafeLoader)
    except yaml.YAMLError as exc:
        return [], [f"{rel}: invalid Buildkite YAML ({exc})"]
    if not isinstance(doc, dict):
        return [], [f"{rel}: Buildkite pipeline must be a YAML mapping"]

    errors: list[str] = []
    pipeline_env = _merge_yaml_env({}, doc.get("env"), rel, errors)
    collected_steps: list[_BuildkiteStep] = []
    _collect_buildkite_steps(
        doc.get("steps"), rel, pipeline_env, collected_steps, errors
    )
    node_ids: list[str] = []
    for step in collected_steps:
        step_script = "\n".join(step.commands)
        step_ids, step_errs = _extract_e2e_node_ids_from_shell(
            step_script,
            rel,
            initial_exported_env=step.env,
        )
        node_ids.extend(step_ids)
        errors.extend(step_errs)
    return node_ids, errors


def check_ci_e2e_node_id_parity(root: Path = ROOT) -> list[str]:
    """Verify Buildkite CUDA E2E node IDs stay in sync with tests/e2e/README.md."""
    repo_files = _list_repo_files(root)
    required = (
        _CI_READY_PIPELINE,
        _CI_MERGE_PIPELINE,
        _CI_WEEKLY_PIPELINE,
        _E2E_README,
    )
    missing = [rel for rel in required if not (root / rel).is_file()]
    if missing:
        return [f"{rel}: file missing" for rel in missing]

    errors: list[str] = []
    ready_ids, ready_errs = _extract_pipeline_e2e_node_ids(
        root / _CI_READY_PIPELINE, _CI_READY_PIPELINE
    )
    merge_ids, merge_errs = _extract_pipeline_e2e_node_ids(
        root / _CI_MERGE_PIPELINE, _CI_MERGE_PIPELINE
    )
    weekly_ids, weekly_errs = _extract_pipeline_e2e_node_ids(
        root / _CI_WEEKLY_PIPELINE, _CI_WEEKLY_PIPELINE
    )
    errors.extend(ready_errs)
    errors.extend(merge_errs)
    errors.extend(weekly_errs)

    for rel, ids in (
        (_CI_READY_PIPELINE, ready_ids),
        (_CI_MERGE_PIPELINE, merge_ids),
        (_CI_WEEKLY_PIPELINE, weekly_ids),
    ):
        if not ids:
            errors.append(f"{rel}: no pytest E2E node IDs found")
        if len(ids) != len(set(ids)):
            errors.append(f"{rel}: duplicate pytest E2E node IDs found")

    if ready_ids != merge_ids:
        errors.append(
            f"{_CI_MERGE_PIPELINE}: E2E node IDs diverge from {_CI_READY_PIPELINE}"
        )

    readme_text = (root / _E2E_README).read_text(encoding="utf-8")
    readme_ready_ids: list[str] = []
    for block in _extract_visible_fenced_blocks_in_section(
        readme_text, _E2E_PR_GATE_SECTION, include_subsections=False
    ):
        block_ids, block_errs = _extract_e2e_node_ids_from_shell(
            block,
            _E2E_README,
            required_env=(_GPU_BACKEND_ENV_KEY, _GPU_BACKEND_ENV_VALUE),
        )
        readme_ready_ids.extend(block_ids)
        errors.extend(block_errs)
    if readme_ready_ids != ready_ids:
        errors.append(
            f"{_E2E_README}: GPU PR/merge gate E2E node IDs diverge from "
            f"{_CI_READY_PIPELINE}"
        )

    readme_weekly_ids: list[str] = []
    for block in _extract_visible_fenced_blocks_in_section(
        readme_text, _E2E_WEEKLY_SECTION, include_subsections=False
    ):
        block_ids, block_errs = _extract_e2e_node_ids_from_shell(block, _E2E_README)
        readme_weekly_ids.extend(block_ids)
        errors.extend(block_errs)
    if readme_weekly_ids != weekly_ids:
        errors.append(
            f"{_E2E_README}: Weekly GSM8K E2E node IDs diverge from "
            f"{_CI_WEEKLY_PIPELINE}"
        )

    seen_files: set[str] = set()
    for node_id in ready_ids + merge_ids + weekly_ids:
        test_file = node_id.split("::", maxsplit=1)[0]
        if test_file in seen_files:
            continue
        seen_files.add(test_file)
        if test_file not in repo_files:
            errors.append(
                f"{test_file}: test file referenced by CI E2E node ID {node_id!r} "
                "does not exist"
            )
    return errors


def run_all_checks(root: Path = ROOT) -> list[str]:
    """Run all documentation and design-contract checks."""
    checks = (
        check_markdown_links,
        check_doc_navigation_and_headings,
        check_top_level_guide_visibility,
        check_design_frontmatter_and_status,
        check_module_ownership,
        check_validation_paths,
        check_codeowners_alignment,
        check_patch_inventory,
        check_code_doc_references,
        check_ci_e2e_node_id_parity,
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
