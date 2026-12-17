"""Deterministic AST, Markdown, and log chunkers for the local Development RAG."""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from typing import Literal

SourceType = Literal["code", "test", "doc", "log"]

DEFAULT_LOG_BLOCK_MAX_LINES = 12
DEFAULT_LOG_BLOCK_MAX_CHARS = 1800

_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")

_LOG_EVENT_MATCHERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("run_summary", re.compile(r"\bRun summary:", re.IGNORECASE)),
    ("discovery_summary", re.compile(r"\bDiscovery summary:", re.IGNORECASE)),
    ("needs_verification", re.compile(r"\bNeeds verification\b", re.IGNORECASE)),
    ("cloudflare", re.compile(r"\bCloudflare(?:/bot)?\b", re.IGNORECASE)),
    ("prefiltered", re.compile(r"\bPre-filtered\b", re.IGNORECASE)),
    ("error", re.compile(r"\|\s*ERROR\s*\||\b(?:429|503|RESOURCE_EXHAUSTED|UNAVAILABLE)\b")),
    ("warning", re.compile(r"\|\s*WARNING\s*\|")),
    ("evaluated", re.compile(r"\bEvaluated\b")),
)


@dataclass(frozen=True)
class RagChunk:
    """Single indexable unit of code, test, documentation, or runtime log."""

    chunk_id: str
    source_type: SourceType
    path: str
    symbol: str
    line_start: int
    line_end: int
    content: str
    content_hash: str


def compute_content_hash(content: str) -> str:
    """Return deterministic SHA-256 hex digest for ``content``."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def build_chunk_id(
    source_type: SourceType,
    path: str,
    symbol: str,
    occurrence: int = 1,
) -> str:
    """Build a stable, deterministic chunk ID for incremental ChromaDB upserts."""
    suffix = "" if occurrence <= 1 else f"#{occurrence}"
    return f"{source_type}:{path}:{symbol}{suffix}"


def _make_chunk(
    *,
    source_type: SourceType,
    path: str,
    symbol: str,
    line_start: int,
    line_end: int,
    content: str,
    seen_counts: dict[str, int],
) -> RagChunk:
    count = seen_counts.get(symbol, 0) + 1
    seen_counts[symbol] = count
    normalized_content = content.rstrip()
    return RagChunk(
        chunk_id=build_chunk_id(source_type, path, symbol, occurrence=count),
        source_type=source_type,
        path=path,
        symbol=symbol,
        line_start=line_start,
        line_end=line_end,
        content=normalized_content,
        content_hash=compute_content_hash(normalized_content),
    )


def _node_start_line(node: ast.AST) -> int:
    decorators = getattr(node, "decorator_list", ())
    start = getattr(node, "lineno", 1)
    for dec in decorators:
        dec_line = getattr(dec, "lineno", start)
        if dec_line < start:
            start = dec_line
    return start


def _slice_lines(lines: list[str], start: int, end: int) -> str:
    clamped_start = max(1, start)
    clamped_end = min(len(lines), max(clamped_start, end))
    return "\n".join(lines[clamped_start - 1 : clamped_end])


def chunk_python_file(
    path: str,
    text: str,
    *,
    source_type: SourceType = "code",
) -> list[RagChunk]:
    """Split a Python file into full AST classes, methods, and functions with line ranges."""
    if not text.strip():
        return []

    lines = text.splitlines()
    seen_counts: dict[str, int] = {}

    try:
        tree = ast.parse(text, filename=path)
    except SyntaxError:
        return [
            _make_chunk(
                source_type=source_type,
                path=path,
                symbol="<module:syntax_error>",
                line_start=1,
                line_end=len(lines),
                content=text,
                seen_counts=seen_counts,
            )
        ]

    chunks: list[RagChunk] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = _node_start_line(node)
            end = getattr(node, "end_lineno", start) or start
            chunks.append(
                _make_chunk(
                    source_type=source_type,
                    path=path,
                    symbol=node.name,
                    line_start=start,
                    line_end=end,
                    content=_slice_lines(lines, start, end),
                    seen_counts=seen_counts,
                )
            )
        elif isinstance(node, ast.ClassDef):
            cls_start = _node_start_line(node)
            cls_end = getattr(node, "end_lineno", cls_start) or cls_start
            methods = [
                item
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if not methods:
                chunks.append(
                    _make_chunk(
                        source_type=source_type,
                        path=path,
                        symbol=node.name,
                        line_start=cls_start,
                        line_end=cls_end,
                        content=_slice_lines(lines, cls_start, cls_end),
                        seen_counts=seen_counts,
                    )
                )
            else:
                first_method_start = _node_start_line(methods[0])
                header_end = max(cls_start, first_method_start - 1)
                chunks.append(
                    _make_chunk(
                        source_type=source_type,
                        path=path,
                        symbol=node.name,
                        line_start=cls_start,
                        line_end=header_end,
                        content=_slice_lines(lines, cls_start, header_end),
                        seen_counts=seen_counts,
                    )
                )
                for method in methods:
                    m_start = _node_start_line(method)
                    m_end = getattr(method, "end_lineno", m_start) or m_start
                    chunks.append(
                        _make_chunk(
                            source_type=source_type,
                            path=path,
                            symbol=f"{node.name}.{method.name}",
                            line_start=m_start,
                            line_end=m_end,
                            content=_slice_lines(lines, m_start, m_end),
                            seen_counts=seen_counts,
                        )
                    )

    if not chunks:
        chunks.append(
            _make_chunk(
                source_type=source_type,
                path=path,
                symbol="<module>",
                line_start=1,
                line_end=len(lines),
                content=text,
                seen_counts=seen_counts,
            )
        )

    return chunks


def chunk_markdown_file(path: str, text: str) -> list[RagChunk]:
    """Split a Markdown file on ``##`` and ``###`` headings while preserving heading hierarchy."""
    if not text.strip():
        return []

    lines = text.splitlines()
    seen_counts: dict[str, int] = {}
    chunks: list[RagChunk] = []

    h1 = ""
    h2 = ""
    current_symbol = "<preamble>"
    current_start = 1
    current_lines: list[str] = []
    in_fence = False

    def _flush(end_line: int) -> None:
        nonlocal current_lines
        body = "\n".join(current_lines).strip()
        if body:
            chunks.append(
                _make_chunk(
                    source_type="doc",
                    path=path,
                    symbol=current_symbol,
                    line_start=current_start,
                    line_end=max(current_start, end_line),
                    content=body,
                    seen_counts=seen_counts,
                )
            )
        current_lines = []

    for line_no, line in enumerate(lines, start=1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        heading_match = None if in_fence else _MD_HEADING_RE.match(line)
        if heading_match:
            hashes, title = heading_match.group(1), heading_match.group(2).strip()
            level = len(hashes)
            if level == 1:
                h1 = title
                current_lines.append(line)
                continue

            _flush(line_no - 1)
            if level == 2:
                h2 = title
                parts = [p for p in (h1, h2) if p]
            else:
                parts = [p for p in (h1, h2, title) if p]
            current_symbol = " > ".join(parts)
            current_start = line_no
            current_lines = [line]
        else:
            current_lines.append(line)

    _flush(len(lines))
    return chunks


def _classify_log_line(line: str) -> str | None:
    """Return event category for high-signal log lines, or None for routine noise."""
    for category, pattern in _LOG_EVENT_MATCHERS:
        if pattern.search(line):
            return category
    return None


def chunk_log_file(
    path: str,
    text: str,
    *,
    max_block_lines: int = DEFAULT_LOG_BLOCK_MAX_LINES,
    max_block_chars: int = DEFAULT_LOG_BLOCK_MAX_CHARS,
) -> list[RagChunk]:
    """Group meaningful runtime log events into compact logical blocks for RAG search."""
    if not text.strip():
        return []

    lines = text.splitlines()
    seen_counts: dict[str, int] = {}
    chunks: list[RagChunk] = []

    block_category = ""
    block_start = 0
    block_end = 0
    block_lines: list[str] = []
    block_chars = 0

    def _flush() -> None:
        nonlocal block_category, block_start, block_end, block_lines, block_chars
        if block_lines:
            chunks.append(
                _make_chunk(
                    source_type="log",
                    path=path,
                    symbol=block_category or "log_events",
                    line_start=block_start,
                    line_end=block_end,
                    content="\n".join(block_lines),
                    seen_counts=seen_counts,
                )
            )
        block_category = ""
        block_start = 0
        block_end = 0
        block_lines = []
        block_chars = 0

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        category = _classify_log_line(line)
        if category is None:
            continue

        # Keep summary lines crisp as standalone or grouped logical blocks by category.
        if block_lines and (
            category != block_category
            or len(block_lines) >= max_block_lines
            or block_chars + len(line) > max_block_chars
        ):
            _flush()

        if not block_lines:
            block_category = category
            block_start = line_no
        block_end = line_no
        block_lines.append(line)
        block_chars += len(line) + 1

    _flush()
    return chunks
