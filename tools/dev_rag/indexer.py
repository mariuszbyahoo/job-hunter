"""Incremental project indexer that syncs code, tests, docs, and logs into ChromaDB."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from tools.dev_rag.chunkers import (
    RagChunk,
    SourceType,
    chunk_log_file,
    chunk_markdown_file,
    chunk_python_file,
)
from tools.dev_rag.config import DevRagConfig
from tools.dev_rag.store import ChromaDevStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexStats:
    """Summary counters produced by an incremental ``ProjectIndexer.index()`` run."""

    files_scanned: int
    chunks_added: int
    chunks_updated: int
    chunks_deleted: int
    chunks_unchanged: int


class ProjectIndexer:
    """Walks configured project files and performs SHA-256 incremental sync into ChromaDB."""

    def __init__(self, *, config: DevRagConfig, store: ChromaDevStore) -> None:
        self._config = config
        self._store = store

    def index(self) -> IndexStats:
        """Scan project files, upsert only new/modified chunks, and delete orphaned IDs."""
        discovered = self._collect_target_files()
        current_chunks: dict[str, RagChunk] = {}

        for file_path, source_type in discovered:
            rel_path = self._relative_posix(file_path)
            try:
                text = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                logger.warning("Skipping unreadable file %s: %s", rel_path, exc)
                continue

            for chunk in self._chunk_file(rel_path, text, source_type):
                current_chunks[chunk.chunk_id] = chunk

        existing_hashes = self._store.get_existing_hashes()
        to_upsert: list[RagChunk] = []
        added = 0
        updated = 0
        unchanged = 0

        for cid, chunk in current_chunks.items():
            prev_hash = existing_hashes.get(cid)
            if prev_hash is None:
                to_upsert.append(chunk)
                added += 1
            elif prev_hash != chunk.content_hash:
                to_upsert.append(chunk)
                updated += 1
            else:
                unchanged += 1

        orphan_ids = [cid for cid in existing_hashes if cid not in current_chunks]

        if to_upsert:
            self._store.upsert_chunks(to_upsert)
        if orphan_ids:
            self._store.delete_by_ids(orphan_ids)

        return IndexStats(
            files_scanned=len(discovered),
            chunks_added=added,
            chunks_updated=updated,
            chunks_deleted=len(orphan_ids),
            chunks_unchanged=unchanged,
        )

    def _collect_target_files(self) -> list[tuple[Path, SourceType]]:
        root = self._config.project_root.resolve()
        collected: list[tuple[Path, SourceType]] = []
        seen_paths: set[Path] = set()

        def _add(candidate: Path, source_type: SourceType) -> None:
            resolved = candidate.resolve()
            if resolved in seen_paths or not resolved.is_file():
                return
            if self._config.is_ignored_path(resolved):
                return
            seen_paths.add(resolved)
            collected.append((resolved, source_type))

        for dir_name in self._config.include_dirs:
            dir_path = (root / dir_name).resolve()
            if not dir_path.is_dir() or self._config.is_ignored_path(dir_path):
                continue
            source_type: SourceType = "test" if dir_name.strip("/").endswith("tests") else "code"
            for py_file in sorted(dir_path.rglob("*.py")):
                _add(py_file, source_type)

        for rel_file in self._config.include_files:
            file_path = (root / rel_file).resolve()
            inferred_type: SourceType = (
                "doc" if file_path.suffix.lower() in {".md", ".markdown", ".txt"} else "code"
            )
            _add(file_path, inferred_type)

        logs_dir = self._config.resolved_logs_dir()
        if logs_dir.is_dir() and not self._config.is_ignored_path(logs_dir):
            for log_file in sorted(logs_dir.glob("*.log")):
                _add(log_file, "log")

        return collected

    def _relative_posix(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self._config.project_root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    @staticmethod
    def _chunk_file(rel_path: str, text: str, source_type: SourceType) -> list[RagChunk]:
        if source_type in {"code", "test"}:
            return chunk_python_file(rel_path, text, source_type=source_type)
        if source_type == "doc":
            return chunk_markdown_file(rel_path, text)
        return chunk_log_file(rel_path, text)
