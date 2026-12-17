"""Configuration and ignore rules for the local job-hunter Development RAG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_CHROMA_DIR = Path(".cache/dev_rag_chroma")
DEFAULT_COLLECTION_NAME = "job_hunter_dev"
DEFAULT_INCLUDE_DIRS: tuple[str, ...] = ("src", "tests")
DEFAULT_INCLUDE_FILES: tuple[str, ...] = ("docs/SYSTEM_REFERENCE.md", "AGENTS.md")
DEFAULT_LOGS_DIR = "logs"

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        "pw_chrome_profile",
        ".venv",
        "venv",
        "__pycache__",
        ".git",
        ".cache",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
    }
)
DEFAULT_IGNORED_FILES: frozenset[str] = frozenset(
    {
        ".env",
        "candidate.json",
        "cv.txt",
    }
)
DEFAULT_IGNORED_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pdf",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".pyc",
        ".pyo",
        ".png",
        ".jpg",
        ".jpeg",
        ".zip",
        ".whl",
    }
)


@dataclass(frozen=True)
class DevRagConfig:
    """Immutable configuration controlling which project files are indexed into ChromaDB."""

    project_root: Path = Path(".")
    chroma_dir: Path = DEFAULT_CHROMA_DIR
    collection_name: str = DEFAULT_COLLECTION_NAME
    include_dirs: tuple[str, ...] = DEFAULT_INCLUDE_DIRS
    include_files: tuple[str, ...] = DEFAULT_INCLUDE_FILES
    logs_dir: str = DEFAULT_LOGS_DIR
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS
    ignored_files: frozenset[str] = DEFAULT_IGNORED_FILES
    ignored_suffixes: frozenset[str] = DEFAULT_IGNORED_SUFFIXES

    def resolved_chroma_dir(self) -> Path:
        """Return absolute path to the persistent ChromaDB directory."""
        if self.chroma_dir.is_absolute():
            return self.chroma_dir
        return (self.project_root / self.chroma_dir).resolve()

    def resolved_logs_dir(self) -> Path:
        """Return absolute path to the runtime logs directory."""
        logs_path = Path(self.logs_dir)
        if logs_path.is_absolute():
            return logs_path
        return (self.project_root / logs_path).resolve()

    def is_ignored_path(self, path: Path) -> bool:
        """Return True when ``path`` must never be indexed (secrets, profiles, PDFs, DBs)."""
        try:
            rel = path.resolve().relative_to(self.project_root.resolve())
            parts = rel.parts
        except ValueError:
            parts = path.parts

        for part in parts[:-1]:
            if part in self.ignored_dirs:
                return True

        name = path.name
        if name in self.ignored_dirs or name in self.ignored_files:
            return True
        if name.startswith(".env.") and name != ".env.example":
            return True
        if path.suffix.lower() in self.ignored_suffixes:
            return True
        return False
