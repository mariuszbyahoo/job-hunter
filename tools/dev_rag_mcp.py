"""Local FastMCP server exposing job-hunter Development RAG over stdio."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

# Ensure repo root is importable when launched directly via `python tools/dev_rag_mcp.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.dev_rag.config import DevRagConfig
from tools.dev_rag.indexer import ProjectIndexer
from tools.dev_rag.log_analyzer import format_log_summary, summarize_log_issues
from tools.dev_rag.retriever import DevRetriever, format_results
from tools.dev_rag.store import ChromaDevStore

MCP_SERVER_NAME = "job-hunter-dev-rag"


class DevRagService:
    """Facade wiring DevRagConfig, ChromaDevStore, ProjectIndexer, and DevRetriever."""

    def __init__(
        self,
        *,
        config: DevRagConfig | None = None,
        store: ChromaDevStore | None = None,
        indexer: ProjectIndexer | None = None,
        retriever: DevRetriever | None = None,
    ) -> None:
        self._config = config or DevRagConfig(project_root=_REPO_ROOT)
        self._store = store
        self._indexer = indexer
        self._retriever = retriever

    def _get_store(self) -> ChromaDevStore:
        if self._store is None:
            self._store = ChromaDevStore(
                chroma_dir=self._config.resolved_chroma_dir(),
                collection_name=self._config.collection_name,
            )
        return self._store

    def _get_indexer(self) -> ProjectIndexer:
        if self._indexer is None:
            self._indexer = ProjectIndexer(config=self._config, store=self._get_store())
        return self._indexer

    def _get_retriever(self) -> DevRetriever:
        if self._retriever is None:
            self._retriever = DevRetriever(store=self._get_store())
        return self._retriever

    def search_project(
        self,
        query: str,
        source_types: list[str] | None = None,
        top_k: int = 6,
    ) -> str:
        """Search indexed code, tests, docs, and logs with symbol-aware reranking."""
        results = self._get_retriever().search(
            query,
            source_types=source_types,
            top_k=top_k,
        )
        return format_results(results)

    def summarize_log_issues(self, limit_files: int = 5) -> str:
        """Deterministically summarize dead domains, Cloudflare hits, API errors, and totals."""
        summary = summarize_log_issues(
            self._config.resolved_logs_dir(),
            limit_files=limit_files,
        )
        return format_log_summary(summary)

    def reindex_project(self) -> str:
        """Run incremental SHA-256 sync into embedded ChromaDB and return formatted stats."""
        stats = self._get_indexer().index()
        return (
            "Reindex complete: "
            f"files_scanned={stats.files_scanned}, "
            f"added={stats.chunks_added}, "
            f"updated={stats.chunks_updated}, "
            f"deleted={stats.chunks_deleted}, "
            f"unchanged={stats.chunks_unchanged}"
        )


def _resolve_mcp_server_class() -> type[Any]:
    """Import ``MCPServer`` (mcp >= 2.x) with fallback to ``FastMCP`` (mcp 1.x)."""
    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer
    except ImportError:
        pass

    try:
        from mcp.server.fastmcp import FastMCP

        return FastMCP
    except ImportError as exc:
        raise RuntimeError(
            "The 'mcp' package is required to run dev_rag_mcp.py. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc


def create_mcp_server(
    *,
    service: DevRagService | None = None,
    fastmcp_cls: type[Any] | None = None,
) -> Any:
    """Create and configure the ``job-hunter-dev-rag`` MCP server with 3 RAG tools."""
    active_service = service or DevRagService()
    server_cls = fastmcp_cls if fastmcp_cls is not None else _resolve_mcp_server_class()
    mcp = server_cls(MCP_SERVER_NAME)

    @mcp.tool()
    def search_project(
        query: str,
        source_types: list[str] | None = None,
        top_k: int = 6,
    ) -> str:
        """Search job-hunter code, tests, docs, and logs with symbol-aware retrieval."""
        return active_service.search_project(
            query=query,
            source_types=source_types,
            top_k=top_k,
        )

    @mcp.tool()
    def summarize_log_issues(limit_files: int = 5) -> str:
        """Summarize dead/404 domains, Cloudflare challenges, API errors, and run totals."""
        return active_service.summarize_log_issues(limit_files=limit_files)

    @mcp.tool()
    def reindex_project() -> str:
        """Incrementally re-index job-hunter code, tests, docs, and logs into ChromaDB."""
        return active_service.reindex_project()

    return mcp


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for ``tools/dev_rag_mcp.py``."""
    parser = argparse.ArgumentParser(
        description="Local Development RAG MCP server for job-hunter (ChromaDB + FastMCP).",
    )
    parser.add_argument(
        "--reindex-only",
        action="store_true",
        help="Run incremental ChromaDB re-indexing and exit without starting stdio MCP server.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=_REPO_ROOT,
        help="Repository root directory to index (defaults to job-hunter root).",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    service: DevRagService | None = None,
    server_factory: Callable[..., Any] = create_mcp_server,
) -> int:
    """Entry point supporting ``--reindex-only`` and stdio MCP server execution."""
    args = build_arg_parser().parse_args(argv)
    active_service = service or DevRagService(
        config=DevRagConfig(project_root=args.project_root.resolve())
    )

    if args.reindex_only:
        print(active_service.reindex_project())
        return 0

    server = server_factory(service=active_service)
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
