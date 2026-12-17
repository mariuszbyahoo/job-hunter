"""Offline unit tests for tools/dev_rag_mcp.py (FastMCP tools and --reindex-only CLI)."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from tools.dev_rag.config import DevRagConfig
from tools.dev_rag.indexer import IndexStats
from tools.dev_rag.store import SearchResult
from tools.dev_rag_mcp import DevRagService, create_mcp_server, main


class _FakeFastMCP:
    """Minimal FastMCP double capturing server name, registered tools, and run() transport."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.tools: dict[str, Any] = {}
        self.run_transports: list[str] = []

    def tool(self):
        def _decorator(fn):
            self.tools[fn.__name__] = fn
            return fn

        return _decorator

    def run(self, *, transport: str = "stdio") -> None:
        self.run_transports.append(transport)


class _FakeIndexer:
    def __init__(self, stats: IndexStats) -> None:
        self._stats = stats
        self.calls = 0

    def index(self) -> IndexStats:
        self.calls += 1
        return self._stats


class _FakeRetriever:
    def __init__(self, results: list[SearchResult]) -> None:
        self._results = results
        self.calls: list[tuple[str, list[str] | None, int]] = []

    def search(self, query: str, *, source_types=None, top_k: int = 6) -> list[SearchResult]:
        self.calls.append((query, list(source_types) if source_types else None, top_k))
        return list(self._results)


class TestDevRagMcpServer(unittest.TestCase):
    def test_registers_three_mcp_tools_and_delegates_to_service(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            logs_dir = root / "logs"
            logs_dir.mkdir()
            (logs_dir / "job-hunter-20261217-043018.log").write_text(
                "2026-12-17 04:30:33 | WARNING | src.runner | Needs verification (expired/missing listing) 'Role' (https://startup.jobs/1): HTTP 404\n",
                encoding="utf-8",
            )

            sample_result = SearchResult(
                chunk_id="code:src/runner.py:_safe_close_page",
                source_type="code",
                path="src/runner.py",
                symbol="_safe_close_page",
                line_start=640,
                line_end=648,
                content="def _safe_close_page(page): ...",
                distance=0.10,
            )
            fake_retriever = _FakeRetriever([sample_result])
            fake_indexer = _FakeIndexer(
                IndexStats(
                    files_scanned=12,
                    chunks_added=5,
                    chunks_updated=2,
                    chunks_deleted=1,
                    chunks_unchanged=40,
                )
            )
            service = DevRagService(
                config=DevRagConfig(project_root=root),
                indexer=fake_indexer,  # type: ignore[arg-type]
                retriever=fake_retriever,  # type: ignore[arg-type]
            )

            server = create_mcp_server(service=service, fastmcp_cls=_FakeFastMCP)
            self.assertEqual(server.name, "job-hunter-dev-rag")
            self.assertEqual(
                set(server.tools.keys()),
                {"search_project", "summarize_log_issues", "reindex_project"},
            )

            search_out = server.tools["search_project"](
                query="_safe_close_page",
                source_types=["code"],
                top_k=4,
            )
            self.assertIn("[code] src/runner.py:640-648 (_safe_close_page)", search_out)
            self.assertEqual(fake_retriever.calls, [("_safe_close_page", ["code"], 4)])

            log_out = server.tools["summarize_log_issues"](limit_files=3)
            self.assertIn("startup.jobs", log_out)

            reindex_out = server.tools["reindex_project"]()
            self.assertEqual(fake_indexer.calls, 1)
            self.assertIn("files_scanned=12", reindex_out)
            self.assertIn("added=5", reindex_out)
            self.assertIn("updated=2", reindex_out)
            self.assertIn("deleted=1", reindex_out)
            self.assertIn("unchanged=40", reindex_out)

    def test_cli_reindex_only_runs_indexer_without_starting_mcp_server(self) -> None:
        fake_indexer = _FakeIndexer(
            IndexStats(
                files_scanned=8,
                chunks_added=10,
                chunks_updated=0,
                chunks_deleted=0,
                chunks_unchanged=0,
            )
        )
        service = DevRagService(
            config=DevRagConfig(project_root=Path(".")),
            indexer=fake_indexer,  # type: ignore[arg-type]
            retriever=_FakeRetriever([]),  # type: ignore[arg-type]
        )

        server_created = {"called": False}

        def _fail_if_called(**_kw):
            server_created["called"] = True
            return _FakeFastMCP("should-not-run")

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(
                ["--reindex-only"],
                service=service,
                server_factory=_fail_if_called,
            )

        self.assertEqual(rc, 0)
        self.assertEqual(fake_indexer.calls, 1)
        self.assertFalse(server_created["called"])
        self.assertIn("files_scanned=8", buf.getvalue())

    def test_cli_default_mode_starts_stdio_mcp_server(self) -> None:
        created_server = _FakeFastMCP("job-hunter-dev-rag")
        service = DevRagService(
            config=DevRagConfig(project_root=Path(".")),
            indexer=_FakeIndexer(IndexStats(0, 0, 0, 0, 0)),  # type: ignore[arg-type]
            retriever=_FakeRetriever([]),  # type: ignore[arg-type]
        )

        rc = main(
            [],
            service=service,
            server_factory=lambda **_kw: created_server,
        )

        self.assertEqual(rc, 0)
        self.assertEqual(created_server.run_transports, ["stdio"])

    def test_create_mcp_server_works_with_installed_mcp_sdk(self) -> None:
        service = DevRagService(
            config=DevRagConfig(project_root=Path(".")),
            indexer=_FakeIndexer(IndexStats(0, 0, 0, 0, 0)),  # type: ignore[arg-type]
            retriever=_FakeRetriever([]),  # type: ignore[arg-type]
        )
        server = create_mcp_server(service=service)
        self.assertEqual(server.name, "job-hunter-dev-rag")


if __name__ == "__main__":
    unittest.main()
