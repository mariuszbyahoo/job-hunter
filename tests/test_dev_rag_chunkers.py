"""Offline unit tests for DevRagConfig and AST/Markdown/log chunkers."""

from __future__ import annotations

import unittest
from pathlib import Path

from tools.dev_rag.chunkers import (
    RagChunk,
    chunk_log_file,
    chunk_markdown_file,
    chunk_python_file,
    compute_content_hash,
)
from tools.dev_rag.config import DevRagConfig


class TestDevRagConfig(unittest.TestCase):
    def test_defaults_and_ignore_rules_protect_sensitive_and_runtime_paths(self) -> None:
        root = Path("/tmp/fake-job-hunter").resolve()
        cfg = DevRagConfig(project_root=root)

        self.assertEqual(cfg.collection_name, "job_hunter_dev")
        self.assertEqual(cfg.include_dirs, ("src", "tests"))
        self.assertIn("docs/SYSTEM_REFERENCE.md", cfg.include_files)
        self.assertIn("AGENTS.md", cfg.include_files)
        self.assertEqual(cfg.resolved_chroma_dir(), root / ".cache/dev_rag_chroma")
        self.assertEqual(cfg.resolved_logs_dir(), root / "logs")

        ignored_paths = [
            root / ".env",
            root / ".env.local",
            root / "candidate.json",
            root / "CV.pdf",
            root / "MB_Resume_10122026.pdf",
            root / ".cache/seen_opportunities.db",
            root / "pw_chrome_profile/Default/Cookies",
            root / ".venv/lib/python3.12/site-packages/foo.py",
            root / "src/__pycache__/runner.cpython-312.pyc",
            root / ".git/config",
        ]
        for path in ignored_paths:
            with self.subTest(ignored=str(path)):
                self.assertTrue(cfg.is_ignored_path(path))

        allowed_paths = [
            root / "src/runner.py",
            root / "tests/test_runner.py",
            root / "docs/SYSTEM_REFERENCE.md",
            root / "AGENTS.md",
            root / "logs/job-hunter-20261217-043018.log",
        ]
        for path in allowed_paths:
            with self.subTest(allowed=str(path)):
                self.assertFalse(cfg.is_ignored_path(path))


class TestDevRagChunkers(unittest.TestCase):
    def test_chunk_python_file_extracts_classes_methods_functions_and_line_ranges(self) -> None:
        source = (
            '"""Sample module."""\n'
            "\n"
            "def helper(x: int) -> int:\n"
            "    return x + 1\n"
            "\n"
            "class Worker:\n"
            '    """Runs jobs."""\n'
            "\n"
            "    def run(self) -> str:\n"
            '        return "ok"\n'
            "\n"
            "    @staticmethod\n"
            "    def ping() -> bool:\n"
            "        return True\n"
        )
        chunks = chunk_python_file("src/sample.py", source, source_type="code")
        by_symbol = {c.symbol: c for c in chunks}

        self.assertIn("helper", by_symbol)
        self.assertIn("Worker", by_symbol)
        self.assertIn("Worker.run", by_symbol)
        self.assertIn("Worker.ping", by_symbol)

        self.assertEqual(by_symbol["helper"].line_start, 3)
        self.assertEqual(by_symbol["helper"].line_end, 4)
        self.assertEqual(by_symbol["Worker.run"].line_start, 9)
        self.assertEqual(by_symbol["Worker.run"].line_end, 10)
        # Decorator line is included in Worker.ping range.
        self.assertEqual(by_symbol["Worker.ping"].line_start, 12)
        self.assertEqual(by_symbol["Worker.ping"].line_end, 14)
        self.assertTrue(all(c.source_type == "code" for c in chunks))
        self.assertTrue(all(c.path == "src/sample.py" for c in chunks))

        # Deterministic chunk_id and SHA-256 content_hash across repeated calls.
        chunks_again = chunk_python_file("src/sample.py", source, source_type="code")
        self.assertEqual([c.chunk_id for c in chunks], [c.chunk_id for c in chunks_again])
        self.assertEqual([c.content_hash for c in chunks], [c.content_hash for c in chunks_again])
        self.assertEqual(
            by_symbol["helper"].content_hash,
            compute_content_hash(by_symbol["helper"].content),
        )

    def test_chunk_python_file_handles_syntax_errors_gracefully(self) -> None:
        broken = "def broken(:\n    pass\n"
        chunks = chunk_python_file("src/broken.py", broken, source_type="test")

        self.assertEqual(len(chunks), 1)
        self.assertIsInstance(chunks[0], RagChunk)
        self.assertEqual(chunks[0].source_type, "test")
        self.assertEqual(chunks[0].line_start, 1)
        self.assertEqual(chunks[0].line_end, 2)
        self.assertIn("syntax_error", chunks[0].symbol)
        self.assertIn("def broken(:", chunks[0].content)

    def test_chunk_markdown_file_splits_h2_and_h3_preserving_hierarchy(self) -> None:
        md = (
            "# System Reference\n"
            "\n"
            "Intro paragraph.\n"
            "\n"
            "## 3. Modules\n"
            "Overview of modules.\n"
            "\n"
            "### 3.1 src/runner.py\n"
            "Runs Playwright sessions.\n"
            "```python\n"
            "## not a real heading inside code fence\n"
            "```\n"
            "\n"
            "### 3.2 src/prefilter.py\n"
            "Filters roles and compensation.\n"
        )
        chunks = chunk_markdown_file("docs/SYSTEM_REFERENCE.md", md)
        symbols = [c.symbol for c in chunks]

        self.assertTrue(all(c.source_type == "doc" for c in chunks))
        self.assertTrue(any("3. Modules" in s and "3.1 src/runner.py" in s for s in symbols))
        self.assertTrue(any("3. Modules" in s and "3.2 src/prefilter.py" in s for s in symbols))
        # Fenced heading must NOT create a separate chunk.
        self.assertFalse(any("not a real heading" in s for s in symbols))
        runner_chunk = next(c for c in chunks if "3.1 src/runner.py" in c.symbol)
        self.assertIn("## not a real heading inside code fence", runner_chunk.content)
        self.assertEqual(runner_chunk.line_start, 8)

    def test_chunk_log_file_groups_meaningful_events_into_compact_blocks(self) -> None:
        log_text = "\n".join(
            [
                "2026-12-17 04:30:18 | INFO     | root | Logging run output to logs/run.log",
                "2026-12-17 04:30:27 | INFO     | root | Discovery summary: 29 selected | raw=[remotive=3] | duplicates=2 | skipped_seen=10",
                '2026-12-17 04:30:28 | INFO     | httpx2 | HTTP Request: POST https://generativelanguage.googleapis.com/v1/models/gemini:generateContent "HTTP/1.1 200 OK"',
                "2026-12-17 04:30:28 | INFO     | src.runner | Evaluated 'Role A' (a.com) [https://a.com/1]: score=85/100 decision=pass type=software_engineer | Good",
                "2026-12-17 04:30:33 | WARNING  | src.runner | Needs verification (expired/missing listing) 'Role A' (https://a.com/1): HTTP 410 (listing removed/gone)",
                "2026-12-17 04:31:09 | WARNING  | src.runner | Cloudflare/bot challenge detected for 'Role B' (https://startup.jobs/2): title matched 'just a moment'",
                "2026-12-17 04:31:13 | INFO     | src.runner | Pre-filtered 'Role C' (web_1): requires German language",
                "2026-12-17 04:31:20 | ERROR    | src.evaluator | Transient Gemini API error 429 RESOURCE_EXHAUSTED",
                "2026-12-17 04:32:00 | INFO     | src.runner | Run summary: stop_reason='Done' rounds=1 evaluated=2 qualified=1 rejected=0 needs_verification=1 prefiltered=1 duplicates=2 failed=0 unprocessed=0",
            ]
        )
        chunks = chunk_log_file("logs/job-hunter-20261217-043018.log", log_text)

        self.assertGreaterEqual(len(chunks), 2)
        # Compact logical grouping: fewer chunks than total raw lines.
        self.assertLess(len(chunks), len(log_text.splitlines()))
        self.assertTrue(all(c.source_type == "log" for c in chunks))
        merged = "\n".join(c.content for c in chunks)
        self.assertIn("Discovery summary", merged)
        self.assertIn("Needs verification", merged)
        self.assertIn("Cloudflare/bot challenge", merged)
        self.assertIn("Pre-filtered", merged)
        self.assertIn("429 RESOURCE_EXHAUSTED", merged)
        self.assertIn("Run summary", merged)
        # Routine HTTP 200 httpx chatter is omitted from indexed log blocks.
        self.assertNotIn("HTTP/1.1 200 OK", merged)


if __name__ == "__main__":
    unittest.main()
