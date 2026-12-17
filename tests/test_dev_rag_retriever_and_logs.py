"""Offline unit tests for symbol-aware DevRetriever and deterministic log analyzer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.dev_rag.log_analyzer import (
    LogIssuesSummary,
    format_log_summary,
    summarize_log_issues,
)
from tools.dev_rag.retriever import DevRetriever, format_results
from tools.dev_rag.store import SearchResult


class _StubStore:
    """Deterministic stub returning fixed candidate SearchResults for reranking tests."""

    def __init__(self, candidates: list[SearchResult]) -> None:
        self._candidates = candidates
        self.last_top_k: int | None = None
        self.last_source_types: list[str] | None = None

    def query(
        self,
        query_text: str,
        *,
        source_types=None,
        top_k: int = 6,
    ) -> list[SearchResult]:
        del query_text
        self.last_top_k = top_k
        self.last_source_types = list(source_types) if source_types else None
        return list(self._candidates[:top_k])


class TestDevRetriever(unittest.TestCase):
    def test_symbol_and_keyword_boost_promotes_exact_matches_and_fetches_2x_candidates(
        self,
    ) -> None:
        generic_near = SearchResult(
            chunk_id="code:src/runner.py:ApplicationRunner.run_all",
            source_type="code",
            path="src/runner.py",
            symbol="ApplicationRunner.run_all",
            line_start=90,
            line_end=150,
            content="def run_all(self): orchestrates evaluation rounds.",
            distance=0.25,
        )
        exact_symbol = SearchResult(
            chunk_id="code:src/runner.py:_safe_close_page",
            source_type="code",
            path="src/runner.py",
            symbol="_safe_close_page",
            line_start=640,
            line_end=650,
            content="def _safe_close_page(page): close tab safely on HTTP 410 or 404.",
            distance=0.45,
        )
        unrelated = SearchResult(
            chunk_id="doc:docs/SYSTEM_REFERENCE.md:Overview",
            source_type="doc",
            path="docs/SYSTEM_REFERENCE.md",
            symbol="Overview",
            line_start=1,
            line_end=20,
            content="General system architecture.",
            distance=0.30,
        )

        store = _StubStore([generic_near, unrelated, exact_symbol])
        retriever = DevRetriever(store=store)  # type: ignore[arg-type]

        results = retriever.search(
            "Where is _safe_close_page called for HTTP 410?",
            source_types=["code"],
            top_k=2,
        )

        self.assertEqual(store.last_top_k, 4)
        self.assertEqual(store.last_source_types, ["code"])
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].symbol, "_safe_close_page")

    def test_format_results_renders_standard_header_and_handles_empty(self) -> None:
        self.assertIn("No matching", format_results([]))

        sample = SearchResult(
            chunk_id="code:src/browser/safety.py:is_forbidden_submit_control",
            source_type="code",
            path="src/browser/safety.py",
            symbol="is_forbidden_submit_control",
            line_start=70,
            line_end=111,
            content="def is_forbidden_submit_control(control): ...",
            distance=0.12,
        )
        formatted = format_results([sample])
        self.assertIn(
            "[code] src/browser/safety.py:70-111 (is_forbidden_submit_control)",
            formatted,
        )
        self.assertIn("def is_forbidden_submit_control", formatted)


class TestLogAnalyzer(unittest.TestCase):
    def test_summarize_log_issues_parses_dead_domains_cloudflare_errors_prefilters_and_totals(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            logs_dir = Path(tmp_dir)
            # Older file (should be skipped when limit_files=2).
            (logs_dir / "job-hunter-20261215-010000.log").write_text(
                "2026-12-15 01:00:00 | WARNING | src.runner | Needs verification (expired/missing listing) 'Old' (https://old.example.com/1): HTTP 404\n",
                encoding="utf-8",
            )
            # Newer completed run with explicit Run summary line.
            (logs_dir / "job-hunter-20261217-030000.log").write_text(
                "\n".join(
                    [
                        "2026-12-17 03:00:10 | WARNING  | src.runner | Needs verification (expired/missing listing) 'Role 1' (https://www.jobleads.com/a): HTTP 410 (listing removed/gone)",
                        "2026-12-17 03:00:12 | WARNING  | src.runner | Cloudflare/bot challenge detected for 'Role 2' (https://startup.jobs/role-2): title matched 'just a moment'",
                        "2026-12-17 03:00:15 | INFO     | src.runner | Pre-filtered 'Role 3' (id1): requires German language (not in allowed languages)",
                        "2026-12-17 03:00:16 | WARNING  | src.evaluator | Transient Gemini API error for 'id2': 429 RESOURCE_EXHAUSTED",
                        "2026-12-17 03:00:20 | WARNING  | src.evaluator | Transient Gemini API error for 'id3': 503 UNAVAILABLE",
                        "2026-12-17 03:00:30 | INFO     | src.runner | Run summary: stop_reason='Done' rounds=1 evaluated=5 qualified=2 rejected=2 needs_verification=1 prefiltered=1 duplicates=0 failed=0 unprocessed=0",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            # Newest run (interrupted before Run summary, testing fallback event counting).
            (logs_dir / "job-hunter-20261217-043018.log").write_text(
                "\n".join(
                    [
                        "2026-12-17 04:30:28 | INFO     | src.runner | Evaluated 'Role A' (jobleads.com) [https://jobleads.com/b]: score=85/100 decision=pass type=software_engineer | Good",
                        "2026-12-17 04:30:33 | WARNING  | src.runner | Needs verification (expired/missing listing) 'Role A' (https://www.jobleads.com/b): HTTP 404 (page not found)",
                        "2026-12-17 04:30:40 | INFO     | src.runner | Evaluated 'Role B' (ats.com) [https://ats.com/1]: score=90/100 decision=pass type=software_engineer | Great",
                        "2026-12-17 04:30:45 | INFO     | src.runner | Evaluated 'Role C' (bad.com) [https://bad.com/1]: score=20/100 decision=reject type=software_engineer | Low",
                        "2026-12-17 04:30:50 | WARNING  | src.runner | Cloudflare/bot challenge detected for 'Role D' (https://startup.jobs/role-d): cf-turnstile",
                        "2026-12-17 04:30:55 | INFO     | src.runner | Pre-filtered 'Role E' (id5): requires German language (not in allowed languages)",
                        "2026-12-17 04:30:56 | INFO     | src.runner | Pre-filtered 'Role F' (id6): compensation below minimum ($2,500/month < $5,000/month)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            summary = summarize_log_issues(logs_dir, limit_files=2)
            self.assertIsInstance(summary, LogIssuesSummary)
            self.assertEqual(len(summary.files_analyzed), 2)
            self.assertNotIn("job-hunter-20261215-010000.log", summary.files_analyzed)

            dead_dict = dict(summary.dead_domains)
            self.assertEqual(dead_dict.get("jobleads.com"), 2)
            cf_dict = dict(summary.cloudflare_domains)
            self.assertEqual(cf_dict.get("startup.jobs"), 2)
            self.assertEqual(summary.rate_limit_429_count, 1)
            self.assertEqual(summary.unavailable_503_count, 1)

            prefilter_dict = dict(summary.prefilter_reasons)
            self.assertEqual(
                prefilter_dict.get("requires German language (not in allowed languages)"),
                2,
            )
            # Totals combine completed Run summary (2/2/1) + interrupted run (1/1/1) = (3/3/2).
            self.assertEqual(summary.qualified_total, 3)
            self.assertEqual(summary.rejected_total, 3)
            self.assertEqual(summary.needs_verification_total, 2)

            report = format_log_summary(summary)
            self.assertIn("jobleads.com", report)
            self.assertIn("startup.jobs", report)
            self.assertIn("429", report)
            self.assertIn("503", report)
            self.assertIn("requires German language", report)

    def test_summarize_log_issues_handles_missing_or_empty_logs_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            summary = summarize_log_issues(Path(tmp_dir) / "does_not_exist")
            self.assertEqual(summary.files_analyzed, ())
            self.assertEqual(summary.qualified_total, 0)
            self.assertIn("No log files found", format_log_summary(summary))


if __name__ == "__main__":
    unittest.main()
