"""Offline unit tests for deterministic run-report parsing and job-hunter wrapper tools."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import tests.sdlc_core  # noqa: F401  (must run before the sdlc_rag_mcp imports)
from job_hunter.job_runner import run_job_hunter_process
from sdlc_rag_mcp.config import ProjectProfile
from sdlc_rag_mcp.run_report import parse_run_report


def _make_profile(root: Path) -> ProjectProfile:
    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    venv_python = root / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True, exist_ok=True)
    venv_python.write_text("#!/bin/sh\n", encoding="utf-8")
    (root / "job-hunter.py").write_text("print('stub')\n", encoding="utf-8")
    return ProjectProfile(
        name="job-hunter",
        project_root=root,
        logs_dir=logs_dir,
        state_db_path=None,
        docs_path=None,
        max_log_files=5,
        allowed_sql_presets={},
    )


class TestJobRunnerTools(unittest.TestCase):
    def test_get_run_report_and_run_job_hunter_contract(self) -> None:
        sample_log = "\n".join(
            [
                "INFO: Pre-filtered 'Manager' (a_1): requires German language (token=secret_user@example.com)",
                "WARNING: Needs verification (expired/missing listing) 'Role' (https://linkedin.com/jobs/1): HTTP 404",
                "WARNING: Location/work-authorization skip 'US Role' (https://example.com/2): W2 only",
                "WARNING: Cloudflare/bot challenge detected for 'CF Role' (https://justjoin.it/1): cf-turnstile",
                "WARNING: Transient Gemini API error: 503 UNAVAILABLE",
                "WARNING: Rate limit 429 RESOURCE_EXHAUSTED",
                "INFO: Run summary: stop_reason='Done' rounds=2 evaluated=49 qualified=10 rejected=23 needs_verification=16 prefiltered=31 duplicates=4 failed=0 unprocessed=16",
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            profile = _make_profile(root)
            (profile.logs_dir / "job-hunter-20261217-010000.log").write_text("old", encoding="utf-8")
            (profile.logs_dir / "job-hunter-20261217-020000.log").write_text(sample_log, encoding="utf-8")

            with self.subTest(case="happy_path_latest_report"):
                report = parse_run_report(profile.logs_dir, log_file="latest")
                self.assertEqual(report["log_file"], "job-hunter-20261217-020000.log")
                self.assertEqual(report["evaluated"], 49)
                self.assertEqual(report["qualified"], 10)
                self.assertEqual(report["rejected"], 23)
                self.assertEqual(report["prefiltered"], 31)
                self.assertEqual(report["duplicates"], 4)
                self.assertEqual(report["needs_verification"], 16)
                self.assertEqual(report["location_skips"], 1)
                self.assertEqual(report["errors"], 0)
                self.assertEqual(report["http_429"], 1)
                self.assertEqual(report["http_503"], 1)
                self.assertEqual(report["cloudflare_challenges"], {"justjoin.it": 1})
                self.assertEqual(report["top_dead_domains"], [{"domain": "linkedin.com", "count": 1}])

            with self.subTest(case="guardrail_redacts_emails_in_prefilter_reasons"):
                serialized = json.dumps(report)
                self.assertNotIn("secret_user@example.com", serialized)

            with self.subTest(case="boundary_missing_summary_line"):
                (profile.logs_dir / "job-hunter-20261217-030000.log").write_text(
                    "INFO: Starting run without summary\n",
                    encoding="utf-8",
                )
                partial = parse_run_report(profile.logs_dir, log_file="job-hunter-20261217-030000.log")
                self.assertEqual(partial["evaluated"], 0)
                self.assertEqual(partial["qualified"], 0)

            with self.subTest(case="security_rejects_path_traversal"):
                for bad_name in ("../../.env", "../secret.log", "sub/file.log"):
                    with self.assertRaises(ValueError):
                        parse_run_report(profile.logs_dir, log_file=bad_name)

            with self.subTest(case="happy_path_run_job_hunter_subprocess"):
                captured: dict[str, object] = {}

                def _fake_run(cmd, **kwargs):
                    captured["cmd"] = cmd
                    captured["kwargs"] = kwargs
                    return SimpleNamespace(returncode=0)

                (profile.logs_dir / "job-hunter-20261217-030000.log").unlink()
                res = run_job_hunter_process(
                    profile,
                    discover=True,
                    target_matches=5,
                    max_evaluations=20,
                    evaluate_only=True,
                    subprocess_run=_fake_run,
                )
                self.assertEqual(res["exit_code"], 0)
                self.assertIn("duration_seconds", res)
                self.assertEqual(res["qualified"], 10)
                self.assertFalse(captured["kwargs"]["shell"])  # type: ignore[index]
                self.assertIn("--discover", captured["cmd"])  # type: ignore[operator]
                self.assertIn("--evaluate-only", captured["cmd"])  # type: ignore[operator]

            with self.subTest(case="invalid_inputs"):
                with self.assertRaises(ValueError):
                    run_job_hunter_process(profile, target_matches=0, max_evaluations=10)
                with self.assertRaises(ValueError):
                    run_job_hunter_process(profile, target_matches=5, max_evaluations=0)
                with self.assertRaises(FileNotFoundError):
                    parse_run_report(root / "missing_logs")


if __name__ == "__main__":
    unittest.main()
