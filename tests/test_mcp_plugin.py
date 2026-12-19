"""Offline unit tests for the sdlc-rag-mcp plugin entry point and the job-hunter profile."""

from __future__ import annotations

import inspect
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tests.sdlc_core  # noqa: F401  (must run before the sdlc_rag_mcp imports)
from job_hunter import mcp_plugin
from sdlc_rag_mcp.config import load_project_profile
from sdlc_rag_mcp.db_auditor import run_readonly_audit

_REPO_ROOT = Path(__file__).resolve().parent.parent


def seed_seen_opportunities_db(db_path: Path) -> None:
    """Create and seed a temporary ``seen_opportunities`` SQLite database."""
    conn = sqlite3.connect(str(db_path))
    with conn:
        conn.execute(
            """
            CREATE TABLE seen_opportunities (
                canonical_key TEXT PRIMARY KEY,
                opportunity_id TEXT NOT NULL,
                normalized_url TEXT NOT NULL,
                source_name TEXT NOT NULL,
                title TEXT NOT NULL,
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                last_fit_score INTEGER,
                last_decision TEXT,
                organization TEXT NOT NULL DEFAULT '',
                description_snippet TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO seen_opportunities (
                canonical_key, opportunity_id, normalized_url, source_name, title,
                first_seen_at, last_seen_at, last_fit_score, last_decision, organization
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    "k1",
                    "id_1",
                    "https://example.com/1",
                    "web_search",
                    "Senior .NET Engineer",
                    "2026-12-17T01:00:00Z",
                    "2026-12-17T02:00:00Z",
                    68,
                    "reject",
                    "Acme",
                ),
                (
                    "k2",
                    "id_2",
                    "https://example.com/2",
                    "remotive",
                    "Backend C# Engineer",
                    "2026-12-17T01:00:00Z",
                    "2026-12-17T03:00:00Z",
                    85,
                    "needs_verification",
                    "BetaCo",
                ),
            ],
        )
    conn.close()


class _FakeMcp:
    def __init__(self) -> None:
        self.tools: dict = {}

    def tool(self):
        return lambda fn: self.tools.setdefault(fn.__name__, fn)


class TestMcpPlugin(unittest.TestCase):
    def setUp(self) -> None:
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("SDLC_RAG_PROFILE", None)
        self.mcp = _FakeMcp()
        mcp_plugin.register(self.mcp)

    def test_registers_job_hunter_tools_with_project_default(self) -> None:
        self.assertEqual(
            set(self.mcp.tools),
            {"run_job_hunter", "learn_from_open_tab", "start_recording_flow", "stop_recording_flow"},
        )
        for name, fn in self.mcp.tools.items():
            with self.subTest(tool=name):
                self.assertEqual(inspect.signature(fn).parameters["project"].default, "job-hunter")

    def test_tools_use_the_job_hunter_profile(self) -> None:
        seen: dict = {}

        def _fake_run(profile, **kwargs):
            seen.update(kwargs, root=profile.project_root)
            return {"exit_code": 0}

        def _fake_learn(**kwargs):
            seen["playbook"] = kwargs["playbook_path"]
            return {"domain": "acme.com"}

        with patch.object(mcp_plugin, "run_job_hunter_process", _fake_run):
            self.assertEqual(json.loads(self.mcp.tools["run_job_hunter"](target_matches=3)), {"exit_code": 0})
        self.assertEqual(seen["root"], _REPO_ROOT)
        self.assertEqual(seen["target_matches"], 3)
        with patch.object(mcp_plugin, "learn_tab_playbook", _fake_learn):
            self.mcp.tools["learn_from_open_tab"]()
        self.assertEqual(seen["playbook"], _REPO_ROOT / ".cache" / "domain_playbooks.json")
        self.assertFalse(json.loads(self.mcp.tools["stop_recording_flow"](save=False))["active"])
        with self.assertRaises(FileNotFoundError):
            self.mcp.tools["run_job_hunter"](project="no-such-project")

    def test_profile_and_sql_presets_against_temp_db(self) -> None:
        profile = load_project_profile(_REPO_ROOT / "profiles", "job-hunter")
        self.assertEqual(profile.project_root, _REPO_ROOT)
        self.assertEqual(profile.state_db_path, _REPO_ROOT / ".cache" / "seen_opportunities.db")
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_db = Path(tmp_dir) / "seen.db"
            seed_seen_opportunities_db(temp_db)
            expected = {"decision_counts": 2, "borderline_scores": 1, "recent_needs_verification": 1}
            self.assertEqual(set(profile.allowed_sql_presets), set(expected))
            for preset, count in expected.items():
                with self.subTest(preset=preset):
                    rows = run_readonly_audit(temp_db, profile.allowed_sql_presets[preset])
                    self.assertEqual(len(rows), count)


if __name__ == "__main__":
    unittest.main()
