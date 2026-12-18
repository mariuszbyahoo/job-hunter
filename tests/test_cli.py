"""Offline unit tests for the job-hunter.py CLI entry point."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.config import AppConfig, ConfigurationError
from src.discovery.base import DiscoveryResult
from src.models import (
    CandidateContext,
    CandidateProfile,
    DiscoveryPreferences,
    Opportunity,
)


def _load_cli_module():
    cli_path = Path(__file__).resolve().parent.parent / "job-hunter.py"
    spec = importlib.util.spec_from_file_location("job_hunter_cli", cli_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["job_hunter_cli"] = module
    spec.loader.exec_module(module)
    return module


CLI = _load_cli_module()


class TestCliHelpersAndMain(unittest.TestCase):
    def test_build_manual_source_supports_json_feed_text_and_composite(self) -> None:
        parser = CLI.build_arg_parser()

        args_empty = parser.parse_args([])
        self.assertIsNone(CLI.build_manual_source(args_empty))

        args_missing_url = parser.parse_args(["--description-file", "desc.txt"])
        with self.assertRaises(ConfigurationError):
            CLI.build_manual_source(args_missing_url)

        args_single = parser.parse_args(["--opportunities", "data/opportunities.sample.json"])
        single = CLI.build_manual_source(args_single)
        self.assertIsNotNone(single)
        assert single is not None
        self.assertIn("opportunities.sample.json", single.source_name)

        args_multi = parser.parse_args(
            [
                "--opportunities",
                "data/opportunities.sample.json",
                "--feed",
                "https://example.com/jobs.rss",
                "--description-file",
                "desc.txt",
                "--apply-url",
                "https://example.com/apply",
            ]
        )
        composite = CLI.build_manual_source(args_multi)
        self.assertIsNotNone(composite)
        assert composite is not None
        self.assertTrue(composite.source_name.startswith("composite["))

    def test_build_discovery_config_merges_cli_profile_and_app_defaults(self) -> None:
        cfg = AppConfig(
            gemini_api_key="k",
            max_results=12,
            discovery_providers=("remotive", "arbeitnow"),
            remotive_category="software-dev",
            tavily_api_key="tav-key",
        )
        ctx = CandidateContext(
            profile=CandidateProfile(
                full_name="Alex",
                email="alex@example.com",
                discovery=DiscoveryPreferences(
                    enabled_providers=("remotive", "web_search"),
                    extra_rss_feeds=("https://example.com/custom.rss",),
                    custom_queries=("freelance python gig",),
                    remotive_category="devops-sysadmin",
                    max_results=9,
                ),
            ),
            resume_text="Python",
        )

        # Profile preferences take precedence over AppConfig defaults when CLI flags are omitted.
        merged = CLI.build_discovery_config(
            config=cfg,
            candidate_context=ctx,
            cli_providers="",
            cli_max_results=None,
        )
        self.assertEqual(merged.enabled_providers, ("remotive", "web_search"))
        self.assertEqual(merged.max_results, 9)
        self.assertEqual(merged.remotive_category, "devops-sysadmin")
        self.assertEqual(merged.extra_rss_feeds, ("https://example.com/custom.rss",))

        # Explicit CLI flags override profile preferences.
        overridden = CLI.build_discovery_config(
            config=cfg,
            candidate_context=ctx,
            cli_providers="arbeitnow,weworkremotely",
            cli_max_results=4,
        )
        self.assertEqual(overridden.enabled_providers, ("arbeitnow", "weworkremotely"))
        self.assertEqual(overridden.max_results, 4)

    def test_merge_opportunities_deduplicates_and_caps(self) -> None:
        opp1 = Opportunity("1", "A", "Org", "https://example.com/1?utm_source=x", "Desc 1")
        opp1_dup = Opportunity("2", "A dup", "Org", "https://example.com/1/", "Desc 1")
        opp2 = Opportunity("3", "B", "Org", "https://example.com/2", "Desc 2")
        opp3 = Opportunity("4", "C", "Org", "https://example.com/3", "Desc 3")

        merged = CLI._merge_opportunities([opp1], [opp1_dup, opp2, opp3], max_results=2)
        self.assertEqual([o.id for o in merged], ["1", "3"])

    def test_main_runs_autonomous_discovery_mode_end_to_end_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            cand_json = root / "candidate.json"
            cand_json.write_text(
                json.dumps({"full_name": "Alex", "email": "alex@example.com"}),
                encoding="utf-8",
            )
            seen_db = root / "seen.db"

            discovered = [
                Opportunity(
                    id="remotive_99",
                    title="Senior Backend Engineer",
                    organization="CloudCo",
                    apply_url="https://example.com/jobs/99",
                    opportunity_description="Python and PostgreSQL.",
                    source_name="remotive",
                )
            ]

            with (
                mock.patch.dict(
                    "os.environ",
                    {"GEMINI_API_KEY": "test-key", "CV_PDF_PATH": ""},
                    clear=True,
                ),
                mock.patch("dotenv.load_dotenv"),
                mock.patch.object(CLI.Path, "cwd", return_value=root),
                mock.patch.object(CLI.genai, "Client", return_value=object()),
                mock.patch.object(
                    CLI.OpportunityDiscovery,
                    "discover",
                    return_value=DiscoveryResult(
                        opportunities=discovered,
                        provider_counts={"remotive": 1},
                        provider_errors={"arbeitnow": "504 timeout"},
                    ),
                ),
                mock.patch.object(CLI.ApplicationRunner, "run_all", return_value=[]) as run_all_mock,
            ):
                exit_code = CLI.main(
                    [
                        "--discover",
                        "--providers",
                        "remotive",
                        "--max-results",
                        "5",
                        "--candidate-json",
                        str(cand_json),
                        "--seen-db",
                        str(seen_db),
                        "--log-dir",
                        str(root / "logs"),
                        "--evaluate-only",
                    ]
                )

            self.assertEqual(exit_code, 0)
            run_all_mock.assert_called_once()
            passed_opps = run_all_mock.call_args.args[0]
            self.assertEqual([o.id for o in passed_opps], ["remotive_99"])

    def test_blocked_domains_flag_reaches_discovery_and_runner(self) -> None:
        # (case, extra argv, expected blocklist); BLOCKED_DOMAINS=env.example is always set.
        cases = [
            ("happy: flag overrides env", ["--blocked-domains", "WeWorkRemotely.com,other.com"], ("weworkremotely.com", "other.com")),
            ("boundary: flag omitted uses env", [], ("env.example",)),
            ("boundary: empty flag unblocks", ["--blocked-domains", ""], ()),
            ("invalid: blank entries ignored", ["--blocked-domains", " ,a.com,,"], ("a.com",)),
        ]
        for case, extra, expected in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                cand_json = root / "candidate.json"
                cand_json.write_text(
                    json.dumps({"full_name": "Alex", "email": "alex@example.com"}), encoding="utf-8"
                )
                with (
                    mock.patch.dict(
                        "os.environ",
                        {"GEMINI_API_KEY": "test-key", "BLOCKED_DOMAINS": "env.example"},
                        clear=True,
                    ),
                    mock.patch("dotenv.load_dotenv"),
                    mock.patch.object(CLI.Path, "cwd", return_value=root),
                    mock.patch.object(CLI.genai, "Client", return_value=object()),
                    mock.patch.object(CLI, "OpportunityDiscovery") as discovery_cls,
                    mock.patch.object(CLI, "ApplicationRunner") as runner_cls,
                ):
                    discovery_cls.return_value.discover.return_value = DiscoveryResult(
                        opportunities=[Opportunity("1", "Dev", "Org", "https://example.com/1", "Desc")]
                    )
                    argv = ["--discover", "--providers", "remotive", "--candidate-json", str(cand_json)]
                    argv += ["--seen-db", str(root / "seen.db"), "--log-dir", str(root / "logs"), *extra]
                    self.assertEqual(CLI.main(argv), 0)
                self.assertEqual(discovery_cls.call_args.kwargs["blocked_domains"], expected)
                self.assertEqual(runner_cls.call_args.kwargs["config"].blocked_domains, expected)

    def test_gemini_timeout_reaches_the_client_in_milliseconds(self) -> None:
        # (case, env value, extra argv, expected milliseconds or None for exit code 1)
        cases = [
            ("happy: env value", "45", [], 45_000),
            ("boundary: default", None, [], 90_000),
            ("boundary: flag overrides env", "45", ["--gemini-timeout", "7.5"], 7_500),
            ("invalid: flag below minimum", None, ["--gemini-timeout", "1"], None),
            ("guardrail: zero cannot disable the timeout", "0", [], None),
        ]
        for case, env_value, extra, expected_ms in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp_dir:
                root = Path(tmp_dir)
                cand_json = root / "candidate.json"
                cand_json.write_text(
                    json.dumps({"full_name": "Alex", "email": "alex@example.com"}), encoding="utf-8"
                )
                env = {"GEMINI_API_KEY": "test-key"}
                if env_value is not None:
                    env["GEMINI_HTTP_TIMEOUT_SECONDS"] = env_value
                with (
                    mock.patch.dict("os.environ", env, clear=True),
                    mock.patch("dotenv.load_dotenv"),
                    mock.patch.object(CLI.Path, "cwd", return_value=root),
                    mock.patch.object(CLI.genai, "Client") as client_cls,
                    mock.patch.object(CLI, "OpportunityDiscovery") as discovery_cls,
                    mock.patch.object(CLI, "ApplicationRunner"),
                ):
                    discovery_cls.return_value.discover.return_value = DiscoveryResult(
                        opportunities=[Opportunity("1", "Dev", "Org", "https://example.com/1", "Desc")]
                    )
                    argv = ["--discover", "--providers", "remotive", "--candidate-json", str(cand_json)]
                    argv += ["--seen-db", str(root / "seen.db"), "--log-dir", str(root / "logs"), *extra]
                    exit_code = CLI.main(argv)
                if expected_ms is None:
                    self.assertEqual(exit_code, 1)
                    client_cls.assert_not_called()
                else:
                    self.assertEqual(exit_code, 0)
                    self.assertEqual(client_cls.call_args.kwargs["http_options"].timeout, expected_ms)

    def test_main_handles_manual_opportunities_opportunity_id_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            cand_json = root / "candidate.json"
            cand_json.write_text(
                json.dumps({"full_name": "Alex", "email": "alex@example.com"}),
                encoding="utf-8",
            )
            opps_json = root / "opps.json"
            opps_json.write_text(
                json.dumps(
                    [
                        {
                            "id": "id_1",
                            "title": "SWE",
                            "organization": "Acme",
                            "apply_url": "https://example.com/1",
                            "opportunity_description": "Full SWE role.",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            with (
                mock.patch.dict(
                    "os.environ",
                    {"GEMINI_API_KEY": "test-key", "CV_PDF_PATH": ""},
                    clear=True,
                ),
                mock.patch("dotenv.load_dotenv"),
                mock.patch.object(CLI.Path, "cwd", return_value=root),
                mock.patch.object(CLI.genai, "Client", return_value=object()),
                mock.patch.object(CLI.ApplicationRunner, "run_all", return_value=[]) as run_all_mock,
            ):
                ok_code = CLI.main(
                    [
                        "--opportunities",
                        str(opps_json),
                        "--opportunity-id",
                        "id_1",
                        "--candidate-json",
                        str(cand_json),
                        "--log-dir",
                        str(root / "logs"),
                        "--evaluate-only",
                    ]
                )
                self.assertEqual(ok_code, 0)
                run_all_mock.assert_called_once()

                # Unknown opportunity-id returns exit code 1 cleanly.
                bad_id_code = CLI.main(
                    [
                        "--opportunities",
                        str(opps_json),
                        "--opportunity-id",
                        "does_not_exist",
                        "--candidate-json",
                        str(cand_json),
                        "--log-dir",
                        str(root / "logs"),
                        "--evaluate-only",
                    ]
                )
                self.assertEqual(bad_id_code, 1)

            # Empty discovery result exits 0 cleanly (with max-rounds=1 so no live Gemini call).
            with (
                mock.patch.dict(
                    "os.environ",
                    {"GEMINI_API_KEY": "test-key", "CV_PDF_PATH": ""},
                    clear=True,
                ),
                mock.patch("dotenv.load_dotenv"),
                mock.patch.object(CLI.Path, "cwd", return_value=root),
                mock.patch.object(
                    CLI.OpportunityDiscovery,
                    "discover",
                    return_value=DiscoveryResult(opportunities=[]),
                ),
            ):
                empty_code = CLI.main(
                    [
                        "--discover",
                        "--max-rounds",
                        "1",
                        "--candidate-json",
                        str(cand_json),
                        "--seen-db",
                        str(root / "seen2.db"),
                        "--log-dir",
                        str(root / "logs"),
                        "--evaluate-only",
                    ]
                )
                self.assertEqual(empty_code, 0)

            # KeyboardInterrupt returns 130; unexpected error returns 1.
            with (
                mock.patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=False),
                mock.patch.object(CLI.AppConfig, "from_env", side_effect=KeyboardInterrupt),
            ):
                self.assertEqual(CLI.main(["--log-dir", str(root / "logs"), "--evaluate-only"]), 130)

            with (
                mock.patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=False),
                mock.patch.object(CLI.AppConfig, "from_env", side_effect=RuntimeError("boom")),
            ):
                self.assertEqual(CLI.main(["--log-dir", str(root / "logs"), "--evaluate-only"]), 1)
                self.assertEqual(
                    CLI.main(["--log-dir", str(root / "logs"), "--evaluate-only", "--verbose"]), 1
                )

    def test_configure_logging_creates_timestamped_log_file_and_writes_formatted_records(self) -> None:
        import logging
        from datetime import datetime

        with tempfile.TemporaryDirectory() as tmp_dir:
            log_dir = Path(tmp_dir) / "logs"
            fixed_time = datetime(2026, 12, 17, 3, 45, 12)
            log_path = CLI.configure_logging(log_dir=log_dir, verbose=False, now=fixed_time)

            try:
                self.assertTrue(log_dir.is_dir())
                self.assertTrue(log_path.is_file())
                self.assertEqual(log_path.name, "job-hunter-20261217-034512.log")

                test_logger = logging.getLogger("test.persistent_file")
                test_logger.info("Discovery summary: 5 selected | qualified=2")
                for handler in logging.getLogger().handlers:
                    handler.flush()

                contents = log_path.read_text(encoding="utf-8")
                self.assertIn("INFO", contents)
                self.assertIn("Discovery summary: 5 selected | qualified=2", contents)
            finally:
                # Close and detach temporary file handler cleanly.
                root_logger = logging.getLogger()
                for handler in list(root_logger.handlers):
                    if isinstance(handler, logging.FileHandler):
                        handler.close()
                        root_logger.removeHandler(handler)

    def test_cli_max_pages_flag_flows_into_discovery_config(self) -> None:
        parser = CLI.build_arg_parser()
        args = parser.parse_args(["--discover", "--max-pages", "5"])
        self.assertEqual(args.max_pages, 5)

        cfg = AppConfig(gemini_api_key="k", max_pages=5)
        ctx = CandidateContext(profile=None, resume_text="Python")
        disc_cfg = CLI.build_discovery_config(
            config=cfg,
            candidate_context=ctx,
            cli_providers="",
            cli_max_results=None,
            cli_max_pages=5,
        )
        self.assertEqual(disc_cfg.max_pages, 5)


if __name__ == "__main__":
    unittest.main()
