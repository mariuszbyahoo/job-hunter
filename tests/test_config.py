"""Tests for AppConfig validation."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.config import AppConfig, ConfigurationError


class TestAppConfig(unittest.TestCase):
    def test_rejects_empty_api_key(self) -> None:
        with self.assertRaises(ConfigurationError):
            AppConfig(gemini_api_key="   ")

    def test_rejects_invalid_min_score(self) -> None:
        with self.assertRaises(ConfigurationError):
            AppConfig(gemini_api_key="test-key", min_score=101)
        with self.assertRaises(ConfigurationError):
            AppConfig(gemini_api_key="test-key", min_score=-1)

    def test_rejects_invalid_max_steps(self) -> None:
        with self.assertRaises(ConfigurationError):
            AppConfig(gemini_api_key="test-key", max_steps=0)

    def test_valid_config_allows_optional_cv_paths(self) -> None:
        cfg = AppConfig(
            gemini_api_key="test-key",
            cv_text_path=None,
            cv_pdf_path=None,
            candidate_path=None,
            evaluate_only=True,
        )
        self.assertEqual(cfg.min_score, 70)
        self.assertTrue(cfg.evaluate_only)

    def test_rejects_invalid_max_results(self) -> None:
        with self.assertRaises(ConfigurationError):
            AppConfig(gemini_api_key="test-key", max_results=0)
        with self.assertRaises(ConfigurationError):
            AppConfig(gemini_api_key="test-key", target_matches=0)
        with self.assertRaises(ConfigurationError):
            AppConfig(gemini_api_key="test-key", max_evaluations=0)
        with self.assertRaises(ConfigurationError):
            AppConfig(gemini_api_key="test-key", min_request_interval_seconds=-0.5)
        with self.assertRaises(ConfigurationError):
            AppConfig(gemini_api_key="test-key", max_rounds=0)
        with self.assertRaises(ConfigurationError):
            AppConfig(gemini_api_key="test-key", max_pages=0)

    def test_from_env_parses_env_file_and_validates_integers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_file = Path(tmp_dir) / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "GEMINI_API_KEY=file-key",
                        "GEMINI_MODEL=gemini-3.5-flash-lite",
                        "MIN_SCORE=75",
                        "MAX_STEPS=6",
                        "MAX_RESULTS=12",
                        "DISCOVERY_PROVIDERS=remotive,web_search",
                        "REMOTIVE_CATEGORY=devops-sysadmin",
                        "TAVILY_API_KEY=tav-secret",
                    ]
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                cfg = AppConfig.from_env(env_file=env_file)
                self.assertEqual(cfg.gemini_api_key, "file-key")
                self.assertEqual(cfg.min_score, 75)
                self.assertEqual(cfg.max_steps, 6)
                self.assertEqual(cfg.max_results, 12)
                self.assertEqual(cfg.discovery_providers, ("remotive", "web_search"))
                self.assertEqual(cfg.remotive_category, "devops-sysadmin")
                self.assertEqual(cfg.tavily_api_key, "tav-secret")

            with mock.patch.dict(
                os.environ,
                {"GEMINI_API_KEY": "k", "MIN_SCORE": "not-an-int"},
                clear=True,
            ):
                with self.assertRaises(ConfigurationError):
                    AppConfig.from_env(env_file=None)

    def test_blocked_domains_from_env_and_override(self) -> None:
        # (case, env value, override, expected)
        cases = [
            ("happy: env csv", "weworkremotely.com,Example.ORG", None, ("weworkremotely.com", "example.org")),
            ("boundary: unset", None, None, ()),
            ("boundary: override wins", "weworkremotely.com", ("other.com",), ("other.com",)),
            ("boundary: empty override unblocks", "weworkremotely.com", (), ()),
            ("invalid: blank entries ignored", " , weworkremotely.com,, ", None, ("weworkremotely.com",)),
            ("invalid: only separators", " , ,", None, ()),
            ("guardrail: look-alike kept verbatim", "notweworkremotely.com", None, ("notweworkremotely.com",)),
        ]
        for case, env_value, override, expected in cases:
            env = {"GEMINI_API_KEY": "k"}
            if env_value is not None:
                env["BLOCKED_DOMAINS"] = env_value
            with (
                self.subTest(case=case),
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch("dotenv.load_dotenv"),
            ):
                self.assertEqual(AppConfig.from_env(blocked_domains=override).blocked_domains, expected)

    def test_gemini_http_timeout_from_env_and_override(self) -> None:
        # (case, env value, override, expected seconds or None for ConfigurationError)
        cases = [
            ("happy: env value", "45", None, 45.0),
            ("boundary: default", None, None, 90.0),
            ("boundary: blank env uses default", "  ", None, 90.0),
            ("boundary: minimum", "5", None, 5.0),
            ("boundary: override wins", "45", 120.0, 120.0),
            ("invalid: below minimum", "4.9", None, None),
            ("invalid: negative", "-1", None, None),
            ("invalid: not a number", "soon", None, None),
            ("invalid: override below minimum", None, 0.0, None),
            ("guardrail: nan cannot disable the timeout", "nan", None, None),
            ("guardrail: inf cannot disable the timeout", "inf", None, None),
        ]
        for case, env_value, override, expected in cases:
            env = {"GEMINI_API_KEY": "k"}
            if env_value is not None:
                env["GEMINI_HTTP_TIMEOUT_SECONDS"] = env_value
            with (
                self.subTest(case=case),
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch("dotenv.load_dotenv"),
            ):
                if expected is None:
                    with self.assertRaises(ConfigurationError):
                        AppConfig.from_env(gemini_http_timeout_seconds=override)
                else:
                    config = AppConfig.from_env(gemini_http_timeout_seconds=override)
                    self.assertEqual(config.gemini_http_timeout_seconds, expected)


if __name__ == "__main__":
    unittest.main()
