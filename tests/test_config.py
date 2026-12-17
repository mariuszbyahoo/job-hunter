"""Tests for AppConfig validation."""

from __future__ import annotations

import unittest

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


if __name__ == "__main__":
    unittest.main()
