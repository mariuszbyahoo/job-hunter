"""Tests for optional cv.txt, PDF resume discovery, and candidate context merging."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.candidate_loader import CandidateLoader, discover_resume_pdf
from src.config import ConfigurationError


class TestCandidateLoader(unittest.TestCase):
    def test_auto_discovers_resume_pdf_and_merges_with_candidate_json_without_cv_txt(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            pdf_path = root / "Alex_Resume_2026.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake")

            candidate_path = root / "candidate.json"
            candidate_path.write_text(
                json.dumps(
                    {
                        "full_name": "Alex Rivera",
                        "email": "alex@example.com",
                        "freelance": {"hourly_rate": "80 USD/hr"},
                    }
                ),
                encoding="utf-8",
            )

            loader = CandidateLoader(
                search_dir=root,
                pdf_extractor=lambda p: f"Extracted resume content from {p.name}: Python, FastAPI",
            )
            context = loader.load(
                configured_cv_pdf=root / "CV.pdf",  # missing default falls back to auto-discovery
                configured_cv_text=root / "cv.txt",  # missing cv.txt is optional
                configured_candidate_json=candidate_path,
            )

            self.assertEqual(context.cv_pdf_path, pdf_path)
            self.assertIsNone(context.cv_text_path)
            self.assertIsNotNone(context.profile)
            self.assertIn("Python, FastAPI", context.resume_text)
            self.assertEqual(context.to_profile_dict()["freelance"]["hourly_rate"], "80 USD/hr")
            self.assertTrue(context.has_usable_data())

    def test_prefers_default_cv_pdf_over_other_pdfs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "Alex_Resume_2026.pdf").write_bytes(b"%PDF")
            cv_pdf = root / "CV.pdf"
            cv_pdf.write_bytes(b"%PDF")

            self.assertEqual(discover_resume_pdf(root), cv_pdf)

    def test_merges_optional_cv_txt_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            pdf_path = root / "Alex_Resume_2026.pdf"
            pdf_path.write_bytes(b"%PDF")
            cv_txt = root / "cv.txt"
            cv_txt.write_text("Extra freelance project notes", encoding="utf-8")

            loader = CandidateLoader(
                search_dir=root,
                pdf_extractor=lambda _: "Main PDF resume text",
            )
            context = loader.load(
                configured_cv_text=cv_txt,
                configured_candidate_json=root / "candidate.json",
            )

            self.assertIn("Main PDF resume text", context.resume_text)
            self.assertIn("Extra freelance project notes", context.resume_text)
            self.assertEqual(context.cv_text_path, cv_txt)

    def test_works_with_candidate_json_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            candidate_path = root / "candidate.json"
            candidate_path.write_text(
                json.dumps({"freelance": {"preferred_stack": ["Python", "TypeScript"]}}),
                encoding="utf-8",
            )

            loader = CandidateLoader(search_dir=root, pdf_extractor=lambda _: "")
            context = loader.load(
                configured_cv_text=root / "cv.txt",
                configured_candidate_json=candidate_path,
            )

            self.assertIsNone(context.cv_pdf_path)
            self.assertEqual(context.resume_text, "")
            self.assertIsNotNone(context.profile)
            self.assertTrue(context.has_usable_data())

    def test_works_with_pdf_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            pdf_path = root / "Alex_Resume_2026.pdf"
            pdf_path.write_bytes(b"%PDF")

            loader = CandidateLoader(
                search_dir=root,
                pdf_extractor=lambda _: "Senior Software Engineer — Python, TypeScript",
            )
            context = loader.load(
                configured_cv_text=root / "cv.txt",
                configured_candidate_json=root / "candidate.json",
            )

            self.assertEqual(context.cv_pdf_path, pdf_path)
            self.assertIsNone(context.profile)
            self.assertIn("Senior Software Engineer", context.resume_text)

    def test_raises_only_when_no_usable_candidate_data_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            loader = CandidateLoader(search_dir=root, pdf_extractor=lambda _: "")
            with self.assertRaises(ConfigurationError):
                loader.load(
                    configured_cv_text=root / "cv.txt",
                    configured_candidate_json=root / "candidate.json",
                )

    def test_raises_when_explicit_cli_paths_do_not_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            loader = CandidateLoader(search_dir=root, pdf_extractor=lambda _: "")

            with self.assertRaises(ConfigurationError):
                loader.load(explicit_cv_pdf=root / "missing.pdf")

            with self.assertRaises(ConfigurationError):
                loader.load(explicit_cv_text=root / "missing.txt")

            with self.assertRaises(ConfigurationError):
                loader.load(explicit_candidate_json=root / "missing.json")


if __name__ == "__main__":
    unittest.main()
