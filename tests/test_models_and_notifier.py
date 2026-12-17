"""Tests for domain models and macOS notification formatting."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path
from unittest import mock

from src.models import CandidateProfile, ControlMetadata, Opportunity
from src.notifier import MacOSNotifier, build_osascript_notification


class TestModelsAndNotifier(unittest.TestCase):
    def test_loads_sample_candidate_json(self) -> None:
        candidate_path = Path(__file__).resolve().parent.parent / "candidate.sample.json"
        profile = CandidateProfile.from_json_file(candidate_path)

        self.assertTrue(profile.full_name)
        self.assertTrue(profile.email)
        self.assertTrue(profile.freelance.hourly_rate)
        self.assertGreater(len(profile.freelance.preferred_stack), 0)
        self.assertTrue(profile.allow_non_coding_it_roles)
        self.assertGreater(len(profile.target_role_families), 0)
        self.assertGreater(len(profile.role_priorities), 0)
        self.assertEqual(profile.min_monthly_compensation.get("USD"), 5000)
        self.assertEqual(profile.min_monthly_compensation.get("EUR"), 5000)
        self.assertEqual(profile.min_monthly_compensation.get("PLN"), 20000)

    def test_control_metadata_serialization(self) -> None:
        meta = ControlMetadata.from_dom_dict(
            {
                "field_id": "f_3",
                "frame_idx": 1,
                "frame_url": "https://boards.greenhouse.io/embed/job_app",
                "tag": "select",
                "role": "",
                "type": "select",
                "name": "location",
                "id": "loc",
                "label": "Location",
                "placeholder": "",
                "required": True,
                "current_value": "",
                "options": [{"value": "eu", "label": "Remote EU"}],
            }
        )
        as_dict = meta.to_prompt_dict()
        self.assertEqual(as_dict["field_id"], "f_3")
        self.assertEqual(as_dict["frame_idx"], 1)
        self.assertEqual(as_dict["options"], [{"value": "eu", "label": "Remote EU"}])

    def test_applescript_notification_escapes_quotes_and_newlines(self) -> None:
        script = build_osascript_notification(
            title='Ready: "Senior SWE"',
            message='Score 88/100\nCheck "CV.pdf" & submit',
        )
        self.assertIn('sound name "Glass"', script)
        self.assertIn(r'\"Senior SWE\"', script)
        self.assertIn(r'\"CV.pdf\"', script)
        self.assertNotIn("\n", script)

    def test_macos_notifier_handles_success_failure_and_missing_binary(self) -> None:
        notifier = MacOSNotifier()
        with mock.patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(["osascript"], 0, "", ""),
        ):
            self.assertTrue(notifier.notify("Title", "Body"))

        with mock.patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(["osascript"], 1, "", "err"),
        ):
            self.assertFalse(notifier.notify("Title", "Body"))

        with mock.patch("subprocess.run", side_effect=FileNotFoundError):
            self.assertFalse(notifier.notify("Title", "Body"))

    def test_opportunity_to_prompt_context_renders_all_optional_fields(self) -> None:
        opp = Opportunity(
            id="opp_full",
            title="Senior SWE",
            organization="Acme",
            apply_url="https://example.com/apply",
            opportunity_description="Own backend APIs.",
            opportunity_type_hint="software_engineer",
            compensation="$120k",
            location="Remote EU",
            engagement_model="B2B",
            requirements=("Python", "PostgreSQL"),
        )
        prompt = opp.to_prompt_context()
        self.assertIn("$120k", prompt)
        self.assertIn("Remote EU", prompt)
        self.assertIn("B2B", prompt)
        self.assertIn("- Python", prompt)


if __name__ == "__main__":
    unittest.main()
