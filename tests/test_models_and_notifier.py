"""Tests for domain models and macOS notification formatting."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.models import CandidateProfile, ControlMetadata
from src.notifier import build_osascript_notification


class TestModelsAndNotifier(unittest.TestCase):
    def test_loads_sample_candidate_json(self) -> None:
        candidate_path = Path(__file__).resolve().parent.parent / "candidate.sample.json"
        profile = CandidateProfile.from_json_file(candidate_path)

        self.assertTrue(profile.full_name)
        self.assertTrue(profile.email)
        self.assertTrue(profile.freelance.hourly_rate)
        self.assertGreater(len(profile.freelance.preferred_stack), 0)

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


if __name__ == "__main__":
    unittest.main()
