"""Tests for opportunity source loaders and deduplication."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.sources import (
    CompositeOpportunitySource,
    FeedOpportunitySource,
    JsonApiOpportunitySource,
    JsonFileOpportunitySource,
    OpportunitySourceError,
    TextFileOpportunitySource,
)


class TestOpportunitySources(unittest.TestCase):
    def test_loads_sample_opportunities_including_swe_and_freelance(self) -> None:
        sample_path = Path(__file__).resolve().parent.parent / "data" / "opportunities.sample.json"
        source = JsonFileOpportunitySource(sample_path)
        opportunities = source.fetch()

        self.assertEqual(len(opportunities), 3)
        type_hints = {opp.opportunity_type_hint for opp in opportunities}
        self.assertIn("software_engineer", type_hints)
        self.assertIn("freelance_gig", type_hints)

        # Ensure title-only filtering is never applied by sources.
        titles = [opp.title for opp in opportunities]
        self.assertTrue(any("Embedded Firmware" in title for title in titles))

    def test_loads_text_file_opportunity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            desc_file = Path(tmp_dir) / "gig.txt"
            desc_file.write_text("Build a FastAPI webhook integration for Stripe.", encoding="utf-8")

            source = TextFileOpportunitySource(
                description_path=desc_file,
                apply_url="https://example.com/gig/1",
                title="Stripe Webhook Gig",
                organization="Client Co",
                opportunity_type_hint="freelance_gig",
            )
            results = source.fetch()

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].opportunity_type_hint, "freelance_gig")
            self.assertIn("FastAPI webhook", results[0].opportunity_description)

    def test_parses_rss_and_atom_feeds_without_title_filtering(self) -> None:
        rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0">
          <channel>
            <title>Test Gigs</title>
            <item>
              <title>Fix Python ETL Script</title>
              <link>https://example.com/gigs/etl</link>
              <description>&lt;p&gt;Need a Python engineer to fix PostgreSQL sync.&lt;/p&gt;</description>
            </item>
          </channel>
        </rss>"""

        atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <title>Test Roles</title>
          <entry>
            <id>role-1</id>
            <title>Backend Engineer</title>
            <link rel="alternate" href="https://example.com/jobs/backend"/>
            <author><name>Acme Tech</name></author>
            <summary>Build resilient REST APIs in Python and Docker.</summary>
          </entry>
        </feed>"""

        with tempfile.TemporaryDirectory() as tmp_dir:
            rss_path = Path(tmp_dir) / "feed.rss"
            atom_path = Path(tmp_dir) / "feed.atom"
            rss_path.write_text(rss_xml, encoding="utf-8")
            atom_path.write_text(atom_xml, encoding="utf-8")

            rss_items = FeedOpportunitySource(str(rss_path), source_name="rss_test").fetch()
            atom_items = FeedOpportunitySource(str(atom_path), source_name="atom_test").fetch()

            self.assertEqual(len(rss_items), 1)
            self.assertEqual(
                rss_items[0].opportunity_description,
                "Need a Python engineer to fix PostgreSQL sync.",
            )

            self.assertEqual(len(atom_items), 1)
            self.assertEqual(atom_items[0].organization, "Acme Tech")
            self.assertEqual(atom_items[0].apply_url, "https://example.com/jobs/backend")

            # Composite source deduplicates identical URLs while preserving distinct entries.
            combined = CompositeOpportunitySource(
                [
                    FeedOpportunitySource(str(rss_path)),
                    FeedOpportunitySource(str(rss_path)),
                    FeedOpportunitySource(str(atom_path)),
                ]
            ).fetch()
            self.assertEqual(len(combined), 2)

    def test_json_api_source_and_error_handling_paths(self) -> None:
        api_payload = json.dumps(
            {
                "results": [
                    {
                        "id": "api_1",
                        "title": "Python Freelance Gig",
                        "company": "ApiClient",
                        "url": "https://example.com/api/1",
                        "description": "Build a Stripe sync script.",
                        "opportunity_type": "freelance_gig",
                        "requirements": ["Python", "Stripe"],
                    }
                ]
            }
        ).encode("utf-8")

        class _FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return api_payload

        with mock.patch("urllib.request.urlopen", return_value=_FakeResponse()):
            source = JsonApiOpportunitySource(
                "https://api.example.com/gigs",
                source_name="example_api",
                items_key="results",
            )
            items = source.fetch()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].id, "api_1")
            self.assertEqual(items[0].source_name, "example_api")

        with mock.patch("urllib.request.urlopen", side_effect=OSError("network down")):
            with self.assertRaises(OpportunitySourceError):
                JsonApiOpportunitySource(
                    "https://api.example.com/gigs",
                    source_name="broken_api",
                ).fetch()

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            bad_json = root / "bad.json"
            bad_json.write_text("{invalid", encoding="utf-8")
            with self.assertRaises(OpportunitySourceError):
                JsonFileOpportunitySource(bad_json).fetch()

            missing_desc = root / "missing_desc.json"
            missing_desc.write_text('[{"apply_url": "https://example.com/1"}]', encoding="utf-8")
            with self.assertRaises(OpportunitySourceError):
                JsonFileOpportunitySource(missing_desc).fetch()

            empty_txt = root / "empty.txt"
            empty_txt.write_text("   ", encoding="utf-8")
            with self.assertRaises(OpportunitySourceError):
                TextFileOpportunitySource(empty_txt, "https://example.com/1").fetch()

            bad_xml = root / "bad.rss"
            bad_xml.write_text("<rss><unclosed>", encoding="utf-8")
            with self.assertRaises(OpportunitySourceError):
                FeedOpportunitySource(str(bad_xml)).fetch()


if __name__ == "__main__":
    unittest.main()
