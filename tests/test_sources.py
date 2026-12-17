"""Tests for opportunity source loaders and deduplication."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.sources import (
    CompositeOpportunitySource,
    FeedOpportunitySource,
    JsonFileOpportunitySource,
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


if __name__ == "__main__":
    unittest.main()
