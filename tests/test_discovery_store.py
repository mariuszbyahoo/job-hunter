"""Offline unit tests for URL normalization and SQLite SeenOpportunityStore."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.discovery.base import normalize_opportunity_url
from src.discovery.store import SeenOpportunityStore
from src.models import Opportunity


def _make_opp(opp_id: str, url: str, title: str = "Role") -> Opportunity:
    return Opportunity(
        id=opp_id,
        title=title,
        organization="Acme",
        apply_url=url,
        opportunity_description="Full engineering description.",
        source_name="remotive",
    )


class TestSeenOpportunityStore(unittest.TestCase):
    def test_url_normalization_strips_tracking_params_and_trailing_slashes(self) -> None:
        url_a = "HTTPS://Example.com/jobs/123/?utm_source=rss&ref=feed#apply"
        url_b = "https://example.com/jobs/123"
        self.assertEqual(normalize_opportunity_url(url_a), normalize_opportunity_url(url_b))

    def test_wwr_url_variants_are_recognized_as_same_opportunity(self) -> None:
        clean_url = "https://weworkremotely.com/remote-jobs/g-p-software-engineer-ii"
        rss_utm_url = (
            "https://weworkremotely.com/remote-jobs/g-p-software-engineer-ii"
            "?utm_source=rss&utm_medium=feed"
        )
        www_source_url = (
            "HTTPS://www.weworkremotely.com/remote-jobs/g-p-software-engineer-ii/"
            "?source=newsletter&ref=top#section"
        )

        self.assertEqual(normalize_opportunity_url(rss_utm_url), clean_url)
        self.assertEqual(normalize_opportunity_url(www_source_url), clean_url)

        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SeenOpportunityStore(Path(tmp_dir) / "seen.db")
            first = _make_opp("wwr_1", clean_url, "G-P: Software Engineer II")
            second = _make_opp("wwr_2", rss_utm_url, "G-P: Software Engineer II")
            third = _make_opp("wwr_3", www_source_url, "Software Engineer II")

            store.mark_seen(first, fit_score=75, decision="pass")
            self.assertTrue(store.is_seen(second))
            self.assertTrue(store.is_seen(third))

    def test_persists_seen_urls_and_ids_across_reopens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / ".cache" / "seen.db"
            store = SeenOpportunityStore(db_path)

            opp1 = _make_opp("remotive_1", "https://example.com/jobs/1?utm_medium=api")
            opp2 = _make_opp("remotive_2", "https://example.com/jobs/2")

            self.assertFalse(store.is_seen(opp1))
            store.mark_seen(opp1, fit_score=82, decision="pass")
            self.assertEqual(store.count(), 1)

            # Reopen store from disk to verify persistence.
            reopened = SeenOpportunityStore(db_path)
            opp1_variant = _make_opp("other_id", "https://example.com/jobs/1/")
            self.assertTrue(reopened.is_seen(opp1_variant))

            unseen, skipped = reopened.filter_unseen([opp1_variant, opp2])
            self.assertEqual(skipped, 1)
            self.assertEqual([o.id for o in unseen], ["remotive_2"])

            fingerprints = reopened.list_fingerprints()
            self.assertEqual(len(fingerprints), 1)
            self.assertEqual(fingerprints[0].title, "Role")
            self.assertEqual(fingerprints[0].organization, "Acme")
            self.assertIn("engineering", fingerprints[0].description_snippet.lower())


if __name__ == "__main__":
    unittest.main()
