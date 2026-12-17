"""Offline unit tests for deterministic near-duplicate ('twin') opportunity detection."""

from __future__ import annotations

import unittest

from src.discovery.deduplicator import (
    NearDuplicateDetector,
    OpportunityFingerprint,
    normalize_organization_stem,
    normalize_title_stem,
)
from src.models import Opportunity


def _make_opp(
    opp_id: str,
    title: str,
    organization: str,
    url: str,
    description: str = "Build production backend systems with Python and PostgreSQL.",
) -> Opportunity:
    return Opportunity(
        id=opp_id,
        title=title,
        organization=organization,
        apply_url=url,
        opportunity_description=description,
        source_name="arbeitnow",
    )


class TestNearDuplicateDetector(unittest.TestCase):
    def test_normalizes_organization_and_title_stems(self) -> None:
        self.assertEqual(normalize_organization_stem("Artefact"), "artefact")
        self.assertEqual(normalize_organization_stem("Artefactlinkedin"), "artefact")
        self.assertEqual(normalize_organization_stem("Artefact GmbH"), "artefact")
        self.assertEqual(normalize_organization_stem("Northstar Labs Inc."), "northstar")

        self.assertEqual(
            normalize_title_stem("Senior Applied AI Engineer (m/w/d)"),
            normalize_title_stem("Senior Applied AI Engineer (all genders)"),
        )
        self.assertEqual(
            normalize_title_stem("Senior Applied AI Engineer (m/w/d)"),
            "senior applied ai engineer",
        )

    def test_detects_cross_posted_twin_by_organization_stem_and_title(self) -> None:
        original = _make_opp(
            "arb_1",
            "Senior Applied AI Engineer (m/w/d)",
            "Artefact",
            "https://arbeitnow.com/view/artefact-ai-1",
        )
        twin = _make_opp(
            "arb_2",
            "Senior Applied AI Engineer (w/m/d)",
            "Artefactlinkedin",
            "https://arbeitnow.com/view/artefactlinkedin-ai-99",
        )

        detector = NearDuplicateDetector()
        self.assertFalse(detector.find_duplicate(original).is_duplicate)
        detector.remember(original)

        match = detector.find_duplicate(twin)
        self.assertTrue(match.is_duplicate)
        self.assertIn("Artefact", match.reason)

    def test_detects_twin_by_title_and_description_similarity_when_org_differs(self) -> None:
        shared_desc = (
            "We are looking for a Senior Backend Engineer to own our FastAPI billing "
            "platform, integrate Stripe webhooks with strict idempotency, optimize "
            "PostgreSQL queries, and ship containerized Docker services in CI."
        )
        first = _make_opp(
            "rem_1",
            "Senior Backend Python Engineer",
            "Northstar Cloud",
            "https://remotive.com/jobs/1",
            description=shared_desc,
        )
        reposted = _make_opp(
            "web_2",
            "Senior Backend Python Engineer (Remote)",
            "TechRecruit Agency",
            "https://agency.example.com/jobs/999",
            description=shared_desc + " Apply today!",
        )

        detector = NearDuplicateDetector()
        detector.remember(first)

        match = detector.find_duplicate(reposted)
        self.assertTrue(match.is_duplicate)
        self.assertIn("description", match.reason.lower())

    def test_does_not_falsely_flag_distinct_roles_or_different_companies(self) -> None:
        backend = _make_opp(
            "1",
            "Senior Backend .NET Engineer",
            "Acme Corp",
            "https://example.com/1",
            description="Design ASP.NET Core microservices, PostgreSQL schemas, and RabbitMQ workers.",
        )
        frontend = _make_opp(
            "2",
            "Senior Frontend React Engineer",
            "Acme Corp",
            "https://example.com/2",
            description="Build responsive TypeScript and React design system components with Figma.",
        )
        other_company = _make_opp(
            "3",
            "Senior Backend .NET Engineer",
            "Beta Systems",
            "https://beta.example.com/3",
            description="Work on maritime telemetry dashboards using Blazor, Azure IoT Hub, and CosmosDB.",
        )

        detector = NearDuplicateDetector()
        detector.remember(backend)

        self.assertFalse(detector.find_duplicate(frontend).is_duplicate)
        self.assertFalse(detector.find_duplicate(other_company).is_duplicate)

    def test_detects_twin_against_preloaded_database_fingerprints(self) -> None:
        db_fp = OpportunityFingerprint(
            canonical_key="https://arbeitnow.com/view/artefact-1",
            title="Senior Applied AI Engineer (m/w/d)",
            organization="Artefact GmbH",
            description_snippet="build production llm pipelines in python",
        )
        detector = NearDuplicateDetector(initial_fingerprints=[db_fp])
        incoming = _make_opp(
            "arb_new",
            "Senior Applied AI Engineer",
            "Artefactlinkedin",
            "https://arbeitnow.com/view/artefact-2",
        )

        match = detector.find_duplicate(incoming)
        self.assertTrue(match.is_duplicate)
        self.assertEqual(match.matched_key, db_fp.canonical_key)


if __name__ == "__main__":
    unittest.main()
