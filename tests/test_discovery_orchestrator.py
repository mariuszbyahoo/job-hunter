"""Offline unit tests for discovery providers, partial failures, dedupe, and result caps."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.discovery.api_providers import (
    ArbeitnowProvider,
    RemotiveProvider,
    WeWorkRemotelyProvider,
)
from src.discovery.orchestrator import OpportunityDiscovery
from src.discovery.search_provider import RawSearchHit, WebSearchProvider
from src.discovery.store import SeenOpportunityStore
from src.models import CandidateContext, CandidateProfile, FreelancePreferences, Opportunity
from src.sources import FeedOpportunitySource


def _sample_context() -> CandidateContext:
    return CandidateContext(
        profile=CandidateProfile(
            full_name="Test Dev",
            email="dev@example.com",
            work_modes=("Remote",),
            freelance=FreelancePreferences(
                preferred_stack=("Python", "Stripe", ".NET"),
                services_offered=("API integrations and automation scripts",),
            ),
        ),
        resume_text="Senior Software Engineer with Python, .NET, Stripe, PostgreSQL, Docker.",
    )


class _StaticProvider:
    def __init__(self, name: str, items: list[Opportunity]) -> None:
        self._name = name
        self._items = items

    @property
    def provider_name(self) -> str:
        return self._name

    def discover(self, candidate_context: CandidateContext, *, limit: int = 15) -> list[Opportunity]:
        del candidate_context
        return self._items[:limit]


class _FailingProvider:
    def __init__(self, name: str, error_msg: str) -> None:
        self._name = name
        self._error_msg = error_msg

    @property
    def provider_name(self) -> str:
        return self._name

    def discover(self, candidate_context: CandidateContext, *, limit: int = 15) -> list[Opportunity]:
        del candidate_context, limit
        raise TimeoutError(self._error_msg)


class TestDiscoveryProvidersAndOrchestrator(unittest.TestCase):
    def test_remotive_and_arbeitnow_providers_parse_mocked_payloads(self) -> None:
        ctx = _sample_context()

        remotive = RemotiveProvider(
            json_fetcher=lambda _url, _timeout: {
                "jobs": [
                    {
                        "id": 42,
                        "title": "Contract Python Integration Engineer",
                        "company_name": "CloudCo",
                        "url": "https://remotive.com/jobs/42",
                        "description": "<p>Build <b>Stripe</b> webhooks in Python.</p>",
                        "job_type": "contract",
                        "salary": "$75/hr",
                        "candidate_required_location": "Worldwide",
                        "tags": ["Python", "Stripe"],
                    }
                ]
            }
        )
        remotive_items = remotive.discover(ctx, limit=5)
        self.assertEqual(len(remotive_items), 1)
        self.assertEqual(remotive_items[0].opportunity_type_hint, "freelance_gig")
        self.assertEqual(
            remotive_items[0].opportunity_description,
            "Build Stripe webhooks in Python.",
        )

        arbeitnow = ArbeitnowProvider(
            json_fetcher=lambda _url, _timeout: {
                "data": [
                    {
                        "slug": "senior-dotnet-dev",
                        "title": "Senior .NET Engineer",
                        "company_name": "EuroTech",
                        "url": "https://arbeitnow.com/view/senior-dotnet-dev",
                        "description": "<div>Own ASP.NET Core &amp; PostgreSQL APIs.</div>",
                        "remote": True,
                        "location": "Berlin",
                        "job_types": ["Full-time"],
                        "tags": [".NET", "PostgreSQL"],
                    }
                ]
            }
        )
        arbeitnow_items = arbeitnow.discover(ctx, limit=5)
        self.assertEqual(len(arbeitnow_items), 1)
        self.assertEqual(arbeitnow_items[0].opportunity_type_hint, "software_engineer")
        self.assertIn("Remote", arbeitnow_items[0].location)
        self.assertIn("ASP.NET Core & PostgreSQL", arbeitnow_items[0].opportunity_description)

    def test_weworkremotely_continues_when_one_rss_feed_fails(self) -> None:
        ctx = _sample_context()
        rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel><item>
          <title>Backend Engineer</title>
          <link>https://weworkremotely.com/remote-jobs/1</link>
          <description>Build resilient APIs with Docker and PostgreSQL.</description>
        </item></channel></rss>"""

        with tempfile.TemporaryDirectory() as tmp_dir:
            good_feed = Path(tmp_dir) / "good.rss"
            bad_feed = Path(tmp_dir) / "missing.rss"
            good_feed.write_text(rss_xml, encoding="utf-8")

            provider = WeWorkRemotelyProvider(
                feed_urls=(str(bad_feed), str(good_feed)),
                feed_source_factory=lambda url, name, timeout: FeedOpportunitySource(
                    url, source_name=name, timeout_seconds=timeout
                ),
            )
            items = provider.discover(ctx, limit=5)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].source_name, "weworkremotely")

    def test_web_search_provider_isolates_failed_queries_and_preserves_gig_hints(self) -> None:
        ctx = _sample_context()
        call_count = 0

        def fake_backend(query: str, max_res: int, _timeout: float) -> list[RawSearchHit]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("Simulated DuckDuckGo rate limit")
            return [
                RawSearchHit(
                    title=f"Result for {query[:20]}",
                    url=f"https://freelance.example.com/gig/{call_count}",
                    snippet="Looking for a developer to integrate Stripe webhooks in Python.",
                )
            ][:max_res]

        provider = WebSearchProvider(search_backend=fake_backend, max_queries=3)
        items = provider.discover(ctx, limit=5)

        self.assertGreaterEqual(len(items), 1)
        self.assertTrue(any(item.opportunity_type_hint == "freelance_gig" for item in items))

    def test_orchestrator_handles_partial_failure_dedupes_interleaves_and_respects_seen_store(
        self,
    ) -> None:
        ctx = _sample_context()

        opp_a1 = Opportunity(
            id="a1",
            title="Role A1",
            organization="OrgA",
            apply_url="https://example.com/jobs/a1?utm_source=x",
            opportunity_description="Desc A1",
            source_name="provider_a",
        )
        opp_a2 = Opportunity(
            id="a2",
            title="Role A2",
            organization="OrgA",
            apply_url="https://example.com/jobs/a2",
            opportunity_description="Desc A2",
            source_name="provider_a",
        )
        # Duplicate URL of a1 coming from provider_b
        opp_b_dup = Opportunity(
            id="b_dup",
            title="Role A1 Duplicate",
            organization="OrgA",
            apply_url="https://example.com/jobs/a1/",
            opportunity_description="Desc A1 duplicate",
            source_name="provider_b",
        )
        opp_b1 = Opportunity(
            id="b1",
            title="Gig B1",
            organization="ClientB",
            apply_url="https://example.com/gigs/b1",
            opportunity_description="Desc B1",
            opportunity_type_hint="freelance_gig",
            source_name="provider_b",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SeenOpportunityStore(Path(tmp_dir) / "seen.db")
            store.mark_seen(opp_a2, fit_score=50, decision="reject")

            discovery = OpportunityDiscovery(
                providers=[
                    _FailingProvider("broken_api", "504 Gateway Timeout"),
                    _StaticProvider("provider_a", [opp_a1, opp_a2]),
                    _StaticProvider("provider_b", [opp_b_dup, opp_b1]),
                ],
                seen_store=store,
                max_results=2,
                ignore_seen=False,
            )

            result = discovery.discover(ctx)

            # Broken provider is recorded without aborting healthy providers.
            self.assertIn("broken_api", result.provider_errors)
            self.assertEqual(result.provider_counts["provider_a"], 2)
            self.assertEqual(result.provider_counts["provider_b"], 2)
            self.assertEqual(result.duplicate_count, 1)
            self.assertEqual(result.skipped_seen_count, 1)
            self.assertEqual([o.id for o in result.opportunities], ["a1", "b1"])

            # Verify --ignore-seen includes opp_a2 again while still respecting max_results.
            ignore_seen_discovery = OpportunityDiscovery(
                providers=[
                    _StaticProvider("provider_a", [opp_a1, opp_a2]),
                    _StaticProvider("provider_b", [opp_b1]),
                ],
                seen_store=store,
                max_results=3,
                ignore_seen=True,
            )
            re_run = ignore_seen_discovery.discover(ctx)
            self.assertEqual(re_run.skipped_seen_count, 0)
            self.assertEqual([o.id for o in re_run.opportunities], ["a1", "b1", "a2"])


if __name__ == "__main__":
    unittest.main()
