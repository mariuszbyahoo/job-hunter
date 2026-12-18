"""Offline unit tests for discovery providers, partial failures, dedupe, and result caps."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.discovery.api_providers import (
    ArbeitnowProvider,
    RemotiveProvider,
    WeWorkRemotelyProvider,
    is_strictly_non_tech_tags,
    matches_remotive_category,
)
from src.discovery.base import DiscoveryConfig, is_blocked_domain
from src.discovery.orchestrator import OpportunityDiscovery, build_default_providers
from src.discovery.query_builder import SearchQuery
from src.discovery.search_provider import (
    ALLOWED_SEARCH_ENGINES,
    DEFAULT_SEARCH_QUERY_DELAY_SECONDS,
    RawSearchHit,
    WebSearchProvider,
    is_job_board_listing_url,
    is_noisy_search_url,
    resolve_allowed_ddgs_engines,
    search_with_ddgs,
    search_with_tavily,
)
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
        requested_urls: list[str] = []

        def fake_remotive_fetch(url: str, _timeout: float):
            requested_urls.append(url)
            return {
                "jobs": [
                    {
                        "id": 41,
                        "title": "Customer Service Representative",
                        "company_name": "SupportCo",
                        "category": "Customer Service",
                        "url": "https://remotive.com/jobs/41",
                        "description": "<p>Answer support tickets all day.</p>",
                        "job_type": "full_time",
                    },
                    {
                        "id": 42,
                        "title": "Contract Python Integration Engineer",
                        "company_name": "CloudCo",
                        "category": "Software Development",
                        "url": "https://remotive.com/jobs/42",
                        "description": "<p>Build <b>Stripe</b> webhooks in Python.</p>",
                        "job_type": "contract",
                        "salary": "$75/hr",
                        "candidate_required_location": "Worldwide",
                        "tags": ["Python", "Stripe"],
                    },
                ]
            }

        remotive = RemotiveProvider(
            category="software-dev",
            json_fetcher=fake_remotive_fetch,
        )
        remotive_items = remotive.discover(ctx, limit=5)
        self.assertEqual(len(requested_urls), 1)
        self.assertIn("category=software-dev", requested_urls[0])
        self.assertEqual(len(remotive_items), 1)
        self.assertEqual(remotive_items[0].id, "remotive_42")
        self.assertEqual(remotive_items[0].opportunity_type_hint, "freelance_gig")
        self.assertEqual(
            remotive_items[0].opportunity_description,
            "Build Stripe webhooks in Python.",
        )

        arbeitnow = ArbeitnowProvider(
            max_pages=1,
            page_delay_seconds=0.0,
            json_fetcher=lambda _url, _timeout: {
                "data": [
                    {
                        "slug": "customer-service-rep",
                        "title": "Customer Service Representative",
                        "company_name": "RetailCo",
                        "url": "https://arbeitnow.com/view/customer-service-rep",
                        "description": "Handle phone inquiries.",
                        "remote": True,
                        "location": "Berlin",
                        "job_types": ["Full-time"],
                        "tags": ["Customer Service"],
                    },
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
                    },
                ]
            }
        )
        arbeitnow_items = arbeitnow.discover(ctx, limit=5)
        self.assertEqual(len(arbeitnow_items), 1)
        self.assertEqual(arbeitnow_items[0].id, "arbeitnow_senior-dotnet-dev")
        self.assertEqual(arbeitnow_items[0].opportunity_type_hint, "software_engineer")
        self.assertIn("Remote", arbeitnow_items[0].location)
        self.assertIn("ASP.NET Core & PostgreSQL", arbeitnow_items[0].opportunity_description)

    def test_category_and_non_tech_tag_helpers(self) -> None:
        self.assertTrue(matches_remotive_category("Software Development", "software-dev"))
        self.assertTrue(matches_remotive_category("", "software-dev"))
        self.assertFalse(matches_remotive_category("Customer Service", "software-dev"))

        self.assertTrue(is_strictly_non_tech_tags(["Customer Service"]))
        self.assertTrue(is_strictly_non_tech_tags(["Sales", "Marketing"]))
        self.assertFalse(is_strictly_non_tech_tags(["Customer Service", "Python"]))
        self.assertFalse(is_strictly_non_tech_tags([]))

    def test_noisy_search_url_filter_blocks_ads_and_generic_search_pages(self) -> None:
        noisy_urls = [
            "https://www.bing.com/aclick?ld=e8abc123&u=https%3a%2f%2fexample.com",
            "https://example.com/aclick?campaign=123",
            "https://www.googleadservices.com/pagead/aclk?sa=L",
            "https://www.indeed.com/q-python-developer-jobs.html",
            "https://pl.indeed.com/q-software-engineer-jobs.html",
            "https://www.indeed.com/jobs?q=python&l=remote",
            "https://www.google.com/search?q=remote+python+developer",
            "https://www.bing.com/search?q=freelance+stripe+developer",
            "https://www.linkedin.com/jobs/search?keywords=dotnet",
            "https://www.glassdoor.com/Job/remote-python-jobs-SRCH_KO0,13.htm",
            "https://duckduckgo.com/y.js?ad_domain=example.com",
        ]
        for url in noisy_urls:
            with self.subTest(noisy_url=url):
                self.assertTrue(is_noisy_search_url(url))

        valid_urls = [
            "https://boards.greenhouse.io/northstar/jobs/4123456",
            "https://jobs.lever.co/acme/12345-backend-engineer",
            "https://www.indeed.com/viewjob?jk=987654321",
            "https://www.linkedin.com/jobs/view/3987654321/",
            "https://company.example.com/careers/senior-dotnet-engineer",
            "https://www.upwork.com/freelance-jobs/apply/stripe-sync_~012345/",
        ]
        for url in valid_urls:
            with self.subTest(valid_url=url):
                self.assertFalse(is_noisy_search_url(url))

    def test_job_board_listing_urls_are_detected_and_filtered_as_noisy(self) -> None:
        # (case, url, is_listing, is_noisy)
        cases = [
            # Happy path: list pages observed in discovery.
            ("totaljobs results", "https://totaljobs.com/jobs/net-developer-remote?q=.Net+Developer+Remote", True, True),
            ("totaljobs contract results", "https://totaljobs.com/jobs/contract/c%23-remote", True, True),
            ("builtin category", "https://builtin.com/jobs/remote/dev-engineering/c-sharp", True, True),
            # Boundary: single-job pages on the same hosts are kept.
            (
                "totaljobs job",
                "https://www.totaljobs.com/job/senior-software-engineer-c-net/pave-talent-partners-limited-job107971889",
                False,
                False,
            ),
            (
                "totaljobs job 2",
                "https://www.totaljobs.com/job/c-net-senior-software-engineer-aws/secure-recruitment-ltd-job107459029",
                False,
                False,
            ),
            ("builtin job", "https://builtin.com/job/senior-net-developer-remote-contract/10166316", False, False),
            ("builtin job 2", "https://builtin.com/job/senior-net-engineer-full-stack/12874730", False, False),
            # Boundary: list-page URL variants.
            ("tracking params", "https://builtin.com/jobs/remote/dev-engineering/c-sharp?utm_source=x", True, True),
            ("trailing slash", "https://totaljobs.com/jobs/net-developer-remote/", True, True),
            ("uppercase host", "https://TOTALJOBS.COM/jobs/net-developer-remote", True, True),
            ("www prefix", "https://www.builtin.com/jobs/remote/dev-engineering/c-sharp", True, True),
            # Invalid input: never a listing; is_noisy keeps dropping URLs without a host.
            ("empty", "", False, True),
            ("not a url", "not a url", False, True),
            ("mailto", "mailto:x@y.z", False, True),
            # Guardrail: look-alike hosts and paths must not match.
            ("suffix look-alike", "https://totaljobs.com.evil.example/jobs/net-developer-remote", False, False),
            ("prefix look-alike", "https://nottotaljobs.com/jobs/net-developer-remote", False, False),
            ("userinfo look-alike", "https://totaljobs.com@evil.example/jobs/net-developer-remote", False, False),
            ("path segment look-alike", "https://builtin.com/jobs-report", False, False),
            ("unlisted host", "https://boards.greenhouse.io/northstar/jobs/4123456", False, False),
        ]
        for case, url, is_listing, is_noisy in cases:
            with self.subTest(helper="is_job_board_listing_url", case=case):
                self.assertIs(is_job_board_listing_url(url), is_listing)
            with self.subTest(helper="is_noisy_search_url", case=case):
                self.assertIs(is_noisy_search_url(url), is_noisy)

        with self.subTest(helper="is_job_board_listing_url", case="malformed IPv6 host"):
            self.assertFalse(is_job_board_listing_url("https://[bad/jobs/x"))

    def test_web_search_provider_filters_out_ad_and_aggregator_links(self) -> None:
        ctx = _sample_context()

        def fake_backend(_query: str, _max_res: int, _timeout: float) -> list[RawSearchHit]:
            return [
                RawSearchHit(
                    title="Sponsored Ad",
                    url="https://www.bing.com/aclick?ld=xyz",
                    snippet="Click here for jobs.",
                ),
                RawSearchHit(
                    title="Indeed Python Jobs",
                    url="https://www.indeed.com/q-python-jobs.html",
                    snippet="1,000+ Python jobs.",
                ),
                RawSearchHit(
                    title="Stripe Integration Freelance Contract",
                    url="https://boards.greenhouse.io/clientco/jobs/999",
                    snippet="Build idempotent Stripe webhook sync in Python.",
                ),
            ]

        provider = WebSearchProvider(search_backend=fake_backend, max_queries=1)
        items = provider.discover(ctx, limit=5)

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].apply_url, "https://boards.greenhouse.io/clientco/jobs/999")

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

    def test_weworkremotely_deduplicates_overlapping_feeds_and_extracts_company(self) -> None:
        ctx = _sample_context()
        feed_1_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel><item>
          <title>G-P: Software Engineer II</title>
          <link>https://weworkremotely.com/remote-jobs/g-p-software-engineer-ii?utm_source=rss&amp;utm_medium=feed</link>
          <description>Build cloud platform APIs in Python and .NET.</description>
        </item></channel></rss>"""
        feed_2_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel><item>
          <title>G-P: Software Engineer II</title>
          <link>https://weworkremotely.com/remote-jobs/g-p-software-engineer-ii</link>
          <description>Build cloud platform APIs in Python and .NET.</description>
        </item></channel></rss>"""

        with tempfile.TemporaryDirectory() as tmp_dir:
            f1 = Path(tmp_dir) / "f1.rss"
            f2 = Path(tmp_dir) / "f2.rss"
            f1.write_text(feed_1_xml, encoding="utf-8")
            f2.write_text(feed_2_xml, encoding="utf-8")

            provider = WeWorkRemotelyProvider(
                feed_urls=(str(f1), str(f2)),
                feed_source_factory=lambda url, name, timeout: FeedOpportunitySource(
                    url, source_name=name, timeout_seconds=timeout
                ),
            )
            items = provider.discover(ctx, limit=10)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].organization, "G-P")
            self.assertEqual(items[0].title, "Software Engineer II")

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

        provider = WebSearchProvider(
            search_backend=fake_backend,
            max_queries=3,
            query_delay_seconds=0,
        )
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

    def test_noisy_search_url_fails_closed_on_unparseable_urls(self) -> None:
        cases = [
            ("happy: valid posting kept", "https://boards.greenhouse.io/northstar/jobs/4123456", False),
            ("boundary: valid IPv6 host kept", "https://[::1]/jobs/1", False),
            ("boundary: malformed IPv6 host", "https://[bad/jobs/1", True),
            ("invalid: empty", "", True),
            ("invalid: garbage without a host", "not a url", True),
            ("guardrail: malformed host cannot hide behind a job path", "https://]bad[/job/1", True),
        ]
        for case, url, expected in cases:
            with self.subTest(case=case):
                self.assertIs(is_noisy_search_url(url), expected)

    def test_malformed_search_hit_does_not_drop_the_other_hits(self) -> None:
        def hit(name: str, url: str) -> RawSearchHit:
            return RawSearchHit(title=f"{name} Engineer", url=url, snippet=f"{name} role")

        provider = WebSearchProvider(
            search_backend=lambda _query, _max, _timeout: [
                hit("Python", "https://jobs.lever.co/acme/1"),
                hit("Broken", "https://[bad/jobs/2"),
                hit("Rust", "https://jobs.lever.co/acme/3"),
            ],
            query_delay_seconds=0.0,
        )
        items = provider.discover_with_queries([SearchQuery("python remote", "software_engineer")], limit=5)
        self.assertEqual(
            [item.apply_url for item in items],
            ["https://jobs.lever.co/acme/1", "https://jobs.lever.co/acme/3"],
        )

    def test_virtualvocations_listing_pages_are_filtered(self) -> None:
        base = "https://virtualvocations.com"
        cases = [
            ("happy: q list", f"{base}/q-remote-senior-net-full-stack-developer-jobs.html", True),
            ("happy: q list 2", f"{base}/q-remote-senior-net-full-stack-engineer-jobs.html", True),
            ("happy: faceted list", f"{base}/jobs/q-.net+remote+europe+jobs/c-senior+level/c-staffing+agency", True),
            ("boundary: single job", f"{base}/job/c-net-software-engineer-2826921-i.html", False),
            ("boundary: single job 2", f"{base}/job/senior-full-stack-net-developer-3204121-i.html", False),
            ("boundary: www and query", "https://www.virtualvocations.com/q-remote-net-jobs.html?p=2", True),
            ("invalid: empty", "", False),
            ("invalid: malformed", "https://[virtualvocations.com/q-x-jobs.html", False),
            ("guardrail: look-alike host", "https://notvirtualvocations.com/q-remote-net-jobs.html", False),
            ("guardrail: suffix host", "https://virtualvocations.com.evil.example/q-remote-net-jobs.html", False),
        ]
        for case, url, expected in cases:
            with self.subTest(case=case):
                self.assertIs(is_job_board_listing_url(url), expected)

    def test_is_blocked_domain_contract(self) -> None:
        wwr = ("weworkremotely.com",)
        cases = [
            ("happy: exact host", "https://weworkremotely.com/remote-jobs/1", wwr, True),
            ("boundary: subdomain", "https://jobs.weworkremotely.com/1", wwr, True),
            ("boundary: uppercase host", "https://WeWorkRemotely.COM/1", wwr, True),
            ("boundary: www prefix", "https://www.weworkremotely.com/1", wwr, True),
            ("boundary: port", "https://weworkremotely.com:443/1", wwr, True),
            ("boundary: www and case in blocklist", "https://weworkremotely.com/1", ("WWW.WeWorkRemotely.com",), True),
            ("boundary: empty blocklist", "https://weworkremotely.com/1", (), False),
            ("invalid: empty url", "", wwr, False),
            ("invalid: malformed url", "https://[bad/jobs", wwr, False),
            ("invalid: not a url", "not a url", wwr, False),
            ("invalid: blank entries", "https://example.com/1", ("", "  "), False),
            ("guardrail: prefix look-alike", "https://notweworkremotely.com/1", wwr, False),
            ("guardrail: suffix look-alike", "https://weworkremotely.com.evil.example/1", wwr, False),
            ("guardrail: domain only in query", "https://example.com/?u=weworkremotely.com", wwr, False),
        ]
        for case, url, blocked, expected in cases:
            with self.subTest(case=case):
                self.assertIs(is_blocked_domain(url, blocked), expected)

    def test_discovery_drops_blocked_domains_before_capping_results(self) -> None:
        def opp(opp_id: str, url: str, title: str) -> Opportunity:
            return Opportunity(opp_id, title, opp_id, url, f"{title} role", source_name="web_search")

        items = [
            opp("wwr", "https://weworkremotely.com/remote-jobs/1", "Python Developer"),
            opp("wwr_sub", "https://jobs.weworkremotely.com/2", "Rust Engineer"),
            opp("lookalike", "https://notweworkremotely.com/3", "Data Architect"),
            opp("ok", "https://example.com/4", "Security Consultant"),
        ]
        # (case, blocklist, expected ids, expected blocked_count)
        cases = [
            ("happy/guardrail: blocked items free their slots", ("weworkremotely.com",), ["lookalike", "ok"], 2),
            ("boundary: empty blocklist is a no-op", (), ["wwr", "wwr_sub"], 0),
            ("invalid: blank entries ignored", ("",), ["wwr", "wwr_sub"], 0),
        ]
        for case, blocked, expected_ids, blocked_count in cases:
            with self.subTest(case=case):
                result = OpportunityDiscovery(
                    providers=[_StaticProvider("web_search", items)],
                    max_results=2,
                    blocked_domains=blocked,
                ).discover(_sample_context())
                self.assertEqual([o.id for o in result.opportunities], expected_ids)
                self.assertEqual(result.blocked_count, blocked_count)

    def test_build_default_providers_and_search_backends_offline(self) -> None:
        cfg = DiscoveryConfig(
            enabled_providers=("remotive", "arbeitnow", "weworkremotely", "web_search", "unknown_x"),
            max_results=10,
            remotive_category="software-dev",
            tavily_api_key="tav-key",
        )
        providers = build_default_providers(cfg)
        self.assertEqual(
            [p.provider_name for p in providers],
            ["remotive", "arbeitnow", "weworkremotely", "web_search"],
        )

        with self.assertRaises(ValueError):
            DiscoveryConfig(max_results=0)
        with self.assertRaises(ValueError):
            DiscoveryConfig(per_provider_limit=0)

        # Tavily REST backend parsing with mocked urllib response.
        tavily_body = json.dumps(
            {
                "results": [
                    {
                        "title": "Freelance Python Stripe Gig",
                        "url": "https://client.example.com/gig/1",
                        "content": "Build Stripe sync in Python.",
                    }
                ]
            }
        ).encode("utf-8")

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return tavily_body

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
            tav_hits = search_with_tavily("python stripe", 3, 5.0, api_key="tav-key")
            self.assertEqual(len(tav_hits), 1)
            self.assertEqual(tav_hits[0].url, "https://client.example.com/gig/1")

        # DuckDuckGo backend parsing with mocked DDGS class.
        class _FakeDDGS:
            def __init__(self, timeout: int = 10) -> None:
                del timeout

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def text(self, query: str, max_results: int = 5, backend: str | None = None):
                del query, max_results, backend
                return [
                    {
                        "title": "Remote .NET Engineer",
                        "href": "https://boards.greenhouse.io/co/jobs/123",
                        "body": "Work with C# and PostgreSQL.",
                    }
                ]

        with mock.patch("src.discovery.search_provider._import_ddgs_class", return_value=_FakeDDGS):
            ddg_hits = search_with_ddgs("dotnet remote", 3, 5.0)
            self.assertEqual(len(ddg_hits), 1)
            self.assertIn("greenhouse.io", ddg_hits[0].url)

        with mock.patch("src.discovery.search_provider._import_ddgs_class", return_value=None):
            with self.assertRaises(RuntimeError):
                search_with_ddgs("dotnet remote", 3, 5.0)

    def test_ddgs_search_restricts_backends_strictly_to_google_brave_and_duckduckgo(self) -> None:
        self.assertEqual(ALLOWED_SEARCH_ENGINES, ("google", "brave", "duckduckgo"))

        # Filtering available ddgs engines never lets disallowed backends through.
        filtered = resolve_allowed_ddgs_engines(
            ["brave", "duckduckgo", "yahoo", "startpage", "mojeek", "wikipedia", "grokipedia"]
        )
        self.assertEqual(filtered, ("brave", "duckduckgo"))
        self.assertEqual(
            resolve_allowed_ddgs_engines(["google", "brave", "duckduckgo", "yahoo"]),
            ("google", "brave", "duckduckgo"),
        )
        self.assertEqual(resolve_allowed_ddgs_engines(["yahoo", "wikipedia"]), ())

        captured_backends: list[str | None] = []

        class _RecordingDDGS:
            def __init__(self, timeout: int = 10) -> None:
                del timeout

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def text(self, query: str, max_results: int = 5, backend: str | None = None):
                del query, max_results
                captured_backends.append(backend)
                return [
                    {
                        "title": "Senior .NET Engineer",
                        "href": "https://boards.greenhouse.io/co/jobs/456",
                        "body": "Build APIs in .NET and PostgreSQL.",
                    }
                ]

        with (
            mock.patch("src.discovery.search_provider._import_ddgs_class", return_value=_RecordingDDGS),
            mock.patch(
                "src.discovery.search_provider._get_available_ddgs_text_engines",
                return_value=("google", "brave", "duckduckgo", "yahoo", "wikipedia", "grokipedia"),
            ),
        ):
            hits = search_with_ddgs("dotnet software engineer remote", 3, 5.0)
            self.assertEqual(len(hits), 1)

        self.assertEqual(captured_backends, ["google,brave,duckduckgo"])
        for disallowed in ("auto", "yahoo", "startpage", "mojeek", "wikipedia", "grokipedia"):
            self.assertNotIn(disallowed, captured_backends[0] or "")

    def test_ddgs_search_falls_back_only_between_allowed_engines(self) -> None:
        attempted_backends: list[str | None] = []

        class _FallbackDDGS:
            def __init__(self, timeout: int = 10) -> None:
                del timeout

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def text(self, query: str, max_results: int = 5, backend: str | None = None):
                del query, max_results
                attempted_backends.append(backend)
                if backend in {"brave,duckduckgo", "brave"}:
                    raise RuntimeError("Brave rate limited")
                return [
                    {
                        "title": "Freelance Python Integration",
                        "href": "https://jobs.lever.co/acme/123",
                        "body": "Stripe webhook sync gig.",
                    }
                ]

        with (
            mock.patch("src.discovery.search_provider._import_ddgs_class", return_value=_FallbackDDGS),
            mock.patch(
                "src.discovery.search_provider._get_available_ddgs_text_engines",
                return_value=("brave", "duckduckgo", "yahoo", "startpage", "mojeek"),
            ),
        ):
            hits = search_with_ddgs("freelance python stripe", 3, 5.0)

        self.assertEqual(len(hits), 1)
        self.assertEqual(attempted_backends, ["brave,duckduckgo", "brave", "duckduckgo"])

    def test_web_search_provider_paces_consecutive_queries(self) -> None:
        ctx = _sample_context()
        sleeps: list[float] = []

        def fake_backend(query: str, max_res: int, _timeout: float) -> list[RawSearchHit]:
            del max_res
            return [
                RawSearchHit(
                    title=f"Hit {query[:10]}",
                    url=f"https://boards.greenhouse.io/co/jobs/{abs(hash(query)) % 10000}",
                    snippet="Remote Python & Stripe contract role.",
                )
            ]

        provider = WebSearchProvider(
            search_backend=fake_backend,
            max_queries=3,
            query_delay_seconds=1.5,
            sleep_fn=sleeps.append,
        )
        items = provider.discover(ctx, limit=6)

        self.assertEqual(len(items), 3)
        # 3 queries => 2 inter-query pacing sleeps of 1.5s each.
        self.assertEqual(sleeps, [1.5, 1.5])

    def test_orchestrator_deduplicates_near_duplicate_twins_across_providers_and_db(self) -> None:
        ctx = _sample_context()
        opp_a = Opportunity(
            id="arb_1",
            title="Senior Applied AI Engineer (m/w/d)",
            organization="Artefact",
            apply_url="https://arbeitnow.com/view/artefact-1",
            opportunity_description="Build production AI systems in Python.",
            source_name="arbeitnow",
        )
        opp_b_twin = Opportunity(
            id="arb_2",
            title="Senior Applied AI Engineer (w/m/d)",
            organization="Artefactlinkedin",
            apply_url="https://arbeitnow.com/view/artefactlinkedin-2",
            opportunity_description="Build production AI systems in Python.",
            source_name="remotive",
        )
        opp_distinct = Opportunity(
            id="rem_3",
            title="Freelance Stripe Webhook Developer",
            organization="CloudCo",
            apply_url="https://remotive.com/jobs/3",
            opportunity_description="Implement Stripe webhook sync in Python and PostgreSQL.",
            source_name="remotive",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SeenOpportunityStore(Path(tmp_dir) / "seen.db")
            discovery = OpportunityDiscovery(
                providers=[
                    _StaticProvider("arbeitnow", [opp_a]),
                    _StaticProvider("remotive", [opp_b_twin, opp_distinct]),
                ],
                seen_store=store,
                max_results=10,
            )
            result = discovery.discover(ctx)

            self.assertEqual([o.id for o in result.opportunities], ["arb_1", "rem_3"])
            self.assertEqual(result.duplicate_count, 1)

    def test_remotive_supports_multiple_comma_separated_categories_and_isolates_errors(self) -> None:
        ctx = _sample_context()
        requested_urls: list[str] = []

        def fake_multi_fetch(url: str, _timeout: float):
            requested_urls.append(url)
            if "category=software-dev" in url:
                return {
                    "jobs": [
                        {
                            "id": 101,
                            "title": "Senior Backend Engineer",
                            "company_name": "DevCo",
                            "category": "Software Development",
                            "url": "https://remotive.com/jobs/101",
                            "description": "<p>Build distributed APIs.</p>",
                        }
                    ]
                }
            if "category=product" in url:
                return {
                    "jobs": [
                        {
                            "id": 102,
                            "title": "Technical Product Manager (API)",
                            "company_name": "ApiCo",
                            "category": "Product",
                            "url": "https://remotive.com/jobs/102",
                            "description": "<p>Own developer API roadmap.</p>",
                        }
                    ]
                }
            if "category=devops-sysadmin" in url:
                raise TimeoutError("category timeout")
            if "category=data" in url:
                return {
                    "jobs": [
                        {
                            "id": 103,
                            "title": "AI Solutions Engineer",
                            "company_name": "DataCo",
                            "category": "Data",
                            "url": "https://remotive.com/jobs/103",
                            "description": "<p>Enable enterprise AI deployments.</p>",
                        }
                    ]
                }
            return {"jobs": []}

        provider = RemotiveProvider(
            category="software-dev,product,devops-sysadmin,data",
            json_fetcher=fake_multi_fetch,
        )
        items = provider.discover(ctx, limit=10)

        self.assertEqual(len(requested_urls), 4)
        self.assertEqual({item.id for item in items}, {"remotive_101", "remotive_102", "remotive_103"})
        self.assertGreaterEqual(DEFAULT_SEARCH_QUERY_DELAY_SECONDS, 3.5)

    def test_arbeitnow_paginates_deduplicates_and_stops_on_empty_duplicate_or_cap(self) -> None:
        ctx = _sample_context()

        # 1. Stops at max_pages=3, sleeps between pages, deduplicates overlapping item.
        urls_seen: list[str] = []
        sleeps: list[float] = []

        def paged_fetcher(url: str, _timeout: float):
            urls_seen.append(url)
            if "page=1" in url:
                return {
                    "data": [
                        {"slug": "j1", "title": "Dev 1", "company_name": "C1", "url": "https://arbeitnow.com/view/j1", "description": "Python APIs.", "remote": True, "location": "Remote", "tags": ["Python"]},
                        {"slug": "j2", "title": "Dev 2", "company_name": "C2", "url": "https://arbeitnow.com/view/j2", "description": ".NET APIs.", "remote": True, "location": "Remote", "tags": [".NET"]},
                    ]
                }
            if "page=2" in url:
                return {
                    "data": [
                        {"slug": "j2", "title": "Dev 2 dup", "company_name": "C2", "url": "https://arbeitnow.com/view/j2/", "description": ".NET APIs.", "remote": True, "location": "Remote", "tags": [".NET"]},
                        {"slug": "j3", "title": "Dev 3", "company_name": "C3", "url": "https://arbeitnow.com/view/j3", "description": "React UI.", "remote": True, "location": "Remote", "tags": ["React"]},
                    ]
                }
            if "page=3" in url:
                return {
                    "data": [
                        {"slug": "j4", "title": "Dev 4", "company_name": "C4", "url": "https://arbeitnow.com/view/j4", "description": "Docker CI.", "remote": True, "location": "Remote", "tags": ["Docker"]},
                    ]
                }
            return {"data": []}

        provider = ArbeitnowProvider(
            max_pages=3,
            page_delay_seconds=0.5,
            sleep_fn=sleeps.append,
            json_fetcher=paged_fetcher,
        )
        items = provider.discover(ctx, limit=10)
        self.assertEqual([i.id for i in items], ["arbeitnow_j1", "arbeitnow_j2", "arbeitnow_j3", "arbeitnow_j4"])
        self.assertEqual(len(urls_seen), 3)
        self.assertTrue(all(f"page={n}" in u for n, u in enumerate(urls_seen, start=1)))
        self.assertEqual(sleeps, [0.5, 0.5])

        # 2. Stops early on empty page (page 2 empty -> never fetches page 3).
        empty_urls: list[str] = []

        def empty_p2_fetcher(url: str, _timeout: float):
            empty_urls.append(url)
            if "page=1" in url:
                return {"data": [{"slug": "a1", "title": "Dev 1", "company_name": "C1", "url": "https://arbeitnow.com/view/a1", "description": "APIs.", "remote": True, "location": "Remote", "tags": ["Python"]}]}
            return {"data": []}

        items_empty = ArbeitnowProvider(
            max_pages=4,
            page_delay_seconds=0.0,
            json_fetcher=empty_p2_fetcher,
        ).discover(ctx, limit=10)
        self.assertEqual(len(items_empty), 1)
        self.assertEqual(len(empty_urls), 2)

        # 3. Stops early on duplicate-only page (page 2 repeats page 1 -> never fetches page 3).
        dup_urls: list[str] = []

        def dup_only_fetcher(url: str, _timeout: float):
            dup_urls.append(url)
            return {"data": [{"slug": "same", "title": "Same", "company_name": "C1", "url": "https://arbeitnow.com/view/same", "description": "APIs.", "remote": True, "location": "Remote", "tags": ["Python"]}]}

        items_dup = ArbeitnowProvider(
            max_pages=4,
            page_delay_seconds=0.0,
            json_fetcher=dup_only_fetcher,
        ).discover(ctx, limit=10)
        self.assertEqual(len(items_dup), 1)
        self.assertEqual(len(dup_urls), 2)

        # 4. Stops early when limit is reached on page 1.
        limit_urls: list[str] = []

        def limit_fetcher(url: str, _timeout: float):
            limit_urls.append(url)
            return {
                "data": [
                    {"slug": f"k{n}", "title": f"Dev {n}", "company_name": "C", "url": f"https://arbeitnow.com/view/k{n}", "description": "APIs.", "remote": True, "location": "Remote", "tags": ["Python"]}
                    for n in range(5)
                ]
            }

        items_lim = ArbeitnowProvider(
            max_pages=3,
            page_delay_seconds=0.0,
            json_fetcher=limit_fetcher,
        ).discover(ctx, limit=2)
        self.assertEqual(len(items_lim), 2)
        self.assertEqual(len(limit_urls), 1)

    def test_web_search_provider_supports_max_pages_scaling_and_page_pagination(self) -> None:
        ctx = _sample_context()

        # 1. Non-paged backend gets max_results scaled proportionally to max_pages.
        seen_max_results: list[int] = []

        def non_paged_backend(query: str, max_res: int, _timeout: float) -> list[RawSearchHit]:
            del query
            seen_max_results.append(max_res)
            return [
                RawSearchHit(
                    title="Remote .NET Role",
                    url="https://boards.greenhouse.io/acme/jobs/1",
                    snippet="Build .NET APIs remotely.",
                )
            ]

        WebSearchProvider(
            max_queries=1,
            max_pages=3,
            query_delay_seconds=0.0,
            search_backend=non_paged_backend,
        ).discover(ctx, limit=30)
        self.assertGreaterEqual(seen_max_results[0], 30)

        # 2. Page-aware backend iterates page=1..max_pages, deduplicates, and stops early on empty page.
        requested_pages: list[int] = []

        def paged_backend(query: str, max_res: int, _timeout: float, *, page: int = 1) -> list[RawSearchHit]:
            del query, max_res
            requested_pages.append(page)
            if page == 1:
                return [
                    RawSearchHit("Job 1", "https://boards.greenhouse.io/acme/jobs/1", "Python APIs"),
                ]
            if page == 2:
                return [
                    RawSearchHit("Job 1 dup", "https://boards.greenhouse.io/acme/jobs/1/", "Python APIs"),
                    RawSearchHit("Job 2", "https://boards.greenhouse.io/acme/jobs/2", "Stripe webhooks"),
                ]
            return []

        items = WebSearchProvider(
            max_queries=1,
            max_pages=4,
            query_delay_seconds=0.0,
            search_backend=paged_backend,  # type: ignore[arg-type]
        ).discover(ctx, limit=20)
        self.assertEqual([i.apply_url for i in items], [
            "https://boards.greenhouse.io/acme/jobs/1",
            "https://boards.greenhouse.io/acme/jobs/2",
        ])
        self.assertEqual(requested_pages, [1, 2, 3])

    def test_cee_pl_job_boards_queries_and_deduplication(self) -> None:
        from src.discovery.query_builder import CEE_PL_JOB_BOARD_DOMAINS, build_cee_pl_board_queries

        ctx = CandidateContext(
            profile=CandidateProfile(
                full_name="Alex",
                email="alex@example.com",
                location="Kraków, Poland",
                work_modes=("Remote",),
            ),
            resume_text="Senior Python and .NET engineer.",
        )

        with self.subTest(case="happy_path_cee_pl_board_domains"):
            expected_domains = {
                "justjoin.it",
                "nofluffjobs.com",
                "theprotocol.it",
                "pracuj.pl",
                "devjob.ro",
                "dev.bg",
            }
            self.assertEqual(set(CEE_PL_JOB_BOARD_DOMAINS), expected_domains)
            queries = build_cee_pl_board_queries(ctx)
            query_texts = [q.query for q in queries]
            for domain in expected_domains:
                self.assertTrue(any(f"site:{domain}" in q for q in query_texts), domain)
            self.assertFalse(any("linkedin.com" in q for q in query_texts))

        with self.subTest(case="web_search_provider_includes_cee_pl_and_dedupes"):
            seen_queries: list[str] = []

            def fake_backend(query: str, max_hits: int, timeout: float):
                del max_hits, timeout
                seen_queries.append(query)
                if "site:justjoin.it" in query:
                    return [
                        RawSearchHit(
                            title="Senior Python Dev",
                            url="https://justjoin.it/job-offer/acme-python?utm_source=ddg",
                            snippet="Remote B2B Python",
                        ),
                        RawSearchHit(
                            title="Senior Python Dev",
                            url="https://justjoin.it/job-offer/acme-python",
                            snippet="Remote B2B Python",
                        ),
                    ]
                return []

            items = WebSearchProvider(
                search_backend=fake_backend,
                max_queries=12,
                max_pages=1,
                query_delay_seconds=0.0,
            ).discover(ctx, limit=15)
            self.assertTrue(any("site:justjoin.it" in q for q in seen_queries))
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].apply_url, "https://justjoin.it/job-offer/acme-python")


if __name__ == "__main__":
    unittest.main()
