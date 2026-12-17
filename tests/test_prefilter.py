"""Offline unit tests for deterministic location, language, and non-coding pre-filtering."""

from __future__ import annotations

import unittest

from src.models import CandidateContext, CandidateProfile, Opportunity
from src.prefilter import OpportunityPreFilter, PreFilterConfig


def _make_opp(
    title: str = "Senior Software Engineer",
    description: str = "Build backend APIs in .NET, Python, and PostgreSQL.",
    location: str = "Remote (EU)",
    organization: str = "Acme Tech",
) -> Opportunity:
    return Opportunity(
        id="opp_test",
        title=title,
        organization=organization,
        apply_url="https://example.com/jobs/1",
        opportunity_description=description,
        location=location,
        source_name="arbeitnow",
    )


def _polish_english_krakow_context() -> CandidateContext:
    return CandidateContext(
        profile=CandidateProfile(
            full_name="Alex Rivera",
            email="alex@example.com",
            location="Kraków, Poland / Remote (EU or US-overlap)",
            work_authorization="EU citizen, eligible for B2B invoice in Poland/EU",
            languages=("English (Fluent)", "Polish (Native)"),
            work_modes=("Remote", "Hybrid (Kraków)"),
        ),
        resume_text="Senior .NET and Python developer.",
    )


class TestOpportunityPreFilter(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PreFilterConfig.from_candidate_context(_polish_english_krakow_context())
        self.prefilter = OpportunityPreFilter(self.config)

    def test_config_extracts_languages_and_locations_from_candidate_json(self) -> None:
        self.assertEqual(self.config.allowed_languages, frozenset({"english", "polish"}))
        self.assertIn("krakow", self.config.allowed_onsite_locations)
        self.assertIn("poland", self.config.allowed_onsite_locations)
        self.assertFalse(self.config.allow_us_only)

    def test_filters_out_german_language_requirements(self) -> None:
        german_cases = [
            _make_opp(title="Backend Developer (m/w/d)", location="Remote"),
            _make_opp(title="Software Engineer (w/m/d)", location="Remote"),
            _make_opp(title="Fullstack Developer (d/f/m)", location="Remote"),
            _make_opp(description="Requirements: fließende Deutschkenntnisse und C# Erfahrung."),
            _make_opp(description="We require German fluency (C1) to work with local stakeholders."),
            _make_opp(description="Sehr gute Deutschkenntnisse in Wort und Schrift erforderlich."),
            _make_opp(description="Wir suchen einen Entwickler. Deine Aufgaben umfassen Backend APIs."),
        ]
        for opp in german_cases:
            with self.subTest(title=opp.title, desc=opp.opportunity_description[:40]):
                decision = self.prefilter.evaluate(opp)
                self.assertFalse(decision.allowed)
                self.assertEqual(decision.category, "language")

    def test_allows_english_and_polish_roles_and_optional_german_bonus(self) -> None:
        allowed_cases = [
            _make_opp(
                title="Senior .NET / React Engineer",
                description="English speaking team. Build APIs with ASP.NET Core and PostgreSQL.",
                location="Remote (EU)",
            ),
            _make_opp(
                title="Programista .NET (Remote / Kraków)",
                description="Wymagany język polski i angielski. Praca zdalna lub hybrydowa w Krakowie.",
                location="Kraków, Poland",
            ),
            _make_opp(
                title="Backend Engineer",
                description="Fluent English required. German is a plus (nice to have).",
                location="Remote Europe",
            ),
        ]
        for opp in allowed_cases:
            with self.subTest(title=opp.title):
                decision = self.prefilter.evaluate(opp)
                self.assertTrue(decision.allowed, f"Unexpectedly filtered: {decision.reason}")

    def test_allows_german_when_candidate_profile_lists_german(self) -> None:
        german_ctx = CandidateContext(
            profile=CandidateProfile(
                full_name="Max",
                email="max@example.com",
                languages=("English (C1)", "German (C1)"),
                work_modes=("Remote",),
            ),
            resume_text="",
        )
        pf = OpportunityPreFilter(PreFilterConfig.from_candidate_context(german_ctx))
        decision = pf.evaluate(_make_opp(title="Backend Engineer (m/w/d)", location="Remote"))
        self.assertTrue(decision.allowed)

    def test_filters_out_foreign_onsite_hybrid_and_us_canada_only_roles(self) -> None:
        location_cases = [
            _make_opp(location="Berlin, Germany", description="Hybrid 3 days/week in Berlin office."),
            _make_opp(location="Munich", description="Onsite software engineering role in Munich."),
            _make_opp(location="Düsseldorf", description="Join our engineering team in Düsseldorf."),
            _make_opp(location="Stuttgart", description="Hybrid role in Stuttgart."),
            _make_opp(location="Frankfurt", description="On-site role in Frankfurt."),
            _make_opp(location="Aachen", description="In-office engineering position in Aachen."),
            _make_opp(location="USA Only", description="Remote software engineer for US residents."),
            _make_opp(location="Canada Only", description="Remote Python developer within Canada only."),
            _make_opp(
                location="Remote",
                description="Must be a US citizen with active Secret security clearance.",
            ),
            _make_opp(
                location="Remote",
                description="Remote position — US only, must reside in the United States.",
            ),
        ]
        for opp in location_cases:
            with self.subTest(location=opp.location, desc=opp.opportunity_description[:40]):
                decision = self.prefilter.evaluate(opp)
                self.assertFalse(decision.allowed)
                self.assertEqual(decision.category, "location")

    def test_allows_eu_remote_worldwide_and_krakow_hybrid_locations(self) -> None:
        allowed_locations = [
            _make_opp(location="Remote (EU)"),
            _make_opp(location="Worldwide"),
            _make_opp(location="Kraków (Hybrid)"),
            _make_opp(location="Poland"),
            _make_opp(location="Berlin (Remote)", description="Fully remote across Europe."),
        ]
        for opp in allowed_locations:
            with self.subTest(location=opp.location):
                decision = self.prefilter.evaluate(opp)
                self.assertTrue(decision.allowed, f"Unexpectedly filtered: {decision.reason}")

    def test_filters_out_non_coding_roles(self) -> None:
        non_coding_titles = [
            "Senior Product Manager",
            "Product Owner",
            "Mechanical Engineer",
            "Management Consultant",
            "People Operations Specialist",
            "Customer Success Manager",
            "PLM Analyst",
            "Account Executive",
            "Legal Counsel",
            "Senior Accountant",
            "HVAC Field Technician",
        ]
        for title in non_coding_titles:
            with self.subTest(title=title):
                decision = self.prefilter.evaluate(_make_opp(title=title, location="Remote (EU)"))
                self.assertFalse(decision.allowed)
                self.assertEqual(decision.category, "non_coding_role")

    def test_allows_high_salary_it_adjacent_roles_when_enabled(self) -> None:
        it_adjacent_titles = [
            "Senior Solutions Engineer",
            "Cloud Solutions Architect",
            "Forward Deployed Engineer",
            "Implementation Engineer (SaaS)",
            "Developer Advocate (DevRel)",
            "Technical Product Manager — Platform & API",
            "Technical Product Manager (DevTools)",
            "Technical Account Manager (SaaS)",
            "AppSec / OAuth Security Consultant",
            "AI Solutions Engineer",
            "AI Enablement Engineer",
        ]
        for title in it_adjacent_titles:
            with self.subTest(title=title):
                decision = self.prefilter.evaluate(_make_opp(title=title, location="Remote"))
                self.assertTrue(decision.allowed, f"Unexpectedly filtered: {decision.reason}")

        # Still respects language and location hard filters on IT-adjacent roles.
        german_se = self.prefilter.evaluate(
            _make_opp(title="Solutions Engineer (m/w/d)", location="Remote")
        )
        self.assertFalse(german_se.allowed)
        self.assertEqual(german_se.category, "language")

        us_only_sa = self.prefilter.evaluate(
            _make_opp(title="Solutions Architect", location="USA Only")
        )
        self.assertFalse(us_only_sa.allowed)
        self.assertEqual(us_only_sa.category, "location")

        # When allow_non_coding_it_roles=False, Technical Product Manager / TAM are blocked.
        strict_pf = OpportunityPreFilter(PreFilterConfig(allow_non_coding_it_roles=False))
        strict_decision = strict_pf.evaluate(
            _make_opp(title="Technical Product Manager — API", location="Remote")
        )
        self.assertFalse(strict_decision.allowed)
        self.assertEqual(strict_decision.category, "non_coding_role")

    def test_allows_coding_and_freelance_gig_titles(self) -> None:
        coding_titles = [
            "Senior Software Engineer (.NET / React)",
            "Freelance Python Stripe Integration Developer",
            "Staff Backend Engineer",
            "Contract Full-Stack Developer",
        ]
        for title in coding_titles:
            with self.subTest(title=title):
                decision = self.prefilter.evaluate(_make_opp(title=title, location="Remote"))
                self.assertTrue(decision.allowed, f"Unexpectedly filtered: {decision.reason}")


if __name__ == "__main__":
    unittest.main()
