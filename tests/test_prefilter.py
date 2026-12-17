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
    compensation: str = "",
    opportunity_type_hint: str = "software_engineer",
) -> Opportunity:
    return Opportunity(
        id="opp_test",
        title=title,
        organization=organization,
        apply_url="https://example.com/jobs/1",
        opportunity_description=description,
        opportunity_type_hint=opportunity_type_hint,  # type: ignore[arg-type]
        compensation=compensation,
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

    def test_rejects_opportunities_below_minimum_monthly_compensation(self) -> None:
        below_min_cases = [
            _make_opp(compensation="$1,800–$2,000 USD/month"),
            _make_opp(compensation="3,500–4,500 EUR/month"),
            _make_opp(compensation="14,000–18,000 PLN/month"),
            _make_opp(compensation="12,000 - 15,000 PLN"),
            _make_opp(description="We offer $25/hr for this remote backend role."),
            _make_opp(description="Compensation: $45,000/year paid monthly."),
            _make_opp(description="Salary range is 4k EUR/mo."),
            _make_opp(
                title="Freelance Python Developer",
                opportunity_type_hint="freelance_gig",
                compensation="$25/hr",
            ),
        ]
        for opp in below_min_cases:
            with self.subTest(comp=opp.compensation, desc=opp.opportunity_description[:45]):
                decision = self.prefilter.evaluate(opp)
                self.assertFalse(decision.allowed, f"Expected reject for {opp.compensation or opp.opportunity_description}")
                self.assertEqual(decision.category, "compensation")
                self.assertIn("below minimum", decision.reason.lower())

    def test_allows_opportunities_meeting_threshold_missing_salary_or_fixed_price_gigs(self) -> None:
        allowed_cases = [
            _make_opp(compensation="$5,000–$7,000 USD/month"),
            _make_opp(compensation="22,000–28,000 PLN/month"),
            _make_opp(compensation="4,000–6,000 EUR/month"),
            _make_opp(compensation="5k EUR/mo"),
            _make_opp(description="Competitive rate: $75/hr remote."),
            _make_opp(description="Base salary $90,000/year."),
            _make_opp(compensation="", description="Great remote backend role. Salary discussed in interview."),
            _make_opp(
                title="Freelance Stripe Integration",
                opportunity_type_hint="freelance_gig",
                compensation="$2,500 fixed price",
                description="Scoped 2-week fixed-price freelance project budget of $2,500.",
            ),
            _make_opp(
                title="Senior Backend Engineer",
                description="Remote EU role. Includes $1,500/year learning stipend and $1,000 home office allowance.",
            ),
        ]
        for opp in allowed_cases:
            with self.subTest(comp=opp.compensation, desc=opp.opportunity_description[:45]):
                decision = self.prefilter.evaluate(opp)
                self.assertTrue(decision.allowed, f"Unexpectedly filtered: {decision.reason}")

    def test_uses_custom_min_monthly_compensation_from_candidate_json(self) -> None:
        ctx = CandidateContext(
            profile=CandidateProfile(
                full_name="Alex",
                email="alex@example.com",
                min_monthly_compensation={"USD": 8000, "EUR": 7000, "PLN": 30000},
            ),
            resume_text="Senior Engineer",
        )
        pf = OpportunityPreFilter(PreFilterConfig.from_candidate_context(ctx))

        self.assertFalse(pf.evaluate(_make_opp(compensation="$6,000 USD/month")).allowed)
        self.assertTrue(pf.evaluate(_make_opp(compensation="$8,500 USD/month")).allowed)

    def test_filters_us_only_w2_only_and_no_visa_sponsorship_contract(self) -> None:
        blocked_cases = [
            (
                "webstaurantstore exact wording",
                _make_opp(
                    location="Remote",
                    description=(
                        "Legal residents of one of the following states: (AK, AL, AR, AZ). "
                        "H-1B Visa Sponsorship Not Available, W2 only."
                    ),
                ),
            ),
            ("w2 only", _make_opp(location="Remote", description="6-month W2 only contract.")),
            ("w-2 only", _make_opp(location="Remote", description="Position is W-2 only.")),
            ("w2 contract", _make_opp(location="Remote", description="Long-term W2 contract role.")),
            ("no visa sponsorship", _make_opp(location="Remote", description="No visa sponsorship.")),
            (
                "visa sponsorship not available",
                _make_opp(location="Remote", description="Visa sponsorship not available for this role."),
            ),
            (
                "sponsorship is not available",
                _make_opp(location="Remote", description="Work visa sponsorship is not available."),
            ),
            (
                "without sponsorship",
                _make_opp(location="Remote", description="Must work without sponsorship."),
            ),
            (
                "not able to sponsor",
                _make_opp(location="Remote", description="We are not able to sponsor visas."),
            ),
            (
                "must reside in the united states",
                _make_opp(location="Remote", description="Applicants must reside in the United States."),
            ),
            (
                "must be authorized to work in the u.s.",
                _make_opp(location="Remote", description="You must be authorized to work in the U.S."),
            ),
            (
                "must be located in the united states",
                _make_opp(location="Remote", description="Candidate must be located in the United States."),
            ),
            (
                "authorized to work in the us without",
                _make_opp(location="Remote", description="Must be authorized to work in the US without restriction."),
            ),
        ]
        for label, opp in blocked_cases:
            with self.subTest(case=label):
                decision = self.prefilter.evaluate(opp)
                self.assertFalse(decision.allowed, f"Expected prefilter to block: {label}")
                self.assertEqual(decision.category, "location")

        allowed_cases = [
            ("remote eu", _make_opp(location="Remote (EU)", description="Python/React backend engineer.")),
            ("remote poland", _make_opp(location="Poland (Remote)", description="B2B contract in Poland.")),
            (
                "remote philippines",
                _make_opp(location="Remote (Philippines / Global)", description="Distributed engineering team."),
            ),
            (
                "global remote",
                _make_opp(location="Worldwide / Global Remote", description="Work from anywhere."),
            ),
            ("empty description", _make_opp(location="Remote", description="")),
        ]
        for label, opp in allowed_cases:
            with self.subTest(case=label):
                decision = self.prefilter.evaluate(opp)
                self.assertTrue(decision.allowed, f"Unexpectedly blocked {label}: {decision.reason}")

        us_ctx = CandidateContext(
            profile=CandidateProfile(
                full_name="Sam",
                email="sam@example.com",
                work_authorization="US Citizen",
            ),
            resume_text="",
        )
        us_pf = OpportunityPreFilter(PreFilterConfig.from_candidate_context(us_ctx))
        with self.subTest(case="allow_us_only_guardrail"):
            decision = us_pf.evaluate(
                _make_opp(
                    location="Remote",
                    description="H-1B Visa Sponsorship Not Available, W2 only.",
                )
            )
            self.assertTrue(decision.allowed)


if __name__ == "__main__":
    unittest.main()
