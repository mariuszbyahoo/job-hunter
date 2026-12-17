"""Offline unit tests for candidate-driven SWE and freelance search query generation."""

from __future__ import annotations

import unittest

from src.discovery.query_builder import build_search_queries, extract_candidate_skills
from src.models import CandidateContext, CandidateProfile, FreelancePreferences


class TestDiscoveryQueryBuilder(unittest.TestCase):
    def test_extracts_skills_from_profile_and_resume_text_without_duplicates(self) -> None:
        profile = CandidateProfile(
            full_name="Test Engineer",
            email="test@example.com",
            work_modes=("Remote",),
            freelance=FreelancePreferences(
                preferred_stack=("Python", "C# / .NET"),
                services_offered=("Stripe webhook automation and API integrations",),
            ),
        )
        ctx = CandidateContext(
            profile=profile,
            resume_text="7 years building ASP.NET Core, Python, Stripe webhooks, PostgreSQL, Docker.",
        )

        skills = extract_candidate_skills(ctx, max_skills=6)
        self.assertEqual(skills[0], "Python")
        self.assertEqual(skills[1], "C#")
        self.assertEqual(skills[2], ".NET")
        self.assertIn("Stripe", skills)
        self.assertIn("PostgreSQL", skills)
        # Ensure Python is not duplicated from resume_text.
        self.assertEqual([s.lower() for s in skills].count("python"), 1)

    def test_generates_balanced_swe_and_freelance_queries(self) -> None:
        profile = CandidateProfile(
            full_name="Test Engineer",
            email="test@example.com",
            work_modes=("Remote",),
            freelance=FreelancePreferences(
                preferred_stack=(".NET", "Python", "Stripe"),
                services_offered=("Backend API development & third-party integrations",),
            ),
        )
        ctx = CandidateContext(profile=profile, resume_text="")

        queries = build_search_queries(ctx, max_queries=6)
        hints = {q.opportunity_type_hint for q in queries}

        self.assertIn("software_engineer", hints)
        self.assertIn("freelance_gig", hints)
        self.assertTrue(any(".NET" in q.query for q in queries))
        self.assertTrue(any("freelance" in q.query.lower() for q in queries))
        self.assertTrue(any("remote" in q.query.lower() for q in queries))

    def test_works_with_resume_text_only_and_custom_queries(self) -> None:
        ctx = CandidateContext(
            profile=None,
            resume_text="Senior developer specializing in Python, FastAPI, Stripe, and React.",
        )

        queries = build_search_queries(
            ctx,
            custom_queries=("freelance Python Stripe webhook gig",),
            max_queries=5,
        )

        self.assertEqual(queries[0].query, "freelance Python Stripe webhook gig")
        self.assertEqual(queries[0].opportunity_type_hint, "freelance_gig")
        self.assertTrue(any("Python" in q.query for q in queries[1:]))

    def test_splits_slash_delimited_stack_into_clean_concise_queries(self) -> None:
        profile = CandidateProfile(
            full_name="Test Engineer",
            email="test@example.com",
            work_modes=("Remote",),
            freelance=FreelancePreferences(
                preferred_stack=(
                    "C# / .NET / ASP.NET Core Web API",
                    "SQL Server / T-SQL",
                    "React / TypeScript",
                    "Docker / Traefik / GitHub Actions",
                ),
                services_offered=(
                    "Backend API development (ASP.NET Core Web API) & third-party integrations",
                ),
            ),
        )
        ctx = CandidateContext(profile=profile, resume_text="")

        skills = extract_candidate_skills(ctx, max_skills=6)
        for skill in skills:
            self.assertNotIn("/", skill)
            self.assertLessEqual(len(skill.split()), 3)

        queries = build_search_queries(ctx, max_queries=6)
        self.assertGreaterEqual(len(queries), 3)
        for sq in queries:
            self.assertNotIn("/", sq.query)
            self.assertNotIn('"', sq.query)
            self.assertLessEqual(len(sq.query.split()), 10)

    def test_generates_it_adjacent_queries_when_target_role_families_configured(self) -> None:
        profile = CandidateProfile(
            full_name="Alex Rivera",
            email="alex@example.com",
            work_modes=("Remote",),
            allow_non_coding_it_roles=True,
            target_role_families=(
                "Solutions Engineer",
                "Solutions Architect",
                "Developer Advocate (DevRel)",
                "Technical Product Manager (Platform / API / DevTools)",
                "AppSec / OAuth Security Consultant",
                "AI Solutions / Enablement Engineer",
            ),
            freelance=FreelancePreferences(preferred_stack=("C#", ".NET", "Python")),
        )
        ctx = CandidateContext(profile=profile, resume_text="Senior .NET, SaaS, OAuth, AI tooling.")

        queries = build_search_queries(ctx, max_queries=8)
        lowered_queries = [sq.query.lower() for sq in queries]
        self.assertTrue(
            any(
                term in q
                for q in lowered_queries
                for term in ("solutions engineer", "solutions architect", "developer advocate", "technical product manager", "ai solutions", "appsec")
            )
        )
        for sq in queries:
            self.assertNotIn("/", sq.query)
            self.assertNotIn('"', sq.query)


if __name__ == "__main__":
    unittest.main()
