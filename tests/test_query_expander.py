"""Offline unit tests for LLM-driven QueryExpander and iterative multi-round discovery."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from src.config import AppConfig
from src.discovery.query_expander import QueryExpander, sanitize_expanded_query
from src.models import (
    CandidateContext,
    CandidateProfile,
    FreelancePreferences,
    Opportunity,
)
from src.runner import ApplicationRunner
from src.schemas import OpportunityEvaluation


def _sample_context() -> CandidateContext:
    return CandidateContext(
        profile=CandidateProfile(
            full_name="Alex Rivera",
            email="alex@example.com",
            location="Kraków, Poland / Remote (EU)",
            work_modes=("Remote",),
            freelance=FreelancePreferences(
                preferred_stack=("C# / .NET / ASP.NET Core Web API", "PostgreSQL", "Python"),
                services_offered=("Stripe webhook integration", "OAuth 2.0 security audits"),
            ),
        ),
        resume_text="Senior .NET, PostgreSQL, React, Docker, and Python engineer.",
    )


class _StubModels:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.prompts: list[str] = []

    def generate_content(self, **kwargs):
        self.prompts.append(str(kwargs.get("contents", "")))
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=outcome)


class _StubClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.models = _StubModels(outcomes)


class _StubNotifier:
    def notify(self, title: str, message: str) -> bool:
        del title, message
        return True


class TestQueryExpanderAndMultiRoundLoop(unittest.TestCase):
    def test_sanitize_expanded_query_enforces_concise_slash_free_queries(self) -> None:
        self.assertEqual(
            sanitize_expanded_query('"C# / .NET / ASP.NET Core" remote backend engineer job'),
            "C# .NET ASP.NET Core remote backend",
        )
        self.assertEqual(sanitize_expanded_query("singleword"), "")
        self.assertEqual(
            sanitize_expanded_query("freelance Stripe webhook Python integration"),
            "freelance Stripe webhook Python integration",
        )

    def test_expander_generates_diverse_deduped_queries_and_never_repeats_tried(self) -> None:
        llm_json = json.dumps(
            {
                "queries": [
                    {"query": "C# .NET backend engineer remote", "opportunity_type": "software_engineer"},
                    {"query": "C# .NET backend engineer remote", "opportunity_type": "software_engineer"},
                    {"query": "already tried query here", "opportunity_type": "software_engineer"},
                    {"query": "freelance Stripe webhook integration contract", "opportunity_type": "freelance_gig"},
                    {"query": "OAuth 2.0 security audit freelance", "opportunity_type": "freelance_gig"},
                    {"query": "PostgreSQL / SQL Server / Docker optimization freelance gig extra words", "opportunity_type": "freelance_gig"},
                ]
            }
        )
        client = _StubClient([llm_json])
        expander = QueryExpander(
            client,  # type: ignore[arg-type]
            min_request_interval_seconds=0.0,
        )

        results = expander.expand(
            _sample_context(),
            tried_queries=["Already Tried Query Here"],
            count=6,
        )

        queries = [r.query for r in results]
        # Previously tried query and exact duplicates are excluded.
        self.assertNotIn("already tried query here", [q.lower() for q in queries])
        self.assertEqual(len(queries), len({q.lower() for q in queries}))
        self.assertEqual(len(results), 4)

        hints = {r.opportunity_type_hint for r in results}
        self.assertEqual(hints, {"software_engineer", "freelance_gig"})
        for q in queries:
            self.assertNotIn("/", q)
            self.assertNotIn('"', q)
            self.assertLessEqual(len(q.split()), 6)
        self.assertIn("Already Tried Query Here", client.models.prompts[0])

    def test_expander_retries_on_429_and_paces_consecutive_calls(self) -> None:
        now = [10.0]
        sleeps: list[float] = []

        def fake_sleep(sec: float) -> None:
            sleeps.append(sec)
            now[0] += sec

        valid_json = json.dumps(
            {"queries": [{"query": "freelance Python automation script", "opportunity_type": "freelance_gig"}]}
        )
        client = _StubClient(
            [
                RuntimeError("429 RESOURCE_EXHAUSTED: {'retryDelay': '12s'}"),
                valid_json,
                valid_json,
            ]
        )
        expander = QueryExpander(
            client,  # type: ignore[arg-type]
            min_request_interval_seconds=4.5,
            max_retry_delay_seconds=30.0,
            clock_fn=lambda: now[0],
            sleep_fn=fake_sleep,
        )

        r1 = expander.expand(_sample_context(), count=2)
        now[0] += 1.0
        r2 = expander.expand(_sample_context(), tried_queries=["other query"], count=2)

        self.assertEqual(len(r1), 1)
        self.assertEqual(len(r2), 1)
        self.assertGreaterEqual(sleeps[0], 12.0)
        self.assertAlmostEqual(sleeps[1], 3.5, places=2)

    def test_runner_expands_across_rounds_until_target_matches_or_max_rounds(self) -> None:
        def _opp(oid: str) -> Opportunity:
            return Opportunity(
                id=oid,
                title=f"Backend Engineer {oid}",
                organization=f"Company {oid}",
                apply_url=f"https://example.com/jobs/{oid}",
                opportunity_description="Build .NET and Python APIs.",
                source_name="web_search",
            )

        evaluations = {
            "r1_1": OpportunityEvaluation(
                fit_score=82, opportunity_type="software_engineer", should_apply=True, summary="Match"
            ),
            "r1_2": OpportunityEvaluation(
                fit_score=40, opportunity_type="software_engineer", should_apply=False, summary="Low"
            ),
            "r2_1": OpportunityEvaluation(
                fit_score=88, opportunity_type="freelance_gig", should_apply=True, summary="Match 2"
            ),
            "r2_2": OpportunityEvaluation(
                fit_score=91, opportunity_type="freelance_gig", should_apply=True, summary="Match 3"
            ),
        }

        class _MapEvaluator:
            def evaluate(self, opportunity: Opportunity, **_kw) -> OpportunityEvaluation:
                return evaluations[opportunity.id]

        rounds_requested: list[int] = []

        def next_round(round_num: int) -> list[Opportunity]:
            rounds_requested.append(round_num)
            if round_num == 2:
                return [_opp("r2_1"), _opp("r2_2")]
            return []

        config = AppConfig(
            gemini_api_key="test-key",
            target_matches=2,
            max_evaluations=10,
            max_rounds=3,
            evaluate_only=True,
        )
        runner = ApplicationRunner(
            config=config,
            evaluator=_MapEvaluator(),  # type: ignore[arg-type]
            planner=None,  # type: ignore[arg-type]
            inspector=None,  # type: ignore[arg-type]
            executor=None,  # type: ignore[arg-type]
            notifier=_StubNotifier(),
        )

        summaries = runner.run_all(
            [_opp("r1_1"), _opp("r1_2")],
            candidate_context=_sample_context(),
            next_round_provider=next_round,
        )

        # Round 1 got 1 match; Round 2 got the 2nd match (r2_1) and stopped before r2_2!
        self.assertEqual(rounds_requested, [2])
        self.assertEqual([s.opportunity.id for s in summaries], ["r1_1", "r1_2", "r2_1"])
        assert runner.last_run_stats is not None
        self.assertEqual(runner.last_run_stats.qualified, 2)
        self.assertEqual(runner.last_run_stats.rounds_run, 2)

        # Safety cap: stops at max_rounds when target_matches is never reached.
        cap_rounds: list[int] = []

        def always_reject_round(round_num: int) -> list[Opportunity]:
            cap_rounds.append(round_num)
            return [_opp(f"cap_{round_num}")]

        class _AlwaysRejectEvaluator:
            def evaluate(self, opportunity: Opportunity, **_kw) -> OpportunityEvaluation:
                del opportunity
                return OpportunityEvaluation(
                    fit_score=30, opportunity_type="software_engineer", should_apply=False, summary="Low"
                )

        cap_runner = ApplicationRunner(
            config=AppConfig(
                gemini_api_key="test-key",
                target_matches=5,
                max_evaluations=20,
                max_rounds=3,
                evaluate_only=True,
            ),
            evaluator=_AlwaysRejectEvaluator(),  # type: ignore[arg-type]
            planner=None,  # type: ignore[arg-type]
            inspector=None,  # type: ignore[arg-type]
            executor=None,  # type: ignore[arg-type]
            notifier=_StubNotifier(),
        )
        cap_runner.run_all(
            [_opp("cap_1")],
            candidate_context=_sample_context(),
            next_round_provider=always_reject_round,
        )
        self.assertEqual(cap_rounds, [2, 3])
        assert cap_runner.last_run_stats is not None
        self.assertEqual(cap_runner.last_run_stats.rounds_run, 3)
        self.assertIn("rounds", cap_runner.last_run_stats.stop_reason.lower())


if __name__ == "__main__":
    unittest.main()
