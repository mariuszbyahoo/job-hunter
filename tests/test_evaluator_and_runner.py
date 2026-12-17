"""Offline unit tests for Gemini retry backoff and per-opportunity runner error isolation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.config import AppConfig
from src.discovery.store import SeenOpportunityStore
from src.evaluator import EvaluationError, OpportunityEvaluator, is_transient_api_error
from src.models import CandidateContext, Opportunity
from src.runner import ApplicationRunner
from src.schemas import OpportunityEvaluation


def _make_opportunity(opp_id: str, url: str, title: str = "Backend Engineer") -> Opportunity:
    return Opportunity(
        id=opp_id,
        title=title,
        organization="Example Corp",
        apply_url=url,
        opportunity_description="Build APIs in Python and PostgreSQL.",
        source_name="remotive",
    )


def _valid_eval_json(score: int = 80) -> str:
    return json.dumps(
        {
            "fit_score": score,
            "opportunity_type": "software_engineer",
            "should_apply": score >= 70,
            "summary": "Strong backend match.",
            "matched_skills": ["Python", "PostgreSQL"],
            "missing_or_unclear": [],
            "tailored_pitch_points": ["Built production APIs."],
        }
    )


class _StubModels:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.call_count = 0

    def generate_content(self, **_kwargs):
        self.call_count += 1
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


class _FakeEvaluator:
    def __init__(self, outcomes: dict[str, OpportunityEvaluation | Exception]) -> None:
        self._outcomes = outcomes

    def evaluate(
        self,
        opportunity: Opportunity,
        *,
        candidate_context: CandidateContext,
        min_score: int,
    ) -> OpportunityEvaluation:
        del candidate_context, min_score
        outcome = self._outcomes[opportunity.id]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class TestEvaluatorRetriesAndRunnerIsolation(unittest.TestCase):
    def test_retries_on_503_and_429_with_exponential_backoff_then_succeeds(self) -> None:
        sleeps: list[float] = []
        client = _StubClient(
            [
                RuntimeError("503 UNAVAILABLE: Service temporarily overloaded"),
                RuntimeError("429 RESOURCE_EXHAUSTED: Rate limit exceeded"),
                _valid_eval_json(score=84),
            ]
        )
        evaluator = OpportunityEvaluator(
            client,  # type: ignore[arg-type]
            max_attempts=3,
            base_backoff_seconds=1.0,
            sleep_fn=sleeps.append,
        )
        ctx = CandidateContext(profile=None, resume_text="Python and PostgreSQL engineer.")
        result = evaluator.evaluate(
            _make_opportunity("opp_1", "https://example.com/1"),
            candidate_context=ctx,
            min_score=70,
        )

        self.assertEqual(client.models.call_count, 3)
        self.assertEqual(sleeps, [1.0, 2.0])
        self.assertEqual(result.fit_score, 84)
        self.assertTrue(result.should_apply)

    def test_raises_evaluation_error_after_exhausting_retries(self) -> None:
        sleeps: list[float] = []
        client = _StubClient(
            [
                RuntimeError("503 UNAVAILABLE"),
                RuntimeError("503 UNAVAILABLE"),
                RuntimeError("503 UNAVAILABLE"),
            ]
        )
        evaluator = OpportunityEvaluator(
            client,  # type: ignore[arg-type]
            max_attempts=3,
            base_backoff_seconds=0.5,
            sleep_fn=sleeps.append,
        )
        ctx = CandidateContext(profile=None, resume_text="Python engineer.")

        with self.assertRaises(EvaluationError):
            evaluator.evaluate(
                _make_opportunity("opp_fail", "https://example.com/fail"),
                candidate_context=ctx,
                min_score=70,
            )

        self.assertEqual(client.models.call_count, 3)
        self.assertEqual(sleeps, [0.5, 1.0])

    def test_does_not_retry_non_transient_errors(self) -> None:
        sleeps: list[float] = []
        client = _StubClient([RuntimeError("404 NOT_FOUND: unknown model")])
        evaluator = OpportunityEvaluator(
            client,  # type: ignore[arg-type]
            max_attempts=3,
            base_backoff_seconds=1.0,
            sleep_fn=sleeps.append,
        )
        ctx = CandidateContext(profile=None, resume_text="Python engineer.")

        self.assertFalse(is_transient_api_error(RuntimeError("404 NOT_FOUND")))
        with self.assertRaises(EvaluationError):
            evaluator.evaluate(
                _make_opportunity("opp_404", "https://example.com/404"),
                candidate_context=ctx,
                min_score=70,
            )

        self.assertEqual(client.models.call_count, 1)
        self.assertEqual(sleeps, [])

    def test_runner_continues_after_evaluation_error_without_marking_failed_item_seen(
        self,
    ) -> None:
        opp_fail = _make_opportunity("opp_fail", "https://example.com/fail", "Broken Eval Role")
        opp_ok = _make_opportunity("opp_ok", "https://example.com/ok", "Healthy Role")
        ok_eval = OpportunityEvaluation(
            fit_score=82,
            opportunity_type="software_engineer",
            should_apply=True,
            summary="Great match.",
            matched_skills=["Python"],
            missing_or_unclear=[],
            tailored_pitch_points=["Strong backend experience."],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            store = SeenOpportunityStore(Path(tmp_dir) / "seen.db")
            config = AppConfig(gemini_api_key="test-key", evaluate_only=True)
            runner = ApplicationRunner(
                config=config,
                evaluator=_FakeEvaluator(  # type: ignore[arg-type]
                    {
                        "opp_fail": EvaluationError("503 UNAVAILABLE after retries"),
                        "opp_ok": ok_eval,
                    }
                ),
                planner=None,  # type: ignore[arg-type]
                inspector=None,  # type: ignore[arg-type]
                executor=None,  # type: ignore[arg-type]
                notifier=_StubNotifier(),
                seen_store=store,
            )

            ctx = CandidateContext(profile=None, resume_text="Python engineer.")
            summaries = runner.run_all([opp_fail, opp_ok], candidate_context=ctx)

            self.assertEqual(len(summaries), 1)
            self.assertEqual(summaries[0].opportunity.id, "opp_ok")
            # Failed opportunity MUST remain unseen so a future run can retry it.
            self.assertFalse(store.is_seen(opp_fail))
            self.assertTrue(store.is_seen(opp_ok))


if __name__ == "__main__":
    unittest.main()
