"""Content-based Gemini evaluator for SWE roles and freelance coding gigs."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable

from google import genai
from google.genai import types

from src.config import DEFAULT_EVALUATION_TEMPERATURE, DEFAULT_GEMINI_MODEL
from src.models import CandidateContext, Opportunity
from src.schemas import OpportunityEvaluation

logger = logging.getLogger(__name__)

DEFAULT_EVALUATION_MAX_ATTEMPTS = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 1.5

_TRANSIENT_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_TRANSIENT_ERROR_MARKERS: tuple[str, ...] = (
    "503",
    "unavailable",
    "429",
    "resource_exhausted",
    "rate limit",
    "too many requests",
    "overloaded",
    "temporarily unavailable",
    "502",
    "504",
    "timed out",
    "timeout",
    "connection reset",
)

_EVALUATOR_SYSTEM_INSTRUCTION = """You are a rigorous technical recruiter and freelance scope advisor evaluating whether a candidate should pursue an opportunity.

Core rules:
1. NEVER evaluate, filter, or reject an opportunity based on its title alone. Always base your judgment on the FULL opportunity description, deliverables, tech stack, responsibilities, requirements, and compensation/budget.
2. Support BOTH traditional Software Engineer roles ('software_engineer') and scoped freelance/contract coding gigs ('freelance_gig', e.g., feature development, scripts, API integrations, bug fixes, MVPs).
3. STRICT TRUTHFULNESS: Never fabricate or assume skills, years of experience, certifications, domain expertise, rates, or availability not explicitly present in the candidate's resume (PDF/text) or candidate profile JSON.
4. For freelance gigs, evaluate technical capability to deliver the requested scope, stack overlap, timeline/availability compatibility, and budget/rate alignment if mentioned.
5. For SWE roles, evaluate core technical stack overlap, engineering responsibilities, seniority alignment, work mode/location compatibility, and explicit hard requirements.
6. Set should_apply=true ONLY when the fit is genuinely strong based on the full description AND fit_score >= the provided minimum score threshold.
7. Provide concise, truthful tailored_pitch_points grounded strictly in the candidate's resume and profile that directly address the opportunity's real needs.
"""


class EvaluationError(RuntimeError):
    """Raised when Gemini fails to return a valid OpportunityEvaluation."""


def is_transient_api_error(exc: Exception) -> bool:
    """Return True when an exception indicates a retryable Gemini API error (e.g., 503/429)."""
    for attr in ("code", "status_code"):
        status = getattr(exc, attr, None)
        if isinstance(status, int) and status in _TRANSIENT_HTTP_CODES:
            return True

    message = str(exc).lower()
    return any(marker in message for marker in _TRANSIENT_ERROR_MARKERS)


class OpportunityEvaluator:
    """Evaluates full opportunity descriptions against merged candidate resume and profile."""

    def __init__(
        self,
        client: genai.Client,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        temperature: float = DEFAULT_EVALUATION_TEMPERATURE,
        max_attempts: int = DEFAULT_EVALUATION_MAX_ATTEMPTS,
        base_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be at least 1, got {max_attempts}.")
        self._client = client
        self._model = model
        self._temperature = temperature
        self._max_attempts = max_attempts
        self._base_backoff_seconds = base_backoff_seconds
        self._sleep_fn = sleep_fn

    def evaluate(
        self,
        opportunity: Opportunity,
        *,
        candidate_context: CandidateContext,
        min_score: int,
    ) -> OpportunityEvaluation:
        """Evaluate an opportunity's full description with retries on transient API errors."""
        prompt = self._build_prompt(
            opportunity=opportunity,
            candidate_context=candidate_context,
            min_score=min_score,
        )
        response = self._generate_with_retry(opportunity_id=opportunity.id, prompt=prompt)

        raw_text = (response.text or "").strip()
        if not raw_text:
            raise EvaluationError(
                f"Gemini returned an empty evaluation response for opportunity '{opportunity.id}'."
            )

        try:
            evaluation = OpportunityEvaluation.model_validate_json(raw_text)
        except Exception as exc:
            raise EvaluationError(
                f"Failed to parse Gemini evaluation JSON for '{opportunity.id}': {exc}"
            ) from exc

        # Enforce threshold deterministically in code even if the model sets should_apply=True below min_score.
        if evaluation.fit_score < min_score and evaluation.should_apply:
            return evaluation.model_copy(update={"should_apply": False})
        return evaluation

    def _generate_with_retry(self, *, opportunity_id: str, prompt: str):
        last_exc: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=_EVALUATOR_SYSTEM_INSTRUCTION,
                        response_mime_type="application/json",
                        response_schema=OpportunityEvaluation,
                        temperature=self._temperature,
                    ),
                )
            except Exception as exc:
                last_exc = exc
                should_retry = (
                    attempt < self._max_attempts and is_transient_api_error(exc)
                )
                if not should_retry:
                    break

                delay_seconds = self._base_backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "Transient Gemini API error for '%s' (attempt %d/%d); retrying in %.1fs: %s",
                    opportunity_id,
                    attempt,
                    self._max_attempts,
                    delay_seconds,
                    exc,
                )
                self._sleep_fn(delay_seconds)

        raise EvaluationError(
            f"Gemini evaluation failed for opportunity '{opportunity_id}': {last_exc}"
        ) from last_exc

    @staticmethod
    def _build_prompt(
        *,
        opportunity: Opportunity,
        candidate_context: CandidateContext,
        min_score: int,
    ) -> str:
        sections: list[str] = [
            f"Minimum score threshold for should_apply=true: {min_score}/100."
        ]

        profile_dict = candidate_context.to_profile_dict()
        if profile_dict:
            candidate_json = json.dumps(profile_dict, ensure_ascii=False, indent=2)
            sections.append(
                "=== CANDIDATE PROFILE (candidate.json — preferences, contact, freelance terms) ===\n"
                f"{candidate_json}"
            )

        if candidate_context.resume_text.strip():
            sections.append(
                "=== CANDIDATE RESUME / CV ===\n"
                f"{candidate_context.resume_text.strip()}"
            )

        sections.append(
            "=== FULL OPPORTUNITY DETAILS ===\n"
            f"{opportunity.to_prompt_context()}"
        )
        return "\n\n".join(sections) + "\n"


def passes_application_gate(evaluation: OpportunityEvaluation, min_score: int) -> bool:
    """Return True strictly when evaluation approves applying and meets min_score."""
    return bool(evaluation.should_apply and evaluation.fit_score >= min_score)
