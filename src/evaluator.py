"""Content-based Gemini evaluator for SWE roles and freelance coding gigs."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable

from google import genai
from google.genai import types

from src.config import (
    DEFAULT_EVALUATION_TEMPERATURE,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MIN_REQUEST_INTERVAL_SECONDS,
)
from src.models import CandidateContext, Opportunity
from src.prefilter import PreFilterConfig
from src.schemas import OpportunityEvaluation

logger = logging.getLogger(__name__)

DEFAULT_EVALUATION_MAX_ATTEMPTS = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 1.5
DEFAULT_MAX_RETRY_DELAY_SECONDS = 65.0
RETRY_DELAY_BUFFER_SECONDS = 1.5
LISTING_PAGE_MAX_SCORE = 20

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

# Matches Gemini API retry hints such as "Please retry in 48.163284s" or "'retryDelay': '52s'".
_RETRY_DELAY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)s", flags=re.IGNORECASE),
    re.compile(r"['\"]?retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s['\"]?", flags=re.IGNORECASE),
    re.compile(r"retry[-_\s]?after\s*[:=]\s*(\d+(?:\.\d+)?)", flags=re.IGNORECASE),
)

_EVALUATOR_SYSTEM_INSTRUCTION = """You are a rigorous technical recruiter and freelance scope advisor evaluating whether a candidate should pursue an opportunity.

Core rules:
1. NEVER evaluate, filter, or reject an opportunity based on its title alone. Always base your judgment on the FULL opportunity description, deliverables, tech stack, responsibilities, requirements, and compensation/budget.
2. Support traditional Software Engineer roles ('software_engineer'), high-salary globally remote IT/software-adjacent roles ('software_engineer' — e.g., Solutions Engineer, Solutions Architect, Forward Deployed / Implementation Engineer, Developer Advocate / DevRel, Technical Product Manager for Platform/API/DevTools, Technical Account Manager for SaaS, AI Solutions / Enablement Engineer), and scoped freelance/contract engagements ('freelance_gig' — e.g., feature delivery, integrations, AppSec/OAuth security audits, automation scripts, bug fixes).
3. STRICT TRUTHFULNESS: Never fabricate or assume skills, years of experience, certifications, domain expertise, rates, or availability not explicitly present in the candidate's resume (PDF/text) or candidate profile JSON.
4. IT-ADJACENT ROLE FAIRNESS: When the candidate's profile enables IT/software-adjacent roles (allow_non_coding_it_roles=true), DO NOT penalize a role solely for having less hands-on coding. Explicitly reward globally remote, high-compensation roles where the candidate's deep software engineering, end-to-end SaaS ownership, security/OAuth audit track record, and AI-tooling experience give them strong leverage.
5. For freelance gigs, evaluate technical capability to deliver the requested scope, stack overlap, timeline/availability compatibility, and budget/rate alignment if mentioned.
6. For SWE and IT-adjacent roles, evaluate technical domain alignment, architecture/product/customer-facing leverage, global/EU remote compatibility, compensation alignment, and explicit hard requirements.
7. Set should_apply=true ONLY when the fit is genuinely strong based on the full description AND fit_score >= the provided minimum score threshold.
8. Provide concise, truthful tailored_pitch_points grounded strictly in the candidate's resume and profile that directly address the opportunity's real needs.
"""

_LISTING_PAGE_RULE = (
    "LISTING PAGE POLICY (HARD REQUIREMENT):\n"
    "- If the page content contains multiple distinct job postings (a search-results or category list), "
    f"set is_listing_page=true, should_apply=false, and fit_score <= {LISTING_PAGE_MAX_SCORE}."
)


class EvaluationError(RuntimeError):
    """Raised when Gemini fails to return a valid OpportunityEvaluation."""


def is_transient_api_error(exc: Exception) -> bool:
    """Return True when an exception indicates a retryable Gemini API error (503/429 or a timeout)."""
    # Timeout exceptions can carry an empty message, so the class name is checked too.
    if "Timeout" in type(exc).__name__:
        return True

    for attr in ("code", "status_code"):
        status = getattr(exc, attr, None)
        if isinstance(status, int) and status in _TRANSIENT_HTTP_CODES:
            return True

    message = str(exc).lower()
    return any(marker in message for marker in _TRANSIENT_ERROR_MARKERS)


def extract_retry_delay_seconds(exc: Exception) -> float | None:
    """Parse a server-requested retry delay (in seconds) from a 429 API error message."""
    message = str(exc)
    for pattern in _RETRY_DELAY_PATTERNS:
        match = pattern.search(message)
        if match:
            try:
                delay = float(match.group(1))
                if delay >= 0:
                    return delay
            except ValueError:
                continue
    return None


class OpportunityEvaluator:
    """Evaluates full opportunity descriptions with request pacing and transient retries."""

    def __init__(
        self,
        client: genai.Client,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        temperature: float = DEFAULT_EVALUATION_TEMPERATURE,
        max_attempts: int = DEFAULT_EVALUATION_MAX_ATTEMPTS,
        base_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        min_request_interval_seconds: float = DEFAULT_MIN_REQUEST_INTERVAL_SECONDS,
        max_retry_delay_seconds: float = DEFAULT_MAX_RETRY_DELAY_SECONDS,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be at least 1, got {max_attempts}.")
        if min_request_interval_seconds < 0:
            raise ValueError(
                f"min_request_interval_seconds must be >= 0, got {min_request_interval_seconds}."
            )
        self._client = client
        self._model = model
        self._temperature = temperature
        self._max_attempts = max_attempts
        self._base_backoff_seconds = base_backoff_seconds
        self._min_request_interval_seconds = min_request_interval_seconds
        self._max_retry_delay_seconds = max_retry_delay_seconds
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._last_request_at: float | None = None

    def evaluate(
        self,
        opportunity: Opportunity,
        *,
        candidate_context: CandidateContext,
        min_score: int,
    ) -> OpportunityEvaluation:
        """Evaluate an opportunity's full description with pacing and retries."""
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

        # A multi-job page is never a single opportunity, whatever the model scored it.
        if evaluation.is_listing_page:
            return evaluation.model_copy(
                update={
                    "should_apply": False,
                    "fit_score": min(evaluation.fit_score, LISTING_PAGE_MAX_SCORE),
                    "summary": f"listing page: {evaluation.summary}",
                }
            )

        # Enforce threshold deterministically in code even if the model sets should_apply=True below min_score.
        if evaluation.fit_score < min_score and evaluation.should_apply:
            return evaluation.model_copy(update={"should_apply": False})
        return evaluation

    def _pace_before_request(self) -> None:
        """Enforce a minimum interval between consecutive Gemini calls (e.g. < 15 RPM)."""
        if self._last_request_at is None or self._min_request_interval_seconds <= 0:
            return
        elapsed = self._clock_fn() - self._last_request_at
        remaining = self._min_request_interval_seconds - elapsed
        if remaining > 0:
            logger.debug("Pacing Gemini request: sleeping %.2fs to stay under RPM limit.", remaining)
            self._sleep_fn(remaining)

    def _compute_retry_delay(self, exc: Exception, attempt: int) -> float:
        server_delay = extract_retry_delay_seconds(exc)
        if server_delay is not None:
            return min(server_delay + RETRY_DELAY_BUFFER_SECONDS, self._max_retry_delay_seconds)
        exponential = self._base_backoff_seconds * (2 ** (attempt - 1))
        return min(exponential, self._max_retry_delay_seconds)

    def _generate_with_retry(self, *, opportunity_id: str, prompt: str):
        self._pace_before_request()

        last_exc: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=_EVALUATOR_SYSTEM_INSTRUCTION,
                        response_mime_type="application/json",
                        response_schema=OpportunityEvaluation,
                        temperature=self._temperature,
                    ),
                )
                self._last_request_at = self._clock_fn()
                return response
            except Exception as exc:
                self._last_request_at = self._clock_fn()
                last_exc = exc
                should_retry = (
                    attempt < self._max_attempts and is_transient_api_error(exc)
                )
                if not should_retry:
                    break

                delay_seconds = self._compute_retry_delay(exc, attempt)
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

        profile = candidate_context.profile
        prefilter_cfg = PreFilterConfig.from_candidate_context(candidate_context)
        min_comp_parts = [
            f"{amount:,} {currency}/month"
            for currency, amount in prefilter_cfg.min_monthly_compensation
        ]
        sections.append(
            "MINIMUM COMPENSATION POLICY (HARD REQUIREMENT):\n"
            f"- Minimum acceptable monthly compensation: {', '.join(min_comp_parts)} "
            "(using ~160 h/month for hourly, ~20 days/month for daily, and /12 for annual rates).\n"
            "- If the listing explicitly states a maximum compensation below these monthly thresholds "
            "(excluding scoped fixed-price freelance project budgets), you MUST set should_apply=false "
            f"and keep fit_score < {min_score}.\n"
            "- If the listing does NOT state compensation, do NOT penalize it for missing salary."
        )

        sections.append(_LISTING_PAGE_RULE)

        if profile is not None and profile.allow_non_coding_it_roles:
            rubric_lines = [
                "EVALUATION RUBRIC NOTE: The candidate explicitly welcomes high-compensation, "
                "globally remote IT/software-adjacent roles (not only pure coding roles). "
                "Do not penalize a role solely for having less hands-on coding if the candidate's "
                "software engineering depth, SaaS ownership, security/OAuth audit experience, "
                "or AI-tooling background provides strong leverage."
            ]
            if profile.target_role_families:
                rubric_lines.append(
                    "Target Role Families: " + ", ".join(profile.target_role_families)
                )
            if profile.role_priorities:
                rubric_lines.append(
                    "Role Priorities: " + " | ".join(profile.role_priorities)
                )
            sections.append("\n".join(rubric_lines))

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
