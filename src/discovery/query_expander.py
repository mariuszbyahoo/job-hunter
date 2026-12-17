"""LLM-driven dynamic keyword & search query expander for iterative web discovery."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Sequence

from google import genai
from google.genai import types

from src.config import DEFAULT_GEMINI_MODEL, DEFAULT_MIN_REQUEST_INTERVAL_SECONDS
from src.discovery.query_builder import SearchQuery
from src.evaluator import (
    DEFAULT_EVALUATION_MAX_ATTEMPTS,
    DEFAULT_MAX_RETRY_DELAY_SECONDS,
    DEFAULT_RETRY_BACKOFF_SECONDS,
    RETRY_DELAY_BUFFER_SECONDS,
    extract_retry_delay_seconds,
    is_transient_api_error,
)
from src.models import CandidateContext
from src.schemas import QueryExpansionPlan

logger = logging.getLogger(__name__)

DEFAULT_EXPANDER_TEMPERATURE = 0.55
_MAX_EXPANDED_QUERY_WORDS = 6
_MIN_EXPANDED_QUERY_WORDS = 2
_QUOTE_OR_SLASH_RE = re.compile(r'["\'/|]+')

_QUERY_EXPANDER_SYSTEM_INSTRUCTION = """You generate high-signal, concise web search queries to discover real job postings and freelance coding gigs for a candidate.

Rules:
1. Generate a balanced mix covering ALL THREE tracks:
   - Full-time / B2B software engineering roles ('software_engineer'): core backend/full-stack languages, frameworks, databases, distributed systems, cloud, remote EU/Poland.
   - High-salary globally remote IT/software-adjacent roles ('software_engineer'): Solutions Engineer, Solutions Architect, Forward Deployed / Implementation Engineer, Developer Advocate (DevRel), Technical Product Manager (Platform/API/DevTools), Technical Account Manager (SaaS), AI Solutions / Enablement Engineer.
   - Freelance coding gigs & short-term contract tasks ('freelance_gig'): concrete scoped work matching the candidate's real background (e.g., Stripe webhook integration, AppSec / OAuth 2.0 security audit, Python automation scripts, Docker/CI/CD troubleshooting, SQL/PostgreSQL optimization).
2. Keep every query SHORT and PUNCHY: 3 to 6 words maximum, NO slashes ('/'), NO quotes ('"'), NO boolean chains. Tailor them so Google, Brave, and DuckDuckGo return concrete job/gig pages rather than empty results.
3. NEVER repeat any query already listed in ALREADY TRIED QUERIES (nor trivial re-wordings of them). Explore new angles, specific technologies, ecosystems, IT-adjacent role families, and freelance problem domains grounded strictly in the candidate's resume and profile.
4. Target English or Polish opportunities compatible with the candidate's languages and globally remote / EU remote / Kraków preferences.
"""


class QueryExpansionError(RuntimeError):
    """Raised when Gemini fails to return a valid QueryExpansionPlan."""


def sanitize_expanded_query(raw: str) -> str:
    """Clean a generated query to 2–6 concise, slash-free, quote-free words."""
    cleaned = _QUOTE_OR_SLASH_RE.sub(" ", raw)
    words = cleaned.split()[:_MAX_EXPANDED_QUERY_WORDS]
    if len(words) < _MIN_EXPANDED_QUERY_WORDS:
        return ""
    return " ".join(words).strip()


class QueryExpander:
    """Uses Gemini to generate fresh, unused search queries across iterative discovery rounds."""

    def __init__(
        self,
        client: genai.Client,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        temperature: float = DEFAULT_EXPANDER_TEMPERATURE,
        max_attempts: int = DEFAULT_EVALUATION_MAX_ATTEMPTS,
        base_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        min_request_interval_seconds: float = DEFAULT_MIN_REQUEST_INTERVAL_SECONDS,
        max_retry_delay_seconds: float = DEFAULT_MAX_RETRY_DELAY_SECONDS,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._model = model
        self._temperature = temperature
        self._max_attempts = max(1, max_attempts)
        self._base_backoff_seconds = base_backoff_seconds
        self._min_request_interval_seconds = max(0.0, min_request_interval_seconds)
        self._max_retry_delay_seconds = max_retry_delay_seconds
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._last_request_at: float | None = None

    def expand(
        self,
        candidate_context: CandidateContext,
        *,
        tried_queries: Sequence[str] = (),
        count: int = 6,
    ) -> list[SearchQuery]:
        """Ask Gemini for ``count`` fresh, unused search queries tailored to the candidate."""
        prompt = self._build_prompt(
            candidate_context=candidate_context,
            tried_queries=tried_queries,
            count=count,
        )
        response = self._generate_with_retry(prompt=prompt)
        raw_text = (response.text or "").strip()
        if not raw_text:
            raise QueryExpansionError("Gemini returned an empty QueryExpansionPlan response.")

        try:
            plan = QueryExpansionPlan.model_validate_json(raw_text)
        except Exception as exc:
            raise QueryExpansionError(f"Failed to parse QueryExpansionPlan JSON: {exc}") from exc

        tried_lower = {
            sanitize_expanded_query(q).lower()
            for q in tried_queries
            if sanitize_expanded_query(q)
        }
        tried_lower.update(q.strip().lower() for q in tried_queries if q.strip())

        fresh: list[SearchQuery] = []
        seen_in_batch: set[str] = set()
        for item in plan.queries:
            cleaned = sanitize_expanded_query(item.query)
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in tried_lower or key in seen_in_batch:
                continue
            seen_in_batch.add(key)
            fresh.append(SearchQuery(query=cleaned, opportunity_type_hint=item.opportunity_type))
            if len(fresh) >= count:
                break

        return fresh

    def _pace_before_request(self) -> None:
        if self._last_request_at is None or self._min_request_interval_seconds <= 0:
            return
        elapsed = self._clock_fn() - self._last_request_at
        remaining = self._min_request_interval_seconds - elapsed
        if remaining > 0:
            self._sleep_fn(remaining)

    def _compute_retry_delay(self, exc: Exception, attempt: int) -> float:
        server_delay = extract_retry_delay_seconds(exc)
        if server_delay is not None:
            return min(server_delay + RETRY_DELAY_BUFFER_SECONDS, self._max_retry_delay_seconds)
        exponential = self._base_backoff_seconds * (2 ** (attempt - 1))
        return min(exponential, self._max_retry_delay_seconds)

    def _generate_with_retry(self, *, prompt: str):
        self._pace_before_request()

        last_exc: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=_QUERY_EXPANDER_SYSTEM_INSTRUCTION,
                        response_mime_type="application/json",
                        response_schema=QueryExpansionPlan,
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
                    "Transient Gemini error during query expansion (attempt %d/%d); retrying in %.1fs: %s",
                    attempt,
                    self._max_attempts,
                    delay_seconds,
                    exc,
                )
                self._sleep_fn(delay_seconds)

        raise QueryExpansionError(f"Gemini query expansion failed: {last_exc}") from last_exc

    @staticmethod
    def _build_prompt(
        *,
        candidate_context: CandidateContext,
        tried_queries: Sequence[str],
        count: int,
    ) -> str:
        sections: list[str] = [
            f"Generate {count} fresh, diverse, 3-6 word search queries balancing "
            "software_engineer roles, high-salary globally remote IT-adjacent roles "
            "(Solutions Engineer, Solutions Architect, Forward Deployed, DevRel, "
            "Technical PM, TAM, AI Solutions), and freelance_gig contracts (including AppSec/OAuth audits)."
        ]
        if tried_queries:
            tried_block = "\n".join(f"- {q}" for q in tried_queries)
            sections.append(f"=== ALREADY TRIED QUERIES (DO NOT REPEAT) ===\n{tried_block}")

        profile_dict = candidate_context.to_profile_dict()
        if profile_dict:
            sections.append(
                "=== CANDIDATE PROFILE (candidate.json) ===\n"
                f"{json.dumps(profile_dict, ensure_ascii=False, indent=2)}"
            )

        if candidate_context.resume_text.strip():
            # Keep prompt compact while exposing full technical background.
            sections.append(
                "=== CANDIDATE RESUME EXCERPT ===\n"
                f"{candidate_context.resume_text.strip()[:3500]}"
            )

        return "\n\n".join(sections) + "\n"
