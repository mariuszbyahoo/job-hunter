"""Content-based Gemini evaluator for SWE roles and freelance coding gigs."""

from __future__ import annotations

import json

from google import genai
from google.genai import types

from src.config import DEFAULT_EVALUATION_TEMPERATURE, DEFAULT_GEMINI_MODEL
from src.models import CandidateContext, Opportunity
from src.schemas import OpportunityEvaluation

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


class OpportunityEvaluator:
    """Evaluates full opportunity descriptions against merged candidate resume and profile."""

    def __init__(
        self,
        client: genai.Client,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        temperature: float = DEFAULT_EVALUATION_TEMPERATURE,
    ) -> None:
        self._client = client
        self._model = model
        self._temperature = temperature

    def evaluate(
        self,
        opportunity: Opportunity,
        *,
        candidate_context: CandidateContext,
        min_score: int,
    ) -> OpportunityEvaluation:
        """Evaluate an opportunity's full description and return structured fit data."""
        prompt = self._build_prompt(
            opportunity=opportunity,
            candidate_context=candidate_context,
            min_score=min_score,
        )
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
        except Exception as exc:
            raise EvaluationError(
                f"Gemini evaluation failed for opportunity '{opportunity.id}': {exc}"
            ) from exc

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
