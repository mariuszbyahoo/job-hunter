"""Multimodal Gemini form planner using viewport screenshots and control metadata."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from google import genai
from google.genai import types

from src.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MIN_REQUEST_INTERVAL_SECONDS,
    DEFAULT_PLANNER_TEMPERATURE,
)
from src.evaluator import (
    DEFAULT_EVALUATION_MAX_ATTEMPTS,
    DEFAULT_MAX_RETRY_DELAY_SECONDS,
    DEFAULT_RETRY_BACKOFF_SECONDS,
    RETRY_DELAY_BUFFER_SECONDS,
    extract_retry_delay_seconds,
    is_transient_api_error,
)
from src.models import CandidateContext, ControlMetadata, Opportunity
from src.schemas import OpportunityEvaluation, StepPlan
from src.vault import normalize_domain

logger = logging.getLogger(__name__)

_DEFAULT_PLAYBOOK_PATH = Path(".cache/domain_playbooks.json")
_SECRET_NOTE_RE = re.compile(
    r"(?:AIza[0-9A-Za-z_-]{16,}|sk-[0-9A-Za-z_-]{16,}|Bearer\s+\S+|password\s*[=:]\s*\S+)",
    re.IGNORECASE,
)

_PLANNER_SYSTEM_INSTRUCTION = """You are a careful, truthful semi-automated form-filling assistant for Software Engineer applications and freelance coding gig proposals.

You receive a viewport screenshot of the current page together with a list of detected form controls across the main page and all accessible iframes (identified by field_id and frame_idx).

STRICT RULES:
1. TRUTHFULNESS GUARDRAIL: Never fabricate experience, years of experience, skills, certifications, rates, timelines, locations, work authorization, or any other fact not explicitly present in the candidate's resume (PDF/text) or candidate profile JSON.
2. MISSING INFO: If a required field asks for information not supported by the resume or candidate profile (or requires a sensitive/subjective decision, login, or CAPTCHA), DO NOT guess — leave that field untouched and emit 'stop_for_user' explaining clearly what the user must fill or verify.
3. LANDING PAGE NAVIGATION & SUBMISSION GUARDRAIL:
   - You receive `filled_fields_count` showing how many form fields/uploads have been completed so far in this session.
   - When the current page is a job listing, job description, or aggregator page with NO application form fields visible yet (and `filled_fields_count < 2`), do NOT immediately emit 'stop_for_user'. Instead, emit 'click' on the relevant navigation button or link (e.g., the job title link / 'View job' / 'See job' on a listing page, or 'Apply' / 'Apply now' / 'Apply on company site' / 'Easy Apply' / 'Start application' / 'Go to application' / 'Aplikuj' / 'Manual' on a job-description page) to advance into the actual application form.
   - NEVER click `input[type="submit"]`, `Submit`, `Send`, `Wyślij`, `Zgłoś`, `Prześlij`, or `Złóż` at any stage.
   - Once `filled_fields_count >= 2` (or whenever fields on the application form have been filled), NEVER click `Apply`, `Apply now`, `Aplikuj`, `Submit`, `Send`, `Wyślij`, `Zgłoś`, `Send Proposal`, etc. Emit 'stop_for_user' when the form is ready for human review.
4. CUSTOM DROPDOWNS: For custom dropdowns (role='combobox', aria_haspopup='listbox', button[aria-expanded]):
   - If the menu is NOT open yet (aria_expanded != 'true' and options are not visible in the screenshot), emit 'click' on its field_id as the last action of this step so the next step can inspect the opened options.
   - If the dropdown options ARE visible in the screenshot, emit 'pick_option' with value set to the exact visible option text (and set field_id to the dropdown's field_id so the right iframe is targeted).
5. FILE UPLOADS: For file inputs (type='file', including is_hidden_file_input=true) meant for a resume/CV, emit 'upload_cv' on that field_id when a PDF resume is configured (skip if current_value already shows a filename uploaded).
6. MULTI-STEP FORMS: Only emit 'click_next' as the final action when all required fields on the current step are filled and the button clearly advances to another form step (Next / Continue / Dalej) rather than submitting the application.
7. AVOID REDUNDANT EDITS: Skip fields whose current_value already matches the intended value.
8. TAILORED TEXT FIELDS: For cover letters, short notes, or freelance proposal/pitch fields, write concise, truthful text grounded strictly in the resume, candidate profile, and tailored_pitch_points.
"""


class PlanningError(RuntimeError):
    """Raised when Gemini fails to produce a valid StepPlan."""


class FormPlanner:
    """Plans the next batch of Playwright actions from a screenshot and DOM controls."""

    def __init__(
        self,
        client: genai.Client,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        temperature: float = DEFAULT_PLANNER_TEMPERATURE,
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
        self._min_request_interval_seconds = min_request_interval_seconds
        self._max_retry_delay_seconds = max_retry_delay_seconds
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._last_request_at: float | None = None

    def plan_step(
        self,
        *,
        screenshot_bytes: bytes,
        controls: Sequence[ControlMetadata],
        candidate_context: CandidateContext,
        opportunity: Opportunity,
        evaluation: OpportunityEvaluation,
        previous_steps: Sequence[str] = (),
        filled_fields_count: int = 0,
        vault_has_credentials_for_domain: bool = False,
    ) -> StepPlan:
        """Ask Gemini for the next structured ``StepPlan`` given current page state."""
        prompt = self._build_prompt(
            controls=controls,
            candidate_context=candidate_context,
            opportunity=opportunity,
            evaluation=evaluation,
            previous_steps=previous_steps,
            filled_fields_count=filled_fields_count,
            vault_has_credentials_for_domain=vault_has_credentials_for_domain,
        )
        image_part = types.Part.from_bytes(data=screenshot_bytes, mime_type="image/png")
        response = self._generate_with_retry(image_part=image_part, prompt=prompt)

        raw_text = (response.text or "").strip()
        if not raw_text:
            raise PlanningError("Gemini returned an empty StepPlan response.")

        try:
            return StepPlan.model_validate_json(raw_text)
        except Exception as exc:
            raise PlanningError(f"Failed to parse StepPlan JSON from Gemini: {exc}") from exc

    def _pace_before_request(self) -> None:
        if self._last_request_at is None or self._min_request_interval_seconds <= 0:
            return
        remaining = self._min_request_interval_seconds - (self._clock_fn() - self._last_request_at)
        if remaining > 0:
            self._sleep_fn(remaining)

    def _compute_retry_delay(self, exc: Exception, attempt: int) -> float:
        server_delay = extract_retry_delay_seconds(exc)
        if server_delay is not None:
            return min(server_delay + RETRY_DELAY_BUFFER_SECONDS, self._max_retry_delay_seconds)
        exponential = self._base_backoff_seconds * (2 ** (attempt - 1))
        return min(exponential, self._max_retry_delay_seconds)

    def _generate_with_retry(self, *, image_part: types.Part, prompt: str):
        self._pace_before_request()
        last_exc: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=[image_part, prompt],
                    config=types.GenerateContentConfig(
                        system_instruction=_PLANNER_SYSTEM_INSTRUCTION,
                        response_mime_type="application/json",
                        response_schema=StepPlan,
                        temperature=self._temperature,
                    ),
                )
                self._last_request_at = self._clock_fn()
                return response
            except Exception as exc:
                self._last_request_at = self._clock_fn()
                last_exc = exc
                if attempt < self._max_attempts and is_transient_api_error(exc):
                    delay = self._compute_retry_delay(exc, attempt)
                    logger.warning(
                        "Transient Gemini planner error (attempt %d/%d); retrying in %.1fs: %s",
                        attempt,
                        self._max_attempts,
                        delay,
                        exc,
                    )
                    self._sleep_fn(delay)
                    continue
                break
        raise PlanningError(f"Gemini form planning call failed: {last_exc}") from last_exc

    @staticmethod
    def _build_prompt(
        *,
        controls: Sequence[ControlMetadata],
        candidate_context: CandidateContext,
        opportunity: Opportunity,
        evaluation: OpportunityEvaluation,
        previous_steps: Sequence[str],
        filled_fields_count: int = 0,
        vault_has_credentials_for_domain: bool = False,
        playbook_path: Path = _DEFAULT_PLAYBOOK_PATH,
    ) -> str:
        controls_json = json.dumps(
            [control.to_prompt_dict() for control in controls],
            ensure_ascii=False,
            indent=2,
        )
        evaluation_json = evaluation.model_dump_json(indent=2)
        history_block = (
            "\n".join(f"- {entry}" for entry in previous_steps)
            if previous_steps
            else "(none yet — first step on this form)"
        )
        pdf_status = (
            candidate_context.cv_pdf_path.name
            if candidate_context.cv_pdf_path is not None
            else "None (no PDF file configured for upload_cv)"
        )
        apply_stage_note = (
            "Landing-page navigation is permitted: when no application form fields are visible yet, "
            "do NOT immediately call stop_for_user — click the relevant navigation link/button "
            "(e.g., View job, Apply, Apply now, Apply on company site, Easy Apply, Start application, Aplikuj) "
            "to open the application form."
            if filled_fields_count < 2
            else "STRICT FINAL-SUBMISSION LOCK ACTIVE: NEVER click Apply, Aplikuj, Submit, Send, or Wyślij."
        )

        sections: list[str] = [
            (
                "=== FORM SESSION PROGRESS ===\n"
                f"filled_fields_count: {filled_fields_count}\n"
                f"vault_has_credentials_for_domain: {str(vault_has_credentials_for_domain).lower()}\n"
                f"Guardrail mode: {apply_stage_note}\n"
                "Credential vault rule: when `vault_has_credentials_for_domain` is `true` and a login "
                "form is visible, emit `action=\"fill_credential\"` with `value=\"username\"` or "
                "`value=\"password\"` (never guess or fabricate passwords)."
            ),
            f"=== PREVIOUS ACTIONS TAKEN ON THIS FORM ===\n{history_block}",
            f"=== AVAILABLE PDF FOR upload_cv ===\n{pdf_status}",
            (
                "=== PHONE NUMBER FIELD RULES ===\n"
                "- When a form splits phone input into two fields (a country-code <select>, "
                "custom combobox/listbox, or text field paired with a local phone field):\n"
                "  1. Always extract the exact country dial code from candidate.json or the resume PDF "
                "(e.g., `+48` / `Poland`) and select/fill it instead of leaving the form default (such as `+1`).\n"
                "  2. In the paired local phone number field, enter the remaining digits WITHOUT duplicating "
                "the country code prefix.\n"
                "- For a single phone input field, keep entering the full international format "
                "(`+<country_code> <number>`)."
            ),
        ]

        profile_dict = candidate_context.to_profile_dict()
        if profile_dict:
            candidate_json = json.dumps(profile_dict, ensure_ascii=False, indent=2)
            sections.append(
                f"=== CANDIDATE PROFILE (candidate.json) ===\n{candidate_json}"
            )

        if candidate_context.resume_text.strip():
            sections.append(
                f"=== CANDIDATE RESUME / CV ===\n{candidate_context.resume_text.strip()}"
            )

        playbook_section = _load_domain_playbook_section(
            opportunity.apply_url,
            playbook_path=playbook_path,
        )
        if playbook_section:
            sections.append(playbook_section)

        sections.extend(
            [
                f"=== OPPORTUNITY DETAILS ===\n{opportunity.to_prompt_context()}",
                f"=== CONTENT-BASED FIT EVALUATION ===\n{evaluation_json}",
                f"=== DETECTED INTERACTIVE CONTROLS ===\n{controls_json}",
            ]
        )
        return "\n\n".join(sections) + "\n"


def _load_domain_playbook_section(apply_url: str, *, playbook_path: Path) -> str | None:
    """Read redacted per-domain hints from ``.cache/domain_playbooks.json`` if present."""
    domain = normalize_domain(apply_url)
    if not domain or not playbook_path.is_file():
        return None
    try:
        data = json.loads(playbook_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    entry = data.get(domain)
    if not isinstance(entry, dict):
        return None

    requires_login = bool(entry.get("requires_login", False))
    raw_notes = entry.get("notes", [])
    clean_notes = [
        _SECRET_NOTE_RE.sub("[REDACTED]", str(item).strip())
        for item in (raw_notes if isinstance(raw_notes, list) else [])
        if str(item).strip()
    ]
    lines = [
        "=== DOMAIN PLAYBOOK ===",
        f"domain: {domain}",
        f"requires_login: {str(requires_login).lower()}",
    ]
    if clean_notes:
        lines.append("notes:")
        lines.extend(f"- {note}" for note in clean_notes[-8:])
    return "\n".join(lines)
