"""Safety guardrails preventing automated final form submission."""

from __future__ import annotations

import re
import unicodedata

from src.models import ControlMetadata

APPLY_GUARDRAIL_MIN_FILLED_FIELDS = 2

# Unambiguously final submission keywords (normalized ASCII) — ALWAYS blocked regardless of step.
_ALWAYS_FORBIDDEN_SUBMIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsubmit\b"),
    re.compile(r"\bsend\b"),
    re.compile(r"\bwyslij\b"),
    re.compile(r"\bzglos\b"),
    re.compile(r"\bprzeslij\b"),
    re.compile(r"\bzloz\b"),
    re.compile(r"\bconfirm\s+application\b"),
    re.compile(r"\bcomplete\s+application\b"),
    re.compile(r"\bfinish\s+application\b"),
)

# Navigation-style Apply CTAs allowed ONLY before 2 form fields have been filled
# (e.g., clicking 'Apply now' on a job description landing page to open the form).
_APPLY_CTA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bapply\b"),
    re.compile(r"\baplikuj\b"),
)

_NON_SUBMIT_CONTROL_TYPES: frozenset[str] = frozenset(
    {"checkbox", "radio", "file", "text", "email", "tel", "url", "number", "search"}
)
_NON_SUBMIT_ROLES: frozenset[str] = frozenset({"checkbox", "radio", "combobox", "listbox"})


def normalize_for_guardrail(text: str) -> str:
    """Lowercase and strip diacritics so Polish/Unicode submit labels match reliably."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    # Polish 'ł'/'Ł' does not decompose under NFKD, so map it explicitly.
    ascii_only = ascii_only.replace("ł", "l").replace("Ł", "l")
    return " ".join(ascii_only.lower().split())


def contains_forbidden_submit_text(
    text: str,
    *,
    allow_initial_apply: bool = False,
) -> bool:
    """Return True if a button/control label looks like a forbidden submission action.

    When ``allow_initial_apply`` is True (fewer than 2 form fields filled), navigation-style
    ``Apply`` / ``Aplikuj`` labels are permitted while ``Submit`` / ``Send`` / ``Wyślij`` /
    ``Zgłoś`` / ``Prześlij`` / ``Złóż`` / ``Confirm|Complete|Finish application`` remain blocked.
    """
    if not text or not text.strip():
        return False
    normalized = normalize_for_guardrail(text)
    if any(pattern.search(normalized) for pattern in _ALWAYS_FORBIDDEN_SUBMIT_PATTERNS):
        return True
    if not allow_initial_apply and any(
        pattern.search(normalized) for pattern in _APPLY_CTA_PATTERNS
    ):
        return True
    return False


def is_forbidden_submit_control(
    control: ControlMetadata,
    *,
    filled_fields_count: int = APPLY_GUARDRAIL_MIN_FILLED_FIELDS,
) -> bool:
    """Check whether clicking ``control`` could trigger final form submission.

    Defaults to ``filled_fields_count=2`` (fail-closed) so callers must explicitly pass
    a lower count when on an unfilled landing page. ``input[type="submit"]`` is ALWAYS
    blocked regardless of ``filled_fields_count``. Checkboxes, radios, inputs, selects,
    and custom dropdown triggers are exempt.
    """
    if control.control_type == "submit":
        return True

    if control.control_type in _NON_SUBMIT_CONTROL_TYPES:
        return False
    if control.role in _NON_SUBMIT_ROLES:
        return False

    allow_initial_apply = filled_fields_count < APPLY_GUARDRAIL_MIN_FILLED_FIELDS

    if control.aria_haspopup == "listbox" or control.aria_expanded in {"true", "false"}:
        # Custom dropdown toggle buttons open a menu rather than submitting the form,
        # unless their own visible label explicitly says Submit/Apply/Send.
        return contains_forbidden_submit_text(
            control.current_value,
            allow_initial_apply=allow_initial_apply,
        )

    if control.tag in {"input", "textarea", "select"} and control.control_type not in {
        "submit",
        "button",
        "image",
    }:
        return False

    candidate_texts = (control.label, control.current_value, control.name, control.element_id)
    return any(
        contains_forbidden_submit_text(text, allow_initial_apply=allow_initial_apply)
        for text in candidate_texts
    )


def is_safe_next_button_text(
    text: str,
    *,
    filled_fields_count: int = APPLY_GUARDRAIL_MIN_FILLED_FIELDS,
) -> bool:
    """Verify a navigation button is safe to click (never a final submission action)."""
    if not text or not text.strip():
        return False
    allow_initial_apply = filled_fields_count < APPLY_GUARDRAIL_MIN_FILLED_FIELDS
    return not contains_forbidden_submit_text(
        text,
        allow_initial_apply=allow_initial_apply,
    )
