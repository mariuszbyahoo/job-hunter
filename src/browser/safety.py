"""Safety guardrails preventing automated final form submission."""

from __future__ import annotations

import re
import unicodedata

from src.models import ControlMetadata

# Forbidden keywords (normalized without diacritics) indicating final application submission.
_FORBIDDEN_SUBMIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsubmit\b"),
    re.compile(r"\bapply\b"),
    re.compile(r"\bsend\b"),
    re.compile(r"\bwyslij\b"),
    re.compile(r"\bzglos\b"),
    re.compile(r"\baplikuj\b"),
    re.compile(r"\bprzeslij\b"),
    re.compile(r"\bzloz\b"),
    re.compile(r"\bconfirm\s+application\b"),
    re.compile(r"\bcomplete\s+application\b"),
    re.compile(r"\bfinish\s+application\b"),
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


def contains_forbidden_submit_text(text: str) -> bool:
    """Return True if a button/control label looks like a final Submit/Apply/Send action."""
    if not text or not text.strip():
        return False
    normalized = normalize_for_guardrail(text)
    return any(pattern.search(normalized) for pattern in _FORBIDDEN_SUBMIT_PATTERNS)


def is_forbidden_submit_control(control: ControlMetadata) -> bool:
    """Check whether clicking ``control`` could trigger final form submission.

    Checkboxes, radios, inputs, selects, and custom dropdown triggers are exempt
    because their labels may legitimately mention words like 'application' or 'submit'.
    """
    if control.control_type == "submit":
        return True

    if control.control_type in _NON_SUBMIT_CONTROL_TYPES:
        return False
    if control.role in _NON_SUBMIT_ROLES:
        return False
    if control.aria_haspopup == "listbox" or control.aria_expanded in {"true", "false"}:
        # Custom dropdown toggle buttons open a menu rather than submitting the form,
        # unless their own visible label explicitly says Submit/Apply/Send.
        return contains_forbidden_submit_text(control.current_value)

    if control.tag in {"input", "textarea", "select"} and control.control_type not in {
        "submit",
        "button",
        "image",
    }:
        return False

    candidate_texts = (control.label, control.current_value, control.name, control.element_id)
    return any(contains_forbidden_submit_text(text) for text in candidate_texts)


def is_safe_next_button_text(text: str) -> bool:
    """Verify a multi-step navigation button is safe to click (never a submit action)."""
    if not text or not text.strip():
        return False
    return not contains_forbidden_submit_text(text)
