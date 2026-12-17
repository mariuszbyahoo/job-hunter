"""Builds targeted SWE and freelance gig search queries from candidate context."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.models import CandidateContext, OpportunityTypeHint

# Curated technical skills recognized from free-form resume text when preferred_stack is absent.
_KNOWN_TECH_KEYWORDS: tuple[tuple[str, str], ...] = (
    (r"\bc#\b|\b\.net\b|\basp\.net\b", ".NET C#"),
    (r"\bpython\b", "Python"),
    (r"\btypescript\b", "TypeScript"),
    (r"\breact\b", "React"),
    (r"\bnext\.?js\b", "Next.js"),
    (r"\bfastapi\b", "FastAPI"),
    (r"\bdjango\b", "Django"),
    (r"\bnode\.?js\b", "Node.js"),
    (r"\bpostgresql\b|\bpostgres\b", "PostgreSQL"),
    (r"\bstripe\b", "Stripe"),
    (r"\bazure\b", "Azure"),
    (r"\baws\b", "AWS"),
    (r"\bdocker\b", "Docker"),
    (r"\bkubernetes\b", "Kubernetes"),
    (r"\bgo\b|\bgolang\b", "Golang"),
    (r"\brust\b", "Rust"),
    (r"\bjava\b", "Java"),
    (r"\bplaywright\b", "Playwright"),
)

_FREELANCE_INTENT_KEYWORDS: tuple[str, ...] = (
    "freelance",
    "gig",
    "contract",
    "b2b",
    "automation",
    "script",
    "integration",
)


@dataclass(frozen=True)
class SearchQuery:
    """Single generated web search query paired with its target opportunity category."""

    query: str
    opportunity_type_hint: OpportunityTypeHint


def extract_candidate_skills(candidate_context: CandidateContext, *, max_skills: int = 6) -> list[str]:
    """Extract ordered, deduplicated technical skills from candidate.json and resume text."""
    ordered: list[str] = []
    seen_lower: set[str] = set()

    def _add(skill: str) -> None:
        cleaned = skill.strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            ordered.append(cleaned)

    if candidate_context.profile is not None:
        for skill in candidate_context.profile.freelance.preferred_stack:
            _add(skill)

    resume_text = candidate_context.resume_text
    if resume_text:
        for pattern, canonical in _KNOWN_TECH_KEYWORDS:
            if re.search(pattern, resume_text, flags=re.IGNORECASE):
                _add(canonical)

    return ordered[:max_skills]


def build_search_queries(
    candidate_context: CandidateContext,
    *,
    custom_queries: tuple[str, ...] = (),
    max_queries: int = 6,
) -> list[SearchQuery]:
    """Generate balanced web search queries covering both SWE roles and freelance coding gigs."""
    queries: list[SearchQuery] = []
    seen_queries: set[str] = set()

    def _append(query_text: str, hint: OpportunityTypeHint) -> None:
        normalized = " ".join(query_text.split()).strip()
        if not normalized or normalized.lower() in seen_queries:
            return
        seen_queries.add(normalized.lower())
        queries.append(SearchQuery(query=normalized, opportunity_type_hint=hint))

    for custom in custom_queries:
        hint: OpportunityTypeHint = (
            "freelance_gig"
            if any(word in custom.lower() for word in _FREELANCE_INTENT_KEYWORDS)
            else "software_engineer"
        )
        _append(custom, hint)

    skills = extract_candidate_skills(candidate_context, max_skills=6)
    primary_skill = skills[0] if skills else "Software"
    secondary_skill = skills[1] if len(skills) > 1 else ""
    skill_pair = f"{primary_skill} {secondary_skill}".strip()

    remote_pref = _infer_work_mode_term(candidate_context)

    # 1. Full-time / contract Software Engineer queries
    _append(
        f'"{primary_skill}" "Software Engineer" {remote_pref} apply',
        "software_engineer",
    )
    if secondary_skill:
        _append(
            f'Senior {skill_pair} Developer {remote_pref} B2B OR contract job',
            "software_engineer",
        )

    # 2. Freelance coding gigs / scoped contract tasks
    _append(
        f'freelance {primary_skill} developer gig OR contract remote',
        "freelance_gig",
    )

    services = (
        candidate_context.profile.freelance.services_offered
        if candidate_context.profile is not None
        else ()
    )
    if services:
        # Derive concise search phrase from the first listed freelance service.
        short_service = _condense_service_phrase(services[0])
        _append(
            f'freelance {primary_skill} {short_service} contract OR project',
            "freelance_gig",
        )
    elif len(skills) >= 3:
        _append(
            f'freelance {skills[0]} {skills[2]} integration OR automation contract',
            "freelance_gig",
        )
    else:
        _append(
            f'freelance {skill_pair} API integration OR automation script gig',
            "freelance_gig",
        )

    # 3. Extra stack-specific gig query if a third distinct skill is present (e.g. Stripe / Python / .NET)
    if len(skills) >= 3:
        _append(
            f'contract {skills[1]} {skills[2]} developer remote',
            "freelance_gig",
        )

    return queries[:max_queries]


def _infer_work_mode_term(candidate_context: CandidateContext) -> str:
    if candidate_context.profile is not None:
        modes = " ".join(candidate_context.profile.work_modes).lower()
        if "remote" in modes:
            return "remote"
        if candidate_context.profile.location:
            first_city = candidate_context.profile.location.split(",")[0].split("/")[0].strip()
            if first_city:
                return first_city
    return "remote"


def _condense_service_phrase(service: str) -> str:
    words = re.findall(r"[A-Za-z0-9+#.-]+", service)
    stop_words = {"and", "or", "with", "for", "the", "a", "an", "of", "to"}
    meaningful = [w for w in words if w.lower() not in stop_words]
    return " ".join(meaningful[:4]) or "backend integration"
