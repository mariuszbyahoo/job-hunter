"""Builds targeted SWE and freelance gig search queries from candidate context."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.models import CandidateContext, OpportunityTypeHint

# Curated technical skills recognized from free-form resume text when preferred_stack is absent.
_KNOWN_TECH_KEYWORDS: tuple[tuple[str, str], ...] = (
    (r"\bc#\b", "C#"),
    (r"\b\.net\b|\basp\.net\b", ".NET"),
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

_SKILL_SPLIT_RE = re.compile(r"\s*[/|,]\s*")
_PARENS_RE = re.compile(r"\([^)]*\)")
_TRAILING_NOISE_RE = re.compile(r"\b(web\s+api|framework|ecosystem)\b", flags=re.IGNORECASE)
_MAX_SKILL_WORDS = 3
_MAX_QUERY_WORDS = 10

CEE_PL_JOB_BOARD_DOMAINS: tuple[str, ...] = (
    "justjoin.it",
    "nofluffjobs.com",
    "theprotocol.it",
    "pracuj.pl",
    "devjob.ro",
    "dev.bg",
)

_IT_ADJACENT_QUERY_TEMPLATES: tuple[tuple[tuple[str, ...], str, OpportunityTypeHint], ...] = (
    (("solutions engineer",), "Solutions Engineer {remote} SaaS API", "software_engineer"),
    (("solutions architect",), "Solutions Architect {remote} cloud SaaS", "software_engineer"),
    (("forward deployed", "implementation"), "Forward Deployed Engineer {remote} SaaS", "software_engineer"),
    (("developer advocate", "devrel"), "Developer Advocate DevRel {remote} API", "software_engineer"),
    (("technical product manager",), "Technical Product Manager {remote} API", "software_engineer"),
    (("technical account manager",), "Technical Account Manager {remote} SaaS", "software_engineer"),
    (("appsec", "oauth", "security consultant"), "AppSec OAuth security consultant {remote}", "freelance_gig"),
    (("ai solutions", "ai enablement"), "AI Solutions Engineer {remote} apply", "software_engineer"),
)


@dataclass(frozen=True)
class SearchQuery:
    """Single generated web search query paired with its target opportunity category."""

    query: str
    opportunity_type_hint: OpportunityTypeHint


def normalize_skill_terms(raw_skill: str) -> list[str]:
    """Split slash/comma-delimited stack labels into concise, engine-friendly skill terms.

    For example, ``"C# / .NET / ASP.NET Core Web API"`` becomes
    ``["C#", ".NET", "ASP.NET Core"]``.
    """
    cleaned = _PARENS_RE.sub(" ", raw_skill).strip()
    if not cleaned:
        return []

    terms: list[str] = []
    for part in _SKILL_SPLIT_RE.split(cleaned):
        candidate = _TRAILING_NOISE_RE.sub("", part)
        candidate = " ".join(candidate.split()).strip(" -–—:")
        if not candidate:
            continue
        words = candidate.split()
        if len(words) > _MAX_SKILL_WORDS:
            candidate = " ".join(words[:_MAX_SKILL_WORDS])
        terms.append(candidate)
    return terms


def extract_candidate_skills(candidate_context: CandidateContext, *, max_skills: int = 6) -> list[str]:
    """Extract ordered, deduplicated, concise skills from candidate.json and resume text."""
    ordered: list[str] = []
    seen_lower: set[str] = set()

    def _add(skill: str) -> None:
        for term in normalize_skill_terms(skill):
            key = term.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                ordered.append(term)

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
    """Generate concise, slash-free search queries covering SWE roles and freelance gigs."""
    queries: list[SearchQuery] = []
    seen_queries: set[str] = set()

    def _append(query_text: str, hint: OpportunityTypeHint) -> None:
        sanitized = query_text.replace("/", " ").replace('"', "")
        words = sanitized.split()[:_MAX_QUERY_WORDS]
        normalized = " ".join(words).strip()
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
        f"{skill_pair} Software Engineer {remote_pref} apply",
        "software_engineer",
    )
    if secondary_skill:
        _append(
            f"Senior {skill_pair} Developer {remote_pref} contract job",
            "software_engineer",
        )

    # 2. Freelance coding gigs / scoped contract tasks
    _append(
        f"freelance {primary_skill} developer contract {remote_pref}",
        "freelance_gig",
    )

    services = (
        candidate_context.profile.freelance.services_offered
        if candidate_context.profile is not None
        else ()
    )
    if services:
        short_service = _condense_service_phrase(services[0])
        _append(
            f"freelance {primary_skill} {short_service} contract",
            "freelance_gig",
        )
    elif len(skills) >= 3:
        _append(
            f"freelance {skills[0]} {skills[2]} integration automation contract",
            "freelance_gig",
        )
    else:
        _append(
            f"freelance {skill_pair} API integration automation gig",
            "freelance_gig",
        )

    # 3. High-salary globally remote IT/software-adjacent roles (when enabled in profile)
    if _allows_it_adjacent_roles(candidate_context):
        for role_query, role_hint in _build_it_adjacent_queries(candidate_context, remote_pref):
            _append(role_query, role_hint)

    # 4. Extra stack-specific gig query if a third distinct skill is present
    if len(skills) >= 3:
        _append(
            f"contract {skills[1]} {skills[2]} developer {remote_pref}",
            "freelance_gig",
        )

    return queries[:max_queries]


def build_cee_pl_board_queries(
    candidate_context: CandidateContext,
    *,
    domains: tuple[str, ...] = CEE_PL_JOB_BOARD_DOMAINS,
) -> list[SearchQuery]:
    """Build polite ``site:`` queries for PL/CEE tech job boards (never LinkedIn)."""
    skills = extract_candidate_skills(candidate_context)
    primary_skill = skills[0] if skills else "Python"
    remote_pref = _infer_work_mode_term(candidate_context)
    return [
        SearchQuery(
            query=f"site:{domain} {primary_skill} {remote_pref}".strip(),
            opportunity_type_hint="software_engineer",
        )
        for domain in domains
    ]


def _allows_it_adjacent_roles(candidate_context: CandidateContext) -> bool:
    if candidate_context.profile is None:
        return False
    return bool(
        candidate_context.profile.allow_non_coding_it_roles
        and candidate_context.profile.target_role_families
    )


def _build_it_adjacent_queries(
    candidate_context: CandidateContext,
    remote_pref: str,
) -> list[tuple[str, OpportunityTypeHint]]:
    profile = candidate_context.profile
    if profile is None:
        return []
    families_blob = " | ".join(profile.target_role_families).lower()
    generated: list[tuple[str, OpportunityTypeHint]] = []
    for triggers, template, hint in _IT_ADJACENT_QUERY_TEMPLATES:
        if any(trigger in families_blob for trigger in triggers):
            generated.append((template.format(remote=remote_pref), hint))
    return generated[:3]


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
    without_parens = _PARENS_RE.sub(" ", service)
    words = re.findall(r"[A-Za-z0-9+#.-]+", without_parens)
    stop_words = {"and", "or", "with", "for", "the", "a", "an", "of", "to"}
    meaningful = [w for w in words if w.lower() not in stop_words]
    return " ".join(meaningful[:3]) or "backend integration"
