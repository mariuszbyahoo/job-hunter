"""Deterministic local pre-filter for languages, locations, and non-coding roles.

Runs before Gemini evaluation so obviously incompatible listings (e.g., German-only
postings, foreign onsite/hybrid roles, US-only clearance jobs, or non-coding roles)
are skipped locally without spending Gemini API quota.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from src.models import CandidateContext, Opportunity

DEFAULT_ALLOWED_LANGUAGES: frozenset[str] = frozenset({"english", "polish"})
DEFAULT_ALLOWED_ONSITE_LOCATIONS: tuple[str, ...] = ("krakow", "poland", "polska")

_KNOWN_LANGUAGE_NAMES: tuple[str, ...] = (
    "english",
    "polish",
    "german",
    "french",
    "spanish",
    "dutch",
    "italian",
    "portuguese",
    "swedish",
    "norwegian",
    "danish",
    "czech",
    "ukrainian",
)

# German gender-neutral job tags & fluency/language markers (normalized ASCII).
_GERMAN_LANGUAGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\(\s*(?:m/w/d|w/m/d|d/f/m|d/m/w|m/w/x|w/m/x|m/f/d)\s*\)"),
    re.compile(r"\b(?:m/w/d|w/m/d|d/f/m|d/m/w)\b"),
    re.compile(r"\b(?:fliessende|sehr\s+gute|gute)?\s*deutschkenntnisse\b"),
    re.compile(r"\bverhandlungssicheres?\s+deutsch\b"),
    re.compile(r"\bdeutsch\s*\(?\s*(?:fliessend|verhandlungssicher|muttersprache|c1|c2|b2)\b"),
    re.compile(r"\bsprache\s*:\s*deutsch\b"),
    re.compile(r"\b(?:fluent|native|business\s+fluent)\s+(?:in\s+)?german\b"),
    re.compile(r"\bgerman\s+(?:fluency|language\s+required|required|mandatory)\b"),
    re.compile(r"\bwir\s+suchen\b.*\b(?:deine\s+aufgaben|dein\s+profil|was\s+du\s+mitbringst)\b"),
)

_OTHER_LANGUAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("french", re.compile(r"\b(?:fluent|native)\s+(?:in\s+)?french\b|\bfrench\s+fluency\b|\bfrancais\s+courant\b")),
    ("spanish", re.compile(r"\b(?:fluent|native)\s+(?:in\s+)?spanish\b|\bspanish\s+fluency\b")),
    ("dutch", re.compile(r"\b(?:fluent|native)\s+(?:in\s+)?dutch\b|\bdutch\s+fluency\b|\bnederlands\s+vereist\b")),
    ("italian", re.compile(r"\b(?:fluent|native)\s+(?:in\s+)?italian\b|\bitalian\s+fluency\b")),
)

_US_CANADA_RESTRICTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:us|u\.s\.|usa|united\s+states)\s+only\b"),
    re.compile(r"\bmust\s+(?:be\s+located|reside|live)\s+in\s+(?:the\s+)?(?:us|u\.s\.|usa|united\s+states)\b"),
    re.compile(r"\bbased\s+in\s+the\s+united\s+states\b"),
    re.compile(r"\b(?:us|u\.s\.)\s+citizenship?\b|\b(?:us|u\.s\.)\s+citizen\b"),
    re.compile(r"\b(?:active\s+)?(?:secret|top\s+secret|ts/sci|dod)?\s*security\s+clearance\b"),
    re.compile(r"\bcanada\s+only\b|\bmust\s+(?:be\s+located|reside)\s+in\s+canada\b"),
    re.compile(r"\bnorth\s+america\s+only\b"),
)

_STRICT_US_CANADA_LOCATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(?:usa?|u\.s\.a?\.?|united\s+states|canada)(?:\s+only)?\s*$"),
    re.compile(r"\b(?:usa?|u\.s\.|united\s+states|canada)\s+only\b"),
    re.compile(r",\s*(?:ca|ny|tx|wa|ma|il|co|va|ga|nc|fl|pa|oh|nj)\b"),
)

_FOREIGN_CITIES: tuple[str, ...] = (
    "berlin",
    "munich",
    "munchen",
    "dusseldorf",
    "stuttgart",
    "frankfurt",
    "aachen",
    "hamburg",
    "cologne",
    "koln",
    "leipzig",
    "dresden",
    "zurich",
    "london",
    "paris",
    "amsterdam",
    "dublin",
    "vienna",
    "wien",
    "new york",
    "san francisco",
    "austin",
    "seattle",
    "chicago",
    "boston",
    "toronto",
    "vancouver",
    "singapore",
    "sydney",
)

_REMOTE_GLOBAL_MARKERS: tuple[str, ...] = (
    "remote",
    "worldwide",
    "global",
    "anywhere",
    "europe",
    "emea",
    "eu",
    "zdalnie",
    "zdalna",
)

_ONSITE_HYBRID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:on-?site|in-?office|hybrid|vor\s+ort|prasenz)\b"),
    re.compile(r"\b\d+\s+days?(?:/|\s+(?:per|a)\s+)week\s+in\b"),
)

# High-leverage IT/software-adjacent roles explicitly permitted when allow_non_coding_it_roles=True.
_IT_ADJACENT_ALLOWLIST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:solutions?|sales|pre-?sales|customer|field|integration)\s+engineer\b"),
    re.compile(r"\b(?:solutions?|cloud|enterprise|security)\s+architect\b"),
    re.compile(r"\b(?:forward\s+deployed|implementation)\s+engineer\b"),
    re.compile(r"\b(?:developer\s+advocate|developer\s+relations|devrel)\b"),
    re.compile(r"\b(?:technical|platform|api|devtools|developer\s+tools|ai)\s+product\s+manager\b"),
    re.compile(r"\btechnical\s+account\s+manager\b"),
    re.compile(r"\b(?:appsec|application\s+security|oauth|security)\s+(?:consultant|engineer|specialist)\b"),
    re.compile(r"\bai\s+(?:solutions?|enablement|implementation)\s+engineer\b"),
)

_NON_CODING_ROLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Product Manager", re.compile(r"\bproduct\s+manager\b")),
    ("Product Owner", re.compile(r"\bproduct\s+owner\b")),
    ("Project/Program Manager", re.compile(r"\b(?:project|program)\s+manager\b")),
    ("Scrum Master / Agile Coach", re.compile(r"\b(?:scrum\s+master|agile\s+coach)\b")),
    ("Mechanical/Hardware Engineer", re.compile(r"\b(?:mechanical|electrical|civil|chemical|structural|manufacturing|hardware)\s+engineer\b")),
    ("Physical Technician / Trades", re.compile(r"\b(?:field\s+technician|hvac\s+technician|maintenance\s+technician|lab\s+technician|service\s+technician|electrician|plumber)\b")),
    ("Management/Strategy Consultant", re.compile(r"\b(?:management|strategy)\s+consultant\b")),
    ("People Operations / HR", re.compile(r"\b(?:people\s+operations|human\s+resources|hr\s+manager|talent\s+acquisition|recruiter)\b")),
    ("Customer Success / Support", re.compile(r"\b(?:customer\s+success|customer\s+support|customer\s+service)\b")),
    ("Sales / Account Management", re.compile(r"\b(?:account\s+executive|account\s+manager|sales\s+representative|business\s+development)\b")),
    ("PLM / Business / Financial Analyst", re.compile(r"\b(?:plm|business|financial|operations)\s+analyst\b")),
    ("Engineering Manager / Director / VP", re.compile(r"\b(?:engineering\s+manager|director\s+of\s+engineering|vp\s+of\s+engineering|head\s+of\s+engineering)\b")),
    ("Field CTO / CTO", re.compile(r"\b(?:field\s+cto|chief\s+technology\s+officer)\b")),
    ("Marketing / Content / Design / Legal / Accounting", re.compile(r"\b(?:marketing\s+manager|content\s+writer|copywriter|graphic\s+designer|product\s+designer|ux\s+designer|legal\s+counsel|paralegal|accountant|accounting\s+manager)\b")),
)


@dataclass(frozen=True)
class PreFilterConfig:
    """Candidate-derived location, language, and role pre-filter rules."""

    allowed_languages: frozenset[str] = DEFAULT_ALLOWED_LANGUAGES
    allowed_onsite_locations: tuple[str, ...] = DEFAULT_ALLOWED_ONSITE_LOCATIONS
    allow_remote_eu: bool = True
    allow_us_only: bool = False
    allow_non_coding_it_roles: bool = True

    @classmethod
    def from_candidate_context(cls, candidate_context: CandidateContext) -> PreFilterConfig:
        """Build pre-filter rules from ``candidate.json`` with Polish/English & EU defaults."""
        profile = candidate_context.profile
        if profile is None:
            return cls()

        languages = _extract_allowed_languages(profile.languages)
        onsite_locations = _extract_allowed_onsite_locations(
            location=profile.location,
            work_modes=profile.work_modes,
        )

        auth_norm = normalize_text(f"{profile.work_authorization} {profile.location}")
        allow_us_only = any(
            token in auth_norm
            for token in ("us citizen", "united states citizen", "authorized to work in the us", "green card")
        )
        modes_norm = normalize_text(" ".join(profile.work_modes) + " " + profile.location)
        allow_remote_eu = "remote" in modes_norm or not profile.work_modes

        return cls(
            allowed_languages=languages or DEFAULT_ALLOWED_LANGUAGES,
            allowed_onsite_locations=onsite_locations or DEFAULT_ALLOWED_ONSITE_LOCATIONS,
            allow_remote_eu=allow_remote_eu,
            allow_us_only=allow_us_only,
            allow_non_coding_it_roles=profile.allow_non_coding_it_roles,
        )


@dataclass(frozen=True)
class PreFilterDecision:
    """Result of pre-filtering a single opportunity."""

    allowed: bool
    reason: str = ""
    category: str = ""


class OpportunityPreFilter:
    """Filters out language-, location-, and role-incompatible opportunities before LLM calls."""

    def __init__(self, config: PreFilterConfig | None = None) -> None:
        self._config = config or PreFilterConfig()

    def evaluate(self, opportunity: Opportunity) -> PreFilterDecision:
        """Return ``PreFilterDecision(allowed=False, ...)`` if the listing fails hard rules."""
        for checker in (
            self._check_non_coding_role,
            self._check_language_requirement,
            self._check_location_requirement,
        ):
            decision = checker(opportunity)
            if not decision.allowed:
                return decision
        return PreFilterDecision(allowed=True)

    def _check_non_coding_role(self, opportunity: Opportunity) -> PreFilterDecision:
        title_norm = normalize_text(opportunity.title)
        if self._config.allow_non_coding_it_roles and any(
            pattern.search(title_norm) for pattern in _IT_ADJACENT_ALLOWLIST_PATTERNS
        ):
            return PreFilterDecision(allowed=True)

        for label, pattern in _NON_CODING_ROLE_PATTERNS:
            if pattern.search(title_norm):
                return PreFilterDecision(
                    allowed=False,
                    category="non_coding_role",
                    reason=f"non-coding role title ({label})",
                )
        return PreFilterDecision(allowed=True)

    def _check_language_requirement(self, opportunity: Opportunity) -> PreFilterDecision:
        combined = normalize_text(f"{opportunity.title}\n{opportunity.opportunity_description}")

        if "german" not in self._config.allowed_languages:
            for pattern in _GERMAN_LANGUAGE_PATTERNS:
                if pattern.search(combined):
                    return PreFilterDecision(
                        allowed=False,
                        category="language",
                        reason="requires German language (not in allowed languages)",
                    )

        for lang_name, pattern in _OTHER_LANGUAGE_PATTERNS:
            if lang_name not in self._config.allowed_languages and pattern.search(combined):
                return PreFilterDecision(
                    allowed=False,
                    category="language",
                    reason=f"requires {lang_name.title()} fluency (not in allowed languages)",
                )

        return PreFilterDecision(allowed=True)

    def _check_location_requirement(self, opportunity: Opportunity) -> PreFilterDecision:
        loc_norm = normalize_text(opportunity.location)
        combined = normalize_text(
            f"{opportunity.title}\n{opportunity.location}\n{opportunity.opportunity_description}"
        )

        # 1. US-only / Canada-only / US citizenship / security clearance restrictions.
        if not self._config.allow_us_only:
            has_eu_or_global = any(
                token in loc_norm
                for token in ("worldwide", "global", "anywhere", "europe", "emea", "eu", "poland", "krakow")
            )
            if loc_norm and not has_eu_or_global:
                for pattern in _STRICT_US_CANADA_LOCATION_PATTERNS:
                    if pattern.search(loc_norm):
                        return PreFilterDecision(
                            allowed=False,
                            category="location",
                            reason=f"restricted to US/Canada location ({opportunity.location})",
                        )
            for pattern in _US_CANADA_RESTRICTION_PATTERNS:
                if pattern.search(combined):
                    return PreFilterDecision(
                        allowed=False,
                        category="location",
                        reason="requires US/Canada residency, citizenship, or security clearance",
                    )

        # 2. Foreign onsite / hybrid locations outside candidate's allowed cities/countries.
        allowed_onsite = set(self._config.allowed_onsite_locations)
        mentions_allowed_city = any(city in combined for city in allowed_onsite)
        loc_is_remote = any(marker in loc_norm for marker in _REMOTE_GLOBAL_MARKERS)

        for city in _FOREIGN_CITIES:
            if city in allowed_onsite:
                continue
            city_re = re.compile(rf"\b{re.escape(city)}\b")

            # Explicit non-remote foreign city in the location field (e.g., "Munich", "Düsseldorf").
            if loc_norm and not loc_is_remote and city_re.search(loc_norm):
                return PreFilterDecision(
                    allowed=False,
                    category="location",
                    reason=f"non-remote location outside allowed region ({opportunity.location})",
                )

            # Description/title requires onsite/hybrid attendance in a foreign city.
            if (
                not mentions_allowed_city
                and city_re.search(combined)
                and "fully remote" not in combined
                and any(pat.search(combined) for pat in _ONSITE_HYBRID_PATTERNS)
            ):
                return PreFilterDecision(
                    allowed=False,
                    category="location",
                    reason=f"requires onsite/hybrid attendance in {city.title()}",
                )

        return PreFilterDecision(allowed=True)


def normalize_text(value: str) -> str:
    """Fold diacritics (including Polish ł and German ß) and normalize whitespace."""
    lowered = value.lower().replace("ß", "ss").replace("ł", "l")
    decomposed = unicodedata.normalize("NFKD", lowered)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(ascii_only.split())


def _extract_allowed_languages(raw_languages: tuple[str, ...]) -> frozenset[str]:
    found: set[str] = set()
    for entry in raw_languages:
        norm = normalize_text(entry)
        for lang in _KNOWN_LANGUAGE_NAMES:
            if re.search(rf"\b{lang}\b", norm):
                found.add(lang)
    return frozenset(found)


def _extract_allowed_onsite_locations(
    *,
    location: str,
    work_modes: tuple[str, ...],
) -> tuple[str, ...]:
    raw_blob = normalize_text(f"{location} {' '.join(work_modes)}")
    extracted: list[str] = []
    for token in re.findall(r"[a-z]{3,}", raw_blob):
        if token in {"remote", "hybrid", "onsite", "overlap", "timezone", "global", "worldwide"}:
            continue
        if token not in extracted:
            extracted.append(token)
    for default_loc in DEFAULT_ALLOWED_ONSITE_LOCATIONS:
        if default_loc in raw_blob and default_loc not in extracted:
            extracted.append(default_loc)
    return tuple(extracted)
