"""Deterministic near-duplicate ('twin') opportunity detection across feeds and runs."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher

from src.discovery.base import normalize_opportunity_url
from src.models import Opportunity

DEFAULT_TITLE_SIMILARITY_THRESHOLD = 0.85
DEFAULT_ORG_SIMILARITY_THRESHOLD = 0.85
DEFAULT_DESCRIPTION_SIMILARITY_THRESHOLD = 0.85
DEFAULT_SNIPPET_MAX_CHARS = 500
_MIN_DESCRIPTION_CHARS_FOR_MATCH = 40

# Parenthetical gender/work-mode tags stripped before comparing titles.
_TITLE_NOISE_TAG_RE = re.compile(
    r"\(\s*(?:m/w/d|w/m/d|d/f/m|d/m/w|m/f/d|f/m/d|m/w/x|w/m/x|all\s+genders|gn|remote|hybrid|onsite|on-site)\s*\)",
    flags=re.IGNORECASE,
)
_STANDALONE_GENDER_RE = re.compile(
    r"\b(?:m/w/d|w/m/d|d/f/m|d/m/w|m/f/d|f/m/d|m/w/x|w/m/x)\b",
    flags=re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9+#]+")
_ATTACHED_PLATFORM_SUFFIX_RE = re.compile(
    r"(linkedin|indeed|glassdoor|stepstone|xing|remotive|arbeitnow)$"
)
_POLISH_SPZOO_RE = re.compile(r"\bsp\s+z\s+o\s+o\b$")
_TRAILING_ORG_STOPWORDS: frozenset[str] = frozenset(
    {
        "gmbh",
        "ag",
        "se",
        "ug",
        "kg",
        "inc",
        "llc",
        "ltd",
        "limited",
        "corp",
        "corporation",
        "co",
        "company",
        "bv",
        "sarl",
        "sas",
        "plc",
        "pty",
        "sa",
        "spzoo",
        "group",
        "technologies",
        "technology",
        "solutions",
        "labs",
        "linkedin",
        "indeed",
        "glassdoor",
        "stepstone",
        "xing",
    }
)


@dataclass(frozen=True)
class OpportunityFingerprint:
    """Lightweight normalized representation persisted for twin-duplicate detection."""

    canonical_key: str
    title: str
    organization: str
    description_snippet: str = ""


@dataclass(frozen=True)
class DuplicateMatch:
    """Result of checking an opportunity against previously seen fingerprints."""

    is_duplicate: bool
    reason: str = ""
    matched_key: str = ""


def _fold_ascii(value: str) -> str:
    lowered = value.lower().replace("ß", "ss").replace("ł", "l")
    decomposed = unicodedata.normalize("NFKD", lowered)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_title_stem(title: str) -> str:
    """Normalize a job/gig title by stripping gender/work-mode tags and punctuation."""
    folded = _fold_ascii(title)
    without_tags = _TITLE_NOISE_TAG_RE.sub(" ", folded)
    without_tags = _STANDALONE_GENDER_RE.sub(" ", without_tags)
    alnum = _NON_ALNUM_RE.sub(" ", without_tags)
    return " ".join(alnum.split())


def normalize_organization_stem(organization: str) -> str:
    """Normalize a company/client name by stripping corporate and job-board suffixes.

    For example, ``"Artefact"``, ``"Artefactlinkedin"``, and ``"Artefact GmbH"`` all
    normalize to ``"artefact"``.
    """
    folded = _fold_ascii(organization)
    cleaned = _NON_ALNUM_RE.sub(" ", folded)
    cleaned = " ".join(cleaned.split())
    cleaned = _POLISH_SPZOO_RE.sub("", cleaned).strip()
    if not cleaned:
        return ""

    tokens = cleaned.split()
    normalized_tokens: list[str] = []
    for token in tokens:
        stripped = _ATTACHED_PLATFORM_SUFFIX_RE.sub("", token)
        normalized_tokens.append(stripped if len(stripped) >= 3 else token)

    while len(normalized_tokens) > 1 and normalized_tokens[-1] in _TRAILING_ORG_STOPWORDS:
        normalized_tokens.pop()

    return " ".join(normalized_tokens).strip()


def normalize_description_snippet(
    description: str,
    *,
    max_chars: int = DEFAULT_SNIPPET_MAX_CHARS,
) -> str:
    """Produce a compact normalized text snippet for description similarity checks."""
    folded = _fold_ascii(description)
    alnum = _NON_ALNUM_RE.sub(" ", folded)
    return " ".join(alnum.split())[:max_chars].strip()


def sequence_similarity(left: str, right: str) -> float:
    """Return ``SequenceMatcher`` similarity ratio in ``[0.0, 1.0]``."""
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return SequenceMatcher(None, left, right).ratio()


def token_jaccard(left: str, right: str) -> float:
    """Return token-level Jaccard overlap in ``[0.0, 1.0]``."""
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def fingerprint_from_opportunity(opportunity: Opportunity) -> OpportunityFingerprint:
    """Build an ``OpportunityFingerprint`` from an ``Opportunity`` instance."""
    canonical_key = normalize_opportunity_url(opportunity.apply_url) or opportunity.id
    return OpportunityFingerprint(
        canonical_key=canonical_key,
        title=opportunity.title,
        organization=opportunity.organization,
        description_snippet=normalize_description_snippet(opportunity.opportunity_description),
    )


class NearDuplicateDetector:
    """Detects near-duplicate ('twin') listings across DB history and within a batch."""

    def __init__(
        self,
        *,
        initial_fingerprints: Iterable[OpportunityFingerprint] = (),
        title_similarity_threshold: float = DEFAULT_TITLE_SIMILARITY_THRESHOLD,
        org_similarity_threshold: float = DEFAULT_ORG_SIMILARITY_THRESHOLD,
        description_similarity_threshold: float = DEFAULT_DESCRIPTION_SIMILARITY_THRESHOLD,
    ) -> None:
        self._title_threshold = title_similarity_threshold
        self._org_threshold = org_similarity_threshold
        self._description_threshold = description_similarity_threshold
        # Store pre-normalized tuples alongside original metadata for fast comparisons.
        self._entries: list[tuple[OpportunityFingerprint, str, str, str]] = []
        for fp in initial_fingerprints:
            self._append_fingerprint(fp)

    def remember(self, opportunity: Opportunity) -> None:
        """Record an accepted opportunity so later twins in the same run are caught."""
        self._append_fingerprint(fingerprint_from_opportunity(opportunity))

    def find_duplicate(self, opportunity: Opportunity) -> DuplicateMatch:
        """Check whether ``opportunity`` is a near-duplicate of any remembered listing."""
        cand_title = normalize_title_stem(opportunity.title)
        if not cand_title:
            return DuplicateMatch(is_duplicate=False)

        cand_org = normalize_organization_stem(opportunity.organization)
        cand_desc = normalize_description_snippet(opportunity.opportunity_description)

        for ref_fp, ref_title, ref_org, ref_desc in self._entries:
            if not ref_title:
                continue

            # Distinct explicit numbers in titles (e.g. "Level 1" vs "Level 2") indicate separate roles.
            if re.findall(r"\d+", cand_title) != re.findall(r"\d+", ref_title):
                continue

            title_sim = max(
                sequence_similarity(cand_title, ref_title),
                token_jaccard(cand_title, ref_title),
            )
            if title_sim < self._title_threshold:
                continue

            if self._organizations_match(cand_org, ref_org):
                return DuplicateMatch(
                    is_duplicate=True,
                    matched_key=ref_fp.canonical_key,
                    reason=(
                        f"near-duplicate of '{ref_fp.title}' at '{ref_fp.organization}' "
                        f"(title_sim={title_sim:.2f})"
                    ),
                )

            if (
                len(cand_desc) >= _MIN_DESCRIPTION_CHARS_FOR_MATCH
                and len(ref_desc) >= _MIN_DESCRIPTION_CHARS_FOR_MATCH
            ):
                desc_sim = max(
                    sequence_similarity(cand_desc, ref_desc),
                    token_jaccard(cand_desc, ref_desc),
                )
                if desc_sim >= self._description_threshold:
                    return DuplicateMatch(
                        is_duplicate=True,
                        matched_key=ref_fp.canonical_key,
                        reason=(
                            f"near-duplicate description of '{ref_fp.title}' "
                            f"(title_sim={title_sim:.2f}, desc_sim={desc_sim:.2f})"
                        ),
                    )

        return DuplicateMatch(is_duplicate=False)

    def _organizations_match(self, cand_org: str, ref_org: str) -> bool:
        if not cand_org or not ref_org or cand_org == "unknown" or ref_org == "unknown":
            return False
        if cand_org == ref_org:
            return True
        if min(len(cand_org), len(ref_org)) >= 4 and (
            cand_org.startswith(ref_org) or ref_org.startswith(cand_org)
        ):
            return True
        return sequence_similarity(cand_org, ref_org) >= self._org_threshold

    def _append_fingerprint(self, fp: OpportunityFingerprint) -> None:
        self._entries.append(
            (
                fp,
                normalize_title_stem(fp.title),
                normalize_organization_stem(fp.organization),
                normalize_description_snippet(fp.description_snippet),
            )
        )
