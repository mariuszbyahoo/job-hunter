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
DEFAULT_MIN_MONTHLY_COMPENSATION: tuple[tuple[str, int], ...] = (
    ("USD", 5000),
    ("EUR", 5000),
    ("PLN", 20000),
)
HOURS_PER_MONTH = 160.0
DAYS_PER_MONTH = 20.0
WEEKS_PER_MONTH = 4.33
MONTHS_PER_YEAR = 12.0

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

US_WORK_AUTH_RESTRICTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bw-?2\s+(?:only|contract)\b"),
    re.compile(r"\bno\s+visa\s+sponsorship\b"),
    re.compile(r"\b(?:h-?1b\s+)?(?:visa\s+)?sponsorship\s+(?:is\s+)?not\s+available\b"),
    re.compile(r"\bwithout\s+(?:visa\s+)?sponsorship\b"),
    re.compile(r"\bnot\s+able\s+to\s+sponsor\b"),
    re.compile(r"\blegal\s+residents?\s+of\s+one\s+of\s+the\s+following\s+states\b"),
    re.compile(r"\bmust\s+(?:be\s+located|reside|live)\s+in\s+(?:the\s+)?(?:us|u\.s\.|usa|united\s+states)\b"),
    re.compile(
        r"\b(?:must\s+be\s+)?authorized\s+to\s+work\s+in\s+(?:the\s+)?(?:united\s+states|usa|u\.s\.?|us)(?=\s|$|[.,;:])"
    ),
)

_US_CANADA_RESTRICTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:us|u\.s\.|usa|united\s+states)\s+only\b"),
    re.compile(r"\bbased\s+in\s+the\s+united\s+states\b"),
    re.compile(r"\b(?:us|u\.s\.)\s+citizenship?\b|\b(?:us|u\.s\.)\s+citizen\b"),
    re.compile(r"\b(?:active\s+)?(?:secret|top\s+secret|ts/sci|dod)?\s*security\s+clearance\b"),
    re.compile(r"\bcanada\s+only\b|\bmust\s+(?:be\s+located|reside)\s+in\s+canada\b"),
    re.compile(r"\bnorth\s+america\s+only\b"),
) + US_WORK_AUTH_RESTRICTION_PATTERNS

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

_NUM_TOKEN = r"(?:\d{1,3}(?:[,\s]\d{3})+|\d+(?:\.\d+)?)(?:\s*[kK])?"
_PERIOD_TOKEN = (
    r"(?:(?:/|\s+per\s+|\s+a\s+)(?:hr|hrs|hour|hours|h|day|days|d|week|weeks|wk|month|months|mo|mth|year|years|yr|y|mies|miesiac|msc|godz|rok)"
    r"|\b(?:hourly|daily|weekly|monthly|annually|annual|p\.a\.|per\s+annum|miesiecznie|rocznie)\b)"
)
_COMPENSATION_PREFIX_RE = re.compile(
    rf"(?P<sym>[$€])\s*(?P<lo>{_NUM_TOKEN})"
    rf"(?:\s*(?:[-–—]|to)\s*(?:[$€]\s*)?(?P<hi>{_NUM_TOKEN}))?"
    rf"(?:\s*(?P<code>USD|EUR|PLN))?"
    rf"(?:\s*(?:net|gross|netto|brutto|b2b))*"
    rf"(?:\s*(?P<period>{_PERIOD_TOKEN}))?",
    flags=re.IGNORECASE,
)
_COMPENSATION_SUFFIX_RE = re.compile(
    rf"(?<!\w)(?P<lo>{_NUM_TOKEN})"
    rf"(?:\s*(?:[-–—]|to)\s*(?P<hi>{_NUM_TOKEN}))?"
    rf"\s*(?P<code>USD|EUR|PLN|zł|zl|€|\$)"
    rf"(?:\s*(?:net|gross|netto|brutto|b2b))*"
    rf"(?:\s*(?P<period>{_PERIOD_TOKEN}))?",
    flags=re.IGNORECASE,
)
_NON_SALARY_PERK_CONTEXT_RE = re.compile(
    r"\b(?:stipend|allowance|learning|training|education|equipment|home\s+office|"
    r"referral|sign-?on|signing|relocation|reimbursement|raised|funding|revenue|"
    r"arr|valuation|series\s+[a-e]|grant|credit|perk|wellness|gym|conference)\b",
    flags=re.IGNORECASE,
)
_FIXED_PROJECT_CONTEXT_RE = re.compile(
    r"\b(?:fixed[- ]price|fixed[- ]scope|project\s+budget|flat\s+fee|milestone|total\s+budget)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class PreFilterConfig:
    """Candidate-derived location, language, compensation, and role pre-filter rules."""

    allowed_languages: frozenset[str] = DEFAULT_ALLOWED_LANGUAGES
    allowed_onsite_locations: tuple[str, ...] = DEFAULT_ALLOWED_ONSITE_LOCATIONS
    allow_remote_eu: bool = True
    allow_us_only: bool = False
    allow_non_coding_it_roles: bool = True
    min_monthly_compensation: tuple[tuple[str, int], ...] = DEFAULT_MIN_MONTHLY_COMPENSATION

    def get_min_monthly(self, currency: str) -> int | None:
        """Return configured minimum monthly amount for ``currency`` (e.g. USD/EUR/PLN)."""
        target = currency.upper()
        for cur, amount in self.min_monthly_compensation:
            if cur.upper() == target:
                return amount
        return None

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

        merged_min_comp = dict(DEFAULT_MIN_MONTHLY_COMPENSATION)
        for cur, amount in profile.min_monthly_compensation.items():
            if amount > 0:
                merged_min_comp[cur.upper()] = int(amount)

        return cls(
            allowed_languages=languages or DEFAULT_ALLOWED_LANGUAGES,
            allowed_onsite_locations=onsite_locations or DEFAULT_ALLOWED_ONSITE_LOCATIONS,
            allow_remote_eu=allow_remote_eu,
            allow_us_only=allow_us_only,
            allow_non_coding_it_roles=profile.allow_non_coding_it_roles,
            min_monthly_compensation=tuple(merged_min_comp.items()),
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
            self._check_compensation_requirement,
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

    def _check_compensation_requirement(self, opportunity: Opportunity) -> PreFilterDecision:
        """Reject listings whose maximum stated monthly equivalent is below configured minimums.

        Missing compensation is always allowed. Scoped fixed-price freelance project budgets
        without an explicit hourly/daily/monthly/annual rate are also allowed.
        """
        is_freelance = opportunity.opportunity_type_hint == "freelance_gig"
        estimates: list[tuple[str, float]] = []

        if opportunity.compensation.strip():
            estimates.extend(
                extract_monthly_compensation_estimates(
                    opportunity.compensation,
                    is_dedicated_field=True,
                    is_freelance_gig=is_freelance,
                )
            )
        if opportunity.opportunity_description.strip():
            estimates.extend(
                extract_monthly_compensation_estimates(
                    opportunity.opportunity_description,
                    is_dedicated_field=False,
                    is_freelance_gig=is_freelance,
                )
            )

        if not estimates:
            return PreFilterDecision(allowed=True)

        # Keep the highest stated monthly equivalent per currency (upper bound of ranges).
        max_by_currency: dict[str, float] = {}
        for currency, monthly_amount in estimates:
            prev = max_by_currency.get(currency)
            if prev is None or monthly_amount > prev:
                max_by_currency[currency] = monthly_amount

        below_reasons: list[str] = []
        for currency, max_monthly in max_by_currency.items():
            threshold = self._config.get_min_monthly(currency)
            if threshold is None:
                continue
            if max_monthly >= threshold:
                return PreFilterDecision(allowed=True)
            below_reasons.append(
                f"{_format_currency_amount(max_monthly, currency)}/month < "
                f"{_format_currency_amount(threshold, currency)}/month"
            )

        if below_reasons:
            return PreFilterDecision(
                allowed=False,
                category="compensation",
                reason=f"compensation below minimum ({'; '.join(below_reasons)})",
            )
        return PreFilterDecision(allowed=True)


def extract_monthly_compensation_estimates(
    text: str,
    *,
    is_dedicated_field: bool,
    is_freelance_gig: bool,
) -> list[tuple[str, float]]:
    """Extract ``(currency, upper_bound_monthly_equivalent)`` pairs from text."""
    results: list[tuple[str, float]] = []
    if not text or not text.strip():
        return results

    for pattern in (_COMPENSATION_PREFIX_RE, _COMPENSATION_SUFFIX_RE):
        for match in pattern.finditer(text):
            start, end = match.span()
            window = text[max(0, start - 50) : min(len(text), end + 50)]
            if not is_dedicated_field and _NON_SALARY_PERK_CONTEXT_RE.search(window):
                continue

            currency = _resolve_currency(
                symbol=match.groupdict().get("sym") or "",
                code=match.groupdict().get("code") or "",
            )
            if not currency:
                continue

            lo_val = _parse_numeric_amount(match.group("lo") or "")
            hi_val = _parse_numeric_amount(match.group("hi") or "") if match.group("hi") else None
            if lo_val is None:
                continue
            upper = max(lo_val, hi_val) if hi_val is not None else lo_val
            if upper <= 0:
                continue

            raw_period = (match.group("period") or "").strip().lower()
            has_explicit_period = bool(raw_period)

            # Skip fixed-price freelance project budgets unless an explicit recurring rate is stated.
            if not has_explicit_period and (
                is_freelance_gig or _FIXED_PROJECT_CONTEXT_RE.search(window)
            ):
                continue

            # In free-form prose, require an explicit time period to avoid mistaking non-salary figures.
            if not is_dedicated_field and not has_explicit_period:
                continue

            monthly = _convert_to_monthly(
                amount=upper,
                currency=currency,
                period=raw_period,
            )
            if monthly is not None:
                results.append((currency, monthly))

    return results


def _resolve_currency(*, symbol: str, code: str) -> str:
    upper_code = code.strip().upper().replace("ZŁ", "PLN").replace("ZL", "PLN")
    if upper_code in {"USD", "EUR", "PLN"}:
        return upper_code
    if upper_code == "$" or symbol == "$":
        return "USD"
    if upper_code == "€" or symbol == "€":
        return "EUR"
    return ""


def _parse_numeric_amount(raw: str) -> float | None:
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    multiplier = 1.0
    if cleaned.endswith("k"):
        multiplier = 1000.0
        cleaned = cleaned[:-1].strip()
    cleaned = cleaned.replace(",", "").replace(" ", "")
    try:
        return float(cleaned) * multiplier
    except ValueError:
        return None


def _convert_to_monthly(*, amount: float, currency: str, period: str) -> float | None:
    if any(tok in period for tok in ("/hr", "/hrs", "/hour", "/hours", "/h", "per hour", "a hour", "hourly", "/godz")):
        return amount * HOURS_PER_MONTH
    if any(tok in period for tok in ("/day", "/days", "/d", "per day", "a day", "daily")):
        return amount * DAYS_PER_MONTH
    if any(tok in period for tok in ("/week", "/weeks", "/wk", "per week", "weekly")):
        return amount * WEEKS_PER_MONTH
    if any(tok in period for tok in ("/year", "/years", "/yr", "/y", "per year", "annually", "annual", "p.a.", "per annum", "/rok", "rocznie")):
        return amount / MONTHS_PER_YEAR
    if any(tok in period for tok in ("/month", "/months", "/mo", "/mth", "per month", "monthly", "/mies", "/msc", "miesiecznie")):
        return amount

    # Dedicated compensation field without explicit unit: infer cleanly by magnitude.
    if currency == "PLN":
        if amount < 500:
            return amount * HOURS_PER_MONTH
        if amount >= 80_000:
            return amount / MONTHS_PER_YEAR
        if amount >= 3_000:
            return amount
        return None

    # USD / EUR without explicit period in dedicated compensation field.
    if amount < 250:
        return amount * HOURS_PER_MONTH
    if amount >= 25_000:
        return amount / MONTHS_PER_YEAR
    if amount >= 500:
        return amount
    return None


def _format_currency_amount(amount: float, currency: str) -> str:
    rounded = int(round(amount))
    if currency == "USD":
        return f"${rounded:,}"
    return f"{rounded:,} {currency}"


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
