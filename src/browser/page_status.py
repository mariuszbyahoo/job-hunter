"""Detects expired, removed, or 404/410 job-listing pages before calling FormPlanner."""

from __future__ import annotations

import html
import re
import unicodedata
from urllib.parse import parse_qsl, urlsplit

from src.discovery.base import normalize_opportunity_url
from src.discovery.search_provider import is_job_board_listing_url
from src.prefilter import US_WORK_AUTH_RESTRICTION_PATTERNS

DEAD_HTTP_STATUS_CODES: frozenset[int] = frozenset({404, 410})

_EXPIRED_ENGLISH_PHRASES: tuple[str, ...] = (
    "page not found",
    "this page doesn't exist",
    "this page does not exist",
    "job not found",
    "no longer listed",
    "no longer available",
    "no longer accepting applications",
    "position has been filled",
    "job has expired",
    "listing has expired",
    "role has been closed",
    "job is no longer active",
    "position is closed",
    # Leading "this" is deliberate: bare "job was removed" matches engineering text
    # such as "no job was removed from the queue".
    "this job was removed",
    "this job has been removed",
    "this position was removed",
    "this position has been removed",
    "this listing was removed",
    "this listing has been removed",
    "this posting was removed",
    "this posting has been removed",
)

# Normalized ASCII forms (Polish diacritics and 'ł' are folded by normalize_page_text).
_EXPIRED_POLISH_PHRASES: tuple[str, ...] = (
    "nie znaleziono strony",
    "strona nie istnieje",
    "ogloszenie wygaslo",
    "oferta wygasla",
    "oferta nieaktualna",
    "rekrutacja zakonczona",
    "nie jest juz dostepne",
    "nie jest juz dostepna",
    "oferta zostala usunieta",
    "ogloszenie zostalo usuniete",
)

_ALL_EXPIRED_PHRASES: tuple[str, ...] = (
    _EXPIRED_ENGLISH_PHRASES + _EXPIRED_POLISH_PHRASES
)

_STANDALONE_404_RE = re.compile(r"(?:^|\b)404(?:\b|$)")
_HEADING_404_HTML_RE = re.compile(r"<h[12]\b[^>]*>\s*(?:error\s+)?404\s*</h[12]>", re.IGNORECASE)
_BODY_404_NOT_FOUND_RE = re.compile(
    r"\b(?:404\s+(?:not\s+found|page\s+not\s+found)|(?:error|blad)\s+404)\b"
)
_SCRIPT_STYLE_RE = re.compile(r"<(?:script|style)\b[^>]*>.*?</(?:script|style)>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

# The token must end its path segment, so "/js/js_login.aspx" matches but "/blog/login-tips" does not.
_LOGIN_PATH_RE = re.compile(
    r"(?:^|[/_\-.])(?:log-?in|sign-?in)(?:\.[a-z0-9]+)?(?:/|$)", re.IGNORECASE
)
_SIGNUP_PATH_RE = re.compile(
    r"(?:^|[/_\-.])(?:sign-?up|register|create-?account)(?:\.[a-z0-9]+)?(?:/|$)", re.IGNORECASE
)
_LOGIN_PHRASES: tuple[str, ...] = ("sign in", "log in", "zaloguj", "logowanie")


def normalize_page_text(text: str) -> str:
    """Fold Unicode diacritics (including Polish ł), typographic quotes, case, and whitespace."""
    lowered = (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("ł", "l")
        .replace("Ł", "l")
        .lower()
    )
    decomposed = unicodedata.normalize("NFKD", lowered)
    ascii_folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(ascii_folded.split())


def extract_visible_body_text(page: object) -> str:
    """Read visible body text from a Playwright page, falling back to stripped HTML."""
    locator_fn = getattr(page, "locator", None)
    if callable(locator_fn):
        try:
            body_loc = locator_fn("body")
            inner_text_fn = getattr(body_loc, "inner_text", None)
            if callable(inner_text_fn):
                raw_text = str(inner_text_fn() or "")
                if raw_text.strip():
                    return raw_text
        except Exception:
            pass

    content_fn = getattr(page, "content", None)
    if callable(content_fn):
        try:
            raw_html = str(content_fn() or "")
        except Exception:
            return ""
        stripped = _SCRIPT_STYLE_RE.sub(" ", raw_html)
        stripped = _HTML_TAG_RE.sub(" ", stripped)
        return html.unescape(stripped)

    return ""


def _read_raw_html(page: object) -> str:
    content_fn = getattr(page, "content", None)
    if callable(content_fn):
        try:
            return str(content_fn() or "")
        except Exception:
            return ""
    return ""


def detect_expired_or_missing_listing(
    page: object,
    *,
    response: object | None = None,
) -> str | None:
    """Return a concise reason if ``page``/``response`` indicates a dead, 404/410, or expired job.

    Returns ``None`` for normal active job listings while avoiding false positives on
    engineering job descriptions that merely mention HTTP 404 status codes.
    """
    status_code = getattr(response, "status", None) if response is not None else None
    if isinstance(status_code, int) and status_code in DEAD_HTTP_STATUS_CODES:
        detail = "page not found" if status_code == 404 else "listing removed/gone"
        return f"HTTP {status_code} ({detail})"

    title_raw = ""
    title_fn = getattr(page, "title", None)
    if callable(title_fn):
        try:
            title_raw = str(title_fn() or "")
        except Exception:
            title_raw = ""

    body_raw = extract_visible_body_text(page)
    norm_title = normalize_page_text(title_raw)
    norm_body = normalize_page_text(body_raw)
    combined = f"{norm_title} {norm_body}".strip()

    for phrase in _ALL_EXPIRED_PHRASES:
        if phrase in combined:
            return f"expired/not-found page text matched {phrase!r}"

    # Match standalone '404' only in page title, explicit <h1>/<h2> heading, explicit
    # 'error 404' / '404 not found' phrasing, or at the start of a short error body.
    if norm_title and _STANDALONE_404_RE.search(norm_title):
        return f"standalone 404 detected in page title ({title_raw.strip()!r})"

    raw_html = _read_raw_html(page)
    if raw_html and _HEADING_404_HTML_RE.search(raw_html):
        return "standalone 404 heading detected on page"

    if norm_body and _BODY_404_NOT_FOUND_RE.search(norm_body):
        return "explicit 404 error wording detected on page"

    if norm_body and len(norm_body) <= 400 and re.match(r"^404(?:\b|$)", norm_body):
        return "short 404 error page detected"

    return None


def detect_us_only_restriction(page: object) -> str | None:
    """Return a concise reason if ``page`` visible body text shows US-only/W2-only/no-sponsorship rules."""
    if page is None:
        return None
    body_raw = extract_visible_body_text(page)
    norm_body = normalize_page_text(body_raw)
    if not norm_body:
        return None
    for pattern in US_WORK_AUTH_RESTRICTION_PATTERNS:
        match = pattern.search(norm_body)
        if match is not None:
            return f"US-only/work-authorization restriction matched ({match.group(0)!r})"
    return None


_SHALLOW_LIST_PATHS: frozenset[str] = frozenset(
    {"", "/jobs", "/careers", "/search", "/remote-jobs"}
)
_JOB_ID_RE = re.compile(r"\d{4,}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)


def detect_redirect_to_listing(*, apply_url: str, final_url: str) -> str | None:
    """Return a reason if a job URL ended on a list or home page, which means it was removed.

    Embedded postings that keep the job ID in the query (``/careers?gh_jid=<id>``) are not
    treated as list pages.
    """
    try:
        if normalize_opportunity_url(apply_url) == normalize_opportunity_url(final_url):
            return None
        apply_parts, final_parts = urlsplit(apply_url.strip()), urlsplit(final_url.strip())
        if not apply_parts.hostname or not final_parts.hostname:
            return None
    except ValueError:
        return None

    apply_path = apply_parts.path.rstrip("/").lower()
    final_path = final_parts.path.rstrip("/").lower()
    if final_path == apply_path:
        return None
    if any(
        _JOB_ID_RE.fullmatch(value) and value.lower() in apply_path
        for _key, value in parse_qsl(final_parts.query)
    ):
        return None

    is_top_level_ancestor = final_path.count("/") <= 1 and apply_path.startswith(f"{final_path}/")
    if (
        final_path in _SHALLOW_LIST_PATHS
        or is_top_level_ancestor
        or is_job_board_listing_url(final_url)
    ):
        return f"redirected to listing ({final_parts.path or '/'})"
    return None


def is_signup_url(url: str) -> bool:
    """Return True when the URL path ends a segment with a signup token and is not a login page."""
    try:
        path = urlsplit(url).path
    except ValueError:
        return False
    return _SIGNUP_PATH_RE.search(path) is not None and _LOGIN_PATH_RE.search(path) is None


def detect_login_wall(page: object, *, original_url: str) -> str | None:
    """Return a concise reason if ``page`` is a login or signup page instead of the listing.

    Matches a login or signup token in the final URL path, or a visible password field together with
    sign-in wording. Page errors count as no detection.
    """
    if page is None:
        return None
    try:
        page_url = str(page.url or "")  # type: ignore[attr-defined]
        path = urlsplit(page_url).path
        is_signup = is_signup_url(page_url)
        if is_signup or _LOGIN_PATH_RE.search(path):
            origin = "" if page_url == original_url else ", redirected from the listing"
            return f"{'signup' if is_signup else 'login'} page URL ({path}{origin})"

        if page.locator("input[type=password]:visible").count() == 0:  # type: ignore[attr-defined]
            return None
        text = normalize_page_text(f"{page.title()} {extract_visible_body_text(page)}")  # type: ignore[attr-defined]
    except Exception:
        return None
    for phrase in _LOGIN_PHRASES:
        if phrase in text:
            return f"password form with login wording ({phrase!r})"
    return None


_SEE_ALL_REMOTE_RE = re.compile(r"see all remote locations", re.IGNORECASE)


def expand_remote_location_restrictions(page: object) -> bool:
    """Click collapsed 'See all remote locations' toggle on arc.dev or restricted pages."""
    if page is None:
        return False
    page_url = str(getattr(page, "url", "") or "").lower()
    norm_body = normalize_page_text(extract_visible_body_text(page))
    if (
        "arc.dev" not in page_url
        and "remote restrictions apply" not in norm_body
        and "see all remote locations" not in norm_body
    ):
        return False

    candidates = []
    for method_name, kwargs in (
        ("get_by_role", {"name": _SEE_ALL_REMOTE_RE}),
        ("get_by_text", {"name": _SEE_ALL_REMOTE_RE}),
    ):
        fn = getattr(page, method_name, None)
        if callable(fn):
            try:
                loc = fn("button", **kwargs) if method_name == "get_by_role" else fn(_SEE_ALL_REMOTE_RE)
                candidates.append(loc)
            except Exception:
                continue

    for loc in candidates:
        try:
            if loc.count() == 0:
                continue
            first = loc.first
            if not first.is_visible():
                continue
            if first.get_attribute("aria-expanded") == "true":
                return False
            first.click()
            wait_fn = getattr(page, "wait_for_timeout", None)
            if callable(wait_fn):
                wait_fn(400)
            return True
        except Exception:
            continue
    return False
