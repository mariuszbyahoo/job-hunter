"""Zero-login public job API and RSS feed providers for autonomous discovery."""

from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import time
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any
from urllib.parse import urlencode

from src.discovery.base import (
    DEFAULT_MAX_PAGES,
    DEFAULT_PER_PROVIDER_LIMIT,
    DEFAULT_REMOTIVE_CATEGORY,
    normalize_opportunity_url,
)
from src.models import CandidateContext, Opportunity, OpportunityTypeHint
from src.sources import FeedOpportunitySource, OpportunitySourceError

logger = logging.getLogger(__name__)

REMOTIVE_API_URL = "https://remotive.com/api/remote-jobs"
ARBEITNOW_API_URL = "https://www.arbeitnow.com/api/job-board-api"
DEFAULT_ARBEITNOW_PAGE_DELAY_SECONDS = 1.0
DEFAULT_WWR_RSS_FEEDS: tuple[str, ...] = (
    "https://weworkremotely.com/categories/remote-programming-jobs.rss",
    "https://weworkremotely.com/categories/remote-back-end-programming-jobs.rss",
    "https://weworkremotely.com/categories/remote-full-stack-programming-jobs.rss",
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_USER_AGENT = "job-hunter/1.0 (+https://localhost)"

# Explicit non-IT department tags used to conservatively drop unrelated listings (e.g. Customer Service).
_NON_IT_DEPARTMENT_TAGS: frozenset[str] = frozenset(
    {
        "customer service",
        "customer support",
        "sales",
        "business development",
        "human resources",
        "hr",
        "recruiting",
        "accounting",
        "finance",
        "legal",
        "marketing",
        "office management",
        "administration",
        "hospitality",
        "retail",
    }
)

JsonFetcher = Callable[[str, float], Any]


def matches_remotive_category(raw_category: str, requested_category: str) -> bool:
    """Return True when a Remotive item's category metadata matches the requested slug.

    Items with empty/missing category metadata are allowed through so partial payloads
    still proceed to full-description evaluation.
    """
    cleaned_raw = raw_category.strip().lower()
    cleaned_req = requested_category.strip().lower()
    if not cleaned_raw or not cleaned_req:
        return True

    if cleaned_raw == cleaned_req or cleaned_raw.replace(" ", "-") == cleaned_req:
        return True

    # Match slug tokens (e.g. 'software-dev' matches 'Software Development').
    req_tokens = [tok for tok in re.split(r"[-_/&\s]+", cleaned_req) if len(tok) >= 3]
    if req_tokens and all(tok in cleaned_raw for tok in req_tokens):
        return True
    return False


def is_strictly_non_tech_tags(tags: Sequence[str]) -> bool:
    """Return True only when tags are present and EVERY tag is a known non-IT department."""
    normalized = [tag.strip().lower() for tag in tags if tag.strip()]
    if not normalized:
        return False
    return all(tag in _NON_IT_DEPARTMENT_TAGS for tag in normalized)


def fetch_json_url(url: str, timeout_seconds: float) -> Any:
    """Fetch and parse a JSON payload over HTTP(S) using the standard library."""
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": _USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        return json.loads(response.read().decode("utf-8"))


class RemotiveProvider:
    """Discovers remote engineering and IT-adjacent roles via the public Remotive API.

    Accepts a single category slug or comma-separated list (default:
    ``software-dev,product,devops-sysadmin,data``).
    """

    def __init__(
        self,
        *,
        category: str = DEFAULT_REMOTIVE_CATEGORY,
        timeout_seconds: float = 15.0,
        json_fetcher: JsonFetcher = fetch_json_url,
    ) -> None:
        self._categories = _parse_category_list(category)
        self._timeout_seconds = timeout_seconds
        self._json_fetcher = json_fetcher

    @property
    def provider_name(self) -> str:
        return "remotive"

    def discover(
        self,
        candidate_context: CandidateContext,
        *,
        limit: int = DEFAULT_PER_PROVIDER_LIMIT,
    ) -> list[Opportunity]:
        del candidate_context  # Remotive returns full descriptions; Gemini evaluates full content.
        categories = self._categories or ("",)
        per_cat_limit = max(2, (limit + len(categories) - 1) // len(categories))

        results: list[Opportunity] = []
        seen_urls: set[str] = set()
        errors: list[str] = []

        for cat in categories:
            if len(results) >= limit:
                break
            query_params: dict[str, Any] = {"limit": per_cat_limit if len(categories) > 1 else max(1, limit)}
            if cat:
                query_params["category"] = cat
            url = f"{REMOTIVE_API_URL}?{urlencode(query_params)}"
            try:
                payload = self._json_fetcher(url, self._timeout_seconds)
            except Exception as exc:
                logger.warning("Remotive category '%s' fetch failed: %s", cat or "all", exc)
                errors.append(str(exc))
                continue

            raw_jobs = payload.get("jobs", []) if isinstance(payload, dict) else []
            cat_count = 0
            for raw in raw_jobs:
                if len(results) >= limit or (len(categories) > 1 and cat_count >= per_cat_limit):
                    break
                if not isinstance(raw, dict):
                    continue
                raw_category = str(raw.get("category") or "")
                if cat and not matches_remotive_category(raw_category, cat):
                    logger.debug(
                        "Skipping Remotive job in non-matching category %r (requested %r).",
                        raw_category,
                        cat,
                    )
                    continue
                apply_url = str(raw.get("url") or "").strip()
                description = _clean_html(str(raw.get("description") or ""))
                if not apply_url or not description:
                    continue
                norm_url = normalize_opportunity_url(apply_url)
                if norm_url and norm_url in seen_urls:
                    continue
                if norm_url:
                    seen_urls.add(norm_url)

                title = str(raw.get("title") or "Untitled Role").strip()
                company = str(raw.get("company_name") or "Unknown").strip()
                job_type = str(raw.get("job_type") or "").strip()
                type_hint: OpportunityTypeHint = (
                    "freelance_gig"
                    if any(token in job_type.lower() for token in ("freelance", "contract"))
                    else "software_engineer"
                )
                raw_tags = raw.get("tags") or []
                requirements = (
                    tuple(str(tag).strip() for tag in raw_tags if str(tag).strip())
                    if isinstance(raw_tags, list)
                    else ()
                )
                opp_id = f"remotive_{raw.get('id') or _stable_hash(apply_url)}"
                results.append(
                    Opportunity(
                        id=opp_id,
                        title=title,
                        organization=company,
                        apply_url=norm_url or apply_url,
                        opportunity_description=description,
                        opportunity_type_hint=type_hint,
                        compensation=str(raw.get("salary") or "").strip(),
                        location=str(raw.get("candidate_required_location") or "Remote").strip(),
                        engagement_model=job_type,
                        source_name=self.provider_name,
                        requirements=requirements,
                    )
                )
                cat_count += 1

        if not results and errors:
            raise RuntimeError(f"All Remotive category requests failed: {'; '.join(errors)}")
        return results[:limit]


class ArbeitnowProvider:
    """Discovers European and remote software engineering roles via the paginated Arbeitnow API."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 15.0,
        max_pages: int = DEFAULT_MAX_PAGES,
        page_delay_seconds: float = DEFAULT_ARBEITNOW_PAGE_DELAY_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
        json_fetcher: JsonFetcher = fetch_json_url,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._max_pages = max(1, max_pages)
        self._page_delay_seconds = max(0.0, page_delay_seconds)
        self._sleep_fn = sleep_fn
        self._json_fetcher = json_fetcher

    @property
    def provider_name(self) -> str:
        return "arbeitnow"

    def discover(
        self,
        candidate_context: CandidateContext,
        *,
        limit: int = DEFAULT_PER_PROVIDER_LIMIT,
    ) -> list[Opportunity]:
        del candidate_context
        results: list[Opportunity] = []
        seen_urls: set[str] = set()

        for page_num in range(1, self._max_pages + 1):
            if len(results) >= limit:
                break
            if page_num > 1 and self._page_delay_seconds > 0:
                self._sleep_fn(self._page_delay_seconds)

            url = f"{ARBEITNOW_API_URL}?page={page_num}"
            try:
                payload = self._json_fetcher(url, self._timeout_seconds)
            except Exception as exc:
                if page_num == 1:
                    raise
                logger.warning("Arbeitnow page %d fetch failed; stopping pagination: %s", page_num, exc)
                break

            raw_jobs = payload.get("data", []) if isinstance(payload, dict) else []
            if not raw_jobs:
                break

            new_urls_on_page = 0
            for raw in raw_jobs:
                if len(results) >= limit:
                    break
                if not isinstance(raw, dict):
                    continue
                apply_url = str(raw.get("url") or "").strip()
                norm_url = normalize_opportunity_url(apply_url)
                if norm_url and norm_url in seen_urls:
                    continue
                if norm_url:
                    seen_urls.add(norm_url)
                    new_urls_on_page += 1

                raw_tags = raw.get("tags") or []
                requirements = (
                    tuple(str(tag).strip() for tag in raw_tags if str(tag).strip())
                    if isinstance(raw_tags, list)
                    else ()
                )
                if is_strictly_non_tech_tags(requirements):
                    logger.debug(
                        "Skipping Arbeitnow non-IT listing with tags=%s (%r).",
                        requirements,
                        raw.get("title"),
                    )
                    continue
                description = _clean_html(str(raw.get("description") or ""))
                if not apply_url or not description:
                    continue

                title = str(raw.get("title") or "Untitled Role").strip()
                company = str(raw.get("company_name") or "Unknown").strip()
                location = str(raw.get("location") or "").strip()
                if raw.get("remote") and "remote" not in location.lower():
                    location = f"{location} (Remote)".strip() if location else "Remote"

                raw_job_types = raw.get("job_types") or []
                engagement = (
                    ", ".join(str(x).strip() for x in raw_job_types if str(x).strip())
                    if isinstance(raw_job_types, list)
                    else ""
                )
                type_hint: OpportunityTypeHint = (
                    "freelance_gig"
                    if any(token in engagement.lower() for token in ("freelance", "contract"))
                    else "software_engineer"
                )
                slug = str(raw.get("slug") or _stable_hash(apply_url)).strip()
                results.append(
                    Opportunity(
                        id=f"arbeitnow_{slug}",
                        title=title,
                        organization=company,
                        apply_url=norm_url or apply_url,
                        opportunity_description=description,
                        opportunity_type_hint=type_hint,
                        location=location,
                        engagement_model=engagement,
                        source_name=self.provider_name,
                        requirements=requirements,
                    )
                )

            if new_urls_on_page == 0:
                break

        return results[:limit]


class WeWorkRemotelyProvider:
    """Discovers remote engineering roles from We Work Remotely and optional custom RSS feeds."""

    def __init__(
        self,
        *,
        feed_urls: Sequence[str] = DEFAULT_WWR_RSS_FEEDS,
        extra_feed_urls: Sequence[str] = (),
        timeout_seconds: float = 15.0,
        feed_source_factory: Callable[[str, str, float], FeedOpportunitySource] | None = None,
    ) -> None:
        combined: list[str] = []
        seen: set[str] = set()
        for url in (*feed_urls, *extra_feed_urls):
            cleaned = url.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                combined.append(cleaned)
        self._feed_urls = tuple(combined)
        self._timeout_seconds = timeout_seconds
        self._feed_source_factory = feed_source_factory or _default_feed_source

    @property
    def provider_name(self) -> str:
        return "weworkremotely"

    def discover(
        self,
        candidate_context: CandidateContext,
        *,
        limit: int = DEFAULT_PER_PROVIDER_LIMIT,
    ) -> list[Opportunity]:
        del candidate_context
        collected: list[Opportunity] = []
        seen_urls: set[str] = set()
        errors: list[str] = []

        for idx, feed_url in enumerate(self._feed_urls, start=1):
            if len(collected) >= limit:
                break
            source = self._feed_source_factory(
                feed_url,
                f"{self.provider_name}_{idx}",
                self._timeout_seconds,
            )
            try:
                items = source.fetch()
            except OpportunitySourceError as exc:
                logger.warning("RSS feed '%s' failed: %s", feed_url, exc)
                errors.append(str(exc))
                continue

            for item in items:
                norm_url = normalize_opportunity_url(item.apply_url)
                if norm_url and norm_url in seen_urls:
                    continue
                if norm_url:
                    seen_urls.add(norm_url)

                title, organization = _split_wwr_title(item.title, item.organization)
                collected.append(
                    Opportunity(
                        id=item.id,
                        title=title,
                        organization=organization,
                        apply_url=norm_url or item.apply_url,
                        opportunity_description=item.opportunity_description,
                        opportunity_type_hint="software_engineer",
                        location=item.location or "Remote",
                        source_name=self.provider_name,
                    )
                )
                if len(collected) >= limit:
                    break

        if not collected and errors:
            raise RuntimeError(f"All RSS feeds failed: {'; '.join(errors)}")
        return collected[:limit]


def _parse_category_list(raw_category: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in raw_category.split(",") if part.strip())


def _split_wwr_title(raw_title: str, raw_org: str) -> tuple[str, str]:
    """Extract ``(title, organization)`` from WWR's ``'Company: Role Title'`` RSS format."""
    if raw_org and raw_org.lower() != "unknown":
        return raw_title, raw_org
    if ":" in raw_title:
        org_part, title_part = raw_title.split(":", 1)
        org_clean = org_part.strip()
        title_clean = title_part.strip()
        if org_clean and title_clean:
            return title_clean, org_clean
    return raw_title, raw_org


def _default_feed_source(
    feed_url: str,
    source_name: str,
    timeout_seconds: float,
) -> FeedOpportunitySource:
    return FeedOpportunitySource(
        feed_url,
        source_name=source_name,
        default_type_hint="software_engineer",
        timeout_seconds=timeout_seconds,
    )


def _clean_html(raw: str) -> str:
    unescaped = html.unescape(raw)
    without_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", without_tags).strip()


def _stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
