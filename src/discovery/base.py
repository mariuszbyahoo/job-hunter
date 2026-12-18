"""Core contracts and configuration models for autonomous opportunity discovery."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from src.models import CandidateContext, Opportunity

DEFAULT_MAX_RESULTS = 15
DEFAULT_PER_PROVIDER_LIMIT = 15
DEFAULT_MAX_PAGES = 3
DEFAULT_REMOTIVE_CATEGORY = "software-dev,product,devops-sysadmin,data"
DEFAULT_PROVIDERS: tuple[str, ...] = (
    "remotive",
    "arbeitnow",
    "weworkremotely",
    "web_search",
)

_TRACKING_QUERY_PREFIXES: tuple[str, ...] = (
    "utm_",
    "ref",
    "source",
    "src",
    "trk",
    "gh_src",
    "lever-source",
    "fbclid",
    "gclid",
    "mc_",
    "via",
    "campaign",
    "medium",
)


class OpportunityProvider(Protocol):
    """Contract implemented by all autonomous web job/gig discovery providers.

    Providers return normalized ``Opportunity`` items with full descriptions and
    should never reject listings by title alone.
    """

    @property
    def provider_name(self) -> str:
        """Unique human-readable identifier for logging and CLI selection."""

    def discover(
        self,
        candidate_context: CandidateContext,
        *,
        limit: int = DEFAULT_PER_PROVIDER_LIMIT,
    ) -> list[Opportunity]:
        """Fetch candidate-relevant opportunities from this web source."""


@dataclass(frozen=True)
class DiscoveryConfig:
    """Settings controlling which autonomous providers run and how results are bounded."""

    enabled_providers: tuple[str, ...] = DEFAULT_PROVIDERS
    max_results: int = DEFAULT_MAX_RESULTS
    per_provider_limit: int = DEFAULT_PER_PROVIDER_LIMIT
    max_pages: int = DEFAULT_MAX_PAGES
    ignore_seen: bool = False
    extra_rss_feeds: tuple[str, ...] = ()
    custom_queries: tuple[str, ...] = ()
    remotive_category: str = DEFAULT_REMOTIVE_CATEGORY
    tavily_api_key: str = ""
    http_timeout_seconds: float = 15.0

    def __post_init__(self) -> None:
        if self.max_results < 1:
            raise ValueError(f"max_results must be at least 1, got {self.max_results}.")
        if self.per_provider_limit < 1:
            raise ValueError(
                f"per_provider_limit must be at least 1, got {self.per_provider_limit}."
            )
        if self.max_pages < 1:
            raise ValueError(f"max_pages must be at least 1, got {self.max_pages}.")


@dataclass(frozen=True)
class DiscoveryResult:
    """Outcome of a multi-provider autonomous discovery run."""

    opportunities: list[Opportunity] = field(default_factory=list)
    provider_counts: dict[str, int] = field(default_factory=dict)
    provider_errors: dict[str, str] = field(default_factory=dict)
    duplicate_count: int = 0
    skipped_seen_count: int = 0
    blocked_count: int = 0


def is_blocked_domain(url: str, blocked: Iterable[str]) -> bool:
    """Return True when the host of ``url`` equals, or is a subdomain of, a blocked domain."""
    try:
        host = (urlsplit(url.strip()).hostname or "").removeprefix("www.")
    except ValueError:
        return False
    if not host:
        return False
    for entry in blocked:
        domain = entry.strip().lower().removeprefix("www.")
        if domain and (host == domain or host.endswith(f".{domain}")):
            return True
    return False


def normalize_opportunity_url(raw_url: str) -> str:
    """Normalize a listing URL for reliable cross-provider deduplication.

    Lowercases scheme and host, strips leading ``www.``, removes tracking query
    parameters (``utm_*``, ``ref``, ``source``, etc.), drops fragments, and
    strips trailing slashes.
    """
    cleaned = raw_url.strip()
    if not cleaned:
        return ""
    parts = urlsplit(cleaned)
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower().removeprefix("www.")
    path = parts.path.rstrip("/") or "/"
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if not k.lower().startswith(_TRACKING_QUERY_PREFIXES)
    ]
    query = urlencode(sorted(filtered_query))
    return urlunsplit((scheme, netloc, path, query, ""))
