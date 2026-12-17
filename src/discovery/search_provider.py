"""Skill-driven web search provider discovering SWE roles and freelance coding gigs."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

from src.discovery.base import DEFAULT_PER_PROVIDER_LIMIT, normalize_opportunity_url
from src.discovery.query_builder import SearchQuery, build_search_queries
from src.models import CandidateContext, Opportunity

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
ALLOWED_SEARCH_ENGINES: tuple[str, ...] = ("google", "brave", "duckduckgo")
DEFAULT_SEARCH_QUERY_DELAY_SECONDS = 3.5
_USER_AGENT = "job-hunter/1.0 (+https://localhost)"

_AD_REDIRECT_HOSTS: tuple[str, ...] = (
    "googleadservices.com",
    "doubleclick.net",
    "r.search.yahoo.com",
    "ads.linkedin.com",
)
_AD_REDIRECT_PATH_MARKERS: tuple[str, ...] = (
    "/aclick",
    "/aclk",
    "/y.js",
)


@dataclass(frozen=True)
class RawSearchHit:
    """Normalized single result returned by DuckDuckGo or Tavily search backends."""

    title: str
    url: str
    snippet: str


SearchBackend = Callable[[str, int, float], list[RawSearchHit]]


def is_noisy_search_url(url: str) -> bool:
    """Return True for ad redirects and generic search/aggregator index pages.

    Keeps individual job/gig posting URLs (e.g., Greenhouse, Lever, company careers,
    specific LinkedIn ``/jobs/view/`` or Indeed ``/viewjob`` links) while dropping
    click-tracker ads and generic search-result pages.
    """
    cleaned = url.strip()
    if not cleaned:
        return True

    parts = urlsplit(cleaned)
    host = parts.netloc.lower().removeprefix("www.")
    path = parts.path.lower()
    query = parts.query.lower()

    if not host:
        return True

    # 1. Explicit ad click/redirect domains and paths (e.g., bing.com/aclick, /aclick?).
    if any(host == domain or host.endswith(f".{domain}") for domain in _AD_REDIRECT_HOSTS):
        return True
    if any(marker in path for marker in _AD_REDIRECT_PATH_MARKERS):
        return True
    if host == "duckduckgo.com" and (path.startswith("/l/") or path == "/y.js"):
        return True

    # 2. Generic web search result pages.
    if host.endswith("google.com") and path.startswith("/search"):
        return True
    if host.endswith("bing.com") and (path.startswith("/search") or path.startswith("/jobs/search")):
        return True
    if host == "search.yahoo.com":
        return True
    if host == "duckduckgo.com" and path in {"", "/"} and "q=" in query:
        return True

    # 3. Generic aggregator search/directory pages rather than specific postings.
    if host == "indeed.com" or host.endswith(".indeed.com"):
        if path.startswith(("/q-", "/l-")):
            return True
        if path in {"/jobs", "/jobs/"} and "jk=" not in query:
            return True

    if host.endswith("linkedin.com") and path.startswith("/jobs/search"):
        return True

    if "glassdoor." in host and "-jobs-srch_" in path:
        return True

    if host.endswith("simplyhired.com") and path.startswith("/search"):
        return True

    if host.endswith("monster.com") and path.startswith("/jobs/search"):
        return True

    if host.endswith("jooble.org") and path.startswith("/jobs-"):
        return True

    if host.endswith("talent.com") and path in {"/jobs", "/jobs/"}:
        return True

    if host.endswith("ziprecruiter.com") and path.startswith("/jobs/"):
        return True

    return False


def search_with_tavily(
    query: str,
    max_results: int,
    timeout_seconds: float,
    *,
    api_key: str,
) -> list[RawSearchHit]:
    """Run a search query against the Tavily REST API using stdlib HTTP."""
    payload = json.dumps(
        {
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_raw_content": False,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        TAVILY_SEARCH_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        data = json.loads(response.read().decode("utf-8"))

    hits: list[RawSearchHit] = []
    for item in data.get("results", []):
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        snippet = str(item.get("content") or "").strip()
        title = str(item.get("title") or url).strip()
        if url and snippet:
            hits.append(RawSearchHit(title=title, url=url, snippet=snippet))
    return hits


def resolve_allowed_ddgs_engines(
    available_engines: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Restrict search backends strictly to Google, Brave, and DuckDuckGo.

    Excludes all other fallback backends (Yahoo, Startpage, Mojeek, Wikipedia,
    Grokipedia, and ddgs ``"auto"``). When ``available_engines`` is provided from
    the installed ``ddgs`` registry, returns the ordered intersection so ``ddgs``
    cannot silently fall back to ``"auto"``.
    """
    if available_engines is None:
        return ALLOWED_SEARCH_ENGINES

    available_set = {str(name).strip().lower() for name in available_engines if str(name).strip()}
    return tuple(engine for engine in ALLOWED_SEARCH_ENGINES if engine in available_set)


def search_with_ddgs(
    query: str,
    max_results: int,
    timeout_seconds: float,
) -> list[RawSearchHit]:
    """Run web search via ``ddgs`` restricted strictly to Google, Brave, and DuckDuckGo."""
    ddgs_cls = _import_ddgs_class()
    if ddgs_cls is None:
        raise RuntimeError(
            "DuckDuckGo search requires the 'ddgs' package (pip install -r requirements.txt) "
            "or a TAVILY_API_KEY in .env."
        )

    allowed_engines = resolve_allowed_ddgs_engines(_get_available_ddgs_text_engines())
    if not allowed_engines:
        raise RuntimeError(
            "None of the allowed search engines (google, brave, duckduckgo) are available "
            "in the installed ddgs package."
        )

    raw_results = _execute_ddgs_with_allowed_backends(
        ddgs_cls=ddgs_cls,
        query=query,
        max_results=max_results,
        timeout_seconds=timeout_seconds,
        allowed_engines=allowed_engines,
    )

    hits: list[RawSearchHit] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        url = str(item.get("href") or item.get("url") or "").strip()
        snippet = str(item.get("body") or item.get("snippet") or "").strip()
        title = str(item.get("title") or url).strip()
        if url and snippet:
            hits.append(RawSearchHit(title=title, url=url, snippet=snippet))
    return hits


def _execute_ddgs_with_allowed_backends(
    *,
    ddgs_cls,
    query: str,
    max_results: int,
    timeout_seconds: float,
    allowed_engines: tuple[str, ...],
) -> list[dict]:
    combined_backend = ",".join(allowed_engines)
    with ddgs_cls(timeout=int(timeout_seconds)) as ddgs:
        try:
            results = list(
                ddgs.text(query, max_results=max_results, backend=combined_backend) or []
            )
            if results:
                return results
        except Exception as exc:
            logger.debug(
                "Combined search backend '%s' failed for %r (%s); trying allowed engines individually.",
                combined_backend,
                query,
                exc,
            )

        # Graceful fallback strictly across the allowed engines (never 'auto').
        if len(allowed_engines) <= 1:
            return []

        last_exc: Exception | None = None
        for engine in allowed_engines:
            try:
                results = list(ddgs.text(query, max_results=max_results, backend=engine) or [])
                if results:
                    return results
            except Exception as exc:
                last_exc = exc
                logger.debug(
                    "Allowed search engine '%s' failed for %r: %s",
                    engine,
                    query,
                    exc,
                )

        if last_exc is not None:
            raise last_exc
        return []


def _get_available_ddgs_text_engines() -> tuple[str, ...] | None:
    try:
        from ddgs import engines

        text_engines = getattr(engines, "ENGINES", {}).get("text")
        if isinstance(text_engines, dict) and text_engines:
            return tuple(str(k).lower() for k in text_engines.keys())
    except Exception:
        return None
    return None


class WebSearchProvider:
    """Generates queries from candidate skills/services and discovers SWE + freelance listings."""

    def __init__(
        self,
        *,
        tavily_api_key: str = "",
        custom_queries: tuple[str, ...] = (),
        max_queries: int = 6,
        timeout_seconds: float = 15.0,
        query_delay_seconds: float = DEFAULT_SEARCH_QUERY_DELAY_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
        search_backend: SearchBackend | None = None,
    ) -> None:
        self._tavily_api_key = tavily_api_key.strip()
        self._custom_queries = custom_queries
        self._max_queries = max_queries
        self._timeout_seconds = timeout_seconds
        self._query_delay_seconds = max(0.0, query_delay_seconds)
        self._sleep_fn = sleep_fn
        self._search_backend = search_backend
        self._last_queries_run: list[str] = []

    @property
    def provider_name(self) -> str:
        return "web_search"

    @property
    def last_queries_run(self) -> tuple[str, ...]:
        """Return search queries executed in the most recent discovery call."""
        return tuple(self._last_queries_run)

    def discover(
        self,
        candidate_context: CandidateContext,
        *,
        limit: int = DEFAULT_PER_PROVIDER_LIMIT,
    ) -> list[Opportunity]:
        queries = build_search_queries(
            candidate_context,
            custom_queries=self._custom_queries,
            max_queries=self._max_queries,
        )
        return self.discover_with_queries(queries, limit=limit)

    def discover_with_queries(
        self,
        queries: Sequence[SearchQuery],
        *,
        limit: int = DEFAULT_PER_PROVIDER_LIMIT,
    ) -> list[Opportunity]:
        """Execute an explicit list of ``SearchQuery`` objects against allowed search engines."""
        if not queries:
            return []

        self._last_queries_run = [sq.query for sq in queries]
        backend = self._resolve_backend()
        per_query_limit = max(2, (limit + len(queries) - 1) // len(queries))
        # Over-fetch slightly so filtering out ad/search links does not starve real postings.
        raw_fetch_limit = per_query_limit + 2
        opportunities: list[Opportunity] = []
        seen_urls: set[str] = set()
        failed_queries = 0
        filtered_noisy = 0

        for query_idx, search_query in enumerate(queries):
            if len(opportunities) >= limit:
                break
            if query_idx > 0 and self._query_delay_seconds > 0:
                self._sleep_fn(self._query_delay_seconds)
            try:
                hits = backend(search_query.query, raw_fetch_limit, self._timeout_seconds)
            except Exception as exc:
                failed_queries += 1
                logger.warning(
                    "Web search query %r failed: %s",
                    search_query.query,
                    exc,
                )
                continue

            for hit in hits:
                if is_noisy_search_url(hit.url):
                    filtered_noisy += 1
                    logger.debug("Filtered noisy/ad search URL: %s", hit.url)
                    continue
                norm_url = normalize_opportunity_url(hit.url)
                if norm_url and norm_url in seen_urls:
                    continue
                if norm_url:
                    seen_urls.add(norm_url)
                domain = urlsplit(hit.url).netloc or "Web"
                opp_id = f"web_{hashlib.sha256((norm_url or hit.url).encode('utf-8')).hexdigest()[:12]}"
                opportunities.append(
                    Opportunity(
                        id=opp_id,
                        title=hit.title,
                        organization=domain,
                        apply_url=norm_url or hit.url,
                        opportunity_description=(
                            f"Discovered via query: {search_query.query}\n\n"
                            f"{hit.title}\n{hit.snippet}"
                        ),
                        opportunity_type_hint=search_query.opportunity_type_hint,
                        source_name=self.provider_name,
                        metadata={"search_query": search_query.query},
                    )
                )
                if len(opportunities) >= limit:
                    break

        if filtered_noisy:
            logger.info(
                "WebSearchProvider filtered %d ad/generic search URL(s).",
                filtered_noisy,
            )

        if not opportunities and failed_queries == len(queries):
            raise RuntimeError("All web search queries failed.")

        return opportunities[:limit]

    def _resolve_backend(self) -> SearchBackend:
        if self._search_backend is not None:
            return self._search_backend
        if self._tavily_api_key:
            api_key = self._tavily_api_key
            return lambda query, max_res, timeout: search_with_tavily(
                query,
                max_res,
                timeout,
                api_key=api_key,
            )
        return search_with_ddgs


def _import_ddgs_class():
    try:
        from ddgs import DDGS

        return DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS

            return DDGS
        except ImportError:
            return None
