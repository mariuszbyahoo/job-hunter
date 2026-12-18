"""Skill-driven web search provider discovering SWE roles and freelance coding gigs."""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import re
import time
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

from src.discovery.base import (
    DEFAULT_MAX_PAGES,
    DEFAULT_PER_PROVIDER_LIMIT,
    normalize_opportunity_url,
)
from src.discovery.query_builder import (
    SearchQuery,
    build_cee_pl_board_queries,
    build_search_queries,
)
from src.models import CandidateContext, Opportunity

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
ALLOWED_SEARCH_ENGINES: tuple[str, ...] = ("google", "brave", "duckduckgo")
DEFAULT_SEARCH_QUERY_DELAY_SECONDS = 3.5
DEFAULT_RESULTS_PER_PAGE = 10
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
# Search-result/category paths per job board; single postings use "/job/..." on these hosts.
_LISTING_PAGE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("totaljobs.com", re.compile(r"/jobs(?:/|$)")),
    ("builtin.com", re.compile(r"/jobs(?:/|$)")),
    ("virtualvocations.com", re.compile(r"/q-[^/]+-jobs\.html$|/jobs/q-")),
)


@dataclass(frozen=True)
class RawSearchHit:
    """Normalized single result returned by DuckDuckGo or Tavily search backends."""

    title: str
    url: str
    snippet: str


SearchBackend = Callable[[str, int, float], list[RawSearchHit]]


def is_job_board_listing_url(url: str) -> bool:
    """Return True when ``url`` is a known job board's multi-job results or category page."""
    try:
        parts = urlsplit(url.strip())
        host = (parts.hostname or "").removeprefix("www.")
    except ValueError:
        return False
    path = parts.path.lower()
    return any(
        (host == suffix or host.endswith(f".{suffix}")) and pattern.match(path) is not None
        for suffix, pattern in _LISTING_PAGE_RULES
    )


def is_noisy_search_url(url: str) -> bool:
    """Return True for ad redirects and generic search/aggregator index pages.

    Keeps individual job/gig posting URLs (e.g., Greenhouse, Lever, company careers,
    specific LinkedIn ``/jobs/view/`` or Indeed ``/viewjob`` links) while dropping
    click-tracker ads and generic search-result pages.
    """
    cleaned = url.strip()
    if not cleaned:
        return True

    try:
        parts = urlsplit(cleaned)
    except ValueError:
        return True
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

    return is_job_board_listing_url(cleaned)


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
    *,
    page: int = 1,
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
        page=page,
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
    page: int = 1,
) -> list[dict]:
    combined_backend = ",".join(allowed_engines)
    extra_kwargs: dict[str, int] = {"page": page} if page > 1 else {}

    with ddgs_cls(timeout=int(timeout_seconds)) as ddgs:
        try:
            results = list(
                ddgs.text(
                    query,
                    max_results=max_results,
                    backend=combined_backend,
                    **extra_kwargs,
                )
                or []
            )
            if results:
                return results
        except Exception as exc:
            logger.debug(
                "Combined search backend '%s' failed for %r page=%d (%s); trying allowed engines individually.",
                combined_backend,
                query,
                page,
                exc,
            )

        # Graceful fallback strictly across the allowed engines (never 'auto').
        if len(allowed_engines) <= 1:
            return []

        last_exc: Exception | None = None
        for engine in allowed_engines:
            try:
                results = list(
                    ddgs.text(
                        query,
                        max_results=max_results,
                        backend=engine,
                        **extra_kwargs,
                    )
                    or []
                )
                if results:
                    return results
            except Exception as exc:
                last_exc = exc
                logger.debug(
                    "Allowed search engine '%s' failed for %r page=%d: %s",
                    engine,
                    query,
                    page,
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
        max_pages: int = DEFAULT_MAX_PAGES,
        timeout_seconds: float = 15.0,
        query_delay_seconds: float = DEFAULT_SEARCH_QUERY_DELAY_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
        search_backend: SearchBackend | None = None,
    ) -> None:
        self._tavily_api_key = tavily_api_key.strip()
        self._custom_queries = custom_queries
        self._max_queries = max_queries
        self._max_pages = max(1, max_pages)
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
        if not self._custom_queries and self._max_queries >= 6:
            cee_queries = build_cee_pl_board_queries(candidate_context)
            seen_q = {sq.query for sq in queries}
            for cee_sq in cee_queries:
                if cee_sq.query not in seen_q:
                    seen_q.add(cee_sq.query)
                    queries.append(cee_sq)
        return self.discover_with_queries(queries, limit=limit)

    def discover_with_queries(
        self,
        queries: Sequence[SearchQuery],
        *,
        limit: int = DEFAULT_PER_PROVIDER_LIMIT,
    ) -> list[Opportunity]:
        """Execute ``SearchQuery`` objects with multi-page depth and pacing across allowed engines."""
        if not queries:
            return []

        self._last_queries_run = [sq.query for sq in queries]
        backend = self._resolve_backend()
        supports_page = _backend_supports_page(backend)
        base_per_query = max(2, (limit + len(queries) - 1) // len(queries))
        scaled_per_query = max(base_per_query, DEFAULT_RESULTS_PER_PAGE * self._max_pages)
        # Over-fetch slightly so filtering out ad/search links does not starve real postings.
        per_call_limit = (
            max(DEFAULT_RESULTS_PER_PAGE, base_per_query) + 2
            if supports_page
            else scaled_per_query + 2
        )
        pages_per_query = self._max_pages if supports_page else 1

        opportunities: list[Opportunity] = []
        seen_urls: set[str] = set()
        failed_queries = 0
        filtered_noisy = 0
        requests_made = 0

        for search_query in queries:
            if len(opportunities) >= limit:
                break

            query_failed_all_pages = True
            for page_num in range(1, pages_per_query + 1):
                if len(opportunities) >= limit:
                    break
                if requests_made > 0 and self._query_delay_seconds > 0:
                    self._sleep_fn(self._query_delay_seconds)
                requests_made += 1

                try:
                    if supports_page:
                        hits = backend(
                            search_query.query,
                            per_call_limit,
                            self._timeout_seconds,
                            page=page_num,  # type: ignore[call-arg]
                        )
                    else:
                        hits = backend(search_query.query, per_call_limit, self._timeout_seconds)
                except Exception as exc:
                    logger.warning(
                        "Web search query %r (page %d) failed: %s",
                        search_query.query,
                        page_num,
                        exc,
                    )
                    break

                query_failed_all_pages = False
                if not hits:
                    break

                new_urls_on_page = 0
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
                        new_urls_on_page += 1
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
                            metadata={"search_query": search_query.query, "page": page_num},
                        )
                    )
                    if len(opportunities) >= limit:
                        break

                if new_urls_on_page == 0:
                    break

            if query_failed_all_pages:
                failed_queries += 1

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


def _backend_supports_page(backend: SearchBackend) -> bool:
    """Return True if ``backend`` accepts a ``page`` keyword argument."""
    try:
        params = inspect.signature(backend).parameters
        return "page" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        return False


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
