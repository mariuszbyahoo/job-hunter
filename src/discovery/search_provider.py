"""Skill-driven web search provider discovering SWE roles and freelance coding gigs."""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

from src.discovery.base import DEFAULT_PER_PROVIDER_LIMIT
from src.discovery.query_builder import build_search_queries
from src.models import CandidateContext, Opportunity

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
_USER_AGENT = "job-hunter/1.0 (+https://localhost)"


@dataclass(frozen=True)
class RawSearchHit:
    """Normalized single result returned by DuckDuckGo or Tavily search backends."""

    title: str
    url: str
    snippet: str


SearchBackend = Callable[[str, int, float], list[RawSearchHit]]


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


def search_with_ddgs(
    query: str,
    max_results: int,
    timeout_seconds: float,
) -> list[RawSearchHit]:
    """Run a free web search via ``ddgs`` (or legacy ``duckduckgo_search``)."""
    ddgs_cls = _import_ddgs_class()
    if ddgs_cls is None:
        raise RuntimeError(
            "DuckDuckGo search requires the 'ddgs' package (pip install -r requirements.txt) "
            "or a TAVILY_API_KEY in .env."
        )

    hits: list[RawSearchHit] = []
    with ddgs_cls(timeout=int(timeout_seconds)) as ddgs:
        raw_results = list(ddgs.text(query, max_results=max_results) or [])

    for item in raw_results:
        if not isinstance(item, dict):
            continue
        url = str(item.get("href") or item.get("url") or "").strip()
        snippet = str(item.get("body") or item.get("snippet") or "").strip()
        title = str(item.get("title") or url).strip()
        if url and snippet:
            hits.append(RawSearchHit(title=title, url=url, snippet=snippet))
    return hits


class WebSearchProvider:
    """Generates queries from candidate skills/services and discovers SWE + freelance listings."""

    def __init__(
        self,
        *,
        tavily_api_key: str = "",
        custom_queries: tuple[str, ...] = (),
        max_queries: int = 6,
        timeout_seconds: float = 15.0,
        search_backend: SearchBackend | None = None,
    ) -> None:
        self._tavily_api_key = tavily_api_key.strip()
        self._custom_queries = custom_queries
        self._max_queries = max_queries
        self._timeout_seconds = timeout_seconds
        self._search_backend = search_backend

    @property
    def provider_name(self) -> str:
        return "web_search"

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
        if not queries:
            return []

        backend = self._resolve_backend()
        per_query_limit = max(2, (limit + len(queries) - 1) // len(queries))
        opportunities: list[Opportunity] = []
        failed_queries = 0

        for search_query in queries:
            if len(opportunities) >= limit:
                break
            try:
                hits = backend(search_query.query, per_query_limit, self._timeout_seconds)
            except Exception as exc:
                failed_queries += 1
                logger.warning(
                    "Web search query %r failed: %s",
                    search_query.query,
                    exc,
                )
                continue

            for hit in hits:
                domain = urlsplit(hit.url).netloc or "Web"
                opp_id = f"web_{hashlib.sha256(hit.url.encode('utf-8')).hexdigest()[:12]}"
                opportunities.append(
                    Opportunity(
                        id=opp_id,
                        title=hit.title,
                        organization=domain,
                        apply_url=hit.url,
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
