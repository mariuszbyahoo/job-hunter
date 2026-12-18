"""Multi-provider autonomous discovery orchestrator with deduplication and fault isolation."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from src.discovery.api_providers import (
    ArbeitnowProvider,
    RemotiveProvider,
    WeWorkRemotelyProvider,
)
from src.discovery.base import (
    DiscoveryConfig,
    DiscoveryResult,
    OpportunityProvider,
    is_blocked_domain,
    normalize_opportunity_url,
)
from src.discovery.deduplicator import NearDuplicateDetector
from src.discovery.search_provider import WebSearchProvider
from src.discovery.store import SeenOpportunityStore
from src.models import CandidateContext, Opportunity

logger = logging.getLogger(__name__)


def build_default_providers(config: DiscoveryConfig) -> list[OpportunityProvider]:
    """Instantiate enabled built-in web discovery providers from ``DiscoveryConfig``."""
    registry: dict[str, OpportunityProvider] = {
        "remotive": RemotiveProvider(
            category=config.remotive_category,
            timeout_seconds=config.http_timeout_seconds,
        ),
        "arbeitnow": ArbeitnowProvider(
            timeout_seconds=config.http_timeout_seconds,
            max_pages=config.max_pages,
        ),
        "weworkremotely": WeWorkRemotelyProvider(
            extra_feed_urls=config.extra_rss_feeds,
            timeout_seconds=config.http_timeout_seconds,
        ),
        "web_search": WebSearchProvider(
            tavily_api_key=config.tavily_api_key,
            custom_queries=config.custom_queries,
            max_pages=config.max_pages,
            timeout_seconds=config.http_timeout_seconds,
        ),
    }

    selected: list[OpportunityProvider] = []
    for raw_name in config.enabled_providers:
        name = raw_name.strip().lower()
        if not name:
            continue
        provider = registry.get(name)
        if provider is None:
            logger.warning(
                "Unknown discovery provider %r ignored (available: %s).",
                name,
                ", ".join(sorted(registry)),
            )
            continue
        selected.append(provider)

    return selected


class OpportunityDiscovery:
    """Runs multiple web providers, isolates failures, deduplicates, and caps results."""

    def __init__(
        self,
        providers: Sequence[OpportunityProvider],
        *,
        seen_store: SeenOpportunityStore | None = None,
        max_results: int = 15,
        per_provider_limit: int = 15,
        ignore_seen: bool = False,
        blocked_domains: Sequence[str] = (),
    ) -> None:
        self._providers = list(providers)
        self._seen_store = seen_store
        self._max_results = max_results
        self._per_provider_limit = per_provider_limit
        self._ignore_seen = ignore_seen
        self._blocked_domains = tuple(blocked_domains)

    def discover(self, candidate_context: CandidateContext) -> DiscoveryResult:
        """Fetch, deduplicate, filter unseen, and round-robin interleave opportunities."""
        provider_buckets: list[list[Opportunity]] = []
        provider_counts: dict[str, int] = {}
        provider_errors: dict[str, str] = {}

        for provider in self._providers:
            name = provider.provider_name
            try:
                items = provider.discover(
                    candidate_context,
                    limit=self._per_provider_limit,
                )
                provider_counts[name] = len(items)
                if items:
                    provider_buckets.append(items)
                logger.info("Discovery provider '%s' returned %d item(s).", name, len(items))
            except Exception as exc:
                provider_counts[name] = 0
                provider_errors[name] = str(exc)
                logger.warning(
                    "Discovery provider '%s' failed; continuing with remaining providers: %s",
                    name,
                    exc,
                )

        # Round-robin interleave across providers before capping so one high-volume API
        # does not crowd out freelance gigs or smaller RSS/search sources.
        interleaved = _round_robin_interleave(provider_buckets)

        seen_keys_in_run: set[str] = set()
        deduped: list[Opportunity] = []
        duplicate_count = 0
        skipped_seen_count = 0
        blocked_count = 0

        initial_fps = (
            self._seen_store.list_fingerprints()
            if (self._seen_store is not None and not self._ignore_seen)
            else ()
        )
        twin_detector = NearDuplicateDetector(initial_fingerprints=initial_fps)

        for opp in interleaved:
            if is_blocked_domain(opp.apply_url, self._blocked_domains):
                blocked_count += 1
                continue
            url_key = normalize_opportunity_url(opp.apply_url)
            id_key = opp.id.strip().lower()
            if (url_key and url_key in seen_keys_in_run) or (id_key and id_key in seen_keys_in_run):
                duplicate_count += 1
                continue
            if url_key:
                seen_keys_in_run.add(url_key)
            if id_key:
                seen_keys_in_run.add(id_key)

            if self._seen_store is not None and not self._ignore_seen and self._seen_store.is_seen(opp):
                skipped_seen_count += 1
                continue

            dup_match = twin_detector.find_duplicate(opp)
            if dup_match.is_duplicate:
                duplicate_count += 1
                logger.info(
                    "Skipping near-duplicate '%s' (%s): %s",
                    opp.title,
                    opp.organization,
                    dup_match.reason,
                )
                continue

            twin_detector.remember(opp)
            deduped.append(opp)

        capped = deduped[: self._max_results]
        return DiscoveryResult(
            opportunities=capped,
            provider_counts=provider_counts,
            provider_errors=provider_errors,
            duplicate_count=duplicate_count,
            skipped_seen_count=skipped_seen_count,
            blocked_count=blocked_count,
        )


def _round_robin_interleave(buckets: Sequence[Sequence[Opportunity]]) -> list[Opportunity]:
    if not buckets:
        return []
    interleaved: list[Opportunity] = []
    max_len = max(len(bucket) for bucket in buckets)
    for idx in range(max_len):
        for bucket in buckets:
            if idx < len(bucket):
                interleaved.append(bucket[idx])
    return interleaved
