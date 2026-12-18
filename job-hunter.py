#!/usr/bin/env python3
"""CLI entry point for Job Hunter (autonomous web discovery + SWE/freelance assistant)."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from google import genai
from google.genai import types as genai_types

from src.browser.dom_inspector import DomInspector
from src.browser.form_executor import FormExecutor
from src.browser.form_planner import FormPlanner
from src.candidate_loader import CandidateLoader
from src.config import (
    AppConfig,
    ConfigurationError,
    DEFAULT_HTTP_TIMEOUT_SECONDS,
    DEFAULT_LOG_DIR,
)
from src.discovery.base import DiscoveryConfig, normalize_opportunity_url
from src.discovery.orchestrator import OpportunityDiscovery, build_default_providers
from src.discovery.query_expander import QueryExpander, QueryExpansionError
from src.discovery.search_provider import WebSearchProvider
from src.discovery.store import SeenOpportunityStore
from src.evaluator import OpportunityEvaluator
from src.models import CandidateContext, Opportunity, OpportunityTypeHint
from src.notifier import MacOSNotifier
from src.prefilter import OpportunityPreFilter, PreFilterConfig
from src.runner import ApplicationRunner
from src.vault import CredentialVault
from src.sources import (
    CompositeOpportunitySource,
    FeedOpportunitySource,
    JsonFileOpportunitySource,
    OpportunitySource,
    OpportunitySourceError,
    TextFileOpportunitySource,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="job-hunter.py",
        description=(
            "Semi-automated assistant for autonomously discovering, evaluating, and "
            "preparing applications for Software Engineer roles and freelance coding gigs on macOS."
        ),
    )

    discovery_group = parser.add_argument_group("Autonomous Web Discovery")
    discovery_group.add_argument(
        "--discover",
        action="store_true",
        help=(
            "Run autonomous web discovery across public job APIs, RSS feeds, and "
            "skill-driven web search (also enabled by default when no local file/feed is given)."
        ),
    )
    discovery_group.add_argument(
        "--providers",
        type=str,
        default="",
        help=(
            "Comma-separated discovery providers to enable "
            "(available: remotive, arbeitnow, weworkremotely, web_search)."
        ),
    )
    discovery_group.add_argument(
        "--blocked-domains",
        type=str,
        default=None,
        help=(
            "Comma-separated domains (including their subdomains) to skip from every source; "
            "overrides BLOCKED_DOMAINS. Pass an empty string to unblock all."
        ),
    )
    discovery_group.add_argument(
        "--target-matches",
        type=int,
        default=None,
        help=(
            "Stop immediately once this many qualified opportunities (should_apply=True "
            "and fit_score >= min_score) have been collected (default: 10)."
        ),
    )
    discovery_group.add_argument(
        "--max-evaluations",
        type=int,
        default=None,
        help=(
            "Safety cap on total opportunities evaluated per run so irrelevant feeds "
            "or API errors cannot loop indefinitely (default: 50)."
        ),
    )
    discovery_group.add_argument(
        "--max-rounds",
        type=int,
        default=None,
        help=(
            "Maximum iterative discovery + LLM query-expansion rounds per run "
            "(default: 4)."
        ),
    )
    discovery_group.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Maximum pages per paginated discovery provider (default: 3).",
    )
    discovery_group.add_argument(
        "--max-results",
        type=int,
        default=None,
        help=(
            "Optional backward-compatible cap on candidate pool / evaluations per run "
            "(prefer --target-matches and --max-evaluations)."
        ),
    )
    discovery_group.add_argument(
        "--ignore-seen",
        action="store_true",
        help="Re-evaluate opportunities even if their URL/ID is already in the seen store.",
    )
    discovery_group.add_argument(
        "--seen-db",
        type=Path,
        default=None,
        help="Path to SQLite store tracking seen opportunities (default: .cache/seen_opportunities.db).",
    )

    source_group = parser.add_argument_group("Manual / File Opportunity Sources (Optional)")
    source_group.add_argument(
        "--opportunities",
        type=Path,
        default=None,
        help="Path to a local JSON file containing opportunities (e.g. data/opportunities.sample.json).",
    )
    source_group.add_argument(
        "--feed",
        action="append",
        default=[],
        help="RSS/Atom feed URL or local XML path (repeatable).",
    )
    source_group.add_argument(
        "--description-file",
        type=Path,
        default=None,
        help="Path to a single plain-text/Markdown opportunity description file.",
    )
    source_group.add_argument(
        "--apply-url",
        type=str,
        default="",
        help="Application URL used together with --description-file.",
    )
    source_group.add_argument(
        "--title",
        type=str,
        default="Manual Opportunity",
        help="Optional title label used with --description-file.",
    )
    source_group.add_argument(
        "--organization",
        type=str,
        default="Unknown",
        help="Optional company or client name used with --description-file.",
    )
    source_group.add_argument(
        "--type-hint",
        choices=("software_engineer", "freelance_gig", "unknown"),
        default="unknown",
        help="Optional opportunity type hint used with --description-file.",
    )
    source_group.add_argument(
        "--opportunity-id",
        type=str,
        default="",
        help="Only process the opportunity matching this ID.",
    )

    profile_group = parser.add_argument_group("Candidate Resume & Profile")
    profile_group.add_argument(
        "--cv-pdf",
        type=Path,
        default=None,
        help=(
            "Optional path to a PDF resume (used for both text extraction and form upload). "
            "When omitted, auto-discovers CV.pdf or a *resume*/*cv*.pdf in the project root."
        ),
    )
    profile_group.add_argument(
        "--cv-text",
        type=Path,
        default=None,
        help="Optional path to supplemental plain-text CV (cv.txt is never required).",
    )
    profile_group.add_argument(
        "--candidate-json",
        "--candidate",
        dest="candidate_json",
        type=Path,
        default=None,
        help="Optional path to structured candidate profile JSON (default: candidate.json if present).",
    )

    runtime_group = parser.add_argument_group("Runtime Controls")
    runtime_group.add_argument(
        "--min-score",
        type=int,
        default=None,
        help="Minimum content-based fit score (0-100) required to launch the browser (default: 70).",
    )
    runtime_group.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum Gemini + Playwright form-filling steps per opportunity (default: 8).",
    )
    runtime_group.add_argument(
        "--model",
        type=str,
        default=None,
        help="Gemini model name (default: gemini-3.5-flash-lite).",
    )
    runtime_group.add_argument(
        "--min-request-interval",
        type=float,
        default=None,
        help=(
            "Minimum seconds between consecutive Gemini evaluation calls to stay under "
            "free-tier RPM limits (default: 4.5)."
        ),
    )
    runtime_group.add_argument(
        "--gemini-timeout",
        type=float,
        default=None,
        help="Seconds to wait for each Gemini HTTP request, at least 5 (default: 90).",
    )
    runtime_group.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Evaluate opportunities and print structured reports without launching Chromium.",
    )
    runtime_group.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="Directory for timestamped run log files (default: logs).",
    )
    runtime_group.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def configure_logging(
    *,
    log_dir: Path = DEFAULT_LOG_DIR,
    verbose: bool = False,
    now: datetime | None = None,
) -> Path:
    """Configure dual console + persistent timestamped file logging under ``logs/``."""
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    log_path = log_dir / f"job-hunter-{stamp}.log"
    level = logging.DEBUG if verbose else logging.INFO

    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    root_logger.setLevel(level)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    if not verbose:
        # Suppress benign PDF font CMap warnings and verbose HTTP client chatter.
        logging.getLogger("pypdf").setLevel(logging.ERROR)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("google_genai").setLevel(logging.WARNING)

    return log_path


def build_manual_source(args: argparse.Namespace) -> OpportunitySource | None:
    """Build an OpportunitySource for explicitly provided local files or RSS/Atom feeds."""
    sources: list[OpportunitySource] = []

    if args.opportunities is not None:
        sources.append(JsonFileOpportunitySource(args.opportunities))

    for idx, feed_loc in enumerate(args.feed, start=1):
        sources.append(FeedOpportunitySource(feed_loc, source_name=f"feed_{idx}"))

    if args.description_file is not None:
        if not args.apply_url:
            raise ConfigurationError(
                "--apply-url is required when using --description-file."
            )
        type_hint: OpportunityTypeHint = args.type_hint
        sources.append(
            TextFileOpportunitySource(
                description_path=args.description_file,
                apply_url=args.apply_url,
                title=args.title,
                organization=args.organization,
                opportunity_type_hint=type_hint,
            )
        )

    if not sources:
        return None
    if len(sources) == 1:
        return sources[0]
    return CompositeOpportunitySource(sources)


def build_discovery_config(
    *,
    config: AppConfig,
    candidate_context: CandidateContext,
    cli_providers: str,
    cli_max_results: int | None,
    cli_max_pages: int | None = None,
) -> DiscoveryConfig:
    """Merge CLI flags, .env settings, and optional candidate.json discovery preferences."""
    profile_disc = (
        candidate_context.profile.discovery
        if candidate_context.profile is not None
        else None
    )

    if cli_providers.strip():
        enabled_providers = tuple(
            p.strip().lower() for p in cli_providers.split(",") if p.strip()
        )
    elif profile_disc is not None and profile_disc.enabled_providers:
        enabled_providers = profile_disc.enabled_providers
    else:
        enabled_providers = config.discovery_providers

    if cli_max_results is not None:
        resolved_pool_size = cli_max_results
    elif profile_disc is not None and profile_disc.max_evaluations is not None:
        resolved_pool_size = profile_disc.max_evaluations
    elif profile_disc is not None and profile_disc.max_results is not None:
        resolved_pool_size = profile_disc.max_results
    else:
        resolved_pool_size = config.max_evaluations

    if cli_max_pages is not None:
        resolved_max_pages = cli_max_pages
    elif profile_disc is not None and profile_disc.max_pages is not None:
        resolved_max_pages = profile_disc.max_pages
    else:
        resolved_max_pages = config.max_pages

    resolved_remotive_category = (
        profile_disc.remotive_category
        if (profile_disc is not None and profile_disc.remotive_category)
        else config.remotive_category
    )

    return DiscoveryConfig(
        enabled_providers=enabled_providers,
        max_results=resolved_pool_size,
        per_provider_limit=max(resolved_pool_size, 50),
        max_pages=resolved_max_pages,
        ignore_seen=config.ignore_seen,
        extra_rss_feeds=profile_disc.extra_rss_feeds if profile_disc is not None else (),
        custom_queries=profile_disc.custom_queries if profile_disc is not None else (),
        remotive_category=resolved_remotive_category,
        tavily_api_key=config.tavily_api_key,
        http_timeout_seconds=DEFAULT_HTTP_TIMEOUT_SECONDS,
    )


def _merge_opportunities(
    primary: Sequence[Opportunity],
    secondary: Sequence[Opportunity],
    *,
    max_results: int,
) -> list[Opportunity]:
    seen_keys: set[str] = set()
    merged: list[Opportunity] = []
    for opp in (*primary, *secondary):
        key = normalize_opportunity_url(opp.apply_url) or opp.id
        if key in seen_keys:
            continue
        seen_keys.add(key)
        merged.append(opp)
        if len(merged) >= max_results:
            break
    return merged


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    log_path = configure_logging(log_dir=args.log_dir, verbose=args.verbose)
    logging.info("Logging run output to %s", log_path)

    try:
        cli_provider_tuple = (
            tuple(p.strip().lower() for p in args.providers.split(",") if p.strip())
            if args.providers.strip()
            else None
        )
        cli_blocked_domains = (
            tuple(d.strip().lower() for d in args.blocked_domains.split(",") if d.strip())
            if args.blocked_domains is not None
            else None
        )
        config = AppConfig.from_env(
            min_score=args.min_score,
            max_steps=args.max_steps,
            target_matches=args.target_matches,
            max_evaluations=args.max_evaluations,
            max_rounds=args.max_rounds,
            max_pages=args.max_pages,
            max_results=args.max_results,
            min_request_interval_seconds=args.min_request_interval,
            cv_text_path=args.cv_text,
            cv_pdf_path=args.cv_pdf,
            candidate_path=args.candidate_json,
            seen_db_path=args.seen_db,
            ignore_seen=args.ignore_seen,
            discovery_providers=cli_provider_tuple,
            gemini_model=args.model,
            evaluate_only=args.evaluate_only,
            blocked_domains=cli_blocked_domains,
            gemini_http_timeout_seconds=args.gemini_timeout,
        )

        candidate_context = CandidateLoader(search_dir=Path.cwd()).load(
            explicit_cv_pdf=args.cv_pdf,
            configured_cv_pdf=config.cv_pdf_path,
            explicit_cv_text=args.cv_text,
            configured_cv_text=config.cv_text_path,
            explicit_candidate_json=args.candidate_json,
            configured_candidate_json=config.candidate_path,
        )
        print(f"Candidate sources: {', '.join(candidate_context.sources_loaded)}")

        manual_source = build_manual_source(args)
        use_autonomous_discovery = args.discover or manual_source is None
        seen_store = SeenOpportunityStore(config.seen_db_path) if use_autonomous_discovery else None

        discovered_opportunities: list[Opportunity] = []
        manual_opportunities: list[Opportunity] = []
        web_search_provider: WebSearchProvider | None = None
        tried_queries: list[str] = []

        if use_autonomous_discovery:
            discovery_cfg = build_discovery_config(
                config=config,
                candidate_context=candidate_context,
                cli_providers=args.providers,
                cli_max_results=args.max_evaluations or args.max_results,
                cli_max_pages=args.max_pages,
            )
            providers = build_default_providers(discovery_cfg)
            for provider in providers:
                if isinstance(provider, WebSearchProvider):
                    web_search_provider = provider
                    break
            discovery = OpportunityDiscovery(
                providers=providers,
                seen_store=seen_store,
                max_results=discovery_cfg.max_results,
                per_provider_limit=discovery_cfg.per_provider_limit,
                ignore_seen=discovery_cfg.ignore_seen,
                blocked_domains=config.blocked_domains,
            )
            print(
                f"Discovering opportunities via: {', '.join(p.provider_name for p in providers)} "
                f"(target_matches={config.target_matches}, "
                f"max_evaluations={discovery_cfg.max_results}, "
                f"max_rounds={config.max_rounds}, "
                f"max_pages={discovery_cfg.max_pages}, "
                f"ignore_seen={discovery_cfg.ignore_seen})"
            )
            disc_result = discovery.discover(candidate_context)
            discovered_opportunities = disc_result.opportunities
            if web_search_provider is not None:
                tried_queries.extend(web_search_provider.last_queries_run)

            counts_str = ", ".join(
                f"{name}={count}" for name, count in disc_result.provider_counts.items()
            )
            summary_line = (
                f"Discovery summary: {len(discovered_opportunities)} selected | "
                f"raw=[{counts_str}] | duplicates={disc_result.duplicate_count} | "
                f"skipped_seen={disc_result.skipped_seen_count} | "
                f"blocked={disc_result.blocked_count}"
            )
            logging.info(summary_line)
            print(summary_line)
            if disc_result.provider_errors:
                for name, err in disc_result.provider_errors.items():
                    logging.warning("Discovery provider '%s' failed: %s", name, err)
                    print(f"  [WARN] Provider '{name}' failed: {err}")

        if manual_source is not None:
            manual_opportunities = manual_source.fetch()

        if use_autonomous_discovery and manual_source is not None:
            opportunities = _merge_opportunities(
                manual_opportunities,
                discovered_opportunities,
                max_results=config.max_evaluations,
            )
        elif use_autonomous_discovery:
            opportunities = discovered_opportunities
        else:
            opportunities = manual_opportunities[: config.max_evaluations]

        if args.opportunity_id:
            opportunities = [
                opp for opp in opportunities if opp.id == args.opportunity_id
            ]
            if not opportunities:
                raise OpportunitySourceError(
                    f"No opportunity found with id='{args.opportunity_id}'."
                )

        if not opportunities and not (
            use_autonomous_discovery and web_search_provider is not None and config.max_rounds > 1
        ):
            print(
                "No new opportunities to evaluate. "
                "Try --ignore-seen to re-evaluate previously seen listings or pass --opportunities."
            )
            return 0

        # Without a timeout the SDK waits forever. HttpOptions.timeout is in milliseconds.
        client = genai.Client(
            api_key=config.gemini_api_key,
            http_options=genai_types.HttpOptions(
                timeout=int(config.gemini_http_timeout_seconds * 1000)
            ),
        )
        next_round_provider = None
        if use_autonomous_discovery and web_search_provider is not None and config.max_rounds > 1:
            expander = QueryExpander(
                client,
                model=config.gemini_model,
                min_request_interval_seconds=config.min_request_interval_seconds,
            )
            active_web_provider = web_search_provider

            def _expand_next_round(round_num: int) -> list[Opportunity]:
                try:
                    new_queries = expander.expand(
                        candidate_context,
                        tried_queries=tried_queries,
                        count=6,
                    )
                except QueryExpansionError as exc:
                    logging.warning("Query expansion round %d failed: %s", round_num, exc)
                    return []
                if not new_queries:
                    return []
                tried_queries.extend(sq.query for sq in new_queries)
                print(
                    f"Expanded queries (round {round_num}): "
                    + ", ".join(f"'{sq.query}'" for sq in new_queries)
                )
                try:
                    return active_web_provider.discover_with_queries(
                        new_queries,
                        limit=max(config.max_evaluations, 25),
                    )
                except Exception as exc:
                    logging.warning(
                        "Web search failed in expansion round %d: %s",
                        round_num,
                        exc,
                    )
                    return []

            next_round_provider = _expand_next_round

        prefilter = (
            OpportunityPreFilter(PreFilterConfig.from_candidate_context(candidate_context))
            if use_autonomous_discovery
            else None
        )
        vault = CredentialVault(
            key_path=config.vault_key_path,
            vault_path=config.vault_file_path,
        )
        runner = ApplicationRunner(
            config=config,
            evaluator=OpportunityEvaluator(
                client,
                model=config.gemini_model,
                min_request_interval_seconds=config.min_request_interval_seconds,
            ),
            planner=FormPlanner(client, model=config.gemini_model),
            inspector=DomInspector(),
            executor=FormExecutor(vault=vault),
            notifier=MacOSNotifier(),
            seen_store=seen_store,
            prefilter=prefilter,
            vault=vault,
        )
        runner.run_all(
            opportunities,
            candidate_context=candidate_context,
            next_round_provider=next_round_provider,
        )
        return 0

    except (ConfigurationError, OpportunitySourceError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        if args.verbose:
            logging.exception("Unexpected error during Job Hunter execution.")
        else:
            print(
                f"Unexpected error: {exc} (re-run with --verbose for details)",
                file=sys.stderr,
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
