"""High-level orchestration for opportunity evaluation and human-in-the-loop form filling."""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from src.browser.dom_inspector import DomInspector
from src.browser.form_executor import FormExecutor
from src.browser.form_planner import FormPlanner, PlanningError
from src.browser.page_status import (
    detect_expired_or_missing_listing,
    detect_login_wall,
    detect_redirect_to_listing,
    detect_us_only_restriction,
    expand_remote_location_restrictions,
    is_signup_url,
)
from src.config import AppConfig, DEFAULT_PAGE_LOAD_WAIT_MS
from src.discovery.base import is_blocked_domain, normalize_opportunity_url
from src.discovery.deduplicator import NearDuplicateDetector
from src.discovery.store import SeenOpportunityStore
from src.evaluator import EvaluationError, OpportunityEvaluator, passes_application_gate
from src.models import CandidateContext, Opportunity, StepExecutionResult
from src.notifier import Notifier
from src.prefilter import OpportunityPreFilter
from src.schemas import FormAction, OpportunityEvaluation
from src.vault import CredentialVault, normalize_domain

logger = logging.getLogger(__name__)

CHROME_LAUNCH_ARGS: tuple[str, ...] = ("--disable-blink-features=AutomationControlled",)
CHROME_IGNORE_DEFAULT_ARGS: tuple[str, ...] = ("--enable-automation",)
_CLOUDFLARE_TITLE_MARKERS: tuple[str, ...] = (
    "just a moment",
    "attention required",
    "cloudflare",
    "verify you are human",
)
_CLOUDFLARE_CONTENT_MARKERS: tuple[str, ...] = (
    "cf-turnstile",
    "checking your browser",
    "verify you are human",
    "cf-browser-verification",
    "challenges.cloudflare.com",
)


class NavigationError(RuntimeError):
    """Raised when a Playwright error ends one opportunity's browser session."""


@dataclass(frozen=True)
class OpportunityRunSummary:
    """Result of processing a single opportunity."""

    opportunity: Opportunity
    evaluation: OpportunityEvaluation
    browser_launched: bool
    stop_reason: str
    executed_actions: tuple[str, ...] = ()
    needs_verification: bool = False


@dataclass(frozen=True)
class RunStats:
    """Aggregate metrics and termination reason for an ApplicationRunner batch."""

    evaluated: int
    qualified: int
    rejected: int
    failed: int
    unprocessed: int
    stop_reason: str
    prefiltered: int = 0
    duplicates: int = 0
    rounds_run: int = 1
    needs_verification: int = 0
    blocked: int = 0
    nav_errors: int = 0
    planner_errors: int = 0


@dataclass
class _LoginAttempt:
    """Progress of the single allowed vault login on one domain."""

    step: int
    password_filled: bool = False
    submitted: bool = False


class ApplicationRunner:
    """Coordinates content-based evaluation, Playwright form assistance, and handoff."""

    def __init__(
        self,
        *,
        config: AppConfig,
        evaluator: OpportunityEvaluator,
        planner: FormPlanner,
        inspector: DomInspector,
        executor: FormExecutor,
        notifier: Notifier,
        seen_store: SeenOpportunityStore | None = None,
        prefilter: OpportunityPreFilter | None = None,
        vault: CredentialVault | None = None,
        input_fn: Callable[[str], str] = input,
    ) -> None:
        self._config = config
        self._evaluator = evaluator
        self._planner = planner
        self._inspector = inspector
        self._executor = executor
        self._notifier = notifier
        self._seen_store = seen_store
        self._prefilter = prefilter
        self._vault = vault
        self._input_fn = input_fn
        self._last_run_stats: RunStats | None = None
        self._playwright_cm: Any = None
        self._browser_context: Any = None
        self._open_handoff_tabs: int = 0
        self._is_cdp_attached: bool = False
        # id -> page; holding the reference keeps a closed tab's id from being recycled.
        self._runner_pages: dict[int, Any] = {}
        # Domains where vault credentials were already filled during this run.
        self._login_attempted_domains: set[str] = set()
        self._planner_errors: int = 0

    @property
    def last_run_stats(self) -> RunStats | None:
        """Return aggregate statistics from the most recent ``run_all`` execution."""
        return self._last_run_stats

    def run_all(
        self,
        opportunities: Sequence[Opportunity],
        *,
        candidate_context: CandidateContext,
        next_round_provider: Callable[[int], Sequence[Opportunity]] | None = None,
    ) -> list[OpportunityRunSummary]:
        """Evaluate opportunities across optional expansion rounds until target or safety cap."""
        summaries: list[OpportunityRunSummary] = []
        target_matches = self._config.target_matches
        max_evaluations = self._config.max_evaluations
        max_rounds = self._config.max_rounds

        qualified = 0
        rejected = 0
        needs_verification = 0
        failed = 0
        prefiltered = 0
        duplicates = 0
        blocked = 0
        nav_errors = 0
        self._planner_errors = 0
        attempts = 0
        unprocessed = 0
        rounds_run = 1
        stop_reason = "Exhausted all available opportunities."

        initial_fps = (
            self._seen_store.list_fingerprints()
            if (self._seen_store is not None and not self._config.ignore_seen)
            else ()
        )
        twin_detector = NearDuplicateDetector(initial_fingerprints=initial_fps)
        seen_urls_in_run: set[str] = set()

        current_batch: list[Opportunity] = list(opportunities)
        round_num = 1

        try:
            while True:
                rounds_run = round_num
                batch_total = len(current_batch)
                batch_consumed = 0
                stopped_early = False

                for idx, opportunity in enumerate(current_batch, start=1):
                    if qualified >= target_matches:
                        stop_reason = (
                            f"Reached target of {target_matches} qualified opportunities "
                            "(should_apply=True)."
                        )
                        stopped_early = True
                        break
                    if attempts >= max_evaluations:
                        stop_reason = f"Reached safety cap of {max_evaluations} total evaluations."
                        stopped_early = True
                        break

                    batch_consumed += 1

                    # 0. Blocked domains are not persisted, so unblocking makes them eligible again.
                    if is_blocked_domain(opportunity.apply_url, self._config.blocked_domains):
                        blocked += 1
                        host = urlparse(opportunity.apply_url).hostname
                        logger.info("[BLOCKED DOMAIN SKIP] %s", host)
                        print(f"[BLOCKED DOMAIN SKIP] {host}")
                        continue

                    norm_url = normalize_opportunity_url(opportunity.apply_url)

                    # 1. In-run normalized URL guard (works even with --ignore-seen or no DB).
                    if norm_url and norm_url in seen_urls_in_run:
                        duplicates += 1
                        logger.info(
                            "Skipping duplicate URL in current run '%s' (%s).",
                            opportunity.title,
                            norm_url,
                        )
                        print(
                            f"[DUPLICATE SKIP] {opportunity.title} — {opportunity.organization} "
                            "(reason=duplicate normalized URL in current run)"
                        )
                        continue

                    # 2. Early normalized URL / ID check against persistent DB before any processing.
                    if (
                        self._seen_store is not None
                        and not self._config.ignore_seen
                        and self._seen_store.is_seen(opportunity)
                    ):
                        duplicates += 1
                        logger.info(
                            "Skipping already-seen URL/ID '%s' (%s).",
                            opportunity.title,
                            opportunity.apply_url,
                        )
                        print(
                            f"[DUPLICATE SKIP] {opportunity.title} — {opportunity.organization} "
                            "(reason=already seen URL/ID in database)"
                        )
                        continue

                    # 3. Near-duplicate ("twin") check against DB fingerprints and earlier items in batch.
                    dup_match = twin_detector.find_duplicate(opportunity)
                    if dup_match.is_duplicate:
                        duplicates += 1
                        logger.info(
                            "Skipping near-duplicate '%s' (%s): %s",
                            opportunity.title,
                            opportunity.organization,
                            dup_match.reason,
                        )
                        print(
                            f"[DUPLICATE SKIP] {opportunity.title} — {opportunity.organization} "
                            f"(reason={dup_match.reason})"
                        )
                        if self._seen_store is not None:
                            self._seen_store.mark_seen(
                                opportunity,
                                fit_score=None,
                                decision="duplicate",
                            )
                        continue

                    if norm_url:
                        seen_urls_in_run.add(norm_url)
                    twin_detector.remember(opportunity)

                    # 4. Deterministic local pre-filter (languages, locations, non-coding roles, compensation).
                    if self._prefilter is not None:
                        decision = self._prefilter.evaluate(opportunity)
                        if not decision.allowed:
                            prefiltered += 1
                            logger.info(
                                "Pre-filtered '%s' (%s): %s",
                                opportunity.title,
                                opportunity.id,
                                decision.reason,
                            )
                            print(
                                f"[PRE-FILTER SKIP] {opportunity.title} — {opportunity.organization} "
                                f"(reason={decision.reason})"
                            )
                            if self._seen_store is not None:
                                self._seen_store.mark_seen(
                                    opportunity,
                                    fit_score=None,
                                    decision="prefiltered",
                                )
                            continue

                    print(f"\n{'=' * 72}")
                    print(
                        f"[Round {round_num} | {idx}/{batch_total}] "
                        f"{opportunity.title} — {opportunity.organization} "
                        f"(qualified {qualified}/{target_matches})"
                    )
                    print(f"Source: {opportunity.source_name} | URL: {opportunity.apply_url}")
                    print(f"{'=' * 72}")

                    attempts += 1
                    try:
                        summary = self.run_single(
                            opportunity=opportunity,
                            candidate_context=candidate_context,
                            keep_browser_open=True,
                        )
                        summaries.append(summary)
                        if summary.needs_verification:
                            needs_verification += 1
                        elif passes_application_gate(summary.evaluation, self._config.min_score):
                            qualified += 1
                        else:
                            rejected += 1
                    except NavigationError:
                        # Already logged; left unseen so the listing can be retried later.
                        nav_errors += 1
                    except EvaluationError as exc:
                        # Do not mark failed evaluations as seen so transient errors can be retried later.
                        failed += 1
                        logger.error(
                            "Evaluation failed for '%s' (%s); skipping without marking as seen: %s",
                            opportunity.title,
                            opportunity.id,
                            exc,
                        )
                        print(
                            f"\n[ERROR] Evaluation failed for '{opportunity.title}' "
                            f"(left unseen for future retry): {exc}"
                        )

                    if qualified >= target_matches:
                        stop_reason = (
                            f"Reached target of {target_matches} qualified opportunities "
                            "(should_apply=True)."
                        )
                        stopped_early = True
                        break
                    if attempts >= max_evaluations and (idx < batch_total or next_round_provider is not None):
                        stop_reason = f"Reached safety cap of {max_evaluations} total evaluations."
                        stopped_early = True
                        break

                unprocessed = max(0, batch_total - batch_consumed)
                if stopped_early or next_round_provider is None:
                    break

                if round_num >= max_rounds:
                    stop_reason = f"Reached safety cap of {max_rounds} discovery rounds."
                    break

                round_num += 1
                print(
                    f"\n--- Expanding search queries for discovery round {round_num}/{max_rounds} "
                    f"(qualified {qualified}/{target_matches}) ---"
                )
                next_batch = list(next_round_provider(round_num))
                if not next_batch:
                    stop_reason = "No additional unseen opportunities found after query expansion."
                    break
                current_batch = next_batch

            stats = RunStats(
                evaluated=qualified + rejected + needs_verification,
                qualified=qualified,
                rejected=rejected,
                failed=failed,
                unprocessed=unprocessed,
                stop_reason=stop_reason,
                prefiltered=prefiltered,
                duplicates=duplicates,
                rounds_run=rounds_run,
                needs_verification=needs_verification,
                blocked=blocked,
                nav_errors=nav_errors,
                planner_errors=self._planner_errors,
            )
            self._last_run_stats = stats
            _print_run_summary(stats)
            return summaries
        finally:
            self._wait_and_close_handoff_tabs()

    def run_single(
        self,
        *,
        opportunity: Opportunity,
        candidate_context: CandidateContext,
        keep_browser_open: bool = False,
    ) -> OpportunityRunSummary:
        """Evaluate one opportunity and launch the browser form assistant if it passes the gate."""
        evaluation = self._evaluator.evaluate(
            opportunity=opportunity,
            candidate_context=candidate_context,
            min_score=self._config.min_score,
        )
        passed_gate = passes_application_gate(evaluation, self._config.min_score)
        decision_label = "pass" if passed_gate else "reject"
        logger.info(
            "Evaluated '%s' (%s) [%s]: score=%d/100 decision=%s type=%s | %s",
            opportunity.title,
            opportunity.organization,
            opportunity.apply_url,
            evaluation.fit_score,
            decision_label,
            evaluation.opportunity_type,
            evaluation.summary,
        )
        launches_browser = passed_gate and not self._config.evaluate_only
        if self._seen_store is not None and not launches_browser:
            # Browser sessions persist their own outcome, so navigation errors stay retryable.
            self._seen_store.mark_seen(
                opportunity,
                fit_score=evaluation.fit_score,
                decision=decision_label,
            )
        _print_evaluation_report(evaluation, min_score=self._config.min_score)

        if not passed_gate:
            reason = (
                f"Skipped browser launch (fit_score={evaluation.fit_score}, "
                f"should_apply={evaluation.should_apply}, min_score={self._config.min_score})."
            )
            print(f"\n[SKIPPED] {reason}")
            return OpportunityRunSummary(
                opportunity=opportunity,
                evaluation=evaluation,
                browser_launched=False,
                stop_reason=reason,
            )

        if self._config.evaluate_only:
            reason = "Evaluate-only mode enabled; browser launch skipped."
            print(f"\n[EVALUATE-ONLY] Qualified ({evaluation.fit_score}/100). {reason}")
            return OpportunityRunSummary(
                opportunity=opportunity,
                evaluation=evaluation,
                browser_launched=False,
                stop_reason=reason,
            )

        stop_reason, executed_actions, needs_verification = self._run_browser_session(
            opportunity=opportunity,
            evaluation=evaluation,
            candidate_context=candidate_context,
            keep_browser_open=keep_browser_open,
        )
        return OpportunityRunSummary(
            opportunity=opportunity,
            evaluation=evaluation,
            browser_launched=True,
            stop_reason=stop_reason,
            executed_actions=tuple(executed_actions),
            needs_verification=needs_verification,
        )

    def _ensure_browser_context(self) -> Any:
        """Lazily attach over CDP to detached Chrome or launch persistent Playwright context."""
        if self._browser_context is None:
            self._config.chrome_profile_dir.mkdir(parents=True, exist_ok=True)
            cm = sync_playwright()
            playwright = cm.__enter__()
            cdp_url = (self._config.chrome_cdp_url or "").strip()
            connect_fn = getattr(playwright.chromium, "connect_over_cdp", None)
            try:
                if cdp_url and callable(connect_fn):
                    if not _is_cdp_endpoint_reachable(cdp_url) and self._config.auto_launch_cdp_chrome:
                        _launch_detached_cdp_chrome(cdp_url, self._config.chrome_profile_dir)
                    browser = connect_fn(cdp_url)
                    contexts = getattr(browser, "contexts", None) or []
                    context = contexts[0] if contexts else browser.new_context()
                    self._is_cdp_attached = True
                else:
                    context = _launch_persistent_browser(
                        playwright,
                        profile_dir=self._config.chrome_profile_dir,
                        headless=self._config.headless,
                    )
                    self._is_cdp_attached = False
            except Exception:
                cm.__exit__(None, None, None)
                raise
            self._playwright_cm = cm
            self._browser_context = context
            self._open_handoff_tabs = 0
        return self._browser_context

    def _acquire_session_page(self, context: Any) -> Any:
        """Open a runner-owned tab (CDP), or reuse the persistent context's initial tab."""
        if self._is_cdp_attached:
            # Existing tabs in an attached Chrome belong to the user: never reuse them.
            try:
                page = context.new_page()
            except Exception as exc:
                logger.warning("Could not open a Chrome tab (%s); reattaching once.", exc)
                self._close_shared_browser_context()
                page = self._ensure_browser_context().new_page()
            self._runner_pages[id(page)] = page
            return page

        open_pages = [p for p in context.pages if not _is_page_closed(p)]
        if self._open_handoff_tabs == 0 and open_pages:
            return open_pages[0]
        try:
            return context.new_page()
        except Exception:
            # Closing the sole tab in Chrome can shut down the context; relaunch cleanly.
            self._close_shared_browser_context()
            fresh_context = self._ensure_browser_context()
            fresh_open = [p for p in fresh_context.pages if not _is_page_closed(p)]
            return fresh_open[0] if fresh_open else fresh_context.new_page()

    def _owns_page(self, page: Any) -> bool:
        """Return True when the runner may close ``page`` (always outside CDP mode)."""
        return not self._is_cdp_attached or id(page) in self._runner_pages

    def _track_popup(self, page: Any) -> None:
        """Register a tab as runner-owned when another runner-owned tab opened it."""
        try:
            opener = page.opener()
        except Exception:
            return
        if opener is not None and id(opener) in self._runner_pages:
            self._runner_pages[id(page)] = page

    def _close_session_tabs(self, pages: Sequence[Any]) -> None:
        """Close this session's tabs, newest first, leaving tabs the runner did not create."""
        for page in reversed(pages):
            if self._owns_page(page):
                _safe_close_page(page)
            else:
                logger.info("Leaving a tab open that the runner did not create.")

    def _close_shared_browser_context(self) -> None:
        """Detach Playwright (CDP) or close persistent browser context cleanly."""
        context = self._browser_context
        cm = self._playwright_cm
        was_cdp = self._is_cdp_attached
        self._browser_context = None
        self._playwright_cm = None
        self._open_handoff_tabs = 0
        self._is_cdp_attached = False
        self._runner_pages = {}
        try:
            if context is not None and not was_cdp:
                context.close()
        finally:
            if cm is not None:
                cm.__exit__(None, None, None)

    def _wait_and_close_handoff_tabs(self) -> None:
        """Leave detached CDP Chrome open; otherwise wait for user Enter before closing."""
        if self._browser_context is None:
            return
        try:
            if self._open_handoff_tabs > 0 and not self._is_cdp_attached:
                try:
                    self._input_fn(
                        "Press Enter to close Chrome after reviewing open tabs..."
                    )
                except EOFError:
                    logger.info("stdin closed; proceeding to close Chrome.")
        finally:
            self._close_shared_browser_context()

    def _run_browser_session(
        self,
        *,
        opportunity: Opportunity,
        evaluation: OpportunityEvaluation,
        candidate_context: CandidateContext,
        keep_browser_open: bool = False,
    ) -> tuple[str, list[str], bool]:
        all_executed_actions: list[str] = []
        step_history: list[str] = []
        filled_fields_count = 0
        last_action_signature: tuple[tuple[str | None, str, str | None], ...] | None = None
        stop_reason = f"Reached max_steps ({self._config.max_steps}); ready for manual review."
        is_challenge = False
        is_dead_listing = False
        is_location_restricted = False
        is_login_required = False
        login_attempts: dict[str, _LoginAttempt] = {}
        session_pages: list[Any] = []

        context = self._ensure_browser_context()
        try:
            page = self._acquire_session_page(context)
            context = self._browser_context or context  # May have been reopened above.
            session_pages.append(page)
            print(f"\nOpening application URL in Chrome: {opportunity.apply_url}")
            nav_response = page.goto(opportunity.apply_url, wait_until="domcontentloaded")
            page.wait_for_timeout(DEFAULT_PAGE_LOAD_WAIT_MS)
            _log_final_url(page, opportunity.apply_url)

            dead_reason = detect_expired_or_missing_listing(
                page, response=nav_response
            ) or detect_redirect_to_listing(
                apply_url=opportunity.apply_url, final_url=getattr(page, "url", "")
            )
            if dead_reason is not None:
                is_dead_listing = True
                stop_reason = self._record_dead_listing(
                    opportunity=opportunity,
                    evaluation=evaluation,
                    page_url=getattr(page, "url", "") or opportunity.apply_url,
                    dead_reason=dead_reason,
                )
            else:
                expand_remote_location_restrictions(page)
                restriction_reason = detect_us_only_restriction(page)
                if restriction_reason is not None:
                    is_location_restricted = True
                    stop_reason = self._record_location_skip(
                        opportunity=opportunity,
                        evaluation=evaluation,
                        page_url=getattr(page, "url", "") or opportunity.apply_url,
                        restriction_reason=restriction_reason,
                    )
                else:
                    wall_reason = self._find_blocking_wall(page, opportunity, login_attempts)
                    if wall_reason is not None:
                        is_login_required = True
                        stop_reason = self._record_login_required(
                            opportunity=opportunity,
                            evaluation=evaluation,
                            reason=wall_reason,
                        )

            for step_num in range(1, self._config.max_steps + 1):
                if is_dead_listing or is_location_restricted or is_login_required:
                    break

                challenge_reason = detect_bot_challenge(page)
                if challenge_reason is not None:
                    stop_reason = challenge_reason
                    is_challenge = True
                    logger.warning(
                        "Cloudflare/bot challenge detected for '%s' (%s): %s",
                        opportunity.title,
                        opportunity.apply_url,
                        challenge_reason,
                    )
                    print(f"\n--- Step {step_num}: {stop_reason} ---")
                    break

                step_dead_reason = _safe_detect_dead_listing(page)
                if step_dead_reason is not None:
                    is_dead_listing = True
                    stop_reason = self._record_dead_listing(
                        opportunity=opportunity,
                        evaluation=evaluation,
                        page_url=getattr(page, "url", "") or opportunity.apply_url,
                        dead_reason=step_dead_reason,
                    )
                    break

                controls, frame_map = self._inspector.collect_controls(page)
                if not controls:
                    stop_reason = (
                        "No interactive form controls detected on page or accessible iframes "
                        "(login wall, CAPTCHA, or manual Apply click may be needed)."
                    )
                    print(f"\n--- Step {step_num}: {stop_reason} ---")
                    break

                screenshot_bytes = page.screenshot(full_page=False, type="png")
                vault_has_creds = self._has_vault_credential(
                    getattr(page, "url", "") or opportunity.apply_url
                )
                try:
                    plan = self._planner.plan_step(
                        screenshot_bytes=screenshot_bytes,
                        controls=controls,
                        candidate_context=candidate_context,
                        opportunity=opportunity,
                        evaluation=evaluation,
                        previous_steps=step_history,
                        filled_fields_count=filled_fields_count,
                        vault_has_credentials_for_domain=vault_has_creds,
                    )
                except PlanningError as exc:
                    # Still a qualified match: leave the tab open so the user can finish the form.
                    self._planner_errors += 1
                    error_class = type(exc).__name__
                    if exc.__cause__ is not None:
                        error_class += f"({type(exc.__cause__).__name__})"
                    message = f"[PLANNER ERROR] {opportunity.apply_url} {error_class}"
                    logger.error(message)
                    print(f"\n{message}")
                    stop_reason = f"Form planning failed ({error_class}); fill in the form manually."
                    break
                print(f"\n--- Step {step_num}/{self._config.max_steps}: {plan.status_message} ---")
                for action in plan.actions:
                    print(
                        f"  [{action.action}] field={action.field_id} "
                        f"value={action.value!r} -> {action.reasoning}"
                    )

                signature = _action_signature(plan.actions)
                if signature and signature == last_action_signature:
                    stop_reason = (
                        "Planner proposed the exact same actions twice in a row; "
                        "stopping to avoid a loop."
                    )
                    logger.info(stop_reason)
                    break
                last_action_signature = signature

                pages_before = list(context.pages)
                url_before_step = getattr(page, "url", "")
                result = self._executor.execute(
                    page=page,
                    frame_map=frame_map,
                    controls=controls,
                    actions=plan.actions,
                    cv_pdf_path=candidate_context.cv_pdf_path,
                    status_message=plan.status_message,
                    filled_fields_count=filled_fields_count,
                )
                filled_fields_count += result.filled_fields_delta
                all_executed_actions.extend(result.executed_actions)
                self._track_login_attempt(
                    login_attempts,
                    domain=normalize_domain(url_before_step),
                    step_num=step_num,
                    executed_actions=result.executed_actions,
                )
                if result.executed_actions:
                    step_history.append(
                        f"Step {step_num}: {', '.join(result.executed_actions)}"
                    )

                switched_page = _resolve_active_page(
                    current_page=page,
                    executor_active_page=getattr(self._executor, "active_page", None),
                    context_pages=context.pages,
                    previous_pages=pages_before,
                )
                navigated = False
                switched_tab = switched_page is not page
                if switched_tab:
                    page = switched_page
                    if all(page is not tracked for tracked in session_pages):
                        session_pages.append(page)
                        self._track_popup(page)
                    last_action_signature = None
                    navigated = True
                    new_url = getattr(page, "url", "new tab")
                    logger.info("Switched active browser tab to %s", new_url)
                    print(f"  -> Switched active tab to: {new_url}")
                elif getattr(page, "url", "") != url_before_step:
                    last_action_signature = None
                    navigated = True

                if navigated:
                    _log_final_url(page, opportunity.apply_url)
                    post_nav_dead = detect_expired_or_missing_listing(page)
                    if post_nav_dead is None and switched_tab:
                        post_nav_dead = detect_redirect_to_listing(
                            apply_url=opportunity.apply_url, final_url=getattr(page, "url", "")
                        )
                    if post_nav_dead is not None:
                        is_dead_listing = True
                        stop_reason = self._record_dead_listing(
                            opportunity=opportunity,
                            evaluation=evaluation,
                            page_url=getattr(page, "url", "") or opportunity.apply_url,
                            dead_reason=post_nav_dead,
                        )
                        break
                    expand_remote_location_restrictions(page)
                    post_nav_restriction = detect_us_only_restriction(page)
                    if post_nav_restriction is not None:
                        is_location_restricted = True
                        stop_reason = self._record_location_skip(
                            opportunity=opportunity,
                            evaluation=evaluation,
                            page_url=getattr(page, "url", "") or opportunity.apply_url,
                            restriction_reason=post_nav_restriction,
                        )
                        break
                    post_nav_wall = self._find_blocking_wall(page, opportunity, login_attempts)
                    if post_nav_wall is not None:
                        is_login_required = True
                        stop_reason = self._record_login_required(
                            opportunity=opportunity,
                            evaluation=evaluation,
                            reason=post_nav_wall,
                        )
                        break

                failed_login = self._find_failed_login(
                    page, opportunity, login_attempts, step_num=step_num, result=result
                )
                if failed_login is not None:
                    is_login_required = True
                    stop_reason = self._record_login_required(
                        opportunity=opportunity,
                        evaluation=evaluation,
                        reason=failed_login,
                    )
                    break

                if result.should_stop:
                    stop_reason = result.reason
                    break

            if is_dead_listing or is_location_restricted or is_login_required:
                self._close_session_tabs(session_pages)
                if is_login_required:
                    closed_label = "login-required"
                elif is_location_restricted:
                    closed_label = "US-only/restricted"
                else:
                    closed_label = "expired/404"
                print(f"[TAB CLOSED] Closed {closed_label} listing tab automatically.")
            else:
                if self._seen_store is not None:
                    self._seen_store.mark_seen(
                        opportunity, fit_score=evaluation.fit_score, decision="pass"
                    )
                self._open_handoff_tabs += 1
                self._handoff_to_user(
                    opportunity=opportunity,
                    evaluation=evaluation,
                    candidate_context=candidate_context,
                    stop_reason=stop_reason,
                    executed_actions=all_executed_actions,
                    is_challenge=is_challenge,
                    wait_for_user=not keep_browser_open,
                )
        except PlaywrightError as exc:
            if not session_pages:
                raise  # The browser itself is unavailable, not just this listing.
            self._close_session_tabs(session_pages)
            message = f"[NAV ERROR] {opportunity.apply_url} {type(exc).__name__}"
            logger.error(message)
            print(f"\n{message}")
            raise NavigationError(message) from exc
        finally:
            if not keep_browser_open:
                self._close_shared_browser_context()

        return stop_reason, all_executed_actions, is_dead_listing or is_login_required

    def _has_vault_credential(self, url: str) -> bool:
        """Boolean-only vault lookup; credential values never leave the vault here."""
        if self._vault is None:
            return False
        try:
            return self._vault.has_credential(url)
        except Exception:
            return False

    def _find_blocking_wall(
        self,
        page: Any,
        opportunity: Opportunity,
        login_attempts: dict[str, _LoginAttempt],
    ) -> str | None:
        """Return why a login or signup page blocks progress, or ``None`` when the session may continue."""
        wall = detect_login_wall(page, original_url=opportunity.apply_url)
        if wall is None:
            return None
        final_url = getattr(page, "url", "") or opportunity.apply_url
        parts = urlparse(final_url)
        location = f"{parts.hostname or ''}{parts.path}"
        if is_signup_url(final_url):
            return f"signup required ({location})"  # Never create accounts, even with a vault entry.
        if not self._has_vault_credential(final_url):
            return f"login required ({location})"
        domain = normalize_domain(final_url)
        if domain in self._login_attempted_domains and domain not in login_attempts:
            return _login_failed_reason(domain)
        logger.info("[LOGIN WALL] vault credentials available for this site: %s", wall)
        return None

    def _track_login_attempt(
        self,
        login_attempts: dict[str, _LoginAttempt],
        *,
        domain: str,
        step_num: int,
        executed_actions: Sequence[str],
    ) -> None:
        """Update login progress for ``domain`` from the actions one step executed."""
        for executed in executed_actions:
            if executed.startswith("fill_credential("):
                attempt = login_attempts.setdefault(domain, _LoginAttempt(step=step_num))
                attempt.step = step_num
                attempt.password_filled |= executed.endswith("kind=password)")
                self._login_attempted_domains.add(domain)
            elif executed.startswith("click") and domain in login_attempts:
                login_attempts[domain].submitted |= login_attempts[domain].password_filled

    def _find_failed_login(
        self,
        page: Any,
        opportunity: Opportunity,
        login_attempts: dict[str, _LoginAttempt],
        *,
        step_num: int,
        result: StepExecutionResult,
    ) -> str | None:
        """Return a stop reason when the login page is still showing after the one attempt."""
        domain = normalize_domain(getattr(page, "url", ""))
        attempt = login_attempts.get(domain)
        if attempt is None or result.guardrail_triggered:
            # A blocked submit button means nothing was sent: hand the filled form to the user.
            return None
        password_used = attempt.password_filled and (attempt.submitted or step_num > attempt.step)
        if not (password_used or result.should_stop):
            return None
        if detect_login_wall(page, original_url=opportunity.apply_url) is None:
            return None
        page.wait_for_timeout(DEFAULT_PAGE_LOAD_WAIT_MS)  # Grace period for slow logins.
        if detect_login_wall(page, original_url=opportunity.apply_url) is None:
            return None
        return _login_failed_reason(domain)

    def _record_login_required(
        self,
        *,
        opportunity: Opportunity,
        evaluation: OpportunityEvaluation,
        reason: str,
    ) -> str:
        """Persist ``decision='needs_verification'`` for a listing hidden behind a login or signup page."""
        if self._seen_store is not None:
            self._seen_store.mark_seen(
                opportunity,
                fit_score=evaluation.fit_score,
                decision="needs_verification",
            )
        logger.warning(
            "Needs verification '%s' (%s): %s", opportunity.title, opportunity.apply_url, reason
        )
        print(f"\n[LOGIN REQUIRED] {opportunity.title} — {opportunity.apply_url} (reason={reason})")
        return f"{reason}; marked as needs_verification."

    def _record_dead_listing(
        self,
        *,
        opportunity: Opportunity,
        evaluation: OpportunityEvaluation,
        page_url: str,
        dead_reason: str,
    ) -> str:
        """Persist ``decision='needs_verification'`` and log a concise dead-listing warning."""
        if self._seen_store is not None:
            self._seen_store.mark_seen(
                opportunity,
                fit_score=evaluation.fit_score,
                decision="needs_verification",
            )
        logger.warning(
            "Needs verification (expired/missing listing) '%s' (%s): %s",
            opportunity.title,
            page_url,
            dead_reason,
        )
        print(f"\n[NEEDS VERIFICATION] {opportunity.title} — {page_url} (reason={dead_reason})")
        return f"Expired or missing listing ({dead_reason}); marked as needs_verification."

    def _record_location_skip(
        self,
        *,
        opportunity: Opportunity,
        evaluation: OpportunityEvaluation,
        page_url: str,
        restriction_reason: str,
    ) -> str:
        """Persist ``decision='reject'`` and log a concise US-only/work-authorization skip."""
        if self._seen_store is not None:
            self._seen_store.mark_seen(
                opportunity,
                fit_score=evaluation.fit_score,
                decision="reject",
            )
        logger.warning(
            "Location/work-authorization skip '%s' (%s): %s",
            opportunity.title,
            page_url,
            restriction_reason,
        )
        print(f"\n[LOCATION SKIP] {opportunity.title} — {page_url} (reason={restriction_reason})")
        return f"US-only/work-authorization restricted ({restriction_reason}); marked as reject."

    def _handoff_to_user(
        self,
        *,
        opportunity: Opportunity,
        evaluation: OpportunityEvaluation,
        candidate_context: CandidateContext,
        stop_reason: str,
        executed_actions: Sequence[str],
        is_challenge: bool = False,
        wait_for_user: bool = True,
    ) -> None:
        if is_challenge:
            notification_title = f"Job Hunter: Cloudflare Check ({evaluation.fit_score}/100)"
            notification_body = (
                f"{opportunity.title} at {opportunity.organization} requires manual verification. "
                "Tab left open in Chrome."
            )
        else:
            notification_title = f"Job Hunter Ready ({evaluation.fit_score}/100)"
            notification_body = (
                f"{opportunity.title} at {opportunity.organization}. "
                "Review filled fields & resume, then submit manually."
            )
        self._notifier.notify(notification_title, notification_body)

        pdf_label = (
            candidate_context.cv_pdf_path.name
            if candidate_context.cv_pdf_path is not None
            else "none configured"
        )
        header = (
            "[MANUAL VERIFICATION REQUIRED — CLOUDFLARE / BOT CHALLENGE]"
            if is_challenge
            else "[HUMAN REVIEW REQUIRED — FINAL SUBMISSION IS NEVER AUTOMATED]"
        )
        print(f"\n{'-' * 72}")
        print(header)
        print(f"Opportunity : {opportunity.title} ({opportunity.organization})")
        print(f"URL         : {opportunity.apply_url}")
        print(f"Type / Score: {evaluation.opportunity_type} | {evaluation.fit_score}/100")
        print(f"Resume PDF  : {pdf_label}")
        print(f"Stop Reason : {stop_reason}")
        if executed_actions:
            print(f"Actions Run : {', '.join(executed_actions)}")
        if evaluation.missing_or_unclear:
            print("Verify / Missing:")
            for item in evaluation.missing_or_unclear:
                print(f"  - {item}")
        if evaluation.tailored_pitch_points:
            print("Tailored Pitch Points (for notes / cover letter / proposal):")
            for point in evaluation.tailored_pitch_points:
                print(f"  - {point}")
        print(f"{'-' * 72}")

        if not wait_for_user:
            print("[TAB LEFT OPEN] Continuing with next opportunity in a new Chrome tab...")
            return

        try:
            self._input_fn(
                "Review the form (including any iframes, dropdowns, and attached resume PDF), "
                "click Submit manually if satisfied, then press ENTER to close the browser... "
            )
        except EOFError:
            logger.info("stdin closed; proceeding to close browser.")


def detect_bot_challenge(page: object) -> str | None:
    """Detect Cloudflare or interactive bot-verification pages so the tab is handed to the user."""
    title_fn = getattr(page, "title", None)
    if callable(title_fn):
        try:
            title_lower = str(title_fn() or "").lower()
        except Exception:
            title_lower = ""
        for marker in _CLOUDFLARE_TITLE_MARKERS:
            if marker in title_lower:
                return (
                    f"Cloudflare / bot challenge detected (page title matched {marker!r}); "
                    "leaving tab open for manual verification."
                )

    content_fn = getattr(page, "content", None)
    if callable(content_fn):
        try:
            content_lower = str(content_fn() or "").lower()
        except Exception:
            content_lower = ""
        for marker in _CLOUDFLARE_CONTENT_MARKERS:
            if marker in content_lower:
                return (
                    f"Cloudflare / bot challenge detected (page content matched {marker!r}); "
                    "leaving tab open for manual verification."
                )

    return None


def _launch_persistent_browser(
    playwright: Any,
    *,
    profile_dir: Path,
    headless: bool,
) -> Any:
    """Launch real Google Chrome with anti-automation flags, falling back to bundled Chromium."""
    base_kwargs: dict[str, Any] = {
        "user_data_dir": str(profile_dir.resolve()),
        "headless": headless,
        "args": list(CHROME_LAUNCH_ARGS),
        "ignore_default_args": list(CHROME_IGNORE_DEFAULT_ARGS),
    }
    try:
        return playwright.chromium.launch_persistent_context(
            channel="chrome",
            **base_kwargs,
        )
    except Exception as exc:
        logger.warning(
            "Failed to launch persistent Google Chrome (channel='chrome'): %s. "
            "Falling back to bundled Chromium.",
            exc,
        )
        return playwright.chromium.launch_persistent_context(**base_kwargs)


def _is_cdp_endpoint_reachable(cdp_url: str, timeout: float = 0.5) -> bool:
    """Return True when the Chrome DevTools ``/json/version`` endpoint responds."""
    probe_url = f"{cdp_url.rstrip('/')}/json/version"
    try:
        with urllib.request.urlopen(probe_url, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)) == 200
    except Exception:
        return False


def _resolve_chrome_executable() -> str | None:
    """Locate the local Google Chrome binary on macOS or PATH."""
    mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if mac_chrome.is_file():
        return str(mac_chrome)
    for candidate in ("google-chrome", "chromium"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _launch_detached_cdp_chrome(
    cdp_url: str,
    profile_dir: Path,
    *,
    wait_seconds: float = 8.0,
) -> None:
    """Launch Chrome as a detached session with remote debugging enabled and wait for CDP."""
    executable = _resolve_chrome_executable()
    if executable is None:
        raise RuntimeError("Could not locate Google Chrome executable for detached CDP launch.")
    port = urlparse(cdp_url).port or 9222
    cmd = [
        executable,
        f"--remote-debugging-port={port}",
        f"--user-data-dir={profile_dir.resolve()}",
        "--disable-blink-features=AutomationControlled",
    ]
    subprocess.Popen(
        cmd,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if _is_cdp_endpoint_reachable(cdp_url):
            return
        time.sleep(0.2)
    raise RuntimeError(f"Detached Chrome CDP endpoint did not become ready at {cdp_url}.")


def _is_page_closed(page: Any) -> bool:
    """Return True if a Playwright page (or test fake) is already closed."""
    is_closed_fn = getattr(page, "is_closed", None)
    if callable(is_closed_fn):
        try:
            return bool(is_closed_fn())
        except Exception:
            return True
    return bool(getattr(page, "closed", False))


def _login_failed_reason(domain: str) -> str:
    return f"login failed or extra verification ({domain})"


def _log_final_url(page: Any, original_url: str) -> None:
    """Log where navigation ended; INFO only when it differs from the listing URL."""
    final_url = getattr(page, "url", "")
    level = logging.DEBUG if final_url == original_url else logging.INFO
    logger.log(level, "Navigation: apply_url=%s final_url=%s", original_url, final_url)


def _safe_detect_dead_listing(page: Any) -> str | None:
    """Per-step expired/removed-listing recheck; detector errors count as no detection."""
    try:
        return detect_expired_or_missing_listing(page)
    except Exception as exc:
        logger.debug("Ignoring error during per-step dead-listing recheck: %s", exc)
        return None


def _safe_close_page(page: Any) -> None:
    """Close a browser tab when supported, ignoring non-fatal errors."""
    if _is_page_closed(page):
        return
    close_fn = getattr(page, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception as exc:
            logger.debug("Ignoring error while closing tab: %s", exc)


def _resolve_active_page(
    *,
    current_page: object,
    executor_active_page: object | None,
    context_pages: Sequence[object],
    previous_pages: Sequence[object],
) -> object:
    """Return a newly opened tab if clicking navigation opened one, else ``current_page``."""
    if executor_active_page is not None and executor_active_page is not current_page:
        return executor_active_page
    for candidate in reversed(context_pages):
        if all(candidate is not old for old in previous_pages):
            return candidate
    return current_page


def _action_signature(
    actions: Sequence[FormAction],
) -> tuple[tuple[str | None, str, str | None], ...]:
    return tuple((act.field_id, act.action, act.value) for act in actions)


def _print_evaluation_report(evaluation: OpportunityEvaluation, *, min_score: int) -> None:
    gate_label = (
        "PASS" if passes_application_gate(evaluation, min_score) else "REJECT"
    )
    print(
        f"Evaluation  : {evaluation.fit_score}/100 ({gate_label}, min={min_score}) | "
        f"type={evaluation.opportunity_type} | should_apply={evaluation.should_apply}"
    )
    print(f"Summary     : {evaluation.summary}")
    if evaluation.matched_skills:
        print(f"Matched     : {', '.join(evaluation.matched_skills)}")
    if evaluation.missing_or_unclear:
        print(f"Missing/Ask : {', '.join(evaluation.missing_or_unclear)}")
    if evaluation.tailored_pitch_points:
        print("Pitch Points:")
        for point in evaluation.tailored_pitch_points:
            print(f"  - {point}")


def _print_run_summary(stats: RunStats) -> None:
    logger.info(
        "Run summary: stop_reason=%r rounds=%d evaluated=%d qualified=%d rejected=%d needs_verification=%d prefiltered=%d duplicates=%d blocked=%d nav_errors=%d planner_errors=%d failed=%d unprocessed=%d",
        stats.stop_reason,
        stats.rounds_run,
        stats.evaluated,
        stats.qualified,
        stats.rejected,
        stats.needs_verification,
        stats.prefiltered,
        stats.duplicates,
        stats.blocked,
        stats.nav_errors,
        stats.planner_errors,
        stats.failed,
        stats.unprocessed,
    )
    print(f"\n{'=' * 72}")
    print("RUN SUMMARY")
    print(f"Stop Reason : {stats.stop_reason}")
    print(
        f"Rounds / Eval: {stats.rounds_run} round(s) | Evaluated: {stats.evaluated} "
        f"(Qualified: {stats.qualified} | Rejected: {stats.rejected} | "
        f"Needs Verification: {stats.needs_verification} | "
        f"Pre-filtered: {stats.prefiltered} | Duplicates: {stats.duplicates} | "
        f"Blocked: {stats.blocked} | Nav Errors: {stats.nav_errors} | "
        f"Planner Errors: {stats.planner_errors} | "
        f"Errors: {stats.failed} | Unprocessed: {stats.unprocessed})"
    )
    print(f"{'=' * 72}")
