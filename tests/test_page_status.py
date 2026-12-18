"""Offline unit tests for expired/404 listing detection and runner/store handling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src.browser.page_status import (
    detect_expired_or_missing_listing,
    detect_login_wall,
    detect_redirect_to_listing,
    detect_us_only_restriction,
    expand_remote_location_restrictions,
    is_signup_url,
    normalize_page_text,
)
from src.config import AppConfig
from src.discovery.store import SeenOpportunityStore
from src.models import CandidateContext, ControlMetadata, Opportunity
from src.runner import ApplicationRunner
from src.schemas import FormAction, OpportunityEvaluation, StepPlan


def _make_page(
    *,
    title: str = "",
    body_text: str = "",
    html: str = "",
    url: str = "https://example.com/jobs/1",
) -> object:
    class _FakeBodyLocator:
        def inner_text(self) -> str:
            return body_text

    class _FakePage:
        def __init__(self) -> None:
            self.url = url

        def title(self) -> str:
            return title

        def content(self) -> str:
            return html or f"<html><body>{body_text}</body></html>"

        def locator(self, selector: str) -> _FakeBodyLocator:
            assert selector == "body"
            return _FakeBodyLocator()

    return _FakePage()


class TestDeadOrExpiredListingDetector(unittest.TestCase):
    def test_detects_http_404_and_410_responses(self) -> None:
        clean_page = _make_page(title="Jobs", body_text="Welcome")
        for status_code in (404, 410):
            with self.subTest(status_code=status_code):
                reason = detect_expired_or_missing_listing(
                    clean_page,
                    response=SimpleNamespace(status=status_code),
                )
                self.assertIsNotNone(reason)
                assert reason is not None
                self.assertIn(str(status_code), reason)

        # HTTP 200 on a clean page must not trigger.
        self.assertIsNone(
            detect_expired_or_missing_listing(
                clean_page,
                response=SimpleNamespace(status=200),
            )
        )

    def test_detects_english_expired_and_startup_jobs_404_pages(self) -> None:
        cases = [
            (
                "startup.jobs 404",
                "404 | Startup Jobs",
                "404\nThis page doesn't exist.\nThe job you are looking for is no longer listed.",
                "<html><body><h1>404</h1><p>This page doesn't exist. It is no longer listed.</p></body></html>",
            ),
            ("page not found", "Page Not Found", "Sorry, page not found.", ""),
            ("job not found", "Careers", "Job not found in our system.", ""),
            ("no longer available", "Senior SWE", "This job is no longer available.", ""),
            (
                "no longer accepting",
                "Backend Engineer",
                "We are no longer accepting applications for this role.",
                "",
            ),
            ("position filled", "Acme Jobs", "This position has been filled.", ""),
            ("job expired", "Remote Jobs", "Sorry, this job has expired.", ""),
            ("listing expired", "Board", "This listing has expired.", ""),
            ("role closed", "Careers", "This role has been closed.", ""),
            (
                "standalone 404 heading",
                "Startup Jobs",
                "404\nOops, nothing here.",
                "<html><body><h1>404</h1><p>Oops, nothing here.</p></body></html>",
            ),
        ]
        for label, title, body, html in cases:
            with self.subTest(case=label):
                page = _make_page(title=title, body_text=body, html=html)
                reason = detect_expired_or_missing_listing(page)
                self.assertIsNotNone(reason, f"Expected dead listing detection for: {label}")

    def test_detects_polish_expired_and_not_found_pages(self) -> None:
        polish_cases = [
            ("nie znaleziono strony", "Błąd 404", "Nie znaleziono strony o podanym adresie."),
            ("strona nie istnieje", "Praca IT", "Przepraszamy, ta strona nie istnieje."),
            ("ogloszenie wygaslo", "Oferta pracy", "To ogłoszenie wygasło wczoraj."),
            ("oferta wygasla", "NoFluffJobs", "Wybrana oferta wygasła."),
            ("oferta nieaktualna", "JustJoinIT", "Przepraszamy, oferta nieaktualna."),
            ("rekrutacja zakonczona", "Kariera", "Rekrutacja zakończona — dziękujemy za udział."),
            ("nie jest juz dostepne", "Pracuj.pl", "To ogłoszenie nie jest już dostępne."),
        ]
        for label, title, body in polish_cases:
            with self.subTest(case=label):
                page = _make_page(title=title, body_text=body)
                reason = detect_expired_or_missing_listing(page)
                self.assertIsNotNone(reason, f"Expected Polish dead listing detection for: {label}")

    def test_avoids_false_positives_on_normal_job_descriptions(self) -> None:
        normal_pages = [
            _make_page(
                title="Senior Backend Software Engineer — Northstar",
                body_text=(
                    "Design resilient REST APIs and handle HTTP 404 and 500 status codes cleanly. "
                    "Salary range: 40400 PLN/month or $9,000 USD/month. "
                    "Office located at Building 404, Tech Park (fully remote)."
                ),
            ),
            _make_page(
                title="Full-Stack Engineer (.NET / React)",
                body_text=(
                    "Build scalable SaaS applications, implement custom 404 error handling pages, "
                    "and mentor junior engineers. Apply now to join our distributed team!"
                ),
            ),
            _make_page(
                title="Solutions Architect — Global Remote",
                body_text=(
                    "Partner with enterprise customers across EMEA. Experience with OAuth 2.0, "
                    "PostgreSQL, Docker, and cloud architecture required."
                ),
            ),
        ]
        for idx, page in enumerate(normal_pages):
            with self.subTest(idx=idx):
                self.assertIsNone(
                    detect_expired_or_missing_listing(
                        page,
                        response=SimpleNamespace(status=200),
                    )
                )

    def test_normalize_page_text_folds_polish_diacritics_and_apostrophes(self) -> None:
        self.assertEqual(
            normalize_page_text("  Ogłoszenie wygasło — This page doesn’t exist  "),
            "ogloszenie wygaslo — this page doesn't exist",
        )


    def test_detects_removed_job_banner_without_false_positives(self) -> None:
        normal_title = "Senior .NET Engineer — Built In"
        normal_body = "Build distributed systems with C# and React. Apply now."
        with self.subTest(case="happy_builtin_banner"):
            page = _make_page(
                title=normal_title,
                body_text=(
                    "Sorry, this job was removed at 10:40 a.m. (UTC) on Friday, Jul 17, 2026\n"
                    + normal_body
                ),
            )
            reason = detect_expired_or_missing_listing(page, response=SimpleNamespace(status=200))
            self.assertIsNotNone(reason)
            assert reason is not None
            self.assertIn("this job was removed", reason)

        with self.subTest(case="boundary_casing_typography_and_polish"):
            for title, body in (
                ("Platform Engineer", "THIS JOB HAS BEEN REMOVED. We’re sorry — it’s gone."),
                ("Oferta pracy", "Oferta została usunięta przez pracodawcę."),
                ("Ogłoszenie", "Ogłoszenie zostało usunięte."),
                ("Role", "This posting has been removed by the employer."),
            ):
                with self.subTest(body=body):
                    self.assertIsNotNone(
                        detect_expired_or_missing_listing(_make_page(title=title, body_text=body))
                    )

        with self.subTest(case="invalid_empty_page"):
            self.assertIsNone(detect_expired_or_missing_listing(_make_page(title="", body_text="")))

        with self.subTest(case="guardrail_engineering_text_false_positives"):
            for body in (
                "Ensure no job was removed from the queue without acknowledgement.",
                "We removed legacy services and migrated to .NET 10.",
                "Background jobs are removed after 30 days of retention.",
            ):
                with self.subTest(body=body):
                    self.assertIsNone(
                        detect_expired_or_missing_listing(
                            _make_page(title=normal_title, body_text=body),
                            response=SimpleNamespace(status=200),
                        )
                    )


class TestRunnerNeedsVerificationFlow(unittest.TestCase):
    def test_runner_marks_404_listing_needs_verification_skips_planner_and_continues_batch(
        self,
    ) -> None:
        opp_dead = Opportunity(
            id="opp_dead",
            title="Expired Startup Role",
            organization="GhostStartup",
            apply_url="https://startup.jobs/expired-role-123",
            opportunity_description="Python / .NET role.",
            source_name="web_search",
        )
        opp_live = Opportunity(
            id="opp_live",
            title="Live Backend Engineer",
            organization="Northstar",
            apply_url="https://ats.northstar.example.com/apply/456",
            opportunity_description="Python / .NET role.",
            source_name="remotive",
        )

        eval_map = {
            "opp_dead": OpportunityEvaluation(
                fit_score=84,
                opportunity_type="software_engineer",
                should_apply=True,
                summary="Good match on description.",
            ),
            "opp_live": OpportunityEvaluation(
                fit_score=90,
                opportunity_type="software_engineer",
                should_apply=True,
                summary="Strong live match.",
            ),
        }

        class _FakeEvaluator:
            def evaluate(self, opportunity, **_kw):
                return eval_map[opportunity.id]

        class _TabPage:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.url = ""
                self.closed = False

            def goto(self, url: str, wait_until: str = "domcontentloaded"):
                del wait_until
                self.url = url
                if "startup.jobs" in url:
                    return SimpleNamespace(status=404)
                return SimpleNamespace(status=200)

            def wait_for_timeout(self, _ms: int) -> None:
                pass

            def title(self) -> str:
                if "startup.jobs" in self.url:
                    return "404 — Startup Jobs"
                return "Apply — Northstar"

            def content(self) -> str:
                if "startup.jobs" in self.url:
                    return "<html><body><h1>404</h1><p>This page doesn't exist. No longer listed.</p></body></html>"
                return "<html><body><form><input name='email' /></form></body></html>"

            def locator(self, selector: str):
                del selector
                text = (
                    "404 This page doesn't exist. No longer listed."
                    if "startup.jobs" in self.url
                    else "Apply for Live Backend Engineer"
                )
                return SimpleNamespace(inner_text=lambda: text)

            def screenshot(self, full_page: bool = False, type: str = "png") -> bytes:
                del full_page, type
                return b"png"

            def close(self) -> None:
                self.closed = True

        class _SharedCtx:
            def __init__(self) -> None:
                self.pages: list[_TabPage] = [_TabPage(0)]
                self.new_page_calls = 0
                self.closed = False

            def new_page(self) -> _TabPage:
                self.new_page_calls += 1
                p = _TabPage(len(self.pages))
                self.pages.append(p)
                return p

            def close(self) -> None:
                self.closed = True

        shared_ctx = _SharedCtx()

        class _PWCM:
            def __enter__(self):
                return SimpleNamespace(
                    chromium=SimpleNamespace(
                        launch_persistent_context=lambda **_kw: shared_ctx
                    )
                )

            def __exit__(self, *_a):
                return False

        planner_calls: list[str] = []
        notifications: list[tuple[str, str]] = []
        input_prompts: list[str] = []

        class _RecNotifier:
            def notify(self, title: str, message: str) -> bool:
                notifications.append((title, message))
                return True

        control = ControlMetadata(
            field_id="f_0",
            frame_idx=0,
            frame_url="https://ats.northstar.example.com/apply/456",
            tag="input",
            role="",
            control_type="text",
            name="email",
            element_id="email",
            label="Email",
            placeholder="",
            required=True,
            current_value="",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            store = SeenOpportunityStore(tmp_path / "seen.db")
            runner = ApplicationRunner(
                config=AppConfig(
                    gemini_api_key="test-key",
                    chrome_profile_dir=tmp_path / "chrome",
                    evaluate_only=False,
                    target_matches=5,
                    max_evaluations=10,
                ),
                evaluator=_FakeEvaluator(),  # type: ignore[arg-type]
                planner=SimpleNamespace(
                    plan_step=lambda **kw: (
                        planner_calls.append(kw["opportunity"].id)
                        or StepPlan(
                            actions=[FormAction(action="stop_for_user", reasoning="Ready")],
                            status_message="Ready",
                        )
                    )
                ),  # type: ignore[arg-type]
                inspector=SimpleNamespace(collect_controls=lambda p: ([control], {0: p})),  # type: ignore[arg-type]
                executor=SimpleNamespace(
                    execute=lambda **_kw: SimpleNamespace(
                        should_stop=True,
                        reason="Ready",
                        executed_actions=(),
                        guardrail_triggered=False,
                        filled_fields_delta=0,
                    )
                ),  # type: ignore[arg-type]
                notifier=_RecNotifier(),
                seen_store=store,
                input_fn=lambda prompt: (input_prompts.append(prompt) or ""),
            )

            with mock.patch("src.runner.sync_playwright", return_value=_PWCM()):
                summaries = runner.run_all(
                    [opp_dead, opp_live],
                    candidate_context=CandidateContext(profile=None, resume_text="Python"),
                )

            self.assertEqual(len(summaries), 2)
            self.assertTrue(summaries[0].needs_verification)
            self.assertFalse(summaries[1].needs_verification)
            # FormPlanner must NEVER be called for the dead/404 page.
            self.assertEqual(planner_calls, ["opp_live"])
            # Persisted in SQLite as decision='needs_verification' (and seen for future runs).
            self.assertTrue(store.is_seen(opp_dead))
            self.assertEqual(store.get_decision(opp_dead), "needs_verification")
            self.assertEqual(store.get_decision(opp_live), "pass")
            # Stats count needs_verification accurately and do not count dead pages as qualified.
            assert runner.last_run_stats is not None
            self.assertEqual(runner.last_run_stats.needs_verification, 1)
            self.assertEqual(runner.last_run_stats.qualified, 1)
            self.assertEqual(runner.last_run_stats.evaluated, 2)
            # Dead 404 tab was auto-closed immediately; live ATS tab remained open until final review.
            self.assertTrue(shared_ctx.pages[0].closed)
            self.assertFalse(shared_ctx.pages[1].closed)
            self.assertEqual(len(notifications), 1)
            self.assertEqual(shared_ctx.new_page_calls, 1)
            self.assertEqual(len(input_prompts), 1)
            self.assertTrue(shared_ctx.closed)

    def test_runner_detects_expired_listing_after_navigation_into_new_tab(self) -> None:
        opp = Opportunity(
            id="opp_nav_dead",
            title="Platform Engineer",
            organization="BoardCorp",
            apply_url="https://board.example.com/jobs/777",
            opportunity_description="Build cloud APIs.",
            source_name="web_search",
        )
        passing_eval = OpportunityEvaluation(
            fit_score=85,
            opportunity_type="software_engineer",
            should_apply=True,
            summary="Good fit.",
        )

        class _Page:
            def __init__(self, url: str, title_text: str, body_text: str) -> None:
                self.url = url
                self._title = title_text
                self._body = body_text
                self.closed = False

            def close(self) -> None:
                self.closed = True

            def goto(self, url: str, wait_until: str = "domcontentloaded"):
                del wait_until
                self.url = url
                return SimpleNamespace(status=200)

            def wait_for_timeout(self, _ms: int) -> None:
                pass

            def title(self) -> str:
                return self._title

            def content(self) -> str:
                return f"<html><body>{self._body}</body></html>"

            def locator(self, _selector: str):
                return SimpleNamespace(inner_text=lambda: self._body)

            def screenshot(self, full_page: bool = False, type: str = "png") -> bytes:
                del full_page, type
                return b"png"

        landing_page = _Page(
            "https://board.example.com/jobs/777",
            "Platform Engineer — BoardCorp",
            "Apply on company site",
        )
        expired_ats_tab = _Page(
            "https://ats.boardcorp.example.com/jobs/777",
            "Oferta pracy",
            "Przepraszamy, ogłoszenie wygasło.",
        )
        pages = [landing_page]
        fake_ctx = SimpleNamespace(
            pages=pages,
            new_page=lambda: landing_page,
            close=lambda: None,
        )

        class _PWCM:
            def __enter__(self):
                return SimpleNamespace(
                    chromium=SimpleNamespace(
                        launch_persistent_context=lambda **_kw: fake_ctx
                    )
                )

            def __exit__(self, *_a):
                return False

        planner_steps = {"count": 0}

        def _plan_step(**_kw):
            planner_steps["count"] += 1
            return StepPlan(
                actions=[FormAction(field_id="f_0", action="click", reasoning="Open ATS")],
                status_message="Clicking Apply on company site",
            )

        class _OpeningExecutor:
            active_page = None

            def execute(self, **_kw):
                pages.append(expired_ats_tab)
                self.active_page = expired_ats_tab
                return SimpleNamespace(
                    should_stop=False,
                    reason="Switched to new tab",
                    executed_actions=("click(f_0)",),
                    guardrail_triggered=False,
                    filled_fields_delta=0,
                )

        apply_ctrl = ControlMetadata(
            field_id="f_0",
            frame_idx=0,
            frame_url=landing_page.url,
            tag="a",
            role="",
            control_type="link",
            name="",
            element_id="",
            label="Apply on company site",
            placeholder="",
            required=False,
            current_value="Apply on company site",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            store = SeenOpportunityStore(tmp_path / "seen.db")
            runner = ApplicationRunner(
                config=AppConfig(
                    gemini_api_key="test-key",
                    chrome_profile_dir=tmp_path / "chrome",
                    evaluate_only=False,
                    max_steps=4,
                ),
                evaluator=SimpleNamespace(evaluate=lambda **_kw: passing_eval),  # type: ignore[arg-type]
                planner=SimpleNamespace(plan_step=_plan_step),  # type: ignore[arg-type]
                inspector=SimpleNamespace(collect_controls=lambda p: ([apply_ctrl], {0: p})),  # type: ignore[arg-type]
                executor=_OpeningExecutor(),  # type: ignore[arg-type]
                notifier=SimpleNamespace(notify=lambda _t, _m: True),  # type: ignore[arg-type]
                seen_store=store,
                input_fn=lambda _p: "",
            )

            with mock.patch("src.runner.sync_playwright", return_value=_PWCM()):
                summary = runner.run_single(
                    opportunity=opp,
                    candidate_context=CandidateContext(profile=None, resume_text="Python"),
                )

            self.assertTrue(summary.needs_verification)
            # Planner ran only once on the landing page, NOT on the expired ATS tab!
            self.assertEqual(planner_steps["count"], 1)
            self.assertEqual(store.get_decision(opp), "needs_verification")
            self.assertTrue(expired_ats_tab.closed)

    def test_detect_us_only_restriction_contract(self) -> None:
        cases = [
            (
                "webstaurantstore",
                _make_page(
                    title="Software Developer",
                    body_text=(
                        "Legal residents of one of the following states: (AK, AL, ...). "
                        "H-1B Visa Sponsorship Not Available, W2 only."
                    ),
                ),
                True,
            ),
            (
                "w2_contract",
                _make_page(title="Backend", body_text="This is a W-2 only / W2 contract position."),
                True,
            ),
            (
                "must_reside_us",
                _make_page(title="Engineer", body_text="Applicants must reside in the United States."),
                True,
            ),
            (
                "remote_eu_poland_philippines",
                _make_page(
                    title="Remote Engineer",
                    body_text="Remote role open to candidates in EU, Poland, Philippines, or global.",
                ),
                False,
            ),
            ("empty_body", _make_page(title="", body_text=""), False),
            ("invalid_none_page", None, False),
        ]
        for label, page, should_detect in cases:
            with self.subTest(case=label):
                reason = detect_us_only_restriction(page)
                if should_detect:
                    self.assertIsNotNone(reason, f"Expected US-only detection for {label}")
                else:
                    self.assertIsNone(reason, f"Unexpected US-only detection for {label}: {reason}")

    def test_runner_auto_closes_us_only_listing_on_initial_load_and_tab_switch(self) -> None:
        opp = Opportunity(
            id="opp_us_only_tab",
            title="Senior .NET Developer",
            organization="WebstaurantStore",
            apply_url="https://board.example.com/jobs/us-only",
            opportunity_description="Remote engineer",
            opportunity_type_hint="software_engineer",
            source_name="web_search",
        )
        passing_eval = OpportunityEvaluation(
            opportunity_type="software_engineer",
            fit_score=85,
            should_apply=True,
            summary="Strong fit.",
        )
        apply_ctrl = ControlMetadata(
            field_id="f_0",
            frame_idx=0,
            frame_url="https://board.example.com/jobs/us-only",
            tag="a",
            role="",
            control_type="link",
            name="",
            element_id="",
            label="Apply on company site",
            placeholder="",
            required=False,
            current_value="Apply on company site",
        )

        for scenario in ("initial_load", "post_navigation"):
            with self.subTest(scenario=scenario):
                class _ClosablePage:
                    def __init__(self, url: str, body: str) -> None:
                        self.url = url
                        self._body = body
                        self.closed = False

                    def goto(self, _u: str, **_kw):
                        return SimpleNamespace(status=200)

                    def wait_for_timeout(self, _ms: int) -> None:
                        pass

                    def title(self) -> str:
                        return "Senior .NET Developer"

                    def content(self) -> str:
                        return f"<html><body>{self._body}</body></html>"

                    def locator(self, _s: str):
                        body = self._body
                        return SimpleNamespace(inner_text=lambda: body)

                    def screenshot(self, **_kw) -> bytes:
                        return b"png"

                    def is_closed(self) -> bool:
                        return self.closed

                    def close(self) -> None:
                        self.closed = True

                if scenario == "initial_load":
                    initial_page = _ClosablePage(
                        opp.apply_url,
                        "Legal residents of one of the following states: (AK, AL). H-1B Visa Sponsorship Not Available, W2 only.",
                    )
                    pages = [initial_page]
                    expected_planner_calls = 0
                else:
                    initial_page = _ClosablePage(opp.apply_url, "Click Apply to continue.")
                    ats_page = _ClosablePage(
                        "https://ats.example.com/apply",
                        "Must be authorized to work in the U.S. without sponsorship.",
                    )
                    pages = [initial_page]
                    expected_planner_calls = 1

                fake_ctx = SimpleNamespace(pages=pages, new_page=lambda: pages[0], close=lambda: None)

                class _PWCM:
                    def __enter__(self):
                        return SimpleNamespace(
                            chromium=SimpleNamespace(launch_persistent_context=lambda **_kw: fake_ctx)
                        )

                    def __exit__(self, *_a):
                        return False

                planner_calls = {"count": 0}

                def _plan_step(**_kw):
                    planner_calls["count"] += 1
                    return StepPlan(
                        actions=[FormAction(field_id="f_0", action="click", reasoning="Open ATS")],
                        status_message="Clicking Apply",
                    )

                class _OpeningExecutor:
                    active_page = None

                    def execute(self, **_kw):
                        if scenario == "post_navigation":
                            pages.append(ats_page)
                            self.active_page = ats_page
                        return SimpleNamespace(
                            should_stop=False,
                            reason="Clicked",
                            executed_actions=("click(f_0)",),
                            guardrail_triggered=False,
                            filled_fields_delta=0,
                        )

                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = Path(tmp_dir)
                    store = SeenOpportunityStore(tmp_path / "seen.db")
                    runner = ApplicationRunner(
                        config=AppConfig(
                            gemini_api_key="test-key",
                            chrome_profile_dir=tmp_path / "chrome",
                            evaluate_only=False,
                            max_steps=4,
                        ),
                        evaluator=SimpleNamespace(evaluate=lambda **_kw: passing_eval),  # type: ignore[arg-type]
                        planner=SimpleNamespace(plan_step=_plan_step),  # type: ignore[arg-type]
                        inspector=SimpleNamespace(collect_controls=lambda p: ([apply_ctrl], {0: p})),  # type: ignore[arg-type]
                        executor=_OpeningExecutor(),  # type: ignore[arg-type]
                        notifier=SimpleNamespace(notify=lambda _t, _m: True),  # type: ignore[arg-type]
                        seen_store=store,
                        input_fn=lambda _p: "",
                    )
                    with mock.patch("src.runner.sync_playwright", return_value=_PWCM()):
                        summary = runner.run_single(
                            opportunity=opp,
                            candidate_context=CandidateContext(profile=None, resume_text="Python"),
                            keep_browser_open=True,
                        )

                    self.assertFalse(summary.needs_verification)
                    self.assertEqual(planner_calls["count"], expected_planner_calls)
                    self.assertEqual(store.get_decision(opp), "reject")
                    self.assertEqual(runner._open_handoff_tabs, 0)
                    for tracked_page in pages:
                        self.assertTrue(tracked_page.closed)

    def test_detect_redirect_to_listing_contract(self) -> None:
        himalayas = "https://himalayas.app/companies/commandlink/jobs/solutions-engineer-8417919408"
        job = "https://x.example/jobs/123"
        greenhouse = "https://boards.greenhouse.io/acme/jobs/4123456"
        # (case, apply_url, final_url, expected path in the reason or None)
        cases = [
            ("happy: Himalayas evidence", himalayas, "https://himalayas.app/jobs", "/jobs"),
            ("happy: site root", job, "https://x.example/", "/"),
            ("happy: root without slash", job, "https://x.example", "/"),
            ("happy: careers with query", job, "https://x.example/careers/?expired=1", "/careers/"),
            ("happy: search", job, "https://x.example/search?q=net", "/search"),
            ("happy: remote-jobs, uppercase", job, "https://x.example/Remote-Jobs", "/Remote-Jobs"),
            (
                "happy: known board list page",
                "https://builtin.com/job/senior-net-engineer-full-stack/12874730",
                "https://builtin.com/jobs/remote/dev-engineering/c-sharp",
                "/jobs/remote/dev-engineering/c-sharp",
            ),
            ("happy: depth-1 ancestor", greenhouse, "https://boards.greenhouse.io/acme?error=true", "/acme"),
            ("boundary: depth-2 ancestor", "https://x.example/a/b/c", "https://x.example/a/b", None),
            ("boundary: unchanged", job, job, None),
            ("boundary: apply form below the job", job, f"{job}/apply", None),
            ("boundary: ref added", job, f"{job}?ref=feed", None),
            ("boundary: other query added", job, f"{job}?step=2", None),
            ("boundary: fragment added", job, f"{job}#apply", None),
            ("boundary: trailing slash", job, f"{job}/", None),
            ("boundary: list URL opened on purpose", "https://x.example/jobs", "https://x.example/jobs/?p=1", None),
            (
                "boundary: www added (from logs)",
                "https://collective.work/jobs/en/senior-c-software-developer-freelance-nsxx",
                "https://www.collective.work/jobs/en/senior-c-software-developer-freelance-nsxx",
                None,
            ),
            (
                "boundary: moved to a deeper job page (from logs)",
                "https://9am.works/jobs/net-developer-c-apis-contract-job_contractoruk_569529",
                "https://nova.9am.works/jobs/net-developer-c-apis-contract-bce0f91b-298e-5d4d-dc9c-134954cd1154",
                None,
            ),
            ("invalid: empty final", job, "", None),
            ("invalid: empty apply", "", "https://x.example/jobs", None),
            ("invalid: malformed final", job, "https://[bad/jobs", None),
            ("invalid: malformed apply", "https://[bad/jobs/1", "https://x.example/jobs", None),
            ("invalid: blank tab", job, "about:blank", None),
            ("guardrail: embedded job keeps its id", greenhouse, "https://acme.example/careers?gh_jid=4123456", None),
            ("guardrail: other job id is still a list", greenhouse, "https://acme.example/careers?page=9999", "/careers"),
            ("guardrail: segment prefix is no ancestor", "https://x.example/jobs-it/1", "https://x.example/jobs-i", None),
        ]
        for case, apply_url, final_url, path in cases:
            with self.subTest(case=case):
                reason = detect_redirect_to_listing(apply_url=apply_url, final_url=final_url)
                self.assertEqual(reason, None if path is None else f"redirected to listing ({path})")

    def test_detect_login_wall_contract(self) -> None:
        apply_url = "https://techfetch.com/job-description/senior-dotnet-developer-j3630835"

        def make_page(url: str, body: str = "Apply here", passwords: int = 0) -> object:
            page = _make_page(title="Jobs", body_text=body, url=url)
            body_locator = page.locator  # type: ignore[attr-defined]
            page.locator = lambda sel: (  # type: ignore[attr-defined]
                body_locator(sel) if sel == "body" else SimpleNamespace(count=lambda: passwords)
            )
            return page

        class _BrokenPage:
            @property
            def url(self) -> str:
                raise RuntimeError("page crashed")

        # (case, page, is_wall)
        cases = [
            ("happy: TechFetch redirect", make_page("https://www.techfetch.com/js/js_login.aspx"), True),
            ("happy: /login", make_page("https://x.example/login"), True),
            ("happy: nested sign-in", make_page("https://x.example/account/sign-in"), True),
            ("happy: signin with query", make_page("https://x.example/signin?next=/jobs/1"), True),
            ("boundary: uppercase, trailing slash", make_page("https://x.example/Account/LogIn/"), True),
            ("boundary: login directory", make_page("https://x.example/login/oauth/authorize"), True),
            ("boundary: password form + sign in", make_page(apply_url, "Sign in to continue", 1), True),
            ("boundary: password form, Polish", make_page(apply_url, "Zaloguj się, aby aplikować", 1), True),
            ("boundary: password without wording", make_page(apply_url, "Choose a password", 1), False),
            ("boundary: wording without password", make_page(apply_url, "Sign in or apply as guest"), False),
            ("invalid: None page", None, False),
            ("invalid: empty page", make_page("", ""), False),
            ("invalid: page.url raises", _BrokenPage(), False),
            ("guardrail: blog slug", make_page("https://x.example/blog/login-tips-for-devs"), False),
            ("guardrail: oauth job slug", make_page("https://x.example/jobs/oauth-engineer-123"), False),
            ("guardrail: signing slug", make_page("https://x.example/jobs/designer-signing-bonus"), False),
            ("guardrail: login only in query", make_page("https://x.example/jobs/1?from=/login"), False),
            ("guardrail: login only in host", make_page("https://login.example/jobs/1"), False),
        ]
        for case, page, is_wall in cases:
            with self.subTest(case=case):
                self.assertEqual(detect_login_wall(page, original_url=apply_url) is not None, is_wall)

        arc_signup = (
            "https://arc.dev/signup?publicRandomKey=omkk00rxnn&isExternalJob=true"
            "&to=https%3A%2F%2Farc.dev%2Fremote-jobs%2Fj%2Fredirect%2Fomkk00rxnn"
        )
        # (case, url, is_wall, is_signup)
        signup_cases = [
            ("happy: arc.dev signup", arc_signup, True, True),
            ("happy: WWR register", "https://weworkremotely.com/job-seekers/account/register?alert=x", True, True),
            ("boundary: sign-up, trailing slash", "https://x.example/Sign-Up/", True, True),
            ("boundary: create-account", "https://x.example/create-account", True, True),
            ("boundary: extension", "https://x.example/js/js_register.aspx", True, True),
            ("boundary: login wins over signup", "https://x.example/register/login", True, False),
            ("boundary: plain login", "https://x.example/login", True, False),
            ("invalid: empty", "", False, False),
            ("invalid: malformed", "https://[bad/signup", False, False),
            ("guardrail: registered nurse job", "https://x.example/jobs/registered-nurse-123", False, False),
            ("guardrail: blog slug", "https://x.example/blog/signup-flow-ux", False, False),
            ("guardrail: job slug", "https://x.example/careers/register-interest-engineer", False, False),
            ("guardrail: signup only in query", "https://x.example/jobs/1?next=/signup", False, False),
        ]
        for case, url, is_wall, is_signup in signup_cases:
            with self.subTest(case=case):
                reason = detect_login_wall(make_page(url), original_url=apply_url)
                self.assertEqual(reason is not None, is_wall)
                self.assertIs(is_signup_url(url), is_signup)

        with self.subTest(case="reason distinguishes a redirect from a direct login URL"):
            login = "https://x.example/login"
            self.assertIn("redirected", detect_login_wall(make_page(login), original_url=apply_url) or "")
            self.assertNotIn("redirected", detect_login_wall(make_page(login), original_url=login) or "")

    def test_expand_remote_location_restrictions_and_arc_dev_runner_reject(self) -> None:
        with self.subTest(case="happy_path_clicks_collapsed_toggle"):
            clicks = {"n": 0}
            waits: list[int] = []

            class _Toggle:
                def count(self) -> int:
                    return 1

                @property
                def first(self):
                    return self

                def is_visible(self) -> bool:
                    return True

                def get_attribute(self, name: str):
                    return "false" if name == "aria-expanded" else None

                def click(self) -> None:
                    clicks["n"] += 1

            fake_page = SimpleNamespace(
                url="https://arc.dev/remote-jobs/j/test-job",
                locator=lambda s: (
                    SimpleNamespace(inner_text=lambda: "Remote restrictions apply")
                    if s == "body"
                    else _Toggle()
                ),
                get_by_role=lambda *_a, **_kw: _Toggle(),
                get_by_text=lambda *_a, **_kw: _Toggle(),
                wait_for_timeout=lambda ms: waits.append(ms),
            )
            self.assertTrue(expand_remote_location_restrictions(fake_page))
            self.assertEqual(clicks["n"], 1)
            self.assertEqual(len(waits), 1)

        with self.subTest(case="boundary_already_expanded_not_clicked"):
            clicks = {"n": 0}

            class _ExpandedToggle:
                def count(self) -> int:
                    return 1

                @property
                def first(self):
                    return self

                def is_visible(self) -> bool:
                    return True

                def get_attribute(self, name: str):
                    return "true" if name == "aria-expanded" else None

                def click(self) -> None:
                    clicks["n"] += 1

            fake_page = SimpleNamespace(
                url="https://arc.dev/remote-jobs/j/test-job",
                locator=lambda s: (
                    SimpleNamespace(inner_text=lambda: "Remote restrictions apply")
                    if s == "body"
                    else _ExpandedToggle()
                ),
                get_by_role=lambda *_a, **_kw: _ExpandedToggle(),
                get_by_text=lambda *_a, **_kw: _ExpandedToggle(),
                wait_for_timeout=lambda _ms: None,
            )
            self.assertFalse(expand_remote_location_restrictions(fake_page))
            self.assertEqual(clicks["n"], 0)

        with self.subTest(case="invalid_none_page_returns_false"):
            self.assertFalse(expand_remote_location_restrictions(None))

        with self.subTest(case="runner_expands_arc_dev_and_rejects_us_only"):
            opp = Opportunity(
                id="opp_arc_us",
                title="Senior .NET Engineer",
                organization="ArcCo",
                apply_url="https://arc.dev/remote-jobs/j/test-arc-us",
                opportunity_description="Remote",
                source_name="web_search",
            )
            passing_eval = OpportunityEvaluation(
                opportunity_type="software_engineer",
                fit_score=85,
                should_apply=True,
                summary="Good fit.",
            )

            class _ArcPage:
                def __init__(self) -> None:
                    self.url = opp.apply_url
                    self.expanded = False
                    self.closed = False

                def goto(self, _u: str, **_kw):
                    return SimpleNamespace(status=200)

                def wait_for_timeout(self, _ms: int) -> None:
                    pass

                def title(self) -> str:
                    return "Arc Job"

                def content(self) -> str:
                    return f"<html><body>{self._body_text()}</body></html>"

                def _body_text(self) -> str:
                    if self.expanded:
                        return "Remote restrictions apply. Must be located in the United States."
                    return "Remote restrictions apply. See all remote locations"

                def locator(self, s: str):
                    if s == "body":
                        return SimpleNamespace(inner_text=self._body_text)
                    page_ref = self

                    class _Btn:
                        def count(self) -> int:
                            return 1

                        @property
                        def first(self):
                            return self

                        def is_visible(self) -> bool:
                            return True

                        def get_attribute(self, name: str):
                            return ("true" if page_ref.expanded else "false") if name == "aria-expanded" else None

                        def click(self) -> None:
                            page_ref.expanded = True

                    return _Btn()

                def get_by_role(self, *_a, **_kw):
                    return self.locator("button")

                def get_by_text(self, *_a, **_kw):
                    return self.locator("button")

                def is_closed(self) -> bool:
                    return self.closed

                def close(self) -> None:
                    self.closed = True

            arc_page = _ArcPage()
            fake_ctx = SimpleNamespace(pages=[arc_page], new_page=lambda: arc_page, close=lambda: None)

            class _PWCM:
                def __enter__(self):
                    return SimpleNamespace(
                        chromium=SimpleNamespace(launch_persistent_context=lambda **_kw: fake_ctx)
                    )

                def __exit__(self, *_a):
                    return False

            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                store = SeenOpportunityStore(tmp_path / "seen.db")
                runner = ApplicationRunner(
                    config=AppConfig(
                        gemini_api_key="test-key",
                        chrome_profile_dir=tmp_path / "chrome",
                        chrome_cdp_url="",
                        evaluate_only=False,
                    ),
                    evaluator=SimpleNamespace(evaluate=lambda **_kw: passing_eval),  # type: ignore[arg-type]
                    planner=SimpleNamespace(plan_step=lambda **_kw: AssertionError("Planner must not run")),  # type: ignore[arg-type]
                    inspector=None,  # type: ignore[arg-type]
                    executor=None,  # type: ignore[arg-type]
                    notifier=SimpleNamespace(notify=lambda _t, _m: True),  # type: ignore[arg-type]
                    seen_store=store,
                    input_fn=lambda _p: "",
                )
                with mock.patch("src.runner.sync_playwright", return_value=_PWCM()):
                    summary = runner.run_single(
                        opportunity=opp,
                        candidate_context=CandidateContext(profile=None, resume_text="Python"),
                    )
                self.assertEqual(store.get_decision(opp), "reject")
                self.assertTrue(arc_page.closed)
                self.assertFalse(summary.needs_verification)



_REMOVED_BANNER = "Sorry, this job was removed at 10:40 a.m. (UTC) on Friday, Jul 17, 2026"


class TestRunnerPerStepDeadListingRecheck(unittest.TestCase):
    def _run(
        self,
        *,
        banner_mode: str,
        cdp: bool = False,
        detector_side_effect: object | None = None,
    ) -> dict[str, object]:
        opp = Opportunity(
            id=f"opp_{banner_mode}",
            title="Senior .NET Engineer",
            organization="BuiltInCo",
            apply_url="https://builtin.example.com/job/senior-net-engineer/123",
            opportunity_description="C# / React role.",
            source_name="web_search",
        )
        state = {"planned": 0}

        def _banner_visible() -> bool:
            if banner_mode == "at_load":
                return True
            if banner_mode == "from_step2":
                return state["planned"] >= 1
            return False

        class _Page:
            def __init__(self) -> None:
                self.url = ""
                self.closed = False

            def goto(self, url: str, wait_until: str = "domcontentloaded"):
                del wait_until
                self.url = url
                return SimpleNamespace(status=200)

            def wait_for_timeout(self, _ms: int) -> None:
                pass

            def title(self) -> str:
                return "Senior .NET Engineer — BuiltInCo"

            def _text(self) -> str:
                base = "Senior .NET Engineer. Apply with your resume."
                return f"{_REMOVED_BANNER}\n{base}" if _banner_visible() else base

            def content(self) -> str:
                return f"<html><body><p>{self._text()}</p><form><input name='name'/></form></body></html>"

            def locator(self, selector: str):
                del selector
                return SimpleNamespace(inner_text=self._text)

            def screenshot(self, full_page: bool = False, type: str = "png") -> bytes:
                del full_page, type
                return b"png"

            def close(self) -> None:
                self.closed = True

        class _Ctx:
            def __init__(self) -> None:
                self.pages = [_Page()]
                self.closed = False

            def new_page(self):
                page = _Page()
                self.pages.append(page)
                return page

            def close(self) -> None:
                self.closed = True

        ctx = _Ctx()
        cdp_browser = SimpleNamespace(contexts=[ctx])

        class _PWCM:
            def __enter__(self):
                chromium = SimpleNamespace(launch_persistent_context=lambda **_kw: ctx)
                if cdp:
                    chromium.connect_over_cdp = lambda _url: cdp_browser
                return SimpleNamespace(chromium=chromium)

            def __exit__(self, *_a):
                return False

        planner_calls: list[str] = []
        notifications: list[tuple[str, str]] = []

        def _plan_step(**kw):
            planner_calls.append(kw["opportunity"].id)
            state["planned"] += 1
            return StepPlan(
                actions=[
                    FormAction(
                        field_id="f_0",
                        action="fill",
                        value=f"Alex {state['planned']}",
                        reasoning="Fill name",
                    )
                ],
                status_message="Filling",
            )

        control = ControlMetadata(
            field_id="f_0",
            frame_idx=0,
            frame_url=opp.apply_url,
            tag="input",
            role="",
            control_type="text",
            name="name",
            element_id="name",
            label="Name",
            placeholder="",
            required=True,
            current_value="",
        )
        evaluation = OpportunityEvaluation(
            fit_score=88,
            opportunity_type="software_engineer",
            should_apply=True,
            summary="Good fit.",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            store = SeenOpportunityStore(tmp_path / "seen.db")
            runner = ApplicationRunner(
                config=AppConfig(
                    gemini_api_key="test-key",
                    chrome_profile_dir=tmp_path / "chrome",
                    evaluate_only=False,
                    target_matches=5,
                    max_evaluations=10,
                    max_steps=4,
                    chrome_cdp_url="http://127.0.0.1:1" if cdp else "",
                    auto_launch_cdp_chrome=False,
                ),
                evaluator=SimpleNamespace(evaluate=lambda *_a, **_kw: evaluation),  # type: ignore[arg-type]
                planner=SimpleNamespace(plan_step=_plan_step),  # type: ignore[arg-type]
                inspector=SimpleNamespace(collect_controls=lambda p: ([control], {0: p})),  # type: ignore[arg-type]
                executor=SimpleNamespace(
                    execute=lambda **_kw: SimpleNamespace(
                        should_stop=banner_mode == "never",
                        reason="Ready for review",
                        executed_actions=("fill f_0",),
                        guardrail_triggered=False,
                        filled_fields_delta=1,
                    )
                ),  # type: ignore[arg-type]
                notifier=SimpleNamespace(
                    notify=lambda title, message: notifications.append((title, message)) or True
                ),
                seen_store=store,
                input_fn=lambda _prompt: "",
            )
            patches = [
                mock.patch("src.runner.sync_playwright", return_value=_PWCM()),
                mock.patch("src.runner._is_cdp_endpoint_reachable", return_value=True),
            ]
            if detector_side_effect is not None:
                patches.append(
                    mock.patch("src.runner.detect_expired_or_missing_listing", side_effect=detector_side_effect)
                )
            for patcher in patches:
                patcher.start()
            try:
                summaries = runner.run_all(
                    [opp],
                    candidate_context=CandidateContext(profile=None, resume_text="C#"),
                )
            finally:
                for patcher in reversed(patches):
                    patcher.stop()
            return {
                "summary": summaries[0],
                "decision": store.get_decision(opp),
                "planner_calls": planner_calls,
                "notifications": notifications,
                "page": ctx.pages[0],
                "ctx": ctx,
            }

    def test_per_step_recheck_contract(self) -> None:
        with self.subTest(case="happy_banner_appears_from_step2"):
            res = self._run(banner_mode="from_step2")
            self.assertEqual(len(res["planner_calls"]), 1)  # type: ignore[arg-type]
            self.assertEqual(res["decision"], "needs_verification")
            self.assertTrue(res["summary"].needs_verification)  # type: ignore[union-attr]
            self.assertTrue(res["page"].closed)  # type: ignore[union-attr]
            self.assertEqual(res["notifications"], [])

        with self.subTest(case="boundary_banner_at_load_unchanged"):
            res = self._run(banner_mode="at_load")
            self.assertEqual(res["planner_calls"], [])
            self.assertEqual(res["decision"], "needs_verification")
            self.assertTrue(res["page"].closed)  # type: ignore[union-attr]

        with self.subTest(case="invalid_detector_raises_mid_run_is_ignored"):
            calls = {"n": 0}

            def _first_ok_then_raise(*_a, **_kw):
                calls["n"] += 1
                if calls["n"] == 1:
                    return None
                raise RuntimeError("page crashed while reading body")

            res = self._run(banner_mode="never", detector_side_effect=_first_ok_then_raise)
            self.assertGreaterEqual(calls["n"], 2)
            self.assertEqual(len(res["planner_calls"]), 1)  # type: ignore[arg-type]
            self.assertFalse(res["summary"].needs_verification)  # type: ignore[union-attr]
            self.assertEqual(len(res["notifications"]), 1)  # type: ignore[arg-type]

        with self.subTest(case="guardrail_cdp_context_never_closed"):
            res = self._run(banner_mode="from_step2", cdp=True)
            self.assertEqual(res["decision"], "needs_verification")
            self.assertFalse(res["page"].closed)  # type: ignore[union-attr]  # User's own tab.
            self.assertTrue(res["ctx"].pages[-1].closed)  # type: ignore[union-attr]  # Runner's tab.
            self.assertFalse(res["ctx"].closed)  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
