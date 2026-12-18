"""Offline unit tests for runner tab ownership (CDP) and login-wall handling."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from src.browser.form_planner import PlanningError
from src.config import AppConfig
from src.discovery.store import SeenOpportunityStore
from src.models import CandidateContext, Opportunity
from src.runner import ApplicationRunner
from src.schemas import OpportunityEvaluation

APPLY_URL = "https://example.com/jobs/1"
DEAD_BODY = "This job was removed."
US_ONLY_BODY = "Applicants must reside in the United States."


class _FakePage:
    def __init__(
        self,
        *,
        url: str = "about:blank",
        body: str = "Apply here",
        final_url: str | None = None,
        password_fields: int = 0,
        opener: object | None = None,
        goto_error: Exception | None = None,
    ) -> None:
        self.url = url
        self.body = body
        self.final_url = final_url
        self.password_fields = password_fields
        self._opener = opener
        self.goto_error = goto_error
        self.on_wait = lambda: None
        self.goto_calls: list[str] = []
        self.close_calls = 0

    def goto(self, url: str, **_kw):
        self.goto_calls.append(url)
        if self.goto_error is not None:
            raise self.goto_error
        self.url = self.final_url or url
        return SimpleNamespace(status=200)

    def wait_for_timeout(self, _ms: int) -> None:
        self.on_wait()

    def title(self) -> str:
        return "Senior Engineer"

    def content(self) -> str:
        return f"<html><body>{self.body}</body></html>"

    def locator(self, selector: str):
        if selector == "body":
            return SimpleNamespace(inner_text=lambda: self.body)
        return SimpleNamespace(count=lambda: self.password_fields)

    def screenshot(self, **_kw) -> bytes:
        return b"png"

    def opener(self):
        return self._opener

    def is_closed(self) -> bool:
        return self.close_calls > 0

    def close(self) -> None:
        self.close_calls += 1


class _FakeContext:
    def __init__(self, pages: list[_FakePage], new_pages: list[object]) -> None:
        self.pages = list(pages)
        self._new_pages = list(new_pages)
        self.close_calls = 0

    def new_page(self) -> _FakePage:
        outcome = self._new_pages.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        self.pages.append(outcome)  # type: ignore[arg-type]
        return outcome  # type: ignore[return-value]

    def close(self) -> None:
        self.close_calls += 1


def _execution_result(
    *,
    should_stop: bool = True,
    actions: tuple[str, ...] = (),
    guardrail_triggered: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        should_stop=should_stop,
        reason="Ready",
        executed_actions=actions,
        guardrail_triggered=guardrail_triggered,
        filled_fields_delta=0,
    )


class _RunnerCase(unittest.TestCase):
    """Runs qualified opportunities against a fake browser context."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_path = Path(tmp.name)
        self._runs = 0

    def run_one(
        self,
        context: _FakeContext,
        *,
        cdp: bool = True,
        execute=None,
        vault: object | None = None,
        urls: tuple[str, ...] = (APPLY_URL,),
        plan_step=None,
    ) -> SimpleNamespace:
        self._runs += 1
        planner = mock.Mock()
        planner.plan_step.return_value = SimpleNamespace(actions=[], status_message="Ready")
        planner.plan_step.side_effect = plan_step
        inspector = mock.Mock()
        inspector.collect_controls.side_effect = lambda p: ([SimpleNamespace(field_id="f_0")], {0: p})
        executor = SimpleNamespace(active_page=None)
        executor.execute = execute or (lambda **_kw: _execution_result())
        chromium = (
            SimpleNamespace(connect_over_cdp=lambda _url: SimpleNamespace(contexts=[context]))
            if cdp
            else SimpleNamespace(launch_persistent_context=lambda **_kw: context)
        )
        playwright_cm = mock.MagicMock()
        playwright_cm.__enter__.return_value = SimpleNamespace(chromium=chromium)
        playwright_cm.__exit__.return_value = False
        store = SeenOpportunityStore(self.tmp_path / f"seen_{self._runs}.db")
        notifier = mock.Mock()
        runner = ApplicationRunner(
            config=AppConfig(
                gemini_api_key="test-key",
                chrome_profile_dir=self.tmp_path / "profile",
                chrome_cdp_url="http://127.0.0.1:9222" if cdp else "",
                max_steps=4,
            ),
            evaluator=SimpleNamespace(  # type: ignore[arg-type]
                evaluate=lambda **_kw: OpportunityEvaluation(
                    fit_score=90,
                    opportunity_type="software_engineer",
                    should_apply=True,
                    summary="Great fit.",
                )
            ),
            planner=planner,
            inspector=inspector,
            executor=executor,  # type: ignore[arg-type]
            notifier=notifier,
            seen_store=store,
            vault=vault,  # type: ignore[arg-type]
            input_fn=lambda _p: "",
        )
        specs = (
            ("Senior Engineer", "Acme", "Build APIs."),
            ("Data Architect", "Globex", "Design warehouses."),
            ("Security Consultant", "Initech", "Audit OAuth flows."),
        )
        opportunities = [
            Opportunity(f"opp_{i}", title, org, url, text)
            for i, (url, (title, org, text)) in enumerate(zip(urls, specs), start=1)
        ]
        error: Exception | None = None
        summaries: list = []
        with (
            mock.patch("src.runner.sync_playwright", return_value=playwright_cm),
            mock.patch("src.runner._is_cdp_endpoint_reachable", return_value=True),
        ):
            try:
                summaries = runner.run_all(
                    opportunities,
                    candidate_context=CandidateContext(profile=None, resume_text="Python"),
                )
            except RuntimeError as exc:
                error = exc
        return SimpleNamespace(
            summaries=summaries,
            error=error,
            planner=planner,
            inspector=inspector,
            notifier=notifier,
            stats=runner.last_run_stats,
            decision=store.get_decision(opportunities[0]),
            decisions=[store.get_decision(opp) for opp in opportunities],
            seen=[store.is_seen(opp) for opp in opportunities],
        )

    def assert_untouched(self, *pages: _FakePage) -> None:
        for page in pages:
            self.assertEqual(page.goto_calls, [])
            self.assertEqual(page.close_calls, 0)


class TestRunnerTabOwnership(_RunnerCase):
    def test_cdp_session_opens_own_tab_and_never_touches_user_tabs(self) -> None:
        with self.subTest(case="happy: two pre-existing tabs, qualified listing"):
            user_tabs = [_FakePage(url="https://mail.example"), _FakePage(url="https://docs.example")]
            own = _FakePage()
            self.run_one(_FakeContext(user_tabs, [own]))
            self.assertEqual(own.goto_calls, [APPLY_URL])
            self.assertEqual(own.close_calls, 0)
            self.assert_untouched(*user_tabs)

        with self.subTest(case="boundary: context without pages"):
            own = _FakePage()
            self.run_one(_FakeContext([], [own]))
            self.assertEqual(own.goto_calls, [APPLY_URL])

        with self.subTest(case="boundary: sole user tab survives a dead listing"):
            user_tab, own = _FakePage(url="https://mail.example", body=DEAD_BODY), _FakePage(body=DEAD_BODY)
            context = _FakeContext([user_tab], [own])
            result = self.run_one(context)
            self.assertEqual(result.decision, "needs_verification")
            self.assertEqual(own.close_calls, 1)
            self.assert_untouched(user_tab)
            self.assertEqual(context.close_calls, 0)

        with self.subTest(case="invalid: new_page fails once, then recovers after reconnect"):
            user_tab, own = _FakePage(), _FakePage()
            result = self.run_one(_FakeContext([user_tab], [RuntimeError("target closed"), own]))
            self.assertIsNone(result.error)
            self.assertEqual(own.goto_calls, [APPLY_URL])
            self.assert_untouched(user_tab)

        with self.subTest(case="invalid: new_page keeps failing"):
            user_tab = _FakePage()
            context = _FakeContext([user_tab], [RuntimeError("down"), RuntimeError("still down")])
            result = self.run_one(context)
            self.assertEqual(str(result.error), "still down")
            self.assert_untouched(user_tab)
            self.assertEqual(context.close_calls, 0)

    def test_cdp_auto_close_paths_only_close_runner_tabs(self) -> None:
        for case, body, decision in (
            ("dead listing", DEAD_BODY, "needs_verification"),
            ("US-only", US_ONLY_BODY, "reject"),
        ):
            with self.subTest(case=f"guardrail: {case} on initial load"):
                user_tab, own = _FakePage(), _FakePage(body=body)
                context = _FakeContext([user_tab], [own])
                result = self.run_one(context)
                self.assertEqual(result.decision, decision)
                self.assertEqual(own.close_calls, 1)
                self.assert_untouched(user_tab)
                self.assertEqual(context.close_calls, 0)

            for opened_by_runner in (True, False):
                with self.subTest(case=f"guardrail: {case} after tab switch", runner_popup=opened_by_runner):
                    user_tab, own = _FakePage(), _FakePage()
                    context = _FakeContext([user_tab], [own])
                    new_tab = _FakePage(
                        url="https://other.example/x",
                        body=body,
                        opener=own if opened_by_runner else None,
                    )

                    def execute(**_kw):
                        context.pages.append(new_tab)
                        return _execution_result(should_stop=False)

                    result = self.run_one(context, execute=execute)
                    self.assertEqual(result.decision, decision)
                    self.assertEqual(own.close_calls, 1)
                    self.assertEqual(new_tab.close_calls, 1 if opened_by_runner else 0)
                    self.assert_untouched(user_tab)
                    self.assertEqual(context.close_calls, 0)

    def test_persistent_context_still_reuses_and_closes_its_initial_tab(self) -> None:
        for case, body, close_calls in (("handoff", "Apply here", 0), ("dead listing", DEAD_BODY, 1)):
            with self.subTest(case=case):
                initial = _FakePage(body=body)
                context = _FakeContext([initial], [])
                self.run_one(context, cdp=False)
                self.assertEqual(initial.goto_calls, [APPLY_URL])
                self.assertEqual(initial.close_calls, close_calls)
                self.assertEqual(context.close_calls, 1)


LOGIN_URL = "https://www.example.com/js/js_login.aspx?token=query-secret"


class TestRunnerLoginWall(_RunnerCase):
    def test_login_wall_on_initial_navigation(self) -> None:
        with self.subTest(case="happy: no credentials"), self.assertLogs("src.runner", "INFO") as logs:
            user_tab, own = _FakePage(), _FakePage(final_url=LOGIN_URL)
            context = _FakeContext([user_tab], [own])
            vault = mock.Mock()
            vault.has_credential.return_value = False
            result = self.run_one(context, vault=vault)
            self.assertEqual(result.decision, "needs_verification")
            self.assertTrue(result.summaries[0].needs_verification)
            self.assertIn("login required (www.example.com/js/js_login.aspx)", result.summaries[0].stop_reason)
            self.assertEqual(result.stats.needs_verification, 1)
            result.planner.plan_step.assert_not_called()
            result.notifier.notify.assert_not_called()
            self.assertEqual(own.close_calls, 1)
            self.assert_untouched(user_tab)
            self.assertEqual(context.close_calls, 0)
            self.assertTrue(any(APPLY_URL in line and LOGIN_URL in line for line in logs.output))

        with self.subTest(case="boundary: no vault configured"):
            own = _FakePage(final_url=LOGIN_URL)
            result = self.run_one(_FakeContext([], [own]))
            self.assertEqual(result.decision, "needs_verification")
            self.assertEqual(own.close_calls, 1)

        with (
            self.subTest(case="boundary/guardrail: vault credentials continue into the planner"),
            self.assertLogs(level="DEBUG") as logs,
        ):
            own = _FakePage(final_url=LOGIN_URL)
            vault = mock.Mock()
            vault.has_credential.return_value = True
            vault.get_credential.return_value = SimpleNamespace(username="vault-user", password="vault-pass")
            result = self.run_one(_FakeContext([], [own]), vault=vault)
            result.planner.plan_step.assert_called_once()
            self.assertIs(
                result.planner.plan_step.call_args.kwargs["vault_has_credentials_for_domain"], True
            )
            self.assertEqual(own.close_calls, 0)
            self.assertEqual(result.decision, "pass")
            vault.get_credential.assert_not_called()
            output = "\n".join(logs.output)
            self.assertIn("[LOGIN WALL] vault credentials available", output)
            for secret in ("vault-user", "vault-pass"):
                self.assertNotIn(secret, output)
                self.assertNotIn(secret, str(result.planner.plan_step.call_args))

        with self.subTest(case="invalid: vault lookup raises"):
            own = _FakePage(final_url=LOGIN_URL)
            vault = mock.Mock()
            vault.has_credential.side_effect = RuntimeError("corrupt vault")
            self.assertEqual(self.run_one(_FakeContext([], [own]), vault=vault).decision, "needs_verification")

        with self.subTest(case="invalid: empty body, run continues"):
            own = _FakePage(body="")
            result = self.run_one(_FakeContext([], [own]))
            result.planner.plan_step.assert_called_once()
            self.assertEqual(own.close_calls, 0)

    def test_login_wall_after_navigation_closes_only_runner_tabs(self) -> None:
        for has_credentials in (False, True):
            with self.subTest(has_credentials=has_credentials):
                user_tab, own = _FakePage(), _FakePage()
                context = _FakeContext([user_tab], [own])
                popup = _FakePage(url=LOGIN_URL, opener=own)
                vault = mock.Mock()
                vault.has_credential.return_value = has_credentials
                steps = iter((False, True))

                def execute(**_kw):
                    if popup not in context.pages:
                        context.pages.append(popup)
                    return _execution_result(should_stop=next(steps))

                result = self.run_one(context, execute=execute, vault=vault)
                self.assertEqual(result.planner.plan_step.call_count, 2 if has_credentials else 1)
                self.assertEqual(result.decision, "pass" if has_credentials else "needs_verification")
                for tab in (own, popup):
                    self.assertEqual(tab.close_calls, 0 if has_credentials else 1)
                self.assert_untouched(user_tab)
                self.assertEqual(context.close_calls, 0)


FILL_USER = "fill_credential(f_0, kind=username)"
FILL_PASSWORD = "fill_credential(f_1, kind=password)"
CLICK = "click(f_2)"
LOGIN_FAILED = "login failed or extra verification (example.com)"


class TestRunnerLoginLockoutGuard(_RunnerCase):
    def _vault(self) -> mock.Mock:
        vault = mock.Mock()
        vault.has_credential.return_value = True
        return vault

    def _run_steps(self, page: _FakePage, steps: list, **kwargs) -> SimpleNamespace:
        """Each step is (executed actions, URL after the step or None, result overrides)."""
        remaining = iter(steps)

        def execute(**kw):
            actions, url_after, overrides = next(remaining)
            if url_after:
                kw["page"].url = url_after
            return _execution_result(**{"should_stop": False, "actions": actions, **overrides})

        self.user_tab = _FakePage()
        self.context = _FakeContext([self.user_tab], [page])
        return self.run_one(self.context, execute=execute, vault=self._vault(), **kwargs)

    def test_login_attempt_outcomes(self) -> None:
        stop = {"should_stop": True}
        done = ((), None, stop)
        form = "https://www.example.com/apply/form"
        login = (FILL_USER, FILL_PASSWORD, CLICK)
        # (case, steps, planner calls, login failed)
        cases = [
            ("happy: one attempt succeeds", [(login, form, {}), done], 2, False),
            ("boundary: username first, then password", [
                ((FILL_USER, "click_next('Next')"), None, {}), ((FILL_PASSWORD, CLICK), form, {}), done,
            ], 3, False),
            ("boundary: submit click comes one step later", [
                ((FILL_USER, FILL_PASSWORD), None, {}), ((CLICK,), form, {}), done,
            ], 3, False),
            ("boundary: guardrail blocks the submit button, so nothing was sent", [
                ((FILL_USER, FILL_PASSWORD), None, {**stop, "guardrail_triggered": True}),
            ], 1, False),
            ("boundary: wall still fires in the same step", [(login, None, {})], 1, True),
            ("boundary: wall still fires in the next step", [
                ((FILL_USER, FILL_PASSWORD), None, {}), ((CLICK,), None, {}),
            ], 2, True),
            ("boundary: wall on another login URL", [(login, "https://example.com/login/verify", {})], 1, True),
            ("invalid: planner gives up after the username", [((FILL_USER,), None, {}), done], 2, True),
            ("invalid: planner gives up without credentials", [done], 1, False),
        ]
        for case, steps, planner_calls, failed in cases:
            with self.subTest(case=case):
                own = _FakePage(final_url=LOGIN_URL)
                result = self._run_steps(own, steps)
                self.assertEqual(result.planner.plan_step.call_count, planner_calls)
                self.assertEqual(result.decision, "needs_verification" if failed else "pass")
                self.assertEqual(LOGIN_FAILED in result.summaries[0].stop_reason, failed)
                self.assertEqual(own.close_calls, 1 if failed else 0)
                self.assertEqual(result.notifier.notify.call_count, 0 if failed else 1)
                self.assert_untouched(self.user_tab)
                self.assertEqual(self.context.close_calls, 0)

        with self.subTest(case="boundary: slow login clears during the grace wait"):
            own = _FakePage(final_url=LOGIN_URL)
            waits: list[int] = []

            def on_wait() -> None:
                waits.append(1)
                if len(waits) == 2:  # 1 = initial page load, 2 = grace wait after the submit.
                    own.url = form

            own.on_wait = on_wait
            result = self._run_steps(own, [(login, None, {}), done])
            self.assertEqual(result.decision, "pass")

    def test_attempted_domain_is_skipped_for_later_listings(self) -> None:
        login = (FILL_USER, FILL_PASSWORD, CLICK)
        other_login = "https://other.example.org/login"
        pages = [
            _FakePage(final_url=LOGIN_URL),
            _FakePage(final_url="https://example.com/login"),
            _FakePage(final_url=other_login),
        ]
        user_tab = _FakePage()
        login_domains: list[str] = []

        def execute(**kw):
            page = kw["page"]
            if page.url == other_login:
                login_domains.append("other")
                page.url = "https://other.example.org/apply"
                return _execution_result(should_stop=False, actions=login)
            if "example.com" in page.url:
                login_domains.append("example.com")
                return _execution_result(should_stop=False, actions=login)
            return _execution_result()

        with self.assertLogs(level="DEBUG") as logs:
            result = self.run_one(
                _FakeContext([user_tab], pages),
                execute=execute,
                vault=self._vault(),
                urls=(APPLY_URL, "https://example.com/jobs/2", "https://other.example.org/jobs/3"),
            )
        self.assertEqual(result.decisions, ["needs_verification", "needs_verification", "pass"])
        self.assertEqual(login_domains, ["example.com", "other"])
        for summary in result.summaries[:2]:
            self.assertIn(LOGIN_FAILED, summary.stop_reason)
        self.assertEqual([p.close_calls for p in pages], [1, 1, 0])
        self.assert_untouched(user_tab)
        self.assertNotIn("query-secret", " ".join(s.stop_reason for s in result.summaries))
        self.assertTrue(any(LOGIN_FAILED in line for line in logs.output))


class TestRunnerSignupWall(_RunnerCase):
    def test_signup_wall_never_uses_the_vault_or_planner(self) -> None:
        signup_url = "https://arc.dev/signup?publicRandomKey=omkk00rxnn&isExternalJob=true"
        for has_credentials in (True, False):
            with self.subTest(case="happy/guardrail: initial load", has_credentials=has_credentials):
                user_tab, own = _FakePage(), _FakePage(final_url=signup_url)
                context = _FakeContext([user_tab], [own])
                vault = mock.Mock()
                vault.has_credential.return_value = has_credentials
                result = self.run_one(context, vault=vault)
                self.assertEqual(result.decision, "needs_verification")
                self.assertIn("signup required (arc.dev/signup)", result.summaries[0].stop_reason)
                result.planner.plan_step.assert_not_called()
                self.assertEqual(vault.mock_calls, [])
                self.assertEqual(own.close_calls, 1)
                self.assert_untouched(user_tab)

        with self.subTest(case="boundary: signup page opened by an Apply click"):
            user_tab, own = _FakePage(), _FakePage()
            context = _FakeContext([user_tab], [own])
            popup = _FakePage(url=signup_url, opener=own)

            def execute(**_kw):
                context.pages.append(popup)
                return _execution_result(should_stop=False, actions=("click(f_0)",))

            result = self.run_one(context, execute=execute)
            self.assertEqual(result.decision, "needs_verification")
            self.assertEqual(result.planner.plan_step.call_count, 1)
            self.assertEqual([own.close_calls, popup.close_calls], [1, 1])
            self.assert_untouched(user_tab)

        with self.subTest(case="invalid: job slug that only starts with register"):
            own = _FakePage(final_url="https://example.com/careers/register-interest-engineer")
            self.assertEqual(self.run_one(_FakeContext([], [own])).decision, "pass")


class TestRunnerNavigationIsolation(_RunnerCase):
    URLS = (APPLY_URL, "https://two.example/jobs/2", "https://three.example/jobs/3")

    def test_navigation_errors_affect_only_their_opportunity(self) -> None:
        timeout = PlaywrightTimeoutError("Timeout 30000ms exceeded. token=query-secret")
        refused = PlaywrightError("net::ERR_CONNECTION_REFUSED")
        # (case, cdp, goto errors per item, expected decisions, expected error class)
        cases = [
            ("happy: timeout on item 1 of 3", True, (timeout, None, None), [None, "pass", "pass"], "TimeoutError"),
            ("boundary: last item fails", True, (None, None, refused), ["pass", "pass", None], "Error"),
            ("boundary: every item fails", True, (timeout, refused, timeout), [None] * 3, "TimeoutError"),
            ("boundary: no errors", True, (None, None, None), ["pass"] * 3, None),
        ]
        for case, cdp, errors, decisions, error_class in cases:
            with self.subTest(case=case), self.assertLogs("src.runner", "INFO") as logs:
                user_tab = _FakePage()
                pages = [_FakePage(goto_error=error) for error in errors]
                context = _FakeContext([user_tab], pages)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    result = self.run_one(context, cdp=cdp, urls=self.URLS)
                failed = decisions.count(None)
                self.assertIsNone(result.error)
                self.assertEqual(result.decisions, decisions)
                self.assertEqual(result.seen, [d is not None for d in decisions])
                self.assertEqual(len(result.summaries), 3 - failed)
                self.assertEqual(result.stats.nav_errors, failed)
                self.assertEqual(result.stats.qualified, 3 - failed)
                self.assertIn(f"Nav Errors: {failed}", output.getvalue())
                self.assertEqual([p.close_calls for p in pages], [int(d is None) for d in decisions])
                self.assert_untouched(user_tab)
                self.assertEqual(context.close_calls, 0)
                nav_lines = [line for line in logs.output if "[NAV ERROR]" in line]
                self.assertEqual(len(nav_lines), failed)
                if error_class is not None:
                    self.assertTrue(nav_lines[0].endswith(f" {error_class}"), nav_lines[0])
                self.assertNotIn("query-secret", " ".join(nav_lines))

        with self.subTest(case="boundary: page breaks during a later step"):
            user_tab, pages = _FakePage(), [_FakePage(), _FakePage()]

            def execute(**kw):
                if kw["page"] is pages[0]:
                    raise PlaywrightError("Execution context was destroyed")
                return _execution_result()

            result = self.run_one(_FakeContext([user_tab], pages), execute=execute, urls=self.URLS[:2])
            self.assertEqual(result.decisions, [None, "pass"])
            self.assertEqual([p.close_calls for p in pages], [1, 0])
            self.assert_untouched(user_tab)

        with self.subTest(case="boundary: persistent context mode"):
            initial, second = _FakePage(goto_error=timeout), _FakePage()
            result = self.run_one(_FakeContext([initial], [second]), cdp=False, urls=self.URLS[:2])
            self.assertEqual(result.decisions, [None, "pass"])
            self.assertEqual([initial.close_calls, second.close_calls], [1, 0])

        with self.subTest(case="invalid: browser unavailable is not a navigation error"):
            user_tab = _FakePage()
            context = _FakeContext([user_tab], [PlaywrightError("closed"), PlaywrightError("closed")])
            with self.assertRaises(PlaywrightError):
                self.run_one(context, urls=self.URLS)
            self.assert_untouched(user_tab)


class TestRunnerRedirectToListing(_RunnerCase):
    def test_redirected_listing_needs_verification_without_planning(self) -> None:
        himalayas = "https://himalayas.app/companies/commandlink/jobs/solutions-engineer-8417919408"
        list_url = "https://himalayas.app/jobs?token=query-secret"
        with (
            self.subTest(case="happy/guardrail: initial navigation"),
            mock.patch("src.runner.expand_remote_location_restrictions") as expand,
        ):
            user_tab, own = _FakePage(), _FakePage(final_url=list_url)
            context = _FakeContext([user_tab], [own])
            result = self.run_one(context, urls=(himalayas,))
            self.assertEqual(result.decision, "needs_verification")
            self.assertTrue(result.summaries[0].needs_verification)
            self.assertIn("redirected to listing (/jobs)", result.summaries[0].stop_reason)
            self.assertNotIn("query-secret", result.summaries[0].stop_reason)
            result.planner.plan_step.assert_not_called()
            result.inspector.collect_controls.assert_not_called()
            result.notifier.notify.assert_not_called()
            expand.assert_not_called()
            self.assertEqual(own.close_calls, 1)
            self.assert_untouched(user_tab)
            self.assertEqual(context.close_calls, 0)

        with self.subTest(case="boundary/guardrail: after a tab switch"):
            user_tab, own = _FakePage(), _FakePage()
            context = _FakeContext([user_tab], [own])
            popup = _FakePage(url=list_url, opener=own)

            def execute(**_kw):
                context.pages.append(popup)
                return _execution_result(should_stop=False, actions=("click(f_0)",))

            result = self.run_one(context, execute=execute)
            self.assertEqual(result.decision, "needs_verification")
            self.assertEqual(result.planner.plan_step.call_count, 1)
            self.assertEqual(result.inspector.collect_controls.call_count, 1)
            self.assertEqual([own.close_calls, popup.close_calls], [1, 1])
            self.assert_untouched(user_tab)

        with self.subTest(case="boundary: harmless redirect continues"):
            own = _FakePage(final_url=f"{APPLY_URL}/?ref=feed")
            result = self.run_one(_FakeContext([], [own]))
            self.assertEqual(result.decision, "pass")
            result.planner.plan_step.assert_called_once()

        with self.subTest(case="invalid: unreadable final URL continues"):
            own = _FakePage(final_url="about:blank")
            self.assertEqual(self.run_one(_FakeContext([], [own])).decision, "pass")


class TestRunnerPlannerIsolation(_RunnerCase):
    URLS = (APPLY_URL, "https://two.example/jobs/2", "https://three.example/jobs/3")

    @staticmethod
    def _planning_error() -> PlanningError:
        class ReadTimeout(Exception):
            pass

        error = PlanningError("Gemini failed: prompt=PROMPT-TEXT password=vault-pass")
        error.__cause__ = ReadTimeout("PROMPT-TEXT")
        return error

    def test_planner_errors_hand_the_tab_over_and_continue(self) -> None:
        ready = SimpleNamespace(actions=[], status_message="Ready")
        fill = SimpleNamespace(actions=[], status_message="Filling")
        # (case, planner outcomes, executor stops per step, expected planner errors, expected actions on item 1)
        cases = [
            ("happy: item 1 of 3 fails", [self._planning_error(), ready, ready], [True, True], 1, ()),
            ("boundary: every item fails", [self._planning_error() for _ in range(3)], [], 3, ()),
            (
                "boundary: last step fails after some fills",
                [fill, fill, fill, self._planning_error(), ready, ready],
                [False, False, False, True, True],
                1,
                ("fill(f_0)",) * 3,
            ),
            ("boundary: no errors", [ready] * 3, [True] * 3, 0, ("fill(f_0)",)),
        ]
        for case, outcomes, stops, planner_errors, first_actions in cases:
            with self.subTest(case=case), self.assertLogs("src.runner", "INFO") as logs:
                user_tab, pages = _FakePage(), [_FakePage() for _ in range(3)]
                context = _FakeContext([user_tab], pages)
                remaining = iter(stops)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    result = self.run_one(
                        context,
                        urls=self.URLS,
                        plan_step=outcomes,
                        execute=lambda **_kw: _execution_result(
                            should_stop=next(remaining), actions=("fill(f_0)",)
                        ),
                    )
                self.assertIsNone(result.error)
                self.assertEqual(result.decisions, ["pass"] * 3)
                self.assertEqual(result.stats.planner_errors, planner_errors)
                self.assertEqual(result.stats.qualified, 3)
                self.assertIn(f"Planner Errors: {planner_errors}", output.getvalue())
                self.assertEqual(result.notifier.notify.call_count, 3)
                self.assertEqual(result.summaries[0].executed_actions, first_actions)
                self.assertEqual([p.close_calls for p in pages], [0, 0, 0])
                self.assert_untouched(user_tab)
                self.assertEqual(context.close_calls, 0)
                error_lines = [line for line in logs.output if "[PLANNER ERROR]" in line]
                self.assertEqual(len(error_lines), planner_errors)
                for line in error_lines:
                    self.assertTrue(line.endswith(" PlanningError(ReadTimeout)"), line)
                for secret in ("PROMPT-TEXT", "vault-pass"):
                    self.assertNotIn(secret, "\n".join(logs.output) + output.getvalue())
                    self.assertNotIn(secret, " ".join(s.stop_reason for s in result.summaries))

        with self.subTest(case="invalid: a Playwright error keeps the navigation path"):
            pages = [_FakePage(), _FakePage()]
            result = self.run_one(
                _FakeContext([], pages),
                urls=self.URLS[:2],
                plan_step=[PlaywrightError("Target closed"), ready],
            )
            self.assertEqual(result.decisions, [None, "pass"])
            self.assertEqual((result.stats.nav_errors, result.stats.planner_errors), (1, 0))
            self.assertEqual([p.close_calls for p in pages], [1, 0])


if __name__ == "__main__":
    unittest.main()
