"""Offline unit tests for runner tab ownership (CDP) and login-wall handling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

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
    ) -> None:
        self.url = url
        self.body = body
        self.final_url = final_url
        self.password_fields = password_fields
        self._opener = opener
        self.goto_calls: list[str] = []
        self.close_calls = 0

    def goto(self, url: str, **_kw):
        self.goto_calls.append(url)
        self.url = self.final_url or url
        return SimpleNamespace(status=200)

    def wait_for_timeout(self, _ms: int) -> None:
        pass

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


def _execution_result(*, should_stop: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        should_stop=should_stop,
        reason="Ready",
        executed_actions=(),
        guardrail_triggered=False,
        filled_fields_delta=0,
    )


class _RunnerCase(unittest.TestCase):
    """Runs one qualified opportunity against a fake browser context."""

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
    ) -> SimpleNamespace:
        self._runs += 1
        planner = mock.Mock()
        planner.plan_step.return_value = SimpleNamespace(actions=[], status_message="Ready")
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
                max_steps=2,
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
            inspector=SimpleNamespace(  # type: ignore[arg-type]
                collect_controls=lambda p: ([SimpleNamespace(field_id="f_0")], {0: p})
            ),
            executor=executor,  # type: ignore[arg-type]
            notifier=notifier,
            seen_store=store,
            vault=vault,  # type: ignore[arg-type]
            input_fn=lambda _p: "",
        )
        opportunity = Opportunity("opp_1", "Senior Engineer", "Acme", APPLY_URL, "Build APIs.")
        error: Exception | None = None
        summaries: list = []
        with (
            mock.patch("src.runner.sync_playwright", return_value=playwright_cm),
            mock.patch("src.runner._is_cdp_endpoint_reachable", return_value=True),
        ):
            try:
                summaries = runner.run_all(
                    [opportunity],
                    candidate_context=CandidateContext(profile=None, resume_text="Python"),
                )
            except RuntimeError as exc:
                error = exc
        return SimpleNamespace(
            summaries=summaries,
            error=error,
            planner=planner,
            notifier=notifier,
            stats=runner.last_run_stats,
            decision=store.get_decision(opportunity),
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


if __name__ == "__main__":
    unittest.main()
