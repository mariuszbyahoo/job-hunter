"""Offline unit tests for stateful, non-destructive CDP TabActionRecorder."""

from __future__ import annotations

import json
import re
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import tests.sdlc_core  # noqa: F401  (must run before the sdlc_rag_mcp imports)
from job_hunter.tab_recorder import (
    _MAX_NOTE_STEPS,
    _RECORDER_JS,
    TabActionRecorder,
    _attach_to_page,
    _collapse_steps_for_note,
    _mask_digit_runs,
    _pick_pump_page,
)


class _FakeFrame:
    def __init__(self, url: str, *, raise_on_evaluate: bool = False) -> None:
        self.url = url
        self.eval_calls: list[str] = []
        self.raise_on_evaluate = raise_on_evaluate

    def evaluate(self, js: str) -> None:
        self.eval_calls.append(js)
        if self.raise_on_evaluate:
            raise RuntimeError("Execution context was destroyed (frame detached)")


class _FakePage:
    def __init__(self, url: str, frames: list[_FakeFrame] | None = None) -> None:
        self.url = url
        self.frames = frames or [_FakeFrame(url)]
        self.eval_calls: list[str] = []
        self.closed = False
        self.reloaded = False
        self.handlers: dict[str, list[object]] = {}

    def evaluate(self, js: str) -> None:
        self.eval_calls.append(js)

    def on(self, event: str, fn: object) -> None:
        self.handlers.setdefault(event, []).append(fn)

    def emit_framenavigated(self, frame: _FakeFrame) -> None:
        for fn in self.handlers.get("framenavigated", []):
            fn(frame)  # type: ignore[operator]

    def wait_for_timeout(self, _ms: int) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def reload(self) -> None:
        self.reloaded = True


class _FakeContext:
    def __init__(self, pages: list[_FakePage]) -> None:
        self.pages = pages
        self.init_scripts: list[str] = []
        self.bindings: dict[str, object] = {}
        self.handlers: dict[str, list[object]] = {}
        self.closed = False

    def add_init_script(self, script: str) -> None:
        self.init_scripts.append(script)

    def expose_binding(self, name: str, fn: object) -> None:
        self.bindings[name] = fn

    def on(self, event: str, fn: object) -> None:
        self.handlers.setdefault(event, []).append(fn)

    def emit_page(self, page: _FakePage) -> None:
        self.pages.append(page)
        for fn in self.handlers.get("page", []):
            fn(page)  # type: ignore[operator]

    def close(self) -> None:
        self.closed = True


class TestTabActionRecorder(unittest.TestCase):
    def test_recorder_contract_preexisting_tabs_new_tab_empty_and_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            playbook_path = root / ".cache" / "domain_playbooks.json"

            with self.subTest(case="stop_with_no_active_session"):
                rec = TabActionRecorder()
                res = rec.stop_recording_flow(save=True, playbook_path=playbook_path)
                self.assertFalse(res["active"])
                self.assertEqual(res["events_count"], 0)
                self.assertEqual(res["steps"], [])

            with self.subTest(case="attach_preexisting_capture_new_tab_redact_and_detach_only"):
                existing_page = _FakePage(
                    "https://acme.wd1.myworkdayjobs.com/en-US/Careers/job/Dev_1",
                    frames=[
                        _FakeFrame("https://acme.wd1.myworkdayjobs.com/en-US/Careers/job/Dev_1"),
                        _FakeFrame("https://acme.wd1.myworkdayjobs.com/iframe/form"),
                    ],
                )
                ctx = _FakeContext([existing_page])
                browser_closed = {"value": False}
                fake_browser = SimpleNamespace(
                    contexts=[ctx],
                    close=lambda: browser_closed.__setitem__("value", True),
                )

                class _FakePWCM:
                    def __enter__(self):
                        return SimpleNamespace(
                            chromium=SimpleNamespace(connect_over_cdp=lambda _u: fake_browser)
                        )

                    def __exit__(self, *_a):
                        return False

                recorder = TabActionRecorder(sync_playwright_fn=lambda: _FakePWCM())
                started = recorder.start_recording_flow(
                    cdp_url="http://127.0.0.1:9222",
                    domain="acme.wd1.myworkdayjobs.com",
                    playbook_path=playbook_path,
                )
                self.assertTrue(started["active"])
                self.assertEqual(started["attached_tabs"], 1)
                self.assertIn("__sdlc_record_event", ctx.bindings)
                self.assertTrue(ctx.init_scripts)
                self.assertTrue(existing_page.frames[0].eval_calls)
                self.assertTrue(existing_page.frames[1].eval_calls)
                self.assertFalse(existing_page.reloaded)

                binding_fn = ctx.bindings["__sdlc_record_event"]
                # 1. Click Apply on pre-existing tab
                binding_fn(  # type: ignore[operator]
                    {"page": existing_page, "frame": existing_page.frames[0]},
                    {
                        "event_type": "click",
                        "tag": "a",
                        "role": "button",
                        "input_type": "",
                        "label_or_text": "Apply for AIzaSySecretKey12345678901234567890",
                        "name": "apply_btn",
                        "is_final_submit": False,
                    },
                )
                # 2. Newly spawned tab via context.on("page")
                new_page = _FakePage("https://acme.wd1.myworkdayjobs.com/en-US/Careers/login")
                ctx.emit_page(new_page)
                self.assertTrue(new_page.frames[0].eval_calls)

                # 3. Password/email/tel/hidden events must NEVER store sensitive values
                binding_fn(  # type: ignore[operator]
                    {"page": new_page, "frame": new_page.frames[0]},
                    {
                        "event_type": "change",
                        "tag": "input",
                        "role": "",
                        "input_type": "password",
                        "label_or_text": "Password",
                        "name": "password",
                        "value": "MySuperSecretPassword!99",
                        "is_final_submit": False,
                    },
                )
                binding_fn(  # type: ignore[operator]
                    {"page": new_page, "frame": new_page.frames[0]},
                    {
                        "event_type": "click",
                        "tag": "button",
                        "role": "button",
                        "input_type": "submit",
                        "label_or_text": "Submit Application",
                        "name": "submit",
                        "is_final_submit": True,
                    },
                )

                stopped = recorder.stop_recording_flow(save=True, playbook_path=playbook_path)
                self.assertFalse(stopped["active"])
                self.assertEqual(stopped["events_count"], 3)
                self.assertTrue(stopped["requires_login"])
                self.assertTrue(stopped["saw_final_submit"])
                self.assertFalse(browser_closed["value"])
                self.assertFalse(ctx.closed)
                self.assertFalse(existing_page.closed)
                self.assertFalse(new_page.closed)

                serialized = json.dumps(stopped)
                self.assertNotIn("MySuperSecretPassword!99", serialized)
                self.assertNotIn("AIzaSySecretKey12345678901234567890", serialized)
                self.assertTrue(playbook_path.is_file())
                pb_text = playbook_path.read_text(encoding="utf-8")
                self.assertIn("acme.wd1.myworkdayjobs.com", pb_text)
                self.assertNotIn("MySuperSecretPassword!99", pb_text)



class _FakePWCM:
    def __init__(self, browser: object) -> None:
        self._browser = browser

    def __enter__(self):
        return SimpleNamespace(chromium=SimpleNamespace(connect_over_cdp=lambda _u: self._browser))

    def __exit__(self, *_a):
        return False


def _start_fake_session(
    tmp: Path, pages: list[_FakePage], **recorder_kwargs: object
) -> tuple[TabActionRecorder, _FakeContext, Path]:
    ctx = _FakeContext(pages)
    browser = SimpleNamespace(contexts=[ctx], close=lambda: (_ for _ in ()).throw(AssertionError("browser.close")))
    recorder = TabActionRecorder(sync_playwright_fn=lambda: _FakePWCM(browser), **recorder_kwargs)  # type: ignore[arg-type]
    playbook_path = tmp / ".cache" / "domain_playbooks.json"
    started = recorder.start_recording_flow(domain="acme.wd1.myworkdayjobs.com", playbook_path=playbook_path)
    assert started["active"] is True
    return recorder, ctx, playbook_path


def _payload(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "event_type": "click",
        "tag": "div",
        "role": "option",
        "input_type": "",
        "label_or_text": "Poland (+48)",
        "name": "",
        "is_final_submit": False,
    }
    base.update(overrides)
    return base


class TestRecorderScriptAndNavigation(unittest.TestCase):
    def test_recorder_script_is_self_invoking_and_shared(self) -> None:
        iife_re = re.compile(r"^\(\s*\(\)\s*=>[\s\S]*\}\s*\)\s*\(\)\s*;?$")
        with tempfile.TemporaryDirectory() as tmp_dir:
            page = _FakePage("https://acme.wd1.myworkdayjobs.com/job/1")
            recorder, ctx, _pb = _start_fake_session(Path(tmp_dir), [page])
            try:
                with self.subTest(case="happy_init_script_is_iife"):
                    self.assertEqual(len(ctx.init_scripts), 1)
                    init_script = ctx.init_scripts[0].strip()
                    self.assertFalse(init_script.startswith("() =>"))
                    self.assertRegex(init_script, iife_re)
                with self.subTest(case="boundary_evaluate_uses_same_script"):
                    self.assertEqual(page.frames[0].eval_calls, [ctx.init_scripts[0]])
                with self.subTest(case="invalid_module_constant_is_iife"):
                    self.assertRegex(_RECORDER_JS.strip(), iife_re)
                with self.subTest(case="guardrail_idempotency_guard_and_no_value_read"):
                    self.assertIn("__sdlcRecorderInstalled", _RECORDER_JS)
                    self.assertNotIn(".value", _RECORDER_JS)
            finally:
                recorder.stop_recording_flow(save=False)

    def test_framenavigated_reattach_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            page = _FakePage("https://acme.wd1.myworkdayjobs.com/job/1")
            recorder, ctx, _pb = _start_fake_session(Path(tmp_dir), [page])
            try:
                with self.subTest(case="happy_navigation_reinjects_script"):
                    navigated = _FakeFrame("https://acme.wd1.myworkdayjobs.com/apply/step1")
                    page.emit_framenavigated(navigated)
                    self.assertEqual(navigated.eval_calls, [_RECORDER_JS])

                with self.subTest(case="boundary_new_page_hooked_once"):
                    new_page = _FakePage("https://acme.wd1.myworkdayjobs.com/login")
                    ctx.emit_page(new_page)
                    self.assertEqual(len(new_page.handlers.get("framenavigated", [])), 1)
                    hooked: set[int] = set()
                    other = _FakePage("https://example.com")
                    _attach_to_page(other, hooked)
                    _attach_to_page(other, hooked)
                    self.assertEqual(len(other.handlers.get("framenavigated", [])), 1)

                with self.subTest(case="invalid_evaluate_error_is_swallowed"):
                    broken = _FakeFrame("https://cross-origin.example", raise_on_evaluate=True)
                    page.emit_framenavigated(broken)
                    self.assertEqual(len(broken.eval_calls), 1)
                    self.assertTrue(recorder.is_recording)

                with self.subTest(case="guardrail_nothing_closed_or_reloaded"):
                    recorder.stop_recording_flow(save=False)
                    for candidate in [page, *ctx.pages]:
                        self.assertFalse(candidate.closed)
                        self.assertFalse(candidate.reloaded)
                    self.assertFalse(ctx.closed)
            finally:
                recorder.stop_recording_flow(save=False)


class _ClosablePage:
    def __init__(self, closed: bool = False, raises: bool = False) -> None:
        self._closed = closed
        self._raises = raises

    def is_closed(self) -> bool:
        if self._raises:
            raise RuntimeError("target closed")
        return self._closed


class TestPumpAndAttachTimeout(unittest.TestCase):
    def test_pick_pump_page_contract(self) -> None:
        closed, live = _ClosablePage(closed=True), _ClosablePage()
        with self.subTest(case="happy_skips_closed_first_page"):
            self.assertIs(_pick_pump_page([closed, live]), live)
        with self.subTest(case="boundary_all_closed"):
            self.assertIsNone(_pick_pump_page([closed, _ClosablePage(closed=True)]))
        with self.subTest(case="invalid_empty"):
            self.assertIsNone(_pick_pump_page([]))
        with self.subTest(case="guardrail_is_closed_raising_counts_as_closed"):
            self.assertIs(_pick_pump_page([_ClosablePage(raises=True), live]), live)
            attr_closed = _FakePage("https://example.com")
            attr_closed.closed = True
            self.assertIsNone(_pick_pump_page([attr_closed]))

    def test_attach_timeout_reports_inactive_and_allows_restart(self) -> None:
        release = threading.Event()

        def _blocking_connect(_url: str) -> object:
            release.wait(5.0)
            return SimpleNamespace(contexts=[_FakeContext([_FakePage("https://example.com")])])

        class _BlockingPWCM:
            def __enter__(self):
                return SimpleNamespace(chromium=SimpleNamespace(connect_over_cdp=_blocking_connect))

            def __exit__(self, *_a):
                return False

        with tempfile.TemporaryDirectory() as tmp_dir:
            recorder = TabActionRecorder(sync_playwright_fn=lambda: _BlockingPWCM(), attach_timeout_s=0.2)
            try:
                with self.subTest(case="happy_timeout_is_error"):
                    res = recorder.start_recording_flow(playbook_path=Path(tmp_dir) / "pb.json")
                    self.assertFalse(res["active"])
                    self.assertIn("timed out", res["error"])
                    self.assertNotIn("attached_tabs", res)
                with self.subTest(case="boundary_not_left_recording"):
                    self.assertFalse(recorder.is_recording)
                with self.subTest(case="invalid_stop_after_timeout_is_noop"):
                    self.assertFalse(recorder.stop_recording_flow(save=False)["active"])
                with self.subTest(case="guardrail_restart_allowed"):
                    release.set()
                    good = _FakeContext([_FakePage("https://example.com")])
                    recorder._sync_playwright_fn = lambda: _FakePWCM(SimpleNamespace(contexts=[good]))
                    again = recorder.start_recording_flow(playbook_path=Path(tmp_dir) / "pb.json")
                    self.assertTrue(again["active"])
            finally:
                release.set()
                recorder.stop_recording_flow(save=False)


class TestWorkdayMetadataAndNotes(unittest.TestCase):
    def _record(self, payloads: list[dict[str, object]]) -> tuple[TabActionRecorder, dict, str]:
        with tempfile.TemporaryDirectory() as tmp_dir:
            page = _FakePage("https://acme.wd1.myworkdayjobs.com/apply")
            recorder, ctx, playbook_path = _start_fake_session(Path(tmp_dir), [page])
            binding = ctx.bindings["__sdlc_record_event"]
            for payload in payloads:
                binding({"page": page, "frame": page.frames[0]}, payload)  # type: ignore[operator]
            stopped = recorder.stop_recording_flow(save=True, playbook_path=playbook_path)
            pb_text = playbook_path.read_text(encoding="utf-8") if playbook_path.is_file() else ""
        return recorder, stopped, pb_text

    def test_workday_metadata_contract(self) -> None:
        with self.subTest(case="happy_automation_id_in_step"):
            recorder, stopped, _pb = self._record(
                [_payload(automation_id="countryDropdown", test_id="country-list", aria_selected="true")]
            )
            self.assertIn("#countryDropdown", stopped["steps"][0])
            event = recorder._events[0]
            self.assertEqual(event["test_id"], "country-list")
            self.assertEqual(event["aria_selected"], "true")

        with self.subTest(case="boundary_truncated_to_60"):
            recorder, stopped, _pb = self._record([_payload(automation_id="a" * 100, test_id="b" * 100)])
            self.assertEqual(recorder._events[0]["automation_id"], "a" * 60)
            self.assertEqual(recorder._events[0]["test_id"], "b" * 60)
            self.assertNotIn("a" * 61, stopped["steps"][0])

        with self.subTest(case="invalid_missing_or_non_string"):
            recorder, stopped, _pb = self._record([_payload(automation_id=123, test_id=None)])
            event = recorder._events[0]
            for key in ("automation_id", "test_id", "aria_selected", "aria_expanded", "aria_checked"):
                self.assertEqual(event[key], "")
            self.assertNotIn("#", stopped["steps"][0])

        with self.subTest(case="guardrail_values_never_stored"):
            recorder, stopped, pb_text = self._record(
                [
                    _payload(value="secret123", password="x", automation_id="emailField"),
                    _payload(tag="input", role="", input_type="password", label_or_text="", name=""),
                ]
            )
            blob = json.dumps(recorder._events) + json.dumps(stopped) + pb_text
            self.assertNotIn("secret123", blob)
            for event in recorder._events:
                self.assertNotIn("value", event)
                self.assertNotIn("password", event)
            self.assertEqual(recorder._events[1]["label_or_text"], "password")
            self.assertTrue(stopped["requires_login"])

    def test_mask_digit_runs_contract(self) -> None:
        with self.subTest(case="happy_phone_masked"):
            self.assertEqual(_mask_digit_runs("+48 600 700 800"), "[digits]")
            self.assertEqual(_mask_digit_runs("Call (600) 700-800 now"), "Call [digits] now")
        with self.subTest(case="boundary_short_numbers_kept"):
            for text in ("Step 2 of 5", "2026", "Poland (+48)", "123456"):
                self.assertEqual(_mask_digit_runs(text), text)
        with self.subTest(case="invalid_empty"):
            self.assertEqual(_mask_digit_runs(""), "")
        with self.subTest(case="guardrail_label_pipeline_masks_email_and_phone"):
            recorder, stopped, pb_text = self._record(
                [_payload(label_or_text="jan.kowalski@example.com +48 600 700 800")]
            )
            blob = json.dumps(stopped) + pb_text + json.dumps(recorder._events)
            self.assertNotIn("jan.kowalski@example.com", blob)
            self.assertNotIn("600 700 800", blob)
            self.assertIn("[digits]", recorder._events[0]["label_or_text"])

    def test_note_step_budget_contract(self) -> None:
        with self.subTest(case="happy_25_distinct_keeps_max"):
            steps = [f"[tab 0] click div 'Option {i}'" for i in range(25)]
            kept = _collapse_steps_for_note(steps)
            self.assertEqual(_MAX_NOTE_STEPS, 20)
            self.assertEqual(len(kept), 20)
            self.assertEqual(kept[-1], "[tab 0] click div 'Option 19'")
        with self.subTest(case="boundary_consecutive_duplicates_collapsed"):
            same = "[tab 0] click button 'Next'"
            self.assertEqual(
                _collapse_steps_for_note([same, same, same, "[tab 0] click a 'Done'", same]),
                [f"{same} (x3)", "[tab 0] click a 'Done'", same],
            )
        with self.subTest(case="invalid_zero_steps"):
            self.assertEqual(_collapse_steps_for_note([]), [])
            _rec, stopped, pb_text = self._record([])
            self.assertEqual(stopped["events_count"], 0)
            self.assertFalse(stopped["saved"])
            self.assertEqual(pb_text, "")
        with self.subTest(case="guardrail_final_submit_marked_in_note"):
            payloads = [_payload(label_or_text=f"Option {i}") for i in range(3)]
            payloads.append(_payload(tag="button", role="button", label_or_text="Submit", is_final_submit=True))
            _rec, stopped, pb_text = self._record(payloads)
            self.assertTrue(stopped["saw_final_submit"])
            self.assertIn("[FINAL_SUBMIT]", pb_text)


if __name__ == "__main__":
    unittest.main()
