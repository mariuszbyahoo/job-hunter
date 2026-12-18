"""Offline unit tests for DomInspector, FormPlanner, and FormExecutor."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from unittest.mock import patch

from src.browser.dom_inspector import DomInspector, _INSPECT_FRAME_JS
from src.browser.form_executor import FormExecutor
from src.browser.form_planner import (
    FormPlanner,
    PlanningError,
    _PLANNER_SYSTEM_INSTRUCTION,
    _load_domain_playbook_section,
)
from src.config import AppConfig
from src.models import (
    CandidateContext,
    CandidateProfile,
    ControlMetadata,
    ControlOption,
    Opportunity,
)
from src.runner import ApplicationRunner
from src.schemas import FormAction, OpportunityEvaluation, StepPlan


def _make_control(
    field_id: str,
    *,
    frame_idx: int = 0,
    tag: str = "input",
    control_type: str = "text",
    role: str = "",
    label: str = "Name",
    current_value: str = "",
) -> ControlMetadata:
    return ControlMetadata(
        field_id=field_id,
        frame_idx=frame_idx,
        frame_url=f"https://example.com/frame/{frame_idx}",
        tag=tag,
        role=role,
        control_type=control_type,
        name=field_id,
        element_id=field_id,
        label=label,
        placeholder="",
        required=True,
        current_value=current_value,
        options=(ControlOption(value="eu", label="Remote EU"),) if tag == "select" else (),
    )


class _FakeLocator:
    def __init__(
        self,
        *,
        count_value: int = 1,
        visible: bool = True,
        inner_text_value: str = "",
        attrs: dict[str, str] | None = None,
        fail_select_label: bool = False,
        fail_fill: bool = False,
        on_click=None,
    ) -> None:
        self._count = count_value
        self._visible = visible
        self._inner_text = inner_text_value
        self._attrs = attrs or {}
        self._fail_select_label = fail_select_label
        self._fail_fill = fail_fill
        self._on_click = on_click
        self.calls: list[tuple[str, object]] = []

    @property
    def first(self) -> _FakeLocator:
        return self

    def count(self) -> int:
        return self._count

    def nth(self, idx: int) -> _FakeLocator:
        del idx
        return self

    def is_visible(self) -> bool:
        return self._visible

    def inner_text(self) -> str:
        return self._inner_text

    def get_attribute(self, name: str) -> str | None:
        return self._attrs.get(name)

    def fill(self, value: str) -> None:
        if self._fail_fill:
            raise RuntimeError("Element not editable")
        self.calls.append(("fill", value))

    def select_option(self, *, label: str | None = None, value: str | None = None) -> None:
        if label is not None and self._fail_select_label:
            raise RuntimeError("Label not found")
        if value is not None and self._attrs.get("fail_select_value") == "1":
            valid_values = {v for v in (self._attrs.get("valid_values") or "").split("|") if v}
            if value not in valid_values:
                raise RuntimeError("Value not found")
        self.calls.append(("select_option", label if label is not None else value))

    def click(self) -> None:
        self.calls.append(("click", None))
        if self._on_click is not None:
            self._on_click()

    def set_input_files(self, path: str) -> None:
        self.calls.append(("set_input_files", path))

    def filter(self, *, has_text: str) -> _FakeLocator:
        del has_text
        return self


class _FakeFrameOrPage:
    def __init__(
        self,
        *,
        locators: dict[str, _FakeLocator] | None = None,
        role_locators: dict[tuple[str, str], _FakeLocator] | None = None,
        url: str = "https://example.com/job",
        context=None,
    ) -> None:
        self._locators = locators or {}
        self._role_locators = role_locators or {}
        self.url = url
        self.context = context
        self.waits: list[int] = []
        self.load_state_calls: list[str] = []
        self.brought_to_front = False

    def locator(self, selector: str) -> _FakeLocator:
        return self._locators.get(selector, _FakeLocator(count_value=0, visible=False))

    def get_by_role(self, role: str, *, name: str | re.Pattern[str], exact: bool = False) -> _FakeLocator:
        del exact
        if isinstance(name, re.Pattern):
            for (stored_role, stored_name), loc in self._role_locators.items():
                if stored_role == role and name.search(stored_name):
                    return loc
            return _FakeLocator(count_value=0, visible=False)
        return self._role_locators.get(
            (role, name),
            _FakeLocator(count_value=0, visible=False),
        )

    def wait_for_timeout(self, ms: int) -> None:
        self.waits.append(ms)

    def wait_for_load_state(self, state: str = "load", *, timeout: int | None = None) -> None:
        del timeout
        self.load_state_calls.append(state)

    def bring_to_front(self) -> None:
        self.brought_to_front = True


class TestDomInspector(unittest.TestCase):
    def test_collects_controls_across_frames_and_skips_inaccessible_frame(self) -> None:
        class _GoodFrame:
            url = "https://example.com/main"

            def __init__(self, payload):
                self._payload = payload

            def evaluate(self, _script, _arg):
                return self._payload

        class _CrossOriginFrame:
            url = "https://blocked.example.com/embed"

            def evaluate(self, _script, _arg):
                raise RuntimeError("Blocked a frame with origin")

        frame0 = _GoodFrame(
            [
                {
                    "field_id": "f_0",
                    "frame_idx": 0,
                    "frame_url": "https://example.com/main",
                    "tag": "input",
                    "role": "",
                    "type": "text",
                    "name": "email",
                    "id": "email",
                    "label": "Email",
                    "placeholder": "",
                    "required": True,
                    "current_value": "",
                }
            ]
        )
        frame1 = _CrossOriginFrame()
        frame2 = _GoodFrame(
            [
                {
                    "field_id": "f_1",
                    "frame_idx": 2,
                    "frame_url": "https://ats.example.com/form",
                    "tag": "input",
                    "role": "",
                    "type": "file",
                    "name": "resume",
                    "id": "resume",
                    "label": "CV",
                    "placeholder": "",
                    "required": False,
                    "is_hidden_file_input": True,
                    "current_value": "",
                }
            ]
        )
        fake_page = SimpleNamespace(frames=[frame0, frame1, frame2])

        controls, frame_map = DomInspector().collect_controls(fake_page)  # type: ignore[arg-type]

        self.assertEqual(len(controls), 2)
        self.assertEqual([c.field_id for c in controls], ["f_0", "f_1"])
        self.assertEqual(controls[1].frame_idx, 2)
        self.assertTrue(controls[1].is_hidden_file_input)
        self.assertEqual(set(frame_map.keys()), {0, 1, 2})

    def test_collects_navigation_links_and_buttons_when_no_form_inputs_exist(self) -> None:
        class _LandingPageFrame:
            url = "https://board.example.com/jobs/senior-backend"

            def evaluate(self, script, arg):
                # Ensure the inspected JS script uses raw word-boundary regexes (not \x08 backspace).
                assert "\x08" not in script
                assert arg == {"frameIdx": 0, "startIdx": 0}
                return [
                    {
                        "field_id": "f_0",
                        "frame_idx": 0,
                        "frame_url": self.url,
                        "tag": "a",
                        "role": "",
                        "type": "link",
                        "name": "",
                        "id": "apply-link",
                        "label": "Apply on company site",
                        "placeholder": "",
                        "required": False,
                        "current_value": "Apply on company site",
                    },
                    {
                        "field_id": "f_1",
                        "frame_idx": 0,
                        "frame_url": self.url,
                        "tag": "button",
                        "role": "",
                        "type": "button",
                        "name": "",
                        "id": "easy-apply-btn",
                        "label": "Easy Apply",
                        "placeholder": "",
                        "required": False,
                        "current_value": "Easy Apply",
                    },
                ]

        fake_page = SimpleNamespace(frames=[_LandingPageFrame()])
        controls, _ = DomInspector().collect_controls(fake_page)  # type: ignore[arg-type]

        self.assertEqual(len(controls), 2)
        self.assertEqual(controls[0].tag, "a")
        self.assertEqual(controls[0].control_type, "link")
        self.assertEqual(controls[0].label, "Apply on company site")
        self.assertEqual(controls[1].tag, "button")
        self.assertEqual(controls[1].control_type, "button")
        self.assertEqual(controls[1].label, "Easy Apply")

        # Verify the JS inspector source contains valid regexes & required CTA keywords.
        self.assertNotIn("\x08", _INSPECT_FRAME_JS)
        lowered_js = _INSPECT_FRAME_JS.lower()
        for keyword in (
            "apply",
            "aplikuj",
            "start",
            "continue",
            "next",
            "dalej",
            "view",
            "see",
            "company",
            "easy",
            "manual",
            "submit",
        ):
            self.assertIn(keyword, lowered_js)
        self.assertIn("controlType = 'link'", _INSPECT_FRAME_JS)


class TestFormPlanner(unittest.TestCase):
    def _sample_inputs(self):
        ctx = CandidateContext(
            profile=CandidateProfile(full_name="Alex Rivera", email="alex@example.com"),
            resume_text="Senior Python and .NET developer.",
            cv_pdf_path=Path("Alex_Resume.pdf"),
        )
        opp = Opportunity(
            id="opp_1",
            title="Backend Engineer",
            organization="Northstar",
            apply_url="https://example.com/apply",
            opportunity_description="Build Python APIs.",
        )
        evaluation = OpportunityEvaluation(
            fit_score=85,
            opportunity_type="software_engineer",
            should_apply=True,
            summary="Strong fit.",
            matched_skills=["Python"],
            missing_or_unclear=[],
            tailored_pitch_points=["Experienced backend developer."],
        )
        controls = [_make_control("f_0", label="Full Name")]
        return ctx, opp, evaluation, controls

    def test_plan_step_parses_structured_step_plan(self) -> None:
        ctx, opp, evaluation, controls = self._sample_inputs()
        plan_json = json.dumps(
            {
                "actions": [
                    {
                        "field_id": "f_0",
                        "action": "fill",
                        "value": "Alex Rivera",
                        "reasoning": "From candidate profile.",
                    }
                ],
                "status_message": "Filled candidate name.",
            }
        )
        stub_client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **_kw: SimpleNamespace(text=plan_json)
            )
        )
        planner = FormPlanner(stub_client)  # type: ignore[arg-type]
        plan = planner.plan_step(
            screenshot_bytes=b"\x89PNG\r\n\x1a\n",
            controls=controls,
            candidate_context=ctx,
            opportunity=opp,
            evaluation=evaluation,
            previous_steps=("Step 1: fill(f_0)",),
        )
        self.assertEqual(len(plan.actions), 1)
        self.assertEqual(plan.actions[0].value, "Alex Rivera")
        self.assertEqual(plan.status_message, "Filled candidate name.")

    def test_plan_step_raises_planning_error_on_api_empty_or_invalid_json(self) -> None:
        ctx, opp, evaluation, controls = self._sample_inputs()

        def _raise(**_kw):
            raise RuntimeError("API failure")

        for stub in (
            SimpleNamespace(models=SimpleNamespace(generate_content=_raise)),
            SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_kw: SimpleNamespace(text=""))),
            SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_kw: SimpleNamespace(text="{bad"))),
        ):
            planner = FormPlanner(stub)  # type: ignore[arg-type]
            with self.assertRaises(PlanningError):
                planner.plan_step(
                    screenshot_bytes=b"png",
                    controls=controls,
                    candidate_context=ctx,
                    opportunity=opp,
                    evaluation=evaluation,
                )

    def test_prompt_includes_split_phone_country_code_and_local_number_rules(self) -> None:
        ctx, opp, evaluation, controls = self._sample_inputs()
        prompt = FormPlanner._build_prompt(
            controls=controls,
            candidate_context=ctx,
            opportunity=opp,
            evaluation=evaluation,
            previous_steps=(),
        )
        expected_fragments = [
            ("split_phone", "splits phone"),
            ("dial_code", "+48"),
            ("no_duplicate_prefix", "WITHOUT duplicating the country code prefix"),
            ("single_phone_format", "+<country_code> <number>"),
        ]
        for label, fragment in expected_fragments:
            with self.subTest(rule=label):
                self.assertIn(fragment, prompt)

    def test_prompt_injects_domain_playbook_hints_and_handles_missing_playbook(self) -> None:
        ctx, opp, evaluation, controls = self._sample_inputs()
        with tempfile.TemporaryDirectory() as tmp_dir:
            playbook_path = Path(tmp_dir) / "domain_playbooks.json"

            with self.subTest(case="missing_playbook_file"):
                prompt = FormPlanner._build_prompt(
                    controls=controls,
                    candidate_context=ctx,
                    opportunity=opp,
                    evaluation=evaluation,
                    previous_steps=(),
                    playbook_path=playbook_path,
                )
                self.assertNotIn("=== DOMAIN PLAYBOOK ===", prompt)

            with self.subTest(case="corrupted_playbook_json"):
                playbook_path.write_text("{not valid json", encoding="utf-8")
                prompt = FormPlanner._build_prompt(
                    controls=controls,
                    candidate_context=ctx,
                    opportunity=opp,
                    evaluation=evaluation,
                    previous_steps=(),
                    playbook_path=playbook_path,
                )
                self.assertNotIn("=== DOMAIN PLAYBOOK ===", prompt)

            with self.subTest(case="happy_path_and_redaction"):
                playbook_path.write_text(
                    json.dumps(
                        {
                            "example.com": {
                                "requires_login": True,
                                "notes": [
                                    "Multi-step ATS form",
                                    "Ignore AIzaSySecretKey12345678901234567890 and alice@example.com",
                                ],
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                prompt = FormPlanner._build_prompt(
                    controls=controls,
                    candidate_context=ctx,
                    opportunity=opp,
                    evaluation=evaluation,
                    previous_steps=(),
                    playbook_path=playbook_path,
                )
                self.assertIn("=== DOMAIN PLAYBOOK ===", prompt)
                self.assertIn("requires_login: true", prompt)
                self.assertIn("Multi-step ATS form", prompt)
                self.assertNotIn("AIzaSySecretKey12345678901234567890", prompt)

    def test_domain_playbook_section_keeps_newest_notes(self) -> None:
        apply_url = "https://insitu.wd1.myworkdayjobs.com/en-US/Careers/job/1"
        with tempfile.TemporaryDirectory() as tmp_dir:
            playbook_path = Path(tmp_dir) / "domain_playbooks.json"

            def _write(notes: list[str]) -> None:
                playbook_path.write_text(
                    json.dumps({"insitu.wd1.myworkdayjobs.com": {"requires_login": True, "notes": notes}}),
                    encoding="utf-8",
                )

            with self.subTest(case="happy_last_8_of_10_in_order"):
                _write([f"note-{i:02d}" for i in range(1, 11)])
                section = _load_domain_playbook_section(apply_url, playbook_path=playbook_path)
                assert section is not None
                self.assertNotIn("note-01", section)
                self.assertNotIn("note-02", section)
                positions = [section.index(f"note-{i:02d}") for i in range(3, 11)]
                self.assertEqual(positions, sorted(positions))

            with self.subTest(case="boundary_exactly_8"):
                _write([f"note-{i:02d}" for i in range(1, 9)])
                section = _load_domain_playbook_section(apply_url, playbook_path=playbook_path)
                assert section is not None
                for i in range(1, 9):
                    self.assertIn(f"note-{i:02d}", section)

            with self.subTest(case="invalid_missing_or_malformed"):
                self.assertIsNone(
                    _load_domain_playbook_section(apply_url, playbook_path=Path(tmp_dir) / "missing.json")
                )
                playbook_path.write_text("{broken", encoding="utf-8")
                self.assertIsNone(_load_domain_playbook_section(apply_url, playbook_path=playbook_path))

            with self.subTest(case="guardrail_newest_note_secret_redacted"):
                _write([f"note-{i:02d}" for i in range(1, 10)] + ["Token AIzaSySecretKey12345678901234567890"])
                section = _load_domain_playbook_section(apply_url, playbook_path=playbook_path)
                assert section is not None
                self.assertIn("Token", section)
                self.assertNotIn("AIzaSySecretKey12345678901234567890", section)

    def test_plan_step_retries_transient_503_and_429_errors(self) -> None:
        ctx, opp, evaluation, controls = self._sample_inputs()
        valid_json = json.dumps(
            {
                "actions": [
                    {
                        "field_id": "f_0",
                        "action": "fill",
                        "value": "Alex Rivera",
                        "reasoning": "Fill name",
                    }
                ],
                "status_message": "Recovered after retry.",
            }
        )

        class _TransientErr(RuntimeError):
            def __init__(self, msg: str, code: int) -> None:
                super().__init__(msg)
                self.code = code

        with self.subTest(case="happy_path_503_then_429_then_success"):
            attempts = {"n": 0}
            sleeps: list[float] = []

            def _gen(**_kw):
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise _TransientErr("503 UNAVAILABLE", 503)
                if attempts["n"] == 2:
                    raise _TransientErr("429 RESOURCE_EXHAUSTED retryDelay: '2s'", 429)
                return SimpleNamespace(text=valid_json)

            planner = FormPlanner(
                SimpleNamespace(models=SimpleNamespace(generate_content=_gen)),  # type: ignore[arg-type]
                max_attempts=3,
                base_backoff_seconds=1.0,
                min_request_interval_seconds=0.0,
                sleep_fn=sleeps.append,
            )
            plan = planner.plan_step(
                screenshot_bytes=b"png",
                controls=controls,
                candidate_context=ctx,
                opportunity=opp,
                evaluation=evaluation,
            )
            self.assertEqual(attempts["n"], 3)
            self.assertEqual(plan.status_message, "Recovered after retry.")
            self.assertEqual(len(sleeps), 2)
            self.assertGreaterEqual(sleeps[1], 2.0)

        with self.subTest(case="non_transient_fails_without_retry"):
            attempts = {"n": 0}

            def _gen_bad(**_kw):
                attempts["n"] += 1
                raise ValueError("Invalid argument")

            planner = FormPlanner(
                SimpleNamespace(models=SimpleNamespace(generate_content=_gen_bad)),  # type: ignore[arg-type]
                max_attempts=3,
                min_request_interval_seconds=0.0,
                sleep_fn=lambda _s: None,
            )
            with self.assertRaises(PlanningError):
                planner.plan_step(
                    screenshot_bytes=b"png",
                    controls=controls,
                    candidate_context=ctx,
                    opportunity=opp,
                    evaluation=evaluation,
                )
            self.assertEqual(attempts["n"], 1)


class TestFormExecutor(unittest.TestCase):
    def test_executes_fill_select_click_pick_option_and_upload_cv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            cv_pdf = Path(tmp_dir) / "CV.pdf"
            cv_pdf.write_bytes(b"%PDF")

            fill_loc = _FakeLocator()
            select_loc = _FakeLocator(fail_select_label=True)
            dropdown_loc = _FakeLocator()
            file_loc = _FakeLocator()
            option_loc = _FakeLocator()

            iframe = _FakeFrameOrPage(
                locators={
                    '[data-ai-field-id="f_0"]': fill_loc,
                    '[data-ai-field-id="f_1"]': select_loc,
                    '[data-ai-field-id="f_2"]': dropdown_loc,
                    '[data-ai-field-id="f_3"]': file_loc,
                },
                role_locators={("option", "Remote EU"): option_loc},
            )
            page = _FakeFrameOrPage()

            controls = [
                _make_control("f_0", frame_idx=1, label="Full Name"),
                _make_control("f_1", frame_idx=1, tag="select", control_type="select", label="Region"),
                _make_control("f_2", frame_idx=1, tag="button", control_type="custom_dropdown", role="combobox", label="Work Mode"),
                _make_control("f_3", frame_idx=1, tag="input", control_type="file", label="Resume"),
            ]
            actions = [
                FormAction(field_id="f_0", action="fill", value="Alex Rivera", reasoning="Name"),
                FormAction(field_id="f_1", action="select", value="eu", reasoning="Region"),
                FormAction(field_id="f_2", action="click", value=None, reasoning="Open dropdown"),
                FormAction(field_id="f_2", action="pick_option", value="Remote EU", reasoning="Select option"),
                FormAction(field_id="f_3", action="upload_cv", value=None, reasoning="Attach CV"),
            ]

            executor = FormExecutor(action_wait_ms=10, navigation_wait_ms=20)
            result = executor.execute(
                page=page,  # type: ignore[arg-type]
                frame_map={1: iframe},  # type: ignore[dict-item]
                controls=controls,
                actions=actions,
                cv_pdf_path=cv_pdf,
                status_message="Filled form",
            )

            self.assertFalse(result.should_stop)
            self.assertEqual(fill_loc.calls, [("fill", "Alex Rivera")])
            self.assertEqual(select_loc.calls, [("select_option", "eu")])
            self.assertEqual(dropdown_loc.calls, [("click", None)])
            self.assertEqual(option_loc.calls, [("click", None)])
            self.assertEqual(file_loc.calls, [("set_input_files", str(cv_pdf.resolve()))])
            self.assertEqual(len(result.executed_actions), 5)
            # fill + select + pick_option + upload_cv = 4 filled fields (click does not count).
            self.assertEqual(result.filled_fields_delta, 4)

    def test_guardrail_blocks_submit_click_and_unsafe_next_button(self) -> None:
        submit_loc = _FakeLocator()
        page = _FakeFrameOrPage(locators={'[data-ai-field-id="f_0"]': submit_loc})
        submit_control = _make_control(
            "f_0",
            tag="button",
            control_type="button",
            label="Wyślij aplikację",
            current_value="Wyślij aplikację",
        )
        executor = FormExecutor(action_wait_ms=0, navigation_wait_ms=0)

        res = executor.execute(
            page=page,  # type: ignore[arg-type]
            frame_map={0: page},  # type: ignore[dict-item]
            controls=[submit_control],
            actions=[FormAction(field_id="f_0", action="click", reasoning="Submit")],
            cv_pdf_path=None,
        )
        self.assertTrue(res.should_stop)
        self.assertTrue(res.guardrail_triggered)
        self.assertEqual(submit_loc.calls, [])

    def test_click_next_advances_safe_button_and_handles_missing_next(self) -> None:
        next_loc = _FakeLocator(inner_text_value="Continue")
        page = _FakeFrameOrPage(role_locators={("button", "Continue"): next_loc})
        executor = FormExecutor(action_wait_ms=0, navigation_wait_ms=15)

        res = executor.execute(
            page=page,  # type: ignore[arg-type]
            frame_map={0: page},  # type: ignore[dict-item]
            controls=[],
            actions=[FormAction(action="click_next", reasoning="Next step")],
            cv_pdf_path=None,
        )
        self.assertFalse(res.should_stop)
        self.assertEqual(next_loc.calls, [("click", None)])
        self.assertEqual(page.waits, [15])

        empty_page = _FakeFrameOrPage()
        missing_res = executor.execute(
            page=empty_page,  # type: ignore[arg-type]
            frame_map={0: empty_page},  # type: ignore[dict-item]
            controls=[],
            actions=[FormAction(action="click_next", reasoning="Next step")],
            cv_pdf_path=None,
        )
        self.assertTrue(missing_res.should_stop)

    def test_stops_gracefully_for_empty_actions_stop_for_user_and_missing_cv(self) -> None:
        executor = FormExecutor(action_wait_ms=0, navigation_wait_ms=0)
        page = _FakeFrameOrPage(locators={'[data-ai-field-id="f_0"]': _FakeLocator()})

        empty_res = executor.execute(
            page=page,  # type: ignore[arg-type]
            frame_map={0: page},  # type: ignore[dict-item]
            controls=[],
            actions=[],
            cv_pdf_path=None,
        )
        self.assertTrue(empty_res.should_stop)

        stop_res = executor.execute(
            page=page,  # type: ignore[arg-type]
            frame_map={0: page},  # type: ignore[dict-item]
            controls=[],
            actions=[FormAction(action="stop_for_user", reasoning="CAPTCHA detected")],
            cv_pdf_path=None,
        )
        self.assertTrue(stop_res.should_stop)
        self.assertIn("CAPTCHA", stop_res.reason)

        file_control = _make_control("f_0", tag="input", control_type="file", label="CV")
        missing_cv_res = executor.execute(
            page=page,  # type: ignore[arg-type]
            frame_map={0: page},  # type: ignore[dict-item]
            controls=[file_control],
            actions=[FormAction(field_id="f_0", action="upload_cv", reasoning="Upload CV")],
            cv_pdf_path=None,
        )
        self.assertTrue(missing_cv_res.should_stop)
        self.assertIn("no PDF resume", missing_cv_res.reason)

    def test_handles_unknown_field_detached_locator_empty_pick_and_failed_fill(self) -> None:
        bad_fill = _FakeLocator(fail_fill=True)
        page = _FakeFrameOrPage(locators={'[data-ai-field-id="f_0"]': bad_fill})
        controls = [
            _make_control("f_0", label="Broken Input"),
            _make_control("f_1", label="Detached Input"),
        ]
        actions = [
            FormAction(field_id="unknown", action="fill", value="x", reasoning="Unknown"),
            FormAction(field_id="f_1", action="fill", value="x", reasoning="Detached"),
            FormAction(field_id="f_0", action="pick_option", value="", reasoning="Empty pick"),
            FormAction(field_id="f_0", action="pick_option", value="Missing Opt", reasoning="Miss"),
            FormAction(field_id="f_0", action="fill", value="x", reasoning="Fail fill"),
        ]
        res = FormExecutor(action_wait_ms=0, navigation_wait_ms=0).execute(
            page=page,  # type: ignore[arg-type]
            frame_map={0: page},  # type: ignore[dict-item]
            controls=controls,
            actions=actions,
            cv_pdf_path=None,
        )
        self.assertTrue(res.should_stop)
        self.assertEqual(res.executed_actions, ())

    def test_executor_allows_initial_apply_click_below_two_fields_and_blocks_at_two_or_more(
        self,
    ) -> None:
        apply_loc = _FakeLocator()
        fill_loc_0 = _FakeLocator()
        fill_loc_1 = _FakeLocator()
        submit_loc = _FakeLocator()

        page = _FakeFrameOrPage(
            locators={
                '[data-ai-field-id="f_apply"]': apply_loc,
                '[data-ai-field-id="f_0"]': fill_loc_0,
                '[data-ai-field-id="f_1"]': fill_loc_1,
                '[data-ai-field-id="f_submit"]': submit_loc,
            }
        )
        apply_ctrl = _make_control(
            "f_apply", tag="button", control_type="button", label="Apply now", current_value="Apply now"
        )
        submit_ctrl = _make_control(
            "f_submit", tag="input", control_type="submit", label="Apply now", current_value="Apply now"
        )
        fill_ctrl_0 = _make_control("f_0", label="Name")
        fill_ctrl_1 = _make_control("f_1", label="Email")

        executor = FormExecutor(action_wait_ms=0, navigation_wait_ms=0)

        # 1. With filled_fields_count=0, clicking button 'Apply now' to open form is allowed.
        res_open = executor.execute(
            page=page,  # type: ignore[arg-type]
            frame_map={0: page},  # type: ignore[dict-item]
            controls=[apply_ctrl],
            actions=[FormAction(field_id="f_apply", action="click", reasoning="Open application form")],
            cv_pdf_path=None,
            filled_fields_count=0,
        )
        self.assertFalse(res_open.should_stop)
        self.assertFalse(res_open.guardrail_triggered)
        self.assertEqual(apply_loc.calls, [("click", None)])
        self.assertEqual(res_open.filled_fields_delta, 0)

        # 2. Even with filled_fields_count=0, input[type="submit"] is ALWAYS blocked.
        res_native_submit = executor.execute(
            page=page,  # type: ignore[arg-type]
            frame_map={0: page},  # type: ignore[dict-item]
            controls=[submit_ctrl],
            actions=[FormAction(field_id="f_submit", action="click", reasoning="Click")],
            cv_pdf_path=None,
            filled_fields_count=0,
        )
        self.assertTrue(res_native_submit.should_stop)
        self.assertTrue(res_native_submit.guardrail_triggered)
        self.assertEqual(submit_loc.calls, [])

        # 3. After filling 2 fields in the same step, clicking 'Apply now' is blocked immediately.
        apply_loc.calls.clear()
        res_after_fills = executor.execute(
            page=page,  # type: ignore[arg-type]
            frame_map={0: page},  # type: ignore[dict-item]
            controls=[fill_ctrl_0, fill_ctrl_1, apply_ctrl],
            actions=[
                FormAction(field_id="f_0", action="fill", value="Alex", reasoning="Name"),
                FormAction(field_id="f_1", action="fill", value="alex@example.com", reasoning="Email"),
                FormAction(field_id="f_apply", action="click", reasoning="Submit"),
            ],
            cv_pdf_path=None,
            filled_fields_count=0,
        )
        self.assertTrue(res_after_fills.should_stop)
        self.assertTrue(res_after_fills.guardrail_triggered)
        self.assertEqual(res_after_fills.filled_fields_delta, 2)
        self.assertEqual(apply_loc.calls, [])

    def test_form_planner_prompt_includes_filled_fields_count_guidance(self) -> None:
        ctx = CandidateContext(
            profile=CandidateProfile(full_name="Alex Rivera", email="alex@example.com"),
            resume_text="Senior .NET engineer.",
        )
        opp = Opportunity(
            id="opp_1",
            title="Senior Engineer",
            organization="Acme",
            apply_url="https://example.com/job/1",
            opportunity_description="Build backend APIs.",
        )
        evaluation = OpportunityEvaluation(
            fit_score=85,
            opportunity_type="software_engineer",
            should_apply=True,
            summary="Great fit.",
        )
        prompt = FormPlanner._build_prompt(
            controls=[_make_control("f_0", tag="button", control_type="button", label="Apply now")],
            candidate_context=ctx,
            opportunity=opp,
            evaluation=evaluation,
            previous_steps=(),
            filled_fields_count=0,
        )
        self.assertIn("filled_fields_count: 0", prompt)
        self.assertIn("stop_for_user", _PLANNER_SYSTEM_INSTRUCTION)
        self.assertIn("Apply on company site", _PLANNER_SYSTEM_INSTRUCTION)
        self.assertIn("do NOT immediately", _PLANNER_SYSTEM_INSTRUCTION)

    def test_executor_waits_for_load_and_switches_active_page_when_navigation_opens_new_tab(
        self,
    ) -> None:
        fake_context = SimpleNamespace(pages=[])
        new_tab = _FakeFrameOrPage(url="https://ats.company.example.com/apply/123", context=fake_context)

        def _open_new_tab() -> None:
            fake_context.pages.append(new_tab)

        apply_link_loc = _FakeLocator(on_click=_open_new_tab)
        stale_input_loc = _FakeLocator()
        landing_page = _FakeFrameOrPage(
            url="https://aggregator.example.com/job/123",
            context=fake_context,
            locators={
                '[data-ai-field-id="f_0"]': apply_link_loc,
                '[data-ai-field-id="f_1"]': stale_input_loc,
            },
        )
        fake_context.pages.append(landing_page)

        controls = [
            _make_control(
                "f_0",
                tag="a",
                control_type="link",
                label="Apply on company site",
                current_value="Apply on company site",
            ),
            _make_control("f_1", tag="input", control_type="text", label="Stale Field"),
        ]
        actions = [
            FormAction(field_id="f_0", action="click", reasoning="Open company ATS"),
            FormAction(field_id="f_1", action="fill", value="Should not run", reasoning="Stale"),
        ]

        executor = FormExecutor(action_wait_ms=10, navigation_wait_ms=25)
        result = executor.execute(
            page=landing_page,  # type: ignore[arg-type]
            frame_map={0: landing_page},  # type: ignore[dict-item]
            controls=controls,
            actions=actions,
            cv_pdf_path=None,
            filled_fields_count=0,
        )

        self.assertFalse(result.should_stop)
        self.assertEqual(apply_link_loc.calls, [("click", None)])
        # Stale actions after opening a new tab must not run on the old landing page.
        self.assertEqual(stale_input_loc.calls, [])
        self.assertIn("domcontentloaded", landing_page.load_state_calls)
        self.assertIn("domcontentloaded", new_tab.load_state_calls)
        self.assertTrue(new_tab.brought_to_front)
        self.assertIs(executor.active_page, new_tab)

    def test_runner_switches_to_new_tab_opened_by_landing_page_navigation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            config = AppConfig(
                gemini_api_key="test-key",
                min_score=70,
                max_steps=3,
                chrome_profile_dir=tmp_path / "profile",
            )
            opp = Opportunity(
                id="nav_tab_1",
                title="Senior Backend Engineer",
                organization="Northstar",
                apply_url="https://board.example.com/jobs/1",
                opportunity_description="Python / .NET backend role.",
            )
            ctx = CandidateContext(
                profile=CandidateProfile(full_name="Alex Rivera", email="alex@example.com"),
                resume_text="Backend engineer",
            )
            evaluation = OpportunityEvaluation(
                fit_score=90,
                opportunity_type="software_engineer",
                should_apply=True,
                summary="Great fit.",
            )

            pages: list[object] = []

            class _TabPage:
                def __init__(self, url: str, ctx_ref) -> None:
                    self.url = url
                    self.context = ctx_ref
                    self.frames = [self]
                    self.goto_urls: list[str] = []

                def goto(self, url: str, wait_until: str = "domcontentloaded") -> None:
                    del wait_until
                    self.goto_urls.append(url)

                def wait_for_timeout(self, ms: int) -> None:
                    del ms

                def wait_for_load_state(self, state: str = "domcontentloaded", *, timeout: int | None = None) -> None:
                    del state, timeout

                def bring_to_front(self) -> None:
                    pass

                def screenshot(self, full_page: bool = False, type: str = "png") -> bytes:
                    del full_page, type
                    return b"png"

            fake_context = SimpleNamespace(
                pages=pages,
                close=lambda: None,
                new_page=lambda: None,
            )
            landing_tab = _TabPage("https://board.example.com/jobs/1", fake_context)
            ats_tab = _TabPage("https://ats.northstar.example.com/apply", fake_context)
            pages.append(landing_tab)

            class _FakePWManager:
                def __enter__(self):
                    return SimpleNamespace(
                        chromium=SimpleNamespace(
                            launch_persistent_context=lambda **_kw: fake_context
                        )
                    )

                def __exit__(self, *_exc):
                    return False

            inspected_urls: list[str] = []

            class _StubInspector:
                def collect_controls(self, page):
                    inspected_urls.append(page.url)
                    if page is landing_tab:
                        return (
                            [
                                _make_control(
                                    "f_0",
                                    tag="a",
                                    control_type="link",
                                    label="Apply on company site",
                                    current_value="Apply on company site",
                                )
                            ],
                            {0: page},
                        )
                    return ([_make_control("f_0", label="Full Name")], {0: page})

            plan_calls = {"count": 0}

            class _StubPlanner:
                def plan_step(self, **_kw):
                    plan_calls["count"] += 1
                    if plan_calls["count"] == 1:
                        return StepPlan(
                            actions=[
                                FormAction(
                                    field_id="f_0",
                                    action="click",
                                    reasoning="Open company application page",
                                )
                            ],
                            status_message="Clicking Apply on company site",
                        )
                    return StepPlan(
                        actions=[FormAction(action="stop_for_user", reasoning="ATS form loaded")],
                        status_message="Ready on ATS tab",
                    )

            class _TabOpeningExecutor:
                active_page = None

                def execute(self, *, page, **_kw):
                    if page is landing_tab:
                        pages.append(ats_tab)
                        self.active_page = ats_tab
                        return SimpleNamespace(
                            should_stop=False,
                            reason="Switched to newly opened tab.",
                            executed_actions=("click(f_0)",),
                            guardrail_triggered=False,
                            filled_fields_delta=0,
                        )
                    self.active_page = page
                    return SimpleNamespace(
                        should_stop=True,
                        reason="ATS form loaded",
                        executed_actions=(),
                        guardrail_triggered=False,
                        filled_fields_delta=0,
                    )

            runner = ApplicationRunner(
                config=config,
                evaluator=SimpleNamespace(evaluate=lambda **_kw: evaluation),  # type: ignore[arg-type]
                planner=_StubPlanner(),  # type: ignore[arg-type]
                inspector=_StubInspector(),  # type: ignore[arg-type]
                executor=_TabOpeningExecutor(),  # type: ignore[arg-type]
                notifier=SimpleNamespace(notify=lambda _t, _m: True),  # type: ignore[arg-type]
                input_fn=lambda _p: "",
            )

            with patch("src.runner.sync_playwright", return_value=_FakePWManager()):
                summary = runner.run_single(opportunity=opp, candidate_context=ctx)

            self.assertEqual(
                inspected_urls,
                [
                    "https://board.example.com/jobs/1",
                    "https://ats.northstar.example.com/apply",
                ],
            )
            self.assertEqual(summary.stop_reason, "ATS form loaded")

    def test_select_and_pick_option_fuzzy_dial_code_matching_contract(self) -> None:
        cases = [
            (
                "select_dial_code_matches_poland_label",
                "select",
                "+48",
                (ControlOption(value="US", label="United States (+1)"), ControlOption(value="PL", label="Poland (+48)")),
                "PL",
            ),
            (
                "select_label_with_dial_code_matches_plus48_poland",
                "select",
                "Poland (+48)",
                (ControlOption(value="+1", label="+1 US"), ControlOption(value="+48", label="+48 Poland")),
                "+48",
            ),
            (
                "select_partial_dial_code_plus4_does_not_match_plus48",
                "select",
                "+4",
                (ControlOption(value="PL", label="Poland (+48)"),),
                None,
            ),
            (
                "select_empty_value_does_not_match",
                "select",
                "",
                (ControlOption(value="PL", label="Poland (+48)"),),
                None,
            ),
            (
                "pick_option_dial_code_matches_custom_option",
                "pick_option",
                "+48",
                (),
                "clicked",
            ),
            (
                "pick_option_partial_dial_code_plus4_does_not_match",
                "pick_option",
                "+4",
                (),
                None,
            ),
            (
                "pick_option_empty_value_skips",
                "pick_option",
                "",
                (),
                None,
            ),
        ]
        for label, action_kind, action_value, options, expected in cases:
            with self.subTest(case=label):
                executor = FormExecutor(action_wait_ms=0)
                if action_kind == "select":
                    select_loc = _FakeLocator(
                        fail_select_label=True,
                        attrs={
                            "fail_select_value": "1",
                            "valid_values": "|".join(opt.value for opt in options),
                        },
                    )
                    ctrl = ControlMetadata(
                        field_id="f_cc",
                        frame_idx=0,
                        frame_url="https://example.com/form",
                        tag="select",
                        role="",
                        control_type="select-one",
                        name="country_code",
                        element_id="country_code",
                        label="Country Code",
                        placeholder="",
                        required=True,
                        current_value="+1",
                        options=options,
                    )
                    page = _FakeFrameOrPage(locators={'[data-ai-field-id="f_cc"]': select_loc})
                    result = executor.execute(
                        page=page,  # type: ignore[arg-type]
                        frame_map={0: page},  # type: ignore[dict-item]
                        controls=[ctrl],
                        cv_pdf_path=None,
                        actions=[
                            FormAction(
                                field_id="f_cc",
                                action="select",
                                value=action_value,
                                reasoning="Select country code",
                            )
                        ],
                    )
                    if expected is None:
                        self.assertEqual(result.executed_actions, ())
                        self.assertEqual(select_loc.calls, [])
                    else:
                        self.assertIn(("select_option", expected), select_loc.calls)
                else:
                    option_loc = _FakeLocator()
                    ctrl = _make_control(
                        "f_cc",
                        tag="button",
                        control_type="custom_dropdown",
                        role="combobox",
                        label="Country Code",
                    )
                    page = _FakeFrameOrPage(
                        role_locators={("option", "Poland (+48)"): option_loc}
                    )
                    result = executor.execute(
                        page=page,  # type: ignore[arg-type]
                        frame_map={0: page},  # type: ignore[dict-item]
                        controls=[ctrl],
                        cv_pdf_path=None,
                        actions=[
                            FormAction(
                                field_id="f_cc",
                                action="pick_option",
                                value=action_value,
                                reasoning="Pick country code option",
                            )
                        ],
                    )
                    if expected is None:
                        self.assertEqual(result.executed_actions, ())
                        self.assertEqual(option_loc.calls, [])
                    else:
                        self.assertIn(("click", None), option_loc.calls)


if __name__ == "__main__":
    unittest.main()
