"""Tests for submission safety guardrails."""

from __future__ import annotations

import unittest

from src.browser.safety import (
    contains_forbidden_submit_text,
    is_forbidden_submit_control,
    is_safe_next_button_text,
)
from src.models import ControlMetadata


def _make_control(
    *,
    tag: str = "button",
    control_type: str = "button",
    role: str = "",
    label: str = "",
    current_value: str = "",
    aria_haspopup: str = "",
    aria_expanded: str = "",
) -> ControlMetadata:
    return ControlMetadata(
        field_id="f_0",
        frame_idx=0,
        frame_url="https://example.com/apply",
        tag=tag,
        role=role,
        control_type=control_type,
        name="",
        element_id="",
        label=label,
        placeholder="",
        required=False,
        current_value=current_value,
        aria_haspopup=aria_haspopup,
        aria_expanded=aria_expanded,
    )


class TestSubmissionGuardrail(unittest.TestCase):
    def test_blocks_english_and_polish_submit_labels(self) -> None:
        forbidden_labels = [
            "Submit",
            "Submit Application",
            "Apply Now",
            "Send Proposal",
            "Wyślij",
            "Wyślij aplikację",
            "Wyslij zgloszenie",
            "Zgłoś się",
            "Aplikuj teraz",
            "Prześlij ofertę",
            "Złóż aplikację",
        ]
        for label in forbidden_labels:
            with self.subTest(label=label):
                self.assertTrue(contains_forbidden_submit_text(label))
                self.assertFalse(is_safe_next_button_text(label))

    def test_allows_safe_multi_step_next_buttons(self) -> None:
        safe_labels = ["Next", "Continue", "Next Step", "Dalej", "Kontynuuj"]
        for label in safe_labels:
            with self.subTest(label=label):
                self.assertFalse(contains_forbidden_submit_text(label))
                self.assertTrue(is_safe_next_button_text(label))

    def test_blocks_mixed_continue_and_submit_buttons(self) -> None:
        self.assertFalse(is_safe_next_button_text("Continue & Submit"))
        self.assertFalse(is_safe_next_button_text("Apply and Continue"))

    def test_checkbox_with_application_wording_is_not_blocked(self) -> None:
        consent_checkbox = _make_control(
            tag="input",
            control_type="checkbox",
            label="I consent to processing my data to submit this application.",
        )
        self.assertFalse(is_forbidden_submit_control(consent_checkbox))

    def test_custom_dropdown_toggle_is_allowed_unless_value_is_submit(self) -> None:
        dropdown = _make_control(
            tag="button",
            control_type="button",
            label="Why do you want to apply?",
            current_value="Select an option",
            aria_haspopup="listbox",
            aria_expanded="false",
        )
        self.assertFalse(is_forbidden_submit_control(dropdown))

        submit_btn = _make_control(
            tag="button",
            control_type="button",
            current_value="Wyślij aplikację",
        )
        self.assertTrue(is_forbidden_submit_control(submit_btn))

    def test_native_submit_input_is_always_blocked(self) -> None:
        native_submit = _make_control(
            tag="input",
            control_type="submit",
            current_value="Next",
        )
        self.assertTrue(is_forbidden_submit_control(native_submit))
        self.assertTrue(is_forbidden_submit_control(native_submit, filled_fields_count=0))
        self.assertTrue(is_forbidden_submit_control(native_submit, filled_fields_count=1))

    def test_allows_initial_apply_cta_when_fewer_than_two_fields_filled(self) -> None:
        for tag, ctrl_type, label in (
            ("button", "button", "Apply"),
            ("button", "button", "Apply now"),
            ("a", "a", "Apply for this job"),
            ("button", "button", "Aplikuj"),
            ("a", "a", "Aplikuj teraz"),
        ):
            ctrl = _make_control(tag=tag, control_type=ctrl_type, label=label, current_value=label)
            for count in (0, 1):
                with self.subTest(label=label, filled_fields_count=count):
                    self.assertFalse(
                        is_forbidden_submit_control(ctrl, filled_fields_count=count)
                    )
                    self.assertTrue(
                        is_safe_next_button_text(label, filled_fields_count=count)
                    )

    def test_blocks_apply_and_aplikuj_when_two_or_more_fields_filled(self) -> None:
        for label in ("Apply", "Apply now", "Aplikuj", "Aplikuj teraz"):
            ctrl = _make_control(tag="button", control_type="button", label=label, current_value=label)
            for count in (2, 5):
                with self.subTest(label=label, filled_fields_count=count):
                    self.assertTrue(
                        is_forbidden_submit_control(ctrl, filled_fields_count=count)
                    )
                    self.assertFalse(
                        is_safe_next_button_text(label, filled_fields_count=count)
                    )

    def test_always_blocks_final_submission_wording_even_when_zero_fields_filled(self) -> None:
        always_blocked = (
            "Submit",
            "Submit Application",
            "Apply & Submit",
            "Send",
            "Send Proposal",
            "Wyślij",
            "Wyślij aplikację",
            "Zgłoś się",
            "Prześlij aplikację",
            "Złóż aplikację",
            "Confirm Application",
            "Complete Application",
            "Finish Application",
        )
        for label in always_blocked:
            ctrl = _make_control(tag="button", control_type="button", label=label, current_value=label)
            with self.subTest(label=label):
                self.assertTrue(is_forbidden_submit_control(ctrl, filled_fields_count=0))
                self.assertTrue(is_forbidden_submit_control(ctrl, filled_fields_count=1))
                self.assertFalse(is_safe_next_button_text(label, filled_fields_count=0))


if __name__ == "__main__":
    unittest.main()
