"""Playwright action executor with frame targeting and submission guardrails."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from src.browser.safety import is_forbidden_submit_control, is_safe_next_button_text
from src.config import DEFAULT_ACTION_SETTLE_WAIT_MS, DEFAULT_NAVIGATION_WAIT_MS
from src.models import ControlMetadata, StepExecutionResult
from src.schemas import FormAction

if TYPE_CHECKING:
    from playwright.sync_api import Frame, Locator, Page

logger = logging.getLogger(__name__)

_NEXT_STEP_CANDIDATE_TEXTS: tuple[str, ...] = (
    "Next",
    "Continue",
    "Dalej",
    "Kontynuuj",
)


class FormExecutor:
    """Executes Gemini-planned actions safely inside the exact target page or iframe."""

    def __init__(
        self,
        *,
        action_wait_ms: int = DEFAULT_ACTION_SETTLE_WAIT_MS,
        navigation_wait_ms: int = DEFAULT_NAVIGATION_WAIT_MS,
    ) -> None:
        self._action_wait_ms = action_wait_ms
        self._navigation_wait_ms = navigation_wait_ms

    def execute(
        self,
        *,
        page: Page,
        frame_map: Mapping[int, Frame],
        controls: Sequence[ControlMetadata],
        actions: Sequence[FormAction],
        cv_pdf_path: Path | None,
        status_message: str = "",
        filled_fields_count: int = 0,
    ) -> StepExecutionResult:
        """Execute a step's actions and track newly filled fields for context-aware guardrails."""
        if not actions:
            return StepExecutionResult(
                should_stop=True,
                reason=status_message or "No further actions planned; ready for human review.",
            )

        control_by_id = {control.field_id: control for control in controls}
        resolved_cv_path = (
            str(cv_pdf_path.resolve())
            if cv_pdf_path is not None and cv_pdf_path.is_file()
            else None
        )
        executed: list[str] = []
        filled_delta = 0
        last_frame_idx = 0

        for action in actions:
            current_filled = filled_fields_count + filled_delta

            if action.action == "stop_for_user":
                return StepExecutionResult(
                    should_stop=True,
                    reason=action.reasoning or status_message or "Paused for human review.",
                    executed_actions=tuple(executed),
                    filled_fields_delta=filled_delta,
                )

            if action.action == "click_next":
                next_result = self._execute_click_next(
                    page=page,
                    frame_map=frame_map,
                    preferred_frame_idx=last_frame_idx,
                    executed=executed,
                    filled_fields_count=current_filled,
                    filled_delta=filled_delta,
                )
                return next_result

            if action.action == "pick_option":
                if not action.value:
                    logger.warning("Skipping pick_option action with empty value.")
                    continue
                meta = control_by_id.get(action.field_id or "")
                target_frame_idx = meta.frame_idx if meta else last_frame_idx
                last_frame_idx = target_frame_idx
                picked = self._pick_custom_option(
                    page=page,
                    frame_map=frame_map,
                    target_frame_idx=target_frame_idx,
                    option_text=action.value,
                )
                if picked:
                    executed.append(f"pick_option({action.value!r})")
                    filled_delta += 1
                else:
                    logger.warning(
                        "Could not find visible custom option %r in frame %s or main page.",
                        action.value,
                        target_frame_idx,
                    )
                continue

            if not action.field_id or action.field_id not in control_by_id:
                logger.warning(
                    "Skipping action %s with unknown field_id=%r.",
                    action.action,
                    action.field_id,
                )
                continue

            meta = control_by_id[action.field_id]
            last_frame_idx = meta.frame_idx
            ctx = frame_map.get(meta.frame_idx, page)
            locator = ctx.locator(f'[data-ai-field-id="{action.field_id}"]').first

            if locator.count() == 0:
                logger.warning(
                    "Control %s is no longer attached in frame %s.",
                    action.field_id,
                    meta.frame_idx,
                )
                continue

            if action.action == "click" and is_forbidden_submit_control(
                meta,
                filled_fields_count=current_filled,
            ):
                logger.warning(
                    "Submission guardrail blocked click on %s (label=%r, value=%r, filled=%d).",
                    meta.field_id,
                    meta.label,
                    meta.current_value,
                    current_filled,
                )
                return StepExecutionResult(
                    should_stop=True,
                    reason=(
                        f"Safety guardrail blocked clicking submit-like control "
                        f"'{meta.label or meta.current_value or meta.field_id}'."
                    ),
                    executed_actions=tuple(executed),
                    guardrail_triggered=True,
                    filled_fields_delta=filled_delta,
                )

            if action.action == "upload_cv" and resolved_cv_path is None:
                logger.warning(
                    "upload_cv requested for %s, but no PDF resume file is available.",
                    meta.field_id,
                )
                return StepExecutionResult(
                    should_stop=True,
                    reason=(
                        "Form requested CV upload, but no PDF resume file was found. "
                        "Attach your resume manually or pass --cv-pdf."
                    ),
                    executed_actions=tuple(executed),
                    filled_fields_delta=filled_delta,
                )

            before_count = len(executed)
            self._execute_control_action(
                page=page,
                locator=locator,
                meta=meta,
                action=action,
                resolved_cv_path=resolved_cv_path,
                executed=executed,
            )
            if len(executed) > before_count and action.action in {"fill", "select", "upload_cv"}:
                filled_delta += 1

        if not executed:
            return StepExecutionResult(
                should_stop=True,
                reason="No executable actions succeeded in this step; handing off to user.",
                filled_fields_delta=filled_delta,
            )

        # Continue loop so the next step captures a fresh screenshot and verifies
        # filled fields, opened dropdowns, or newly revealed conditional inputs.
        return StepExecutionResult(
            should_stop=False,
            reason=status_message or "Step actions completed; inspecting updated page state.",
            executed_actions=tuple(executed),
            filled_fields_delta=filled_delta,
        )

    def _execute_control_action(
        self,
        *,
        page: Page,
        locator: Locator,
        meta: ControlMetadata,
        action: FormAction,
        resolved_cv_path: str | None,
        executed: list[str],
    ) -> None:
        try:
            if action.action == "fill" and action.value is not None:
                locator.fill(action.value)
                executed.append(f"fill({meta.field_id})")
            elif action.action == "select" and action.value is not None:
                try:
                    locator.select_option(label=action.value)
                except Exception:
                    locator.select_option(value=action.value)
                executed.append(f"select({meta.field_id}, {action.value!r})")
            elif action.action == "click":
                locator.click()
                page.wait_for_timeout(self._action_wait_ms)
                executed.append(f"click({meta.field_id})")
            elif action.action == "upload_cv" and resolved_cv_path is not None:
                locator.set_input_files(resolved_cv_path)
                page.wait_for_timeout(self._action_wait_ms)
                executed.append(f"upload_cv({meta.field_id})")
        except Exception as exc:
            logger.warning(
                "Action %s on %s (%s) failed: %s",
                action.action,
                meta.field_id,
                meta.label or meta.name,
                exc,
            )

    def _execute_click_next(
        self,
        *,
        page: Page,
        frame_map: Mapping[int, Frame],
        preferred_frame_idx: int,
        executed: list[str],
        filled_fields_count: int = 0,
        filled_delta: int = 0,
    ) -> StepExecutionResult:
        contexts: list[Page | Frame] = []
        if preferred_frame_idx in frame_map:
            contexts.append(frame_map[preferred_frame_idx])
        if page not in contexts:
            contexts.append(page)

        for ctx in contexts:
            button = self._find_safe_next_button(ctx, filled_fields_count=filled_fields_count)
            if button is None:
                continue
            label = self._read_button_label(button)
            if not is_safe_next_button_text(label, filled_fields_count=filled_fields_count):
                logger.warning(
                    "Submission guardrail blocked click_next on button labeled %r.",
                    label,
                )
                return StepExecutionResult(
                    should_stop=True,
                    reason=(
                        f"Safety guardrail blocked click_next because button label "
                        f"{label!r} resembles a final submission action."
                    ),
                    executed_actions=tuple(executed),
                    guardrail_triggered=True,
                    filled_fields_delta=filled_delta,
                )
            button.click()
            page.wait_for_timeout(self._navigation_wait_ms)
            executed.append(f"click_next({label!r})")
            return StepExecutionResult(
                should_stop=False,
                reason=f"Advanced multi-step form via '{label}'.",
                executed_actions=tuple(executed),
                filled_fields_delta=filled_delta,
            )

        return StepExecutionResult(
            should_stop=True,
            reason="Could not find a safe Next/Continue step button; handing off to user.",
            executed_actions=tuple(executed),
            filled_fields_delta=filled_delta,
        )

    def _find_safe_next_button(
        self,
        ctx: Page | Frame,
        *,
        filled_fields_count: int = 0,
    ) -> Locator | None:
        for text in _NEXT_STEP_CANDIDATE_TEXTS:
            candidates = ctx.get_by_role("button", name=text)
            count = candidates.count()
            for idx in range(count):
                candidate = candidates.nth(idx)
                try:
                    if not candidate.is_visible():
                        continue
                    label = self._read_button_label(candidate)
                    if is_safe_next_button_text(label, filled_fields_count=filled_fields_count):
                        return candidate
                except Exception:
                    continue
        return None

    @staticmethod
    def _read_button_label(locator: Locator) -> str:
        parts: list[str] = []
        for reader in (
            lambda: locator.inner_text(),
            lambda: locator.get_attribute("value") or "",
            lambda: locator.get_attribute("aria-label") or "",
        ):
            try:
                value = (reader() or "").strip()
                if value:
                    parts.append(value)
            except Exception:
                continue
        return " ".join(parts)

    def _pick_custom_option(
        self,
        *,
        page: Page,
        frame_map: Mapping[int, Frame],
        target_frame_idx: int,
        option_text: str,
    ) -> bool:
        """Select a visible option by text from an open custom dropdown or listbox."""
        contexts: list[Page | Frame] = []
        if target_frame_idx in frame_map:
            contexts.append(frame_map[target_frame_idx])
        if page not in contexts:
            contexts.append(page)

        for ctx in contexts:
            # Prefer exact ARIA option/menuitem matches first, then broader list/option elements.
            locator_candidates = (
                ctx.get_by_role("option", name=option_text, exact=True),
                ctx.get_by_role("option", name=option_text),
                ctx.get_by_role("menuitem", name=option_text),
                ctx.locator("li").filter(has_text=option_text),
                ctx.locator('div[class*="option"]').filter(has_text=option_text),
            )
            for candidate_group in locator_candidates:
                if candidate_group.count() == 0:
                    continue
                first_match = candidate_group.first
                try:
                    if first_match.is_visible():
                        first_match.click()
                        page.wait_for_timeout(self._action_wait_ms)
                        return True
                except Exception:
                    continue
        return False
