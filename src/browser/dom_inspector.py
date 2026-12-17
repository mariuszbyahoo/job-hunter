"""Frame-aware DOM inspector that discovers and tags interactive form controls."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from src.models import ControlMetadata

if TYPE_CHECKING:
    from playwright.sync_api import Frame, Page

logger = logging.getLogger(__name__)

# JavaScript evaluated inside each accessible frame to find interactive controls
# and attach temporary `data-ai-field-id` attributes (`f_0`, `f_1`, ...).
_INSPECT_FRAME_JS = """
({ frameIdx, startIdx }) => {
    const selector = [
        'input',
        'textarea',
        'select',
        '[role="combobox"]',
        '[role="listbox"]',
        '[role="checkbox"]',
        '[aria-haspopup="listbox"]',
        'button[aria-expanded]',
        'button',
        'a[href]',
        '[role="button"]'
    ].join(',');

    const elements = Array.from(document.querySelectorAll(selector));
    const applyCtaRe = /\b(apply|aplikuj)\b/i;
    const hardSubmitRe = /\b(submit|send|wyślij|wyslij|zgłoś|zglos|prześlij|przeslij|złóż|zloz)\b/i;

    const getLabel = (el) => {
        if (el.id) {
            const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
            if (lbl && lbl.innerText.trim()) return lbl.innerText.trim();
        }
        const parentLbl = el.closest('label');
        if (parentLbl && parentLbl.innerText.trim()) return parentLbl.innerText.trim();

        const ariaLbl = el.getAttribute('aria-label');
        if (ariaLbl && ariaLbl.trim()) return ariaLbl.trim();

        const labelledBy = el.getAttribute('aria-labelledby');
        if (labelledBy) {
            const parts = labelledBy
                .split(/\\s+/)
                .map((id) => document.getElementById(id))
                .filter(Boolean)
                .map((node) => node.innerText.trim())
                .filter(Boolean);
            if (parts.length > 0) return parts.join(' ');
        }

        const titleAttr = el.getAttribute('title');
        if (titleAttr && titleAttr.trim()) return titleAttr.trim();
        return '';
    };

    const isVisuallyVisible = (el) => {
        const rect = el.getBoundingClientRect();
        const style = window.getComputedStyle(el);
        return (
            rect.width > 0 &&
            rect.height > 0 &&
            style.visibility !== 'hidden' &&
            style.display !== 'none'
        );
    };

    const isEligibleControl = (el) => {
        if (el.disabled || el.getAttribute('aria-disabled') === 'true') return false;
        const tag = el.tagName.toLowerCase();
        const role = (el.getAttribute('role') || '').toLowerCase();
        const inputType = (el.getAttribute('type') || '').toLowerCase();

        // Never expose hidden fields or native submit inputs as fillable controls.
        if (tag === 'input' && (inputType === 'hidden' || inputType === 'submit')) {
            return false;
        }
        // Many ATS forms visually hide <input type="file"> behind a styled dropzone;
        // include attached file inputs so Playwright's set_input_files can upload CV.pdf.
        if (tag === 'input' && inputType === 'file') {
            return true;
        }
        if (!isVisuallyVisible(el)) {
            return false;
        }
        // For generic buttons/links without dropdown attributes, only include navigation-style
        // Apply / Aplikuj CTAs (never Submit/Send/Wyślij or arbitrary page links).
        const isGenericButtonOrLink = (
            (tag === 'button' && !el.hasAttribute('aria-expanded') && el.getAttribute('aria-haspopup') !== 'listbox')
            || tag === 'a'
            || (role === 'button' && !el.hasAttribute('aria-expanded') && el.getAttribute('aria-haspopup') !== 'listbox')
        );
        if (isGenericButtonOrLink) {
            if (tag === 'button' && inputType === 'submit') return false;
            const text = `${el.innerText || ''} ${el.getAttribute('aria-label') || ''}`.trim();
            if (!text || text.length > 60) return false;
            if (hardSubmitRe.test(text)) return false;
            return applyCtaRe.test(text);
        }
        return true;
    };

    const eligible = elements.filter(isEligibleControl);
    return eligible.map((el, idx) => {
        const fid = `f_${startIdx + idx}`;
        el.setAttribute('data-ai-field-id', fid);

        const tag = el.tagName.toLowerCase();
        const role = (el.getAttribute('role') || '').toLowerCase();
        const inputType = (el.getAttribute('type') || '').toLowerCase();
        const isNativeSelect = tag === 'select';
        const isFileInput = tag === 'input' && inputType === 'file';

        const options = isNativeSelect
            ? Array.from(el.options).map((o) => ({
                  value: o.value,
                  label: o.text.trim(),
              }))
            : [];

        let controlType = inputType;
        if (!controlType) {
            if (role === 'combobox' || el.getAttribute('aria-haspopup') === 'listbox') {
                controlType = 'custom_dropdown';
            } else if (role === 'checkbox') {
                controlType = 'checkbox';
            } else {
                controlType = tag;
            }
        }

        let checked = null;
        if (tag === 'input' && (inputType === 'checkbox' || inputType === 'radio')) {
            checked = Boolean(el.checked);
        } else if (role === 'checkbox') {
            checked = el.getAttribute('aria-checked') === 'true';
        }

        let currentValue = '';
        if (isNativeSelect) {
            const selectedOption = el.options[el.selectedIndex];
            currentValue = selectedOption ? selectedOption.text.trim() : el.value;
        } else if (isFileInput) {
            currentValue = el.files && el.files.length > 0 ? el.files[0].name : '';
        } else {
            currentValue = (el.value || el.innerText || '').trim().slice(0, 160);
        }

        return {
            field_id: fid,
            frame_idx: frameIdx,
            frame_url: window.location.href,
            tag,
            role,
            type: controlType,
            name: el.getAttribute('name') || '',
            id: el.getAttribute('id') || '',
            label: getLabel(el),
            placeholder: el.getAttribute('placeholder') || '',
            required: Boolean(el.required || el.getAttribute('aria-required') === 'true'),
            checked,
            aria_expanded: el.getAttribute('aria-expanded') || '',
            aria_haspopup: el.getAttribute('aria-haspopup') || '',
            is_hidden_file_input: isFileInput && !isVisuallyVisible(el),
            current_value: currentValue,
            options,
        };
    });
}
"""


class DomInspector:
    """Collects visible interactive controls across the main document and all iframes."""

    def collect_controls(self, page: Page) -> tuple[list[ControlMetadata], dict[int, Frame]]:
        """Tag and extract controls from every accessible frame on ``page``."""
        all_controls: list[ControlMetadata] = []
        frame_map: dict[int, Frame] = {}

        for frame_idx, frame in enumerate(page.frames):
            frame_map[frame_idx] = frame
            raw_controls = self._extract_from_frame(
                frame=frame,
                frame_idx=frame_idx,
                start_idx=len(all_controls),
            )
            all_controls.extend(
                ControlMetadata.from_dom_dict(item) for item in raw_controls
            )

        return all_controls, frame_map

    @staticmethod
    def _extract_from_frame(
        *,
        frame: Frame,
        frame_idx: int,
        start_idx: int,
    ) -> list[dict[str, Any]]:
        try:
            raw = frame.evaluate(
                _INSPECT_FRAME_JS,
                {"frameIdx": frame_idx, "startIdx": start_idx},
            )
            return raw if isinstance(raw, list) else []
        except Exception as exc:
            logger.debug(
                "Skipping inaccessible frame %s (%s): %s",
                frame_idx,
                getattr(frame, "url", "unknown"),
                exc,
            )
            return []
