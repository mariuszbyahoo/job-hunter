"""Stateful, non-destructive CDP action recorder across existing and newly opened tabs."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sdlc_rag_mcp.domain_playbook import (
    DEFAULT_PLAYBOOK_PATH,
    normalize_domain,
    record_domain_hint,
)
from sdlc_rag_mcp.redactor import redact_sensitive_text

_AUTH_URL_RE = re.compile(r"/(?:auth|sign[-_]?in|log[-_]?in)(?:[/?#]|$)", re.IGNORECASE)
_SENSITIVE_INPUT_TYPES: frozenset[str] = frozenset({"password", "email", "tel", "hidden"})
_EXTRA_META_KEYS: tuple[str, ...] = ("automation_id", "test_id", "aria_selected", "aria_expanded", "aria_checked")
_EXTRA_META_MAX_LEN = 60
_MAX_NOTE_STEPS = 20
_DEFAULT_ATTACH_TIMEOUT_S = 10.0
_DIGIT_RUN_RE = re.compile(r"\(?\+?\d(?:[\s().-]*\d){6,}")

logger = logging.getLogger(__name__)

_RECORDER_JS = """(() => {
  if (window.__sdlcRecorderInstalled) return;
  window.__sdlcRecorderInstalled = true;
  const submitRe = /\\b(submit|send|wyślij|zgłoś|prześlij|złóż)\\b/i;

  const extractMeta = (el, eventType) => {
    if (!el || !el.tagName) return null;
    const tag = String(el.tagName || '').toLowerCase();
    const role = String(el.getAttribute ? (el.getAttribute('role') || '') : '').toLowerCase();
    const inputType = String(el.getAttribute ? (el.getAttribute('type') || '') : '').toLowerCase();
    const name = String(el.getAttribute ? (el.getAttribute('name') || '') : '');
    const id = String(el.getAttribute ? (el.getAttribute('id') || '') : '');
    const ariaLabel = String(el.getAttribute ? (el.getAttribute('aria-label') || '') : '');
    const placeholder = String(el.getAttribute ? (el.getAttribute('placeholder') || '') : '');
    const attr = (attrName) => String(el.getAttribute ? (el.getAttribute(attrName) || '') : '').slice(0, 60);
    let automationId = '';
    try {
      const automationEl = el.closest ? el.closest('[data-automation-id]') : null;
      automationId = automationEl ? String(automationEl.getAttribute('data-automation-id') || '').slice(0, 60) : '';
    } catch (_e) {}
    let labelEl = null;
    try {
      if (id && document.querySelector) {
        labelEl = document.querySelector(`label[for="${CSS.escape(id)}"]`);
      }
    } catch (_e) {}
    const text = (el.innerText || el.textContent || '').trim();
    const rawLabel = (labelEl ? labelEl.innerText : '') || ariaLabel || placeholder || text || name || id;
    const labelOrText = String(rawLabel).replace(/\\s+/g, ' ').trim().slice(0, 80);
    const isFinalSubmit = Boolean(
      eventType === 'submit' ||
      inputType === 'submit' ||
      ((tag === 'button' || role === 'button' || inputType === 'button') && submitRe.test(labelOrText))
    );
    return {
      event_type: eventType,
      tag,
      role,
      input_type: inputType,
      label_or_text: labelOrText,
      name: name.slice(0, 60),
      is_final_submit: isFinalSubmit,
      automation_id: automationId,
      test_id: attr('data-testid'),
      aria_selected: attr('aria-selected'),
      aria_expanded: attr('aria-expanded'),
      aria_checked: attr('aria-checked'),
    };
  };

  const emit = (eventType, target) => {
    try {
      if (typeof window.__sdlc_record_event !== 'function') return;
      const meta = extractMeta(target, eventType);
      if (meta) window.__sdlc_record_event(meta);
    } catch (_e) {}
  };

  document.addEventListener('click', (e) => {
    const target = e.target && e.target.closest ? (e.target.closest('a,button,input,select,textarea,[role="button"],[role="option"],[role="combobox"],[role="listbox"],[role="menuitem"],[role="checkbox"],[role="radio"],[role="switch"],[role="tab"]') || e.target) : e.target;
    emit('click', target);
  }, true);
  document.addEventListener('change', (e) => emit('change', e.target), true);
  document.addEventListener('submit', (e) => emit('submit', e.target), true);
})();"""


def _evaluate_recorder(target: Any) -> None:
    """Inject the idempotent recorder into a frame/page, ignoring detached or cross-origin errors."""
    try:
        target.evaluate(_RECORDER_JS)
    except Exception as exc:
        logger.debug("Recorder injection skipped for %s: %s", getattr(target, "url", "?"), exc)


def _attach_to_page(page: Any, hooked_page_ids: set[int] | None = None) -> None:
    frames = getattr(page, "frames", None)
    if frames:
        for frame in frames:
            _evaluate_recorder(frame)
    else:
        _evaluate_recorder(page)

    if hooked_page_ids is None or id(page) in hooked_page_ids:
        return
    on_fn = getattr(page, "on", None)
    if not callable(on_fn):
        return
    try:
        on_fn("framenavigated", _evaluate_recorder)
        hooked_page_ids.add(id(page))
    except Exception as exc:
        logger.debug("Could not hook framenavigated: %s", exc)


def _is_page_closed(page: Any) -> bool:
    is_closed_fn = getattr(page, "is_closed", None)
    if callable(is_closed_fn):
        try:
            return bool(is_closed_fn())
        except Exception:
            return True
    return bool(getattr(page, "closed", False))


def _pick_pump_page(pages: list[Any]) -> Any | None:
    """Return the first live page to pump Playwright events through, or ``None``."""
    for page in pages:
        if not _is_page_closed(page):
            return page
    return None


def _mask_digit_runs(text: str) -> str:
    """Mask runs of 7+ digits (phone-like, optional '+', spaces/dashes/dots/parentheses) as ``[digits]``."""
    if not text:
        return ""
    return _DIGIT_RUN_RE.sub("[digits]", text)


def _clean_extra_meta(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return redact_sensitive_text(value)[:_EXTRA_META_MAX_LEN]


def _collapse_steps_for_note(steps: list[str]) -> list[str]:
    """Collapse consecutive identical steps into one ``(xN)`` entry and cap at ``_MAX_NOTE_STEPS``."""
    collapsed: list[str] = []
    counts: list[int] = []
    for step in steps:
        if collapsed and collapsed[-1] == step:
            counts[-1] += 1
        else:
            collapsed.append(step)
            counts.append(1)
    rendered = [f"{step} (x{count})" if count > 1 else step for step, count in zip(collapsed, counts)]
    return rendered[:_MAX_NOTE_STEPS]


class TabActionRecorder:
    """Non-destructive CDP action recorder attaching to existing and newly opened tabs."""

    def __init__(
        self,
        *,
        sync_playwright_fn: Callable[[], Any] | None = None,
        attach_timeout_s: float = _DEFAULT_ATTACH_TIMEOUT_S,
    ) -> None:
        self._sync_playwright_fn = sync_playwright_fn
        self._attach_timeout_s = attach_timeout_s
        self._hooked_page_ids: set[int] = set()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._events: list[dict[str, Any]] = []
        self._domain: str = ""
        self._playbook_path: Path = DEFAULT_PLAYBOOK_PATH

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start_recording_flow(
        self,
        cdp_url: str = "http://127.0.0.1:9222",
        domain: str = "",
        *,
        playbook_path: Path = DEFAULT_PLAYBOOK_PATH,
    ) -> dict[str, Any]:
        """Attach to all open CDP tabs and start recording structural user actions."""
        if self.is_recording:
            raise RuntimeError("A recording session is already active. Call stop_recording_flow() first.")

        if self._sync_playwright_fn is None:
            try:
                from playwright.sync_api import sync_playwright as pw_fn
            except ImportError as exc:
                raise RuntimeError("Playwright is required to attach over CDP.") from exc
        else:
            pw_fn = self._sync_playwright_fn

        self._events = []
        self._hooked_page_ids = set()
        hooked_page_ids = self._hooked_page_ids
        self._domain = normalize_domain(domain)
        self._playbook_path = Path(playbook_path)
        stop_event = threading.Event()
        ready_event = threading.Event()
        start_state: dict[str, Any] = {"error": None, "attached_tabs": 0}

        def _worker() -> None:
            try:
                with pw_fn() as playwright:
                    browser = playwright.chromium.connect_over_cdp(cdp_url)
                    if stop_event.is_set():
                        return
                    contexts = getattr(browser, "contexts", None) or []
                    if not contexts:
                        raise RuntimeError(f"No browser context found on CDP endpoint {cdp_url}.")
                    context = contexts[0]
                    tracked_pages: list[Any] = list(getattr(context, "pages", []) or [])

                    def _tab_index_for(page_obj: Any) -> int:
                        for idx, candidate in enumerate(tracked_pages):
                            if candidate is page_obj:
                                return idx
                        tracked_pages.append(page_obj)
                        return len(tracked_pages) - 1

                    def _on_record_event(source: dict[str, Any], payload: dict[str, Any]) -> None:
                        if not isinstance(payload, dict):
                            return
                        page_obj = source.get("page") if isinstance(source, dict) else None
                        frame_obj = source.get("frame") if isinstance(source, dict) else None
                        tab_idx = _tab_index_for(page_obj) if page_obj is not None else 0
                        page_url = redact_sensitive_text(str(getattr(page_obj, "url", "") or ""))
                        frame_url = redact_sensitive_text(str(getattr(frame_obj, "url", "") or ""))
                        input_type = str(payload.get("input_type", "") or "").lower()
                        raw_label = str(payload.get("label_or_text", "") or "")
                        if input_type in _SENSITIVE_INPUT_TYPES:
                            safe_label = redact_sensitive_text(raw_label) if raw_label else input_type
                        else:
                            safe_label = redact_sensitive_text(raw_label)
                        safe_label = _mask_digit_runs(safe_label)

                        event = {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "tab_index": tab_idx,
                            "url": page_url,
                            "frame_url": frame_url,
                            "event_type": redact_sensitive_text(str(payload.get("event_type", "click"))),
                            "tag": redact_sensitive_text(str(payload.get("tag", ""))),
                            "role": redact_sensitive_text(str(payload.get("role", ""))),
                            "input_type": redact_sensitive_text(input_type),
                            "label_or_text": safe_label,
                            "name": redact_sensitive_text(str(payload.get("name", ""))),
                            "is_final_submit": bool(payload.get("is_final_submit", False)),
                        }
                        for key in _EXTRA_META_KEYS:
                            event[key] = _clean_extra_meta(payload.get(key))
                        with self._lock:
                            self._events.append(event)

                    context.expose_binding("__sdlc_record_event", _on_record_event)
                    context.add_init_script(_RECORDER_JS)
                    context.on(
                        "page",
                        lambda new_page: (_tab_index_for(new_page), _attach_to_page(new_page, hooked_page_ids)),
                    )
                    for page in tracked_pages:
                        _attach_to_page(page, hooked_page_ids)

                    start_state["attached_tabs"] = len(tracked_pages)
                    ready_event.set()

                    while not stop_event.is_set():
                        pump_page = _pick_pump_page(tracked_pages)
                        wait_fn = getattr(pump_page, "wait_for_timeout", None)
                        if callable(wait_fn):
                            try:
                                wait_fn(150)
                                continue
                            except Exception:
                                pass
                        stop_event.wait(0.15)
            except Exception as exc:
                start_state["error"] = exc
                ready_event.set()

        thread = threading.Thread(target=_worker, name="sdlc-cdp-recorder", daemon=True)
        with self._lock:
            self._stop_event = stop_event
            self._thread = thread
        thread.start()
        if not ready_event.wait(timeout=self._attach_timeout_s):
            stop_event.set()
            thread.join(timeout=0.5)
            with self._lock:
                self._thread = None
                self._stop_event = None
            return {
                "active": False,
                "cdp_url": cdp_url,
                "domain": self._domain,
                "error": f"CDP attach timed out after {self._attach_timeout_s:g}s",
            }

        if start_state["error"] is not None:
            stop_event.set()
            thread.join(timeout=2.0)
            with self._lock:
                self._thread = None
                self._stop_event = None
            raise RuntimeError(f"Failed to start CDP recording: {start_state['error']}") from start_state["error"]

        return {
            "active": True,
            "cdp_url": cdp_url,
            "domain": self._domain,
            "attached_tabs": start_state["attached_tabs"],
        }

    def stop_recording_flow(
        self,
        *,
        save: bool = True,
        playbook_path: Path | None = None,
    ) -> dict[str, Any]:
        """Detach recorder without closing Chrome, distill steps, and optionally save playbook."""
        with self._lock:
            thread = self._thread
            stop_event = self._stop_event
            self._thread = None
            self._stop_event = None

        if thread is None or stop_event is None:
            return {
                "active": False,
                "message": "No active recording session.",
                "events_count": 0,
                "steps": [],
                "requires_login": False,
                "saw_final_submit": False,
                "saved": False,
            }

        stop_event.set()
        thread.join(timeout=5.0)

        with self._lock:
            events = list(self._events)
            domain = self._domain
            target_playbook = playbook_path or self._playbook_path

        steps: list[str] = []
        requires_login = False
        saw_final_submit = False
        for ev in events:
            if ev["input_type"] == "password" or _AUTH_URL_RE.search(ev["url"]):
                requires_login = True
            if ev["is_final_submit"]:
                saw_final_submit = True
            label = ev["label_or_text"] or ev["name"] or ev["tag"]
            step_str = f"[tab {ev['tab_index']}] {ev['event_type']} {ev['tag']} '{label}'"
            if ev.get("automation_id"):
                step_str += f" #{ev['automation_id']}"
            if ev["is_final_submit"]:
                step_str += " [FINAL_SUBMIT]"
            steps.append(redact_sensitive_text(step_str))

        resolved_domain = domain or (normalize_domain(events[0]["url"]) if events else "")
        saved = False
        if save and resolved_domain and steps:
            note = redact_sensitive_text(
                f"Recorded flow ({len(steps)} step(s)): {' -> '.join(_collapse_steps_for_note(steps))}"
            )
            record_domain_hint(
                resolved_domain,
                requires_login=True if requires_login else None,
                note=note,
                playbook_path=target_playbook,
            )
            saved = True

        return {
            "active": False,
            "domain": resolved_domain,
            "events_count": len(events),
            "steps": steps,
            "requires_login": requires_login,
            "saw_final_submit": saw_final_submit,
            "saved": saved,
        }
