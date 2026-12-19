"""Learn structural form hints from an open Chrome tab over CDP (never reads field values)."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from sdlc_rag_mcp.domain_playbook import (
    DEFAULT_PLAYBOOK_PATH,
    normalize_domain,
    record_domain_hint,
)
from sdlc_rag_mcp.redactor import redact_sensitive_text

_AUTH_URL_RE = re.compile(r"/(?:auth|sign[-_]?in|log[-_]?in)(?:[/?#]|$)", re.IGNORECASE)
_AUTH_TITLE_RE = re.compile(r"\b(?:sign\s+in|log\s+in)\b", re.IGNORECASE)

_STRUCTURAL_SNAPSHOT_JS = """() => {
  const inputs = Array.from(document.querySelectorAll('input, select, textarea, button'));
  const controls = [];
  let hasPassword = false;
  for (const el of inputs.slice(0, 60)) {
    const tag = (el.tagName || '').toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    if (tag === 'input' && type === 'password') {
      hasPassword = true;
    }
    const id = el.getAttribute('id') || '';
    const ariaLabel = el.getAttribute('aria-label') || '';
    const placeholder = el.getAttribute('placeholder') || '';
    const labelEl = id ? document.querySelector(`label[for="${CSS.escape(id)}"]`) : null;
    const label = (labelEl ? labelEl.innerText : '') || ariaLabel || placeholder || el.getAttribute('name') || '';
    controls.push({
      tag,
      type,
      label: String(label).trim().slice(0, 80),
      required: Boolean(el.required || el.getAttribute('aria-required') === 'true'),
    });
  }
  return { has_password: hasPassword, controls };
}"""


def _select_target_page(pages: list[Any], domain: str) -> Any | None:
    norm_target = normalize_domain(domain)
    if norm_target:
        for page in pages:
            if normalize_domain(getattr(page, "url", "")) == norm_target:
                return page
    for page in reversed(pages):
        url = str(getattr(page, "url", "") or "")
        if url and not url.startswith("about:"):
            return page
    return pages[-1] if pages else None


def learn_from_open_tab(
    cdp_url: str = "http://127.0.0.1:9222",
    domain: str = "",
    *,
    playbook_path: Path = DEFAULT_PLAYBOOK_PATH,
    sync_playwright_fn: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Attach over CDP, inspect structural form signals (never password values), and update playbook."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _learn_from_open_tab_sync(
            cdp_url=cdp_url,
            domain=domain,
            playbook_path=playbook_path,
            sync_playwright_fn=sync_playwright_fn,
        )
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            _learn_from_open_tab_sync,
            cdp_url=cdp_url,
            domain=domain,
            playbook_path=playbook_path,
            sync_playwright_fn=sync_playwright_fn,
        ).result()


def _learn_from_open_tab_sync(
    *,
    cdp_url: str,
    domain: str,
    playbook_path: Path,
    sync_playwright_fn: Callable[[], Any] | None,
) -> dict[str, Any]:
    if sync_playwright_fn is None:
        try:
            from playwright.sync_api import sync_playwright as pw_fn
        except ImportError as exc:
            raise RuntimeError("Playwright is required to attach over CDP.") from exc
    else:
        pw_fn = sync_playwright_fn

    with pw_fn() as playwright:
        browser = playwright.chromium.connect_over_cdp(cdp_url)
        pages: list[Any] = []
        for ctx in getattr(browser, "contexts", []) or []:
            pages.extend(getattr(ctx, "pages", []) or [])
        page = _select_target_page(pages, domain)
        if page is None:
            raise RuntimeError(f"No open tab found on CDP endpoint {cdp_url}.")

        page_url = redact_sensitive_text(str(getattr(page, "url", "") or ""))
        page_title = redact_sensitive_text(str(page.title() if callable(getattr(page, "title", None)) else ""))
        snapshot = page.evaluate(_STRUCTURAL_SNAPSHOT_JS) or {}

    controls = snapshot.get("controls", []) if isinstance(snapshot, dict) else []
    has_password = bool(snapshot.get("has_password", False)) if isinstance(snapshot, dict) else False
    is_auth_flow = bool(
        has_password
        or _AUTH_URL_RE.search(page_url)
        or _AUTH_TITLE_RE.search(page_title)
    )
    required_labels = [
        redact_sensitive_text(str(c.get("label", "")))
        for c in controls
        if isinstance(c, dict) and c.get("required") and str(c.get("label", "")).strip()
    ][:12]

    resolved_domain = normalize_domain(domain) or normalize_domain(page_url)
    if not resolved_domain:
        raise ValueError("Could not determine domain from open tab URL or domain argument.")

    summary_note = redact_sensitive_text(
        f"Snapshot '{page_title}': {len(controls)} controls ({len(required_labels)} required), login_form={is_auth_flow}."
    )
    entry = record_domain_hint(
        resolved_domain,
        requires_login=True if is_auth_flow else None,
        note=summary_note,
        playbook_path=playbook_path,
    )
    return {
        "domain": resolved_domain,
        "url": page_url,
        "requires_login": entry["requires_login"],
        "controls_count": len(controls),
        "required_labels": required_labels,
        "notes": entry["notes"],
    }
