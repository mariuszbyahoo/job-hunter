"""Extensible opportunity source abstractions for SWE roles and freelance coding gigs.

Sources fetch raw listings and normalize them into ``Opportunity`` records without
filtering or rejecting entries by title. All relevance decisions happen downstream
through content-based evaluation of the full opportunity description.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

from src.config import DEFAULT_HTTP_TIMEOUT_SECONDS
from src.models import Opportunity, OpportunityTypeHint

_VALID_TYPE_HINTS: set[str] = {"software_engineer", "freelance_gig", "unknown"}
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


class OpportunitySourceError(RuntimeError):
    """Raised when an opportunity source fails to load or parse listings."""


class OpportunitySource(Protocol):
    """Contract implemented by all job and freelance gig fetchers."""

    @property
    def source_name(self) -> str:
        """Human-readable identifier of the source."""

    def fetch(self) -> list[Opportunity]:
        """Fetch and return normalized opportunities from this source."""


class JsonFileOpportunitySource:
    """Loads opportunities from a local JSON file (array or ``{'opportunities': [...]}``)."""

    def __init__(self, path: Path, source_name: str | None = None) -> None:
        self._path = path
        self._source_name = source_name or f"json:{path.name}"

    @property
    def source_name(self) -> str:
        return self._source_name

    def fetch(self) -> list[Opportunity]:
        if not self._path.is_file():
            raise OpportunitySourceError(f"Opportunities file not found: '{self._path}'.")
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise OpportunitySourceError(
                f"Invalid JSON in opportunities file '{self._path}': {exc}"
            ) from exc

        items = raw.get("opportunities") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise OpportunitySourceError(
                f"Expected a JSON list or an object with 'opportunities' list in '{self._path}'."
            )

        opportunities: list[Opportunity] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise OpportunitySourceError(
                    f"Opportunity entry at index {idx} in '{self._path}' must be a JSON object."
                )
            opportunities.append(
                _opportunity_from_dict(item, default_source=self._source_name, fallback_idx=idx)
            )
        return opportunities


class TextFileOpportunitySource:
    """Wraps a single plain-text or Markdown opportunity description file."""

    def __init__(
        self,
        description_path: Path,
        apply_url: str,
        *,
        title: str = "Untitled Opportunity",
        organization: str = "Unknown",
        opportunity_type_hint: OpportunityTypeHint = "unknown",
        compensation: str = "",
        location: str = "",
    ) -> None:
        self._description_path = description_path
        self._apply_url = apply_url.strip()
        self._title = title
        self._organization = organization
        self._opportunity_type_hint = opportunity_type_hint
        self._compensation = compensation
        self._location = location

    @property
    def source_name(self) -> str:
        return f"text:{self._description_path.name}"

    def fetch(self) -> list[Opportunity]:
        if not self._description_path.is_file():
            raise OpportunitySourceError(
                f"Opportunity description file not found: '{self._description_path}'."
            )
        if not self._apply_url:
            raise OpportunitySourceError("apply_url is required for TextFileOpportunitySource.")

        description = self._description_path.read_text(encoding="utf-8").strip()
        if not description:
            raise OpportunitySourceError(
                f"Opportunity description file '{self._description_path}' is empty."
            )

        return [
            Opportunity(
                id=_stable_id(self._apply_url, self._title),
                title=self._title,
                organization=self._organization,
                apply_url=self._apply_url,
                opportunity_description=description,
                opportunity_type_hint=self._opportunity_type_hint,
                compensation=self._compensation,
                location=self._location,
                source_name=self.source_name,
            )
        ]


class FeedOpportunitySource:
    """Loads opportunities from an RSS 2.0 or Atom XML feed (URL or local file)."""

    def __init__(
        self,
        feed_location: str,
        *,
        source_name: str = "rss_feed",
        default_type_hint: OpportunityTypeHint = "unknown",
        timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    ) -> None:
        self._feed_location = feed_location
        self._source_name = source_name
        self._default_type_hint = default_type_hint
        self._timeout_seconds = timeout_seconds

    @property
    def source_name(self) -> str:
        return self._source_name

    def fetch(self) -> list[Opportunity]:
        xml_bytes = _read_location_bytes(self._feed_location, timeout=self._timeout_seconds)
        try:
            root = ET.fromstring(xml_bytes)
        except ET.ParseError as exc:
            raise OpportunitySourceError(
                f"Failed to parse XML feed '{self._feed_location}': {exc}"
            ) from exc

        if _local_name(root.tag) == "feed":
            return self._parse_atom(root)
        return self._parse_rss(root)

    def _parse_rss(self, root: ET.Element) -> list[Opportunity]:
        results: list[Opportunity] = []
        for idx, item in enumerate(root.iter()):
            if _local_name(item.tag) != "item":
                continue
            title = _child_text(item, "title") or f"Feed Item #{idx + 1}"
            link = _child_text(item, "link")
            description = (
                _child_text(item, "encoded")
                or _child_text(item, "description")
                or ""
            )
            cleaned_description = _strip_html(description)
            if not link or not cleaned_description:
                continue

            organization = _child_text(item, "author") or _child_text(item, "creator") or "Unknown"
            item_id = _child_text(item, "guid") or _stable_id(link, title)
            results.append(
                Opportunity(
                    id=item_id,
                    title=title,
                    organization=organization,
                    apply_url=link,
                    opportunity_description=cleaned_description,
                    opportunity_type_hint=self._default_type_hint,
                    source_name=self._source_name,
                )
            )
        return results

    def _parse_atom(self, root: ET.Element) -> list[Opportunity]:
        results: list[Opportunity] = []
        for idx, entry in enumerate(root):
            if _local_name(entry.tag) != "entry":
                continue
            title = _child_text(entry, "title") or f"Atom Entry #{idx + 1}"
            link = _extract_atom_link(entry)
            raw_desc = _child_text(entry, "content") or _child_text(entry, "summary") or ""
            cleaned_description = _strip_html(raw_desc)
            if not link or not cleaned_description:
                continue

            organization = _extract_atom_author(entry) or "Unknown"
            item_id = _child_text(entry, "id") or _stable_id(link, title)
            results.append(
                Opportunity(
                    id=item_id,
                    title=title,
                    organization=organization,
                    apply_url=link,
                    opportunity_description=cleaned_description,
                    opportunity_type_hint=self._default_type_hint,
                    source_name=self._source_name,
                )
            )
        return results


class JsonApiOpportunitySource:
    """Extensible HTTP JSON endpoint source for job and freelance gig board APIs.

    Pass a board-specific ``item_mapper`` to translate API payloads into ``Opportunity``
    instances without changing downstream evaluation or browser code.
    """

    def __init__(
        self,
        url: str,
        *,
        source_name: str,
        items_key: str | None = None,
        headers: dict[str, str] | None = None,
        item_mapper: Callable[[dict[str, Any]], Opportunity | None] | None = None,
        timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    ) -> None:
        self._url = url
        self._source_name = source_name
        self._items_key = items_key
        self._headers = headers or {"Accept": "application/json", "User-Agent": "job-hunter/1.0"}
        self._item_mapper = item_mapper
        self._timeout_seconds = timeout_seconds

    @property
    def source_name(self) -> str:
        return self._source_name

    def fetch(self) -> list[Opportunity]:
        request = urllib.request.Request(self._url, headers=self._headers)
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise OpportunitySourceError(
                f"Failed to fetch JSON API '{self._url}': {exc}"
            ) from exc

        items = payload.get(self._items_key) if (self._items_key and isinstance(payload, dict)) else payload
        if not isinstance(items, list):
            raise OpportunitySourceError(
                f"API response from '{self._url}' did not contain a list of opportunities."
            )

        opportunities: list[Opportunity] = []
        for idx, raw_item in enumerate(items):
            if not isinstance(raw_item, dict):
                continue
            if self._item_mapper is not None:
                mapped = self._item_mapper(raw_item)
                if mapped is not None:
                    opportunities.append(mapped)
            else:
                opportunities.append(
                    _opportunity_from_dict(
                        raw_item,
                        default_source=self._source_name,
                        fallback_idx=idx,
                    )
                )
        return opportunities


class CompositeOpportunitySource:
    """Aggregates multiple sources and deduplicates opportunities by URL or ID."""

    def __init__(self, sources: Sequence[OpportunitySource]) -> None:
        self._sources = list(sources)

    @property
    def source_name(self) -> str:
        names = ", ".join(src.source_name for src in self._sources)
        return f"composite[{names}]"

    def fetch(self) -> list[Opportunity]:
        seen_keys: set[str] = set()
        merged: list[Opportunity] = []
        for source in self._sources:
            for opp in source.fetch():
                dedupe_key = opp.apply_url.strip().lower() or opp.id
                if dedupe_key in seen_keys:
                    continue
                seen_keys.add(dedupe_key)
                merged.append(opp)
        return merged


def _opportunity_from_dict(
    raw: dict[str, Any],
    *,
    default_source: str,
    fallback_idx: int,
) -> Opportunity:
    description = str(
        raw.get("opportunity_description")
        or raw.get("description")
        or raw.get("job_description")
        or ""
    ).strip()
    apply_url = str(raw.get("apply_url") or raw.get("url") or "").strip()
    if not description:
        raise OpportunitySourceError(
            f"Opportunity at index {fallback_idx} is missing 'opportunity_description'."
        )
    if not apply_url:
        raise OpportunitySourceError(
            f"Opportunity at index {fallback_idx} is missing 'apply_url'."
        )

    title = str(raw.get("title") or f"Opportunity #{fallback_idx + 1}").strip()
    organization = str(
        raw.get("organization") or raw.get("company") or raw.get("client") or "Unknown"
    ).strip()
    raw_type = str(raw.get("opportunity_type") or raw.get("opportunity_type_hint") or "unknown").strip()
    type_hint: OpportunityTypeHint = (
        raw_type if raw_type in _VALID_TYPE_HINTS else "unknown"  # type: ignore[assignment]
    )

    raw_requirements = raw.get("requirements") or ()
    requirements = (
        tuple(str(item).strip() for item in raw_requirements if str(item).strip())
        if isinstance(raw_requirements, list)
        else ()
    )

    opp_id = str(raw.get("id") or _stable_id(apply_url, title)).strip()
    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}

    return Opportunity(
        id=opp_id,
        title=title,
        organization=organization,
        apply_url=apply_url,
        opportunity_description=description,
        opportunity_type_hint=type_hint,
        compensation=str(raw.get("compensation") or raw.get("budget") or raw.get("rate") or "").strip(),
        location=str(raw.get("location") or "").strip(),
        engagement_model=str(raw.get("engagement_model") or "").strip(),
        source_name=str(raw.get("source_name") or default_source).strip(),
        requirements=requirements,
        metadata=metadata,
    )


def _read_location_bytes(location: str, *, timeout: float) -> bytes:
    if location.startswith(("http://", "https://")):
        request = urllib.request.Request(
            location,
            headers={"User-Agent": "job-hunter/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as exc:
            raise OpportunitySourceError(f"Failed to fetch feed '{location}': {exc}") from exc

    path = Path(location)
    if not path.is_file():
        raise OpportunitySourceError(f"Feed file not found: '{location}'.")
    return path.read_bytes()


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _child_text(element: ET.Element, tag_name: str) -> str:
    target = tag_name.lower()
    for child in element:
        if _local_name(child.tag) == target and child.text:
            return child.text.strip()
    return ""


def _extract_atom_link(entry: ET.Element) -> str:
    fallback = ""
    for child in entry:
        if _local_name(child.tag) != "link":
            continue
        href = (child.attrib.get("href") or "").strip()
        if not href:
            continue
        if child.attrib.get("rel", "alternate") == "alternate":
            return href
        fallback = fallback or href
    return fallback


def _extract_atom_author(entry: ET.Element) -> str:
    for child in entry:
        if _local_name(child.tag) == "author":
            name = _child_text(child, "name")
            if name:
                return name
    return ""


def _strip_html(raw: str) -> str:
    unescaped = html.unescape(raw)
    without_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", without_tags).strip()


def _stable_id(apply_url: str, title: str) -> str:
    digest = hashlib.sha256(f"{apply_url}|{title}".encode("utf-8")).hexdigest()[:12]
    return f"opp_{digest}"
