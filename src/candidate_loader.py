"""Candidate resume and profile discovery, PDF extraction, and context merging.

Resolves candidate information in a clean fallback/merge order without requiring ``cv.txt``:
1. Extract text from a PDF resume (explicit ``--cv-pdf``, ``CV_PDF_PATH``, or auto-discovered
   in the project root such as ``CV.pdf`` or ``Your_Resume.pdf``).
2. Optionally read supplemental plain text from ``cv.txt`` when present.
3. Merge structured facts and freelance preferences from ``candidate.json`` when present.
4. Raise ``ConfigurationError`` only if none of the sources provide usable candidate data.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path

from src.config import ConfigurationError
from src.models import CandidateContext, CandidateProfile

logger = logging.getLogger(__name__)

_RESUME_FILENAME_KEYWORDS: tuple[str, ...] = ("resume", "cv", "curriculum")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract readable plain text from all pages of a PDF resume using ``pypdf``."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ConfigurationError(
            f"Cannot extract text from PDF resume '{pdf_path}' because 'pypdf' is not installed. "
            "Run: pip install -r requirements.txt"
        ) from exc

    try:
        reader = PdfReader(str(pdf_path))
        page_texts: list[str] = []
        for page in reader.pages:
            raw_page_text = (page.extract_text() or "").strip()
            if raw_page_text:
                page_texts.append(raw_page_text)
    except Exception as exc:
        raise ConfigurationError(
            f"Failed to read PDF resume '{pdf_path}': {exc}"
        ) from exc

    combined = "\n\n".join(page_texts).strip()
    if not combined:
        logger.warning(
            "PDF resume '%s' yielded no extractable text (it may be an image-only scan).",
            pdf_path,
        )
        return ""

    return _EXCESS_NEWLINES_RE.sub("\n\n", combined)


def discover_resume_pdf(search_dir: Path) -> Path | None:
    """Auto-discover a resume PDF in ``search_dir`` (non-recursive).

    Preference order:
    1. ``CV.pdf`` (exact default filename)
    2. Most recently modified ``*.pdf`` whose filename contains ``resume`` or ``cv``
    3. A single ``*.pdf`` file in ``search_dir`` when unambiguous
    """
    if not search_dir.is_dir():
        return None

    default_cv = search_dir / "CV.pdf"
    if default_cv.is_file():
        return default_cv

    pdf_files = [
        path for path in search_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    ]
    if not pdf_files:
        return None

    resume_named = [
        path
        for path in pdf_files
        if any(keyword in path.stem.lower() for keyword in _RESUME_FILENAME_KEYWORDS)
    ]
    if resume_named:
        resume_named.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return resume_named[0]

    if len(pdf_files) == 1:
        return pdf_files[0]

    return None


class CandidateLoader:
    """Loads and merges PDF resume text, optional ``cv.txt``, and ``candidate.json``."""

    def __init__(
        self,
        *,
        search_dir: Path = Path("."),
        pdf_extractor: Callable[[Path], str] = extract_text_from_pdf,
    ) -> None:
        self._search_dir = search_dir
        self._pdf_extractor = pdf_extractor

    def load(
        self,
        *,
        explicit_cv_pdf: Path | None = None,
        configured_cv_pdf: Path | None = None,
        explicit_cv_text: Path | None = None,
        configured_cv_text: Path | None = None,
        explicit_candidate_json: Path | None = None,
        configured_candidate_json: Path | None = None,
    ) -> CandidateContext:
        """Resolve all available candidate sources and merge them into a ``CandidateContext``."""
        sources_loaded: list[str] = []
        resume_sections: list[str] = []

        # 1. Resolve and extract PDF resume text (optional, with project-root auto-discovery).
        resolved_pdf = self._resolve_pdf_path(
            explicit_path=explicit_cv_pdf,
            configured_path=configured_cv_pdf,
        )
        if resolved_pdf is not None:
            pdf_text = self._pdf_extractor(resolved_pdf).strip()
            if pdf_text:
                resume_sections.append(
                    f"[Extracted from PDF resume: {resolved_pdf.name}]\n{pdf_text}"
                )
                sources_loaded.append(f"PDF ({resolved_pdf.name})")
            else:
                sources_loaded.append(f"PDF attachment only ({resolved_pdf.name}, no text)")

        # 2. Load optional supplemental cv.txt (never required unless explicitly passed via CLI).
        resolved_cv_text_path, cv_text = self._load_optional_text_cv(
            explicit_path=explicit_cv_text,
            configured_path=configured_cv_text,
        )
        if cv_text and resolved_cv_text_path is not None:
            resume_sections.append(
                f"[Supplemental plain-text CV: {resolved_cv_text_path.name}]\n{cv_text}"
            )
            sources_loaded.append(f"text CV ({resolved_cv_text_path.name})")

        # 3. Load structured candidate.json (contact info, freelance rates, preferences).
        resolved_candidate_path, profile = self._load_optional_candidate_profile(
            explicit_path=explicit_candidate_json,
            configured_path=configured_candidate_json,
        )
        if profile is not None and resolved_candidate_path is not None:
            sources_loaded.append(f"profile JSON ({resolved_candidate_path.name})")

        merged_resume_text = "\n\n".join(resume_sections).strip()
        context = CandidateContext(
            profile=profile,
            resume_text=merged_resume_text,
            cv_pdf_path=resolved_pdf,
            cv_text_path=resolved_cv_text_path,
            candidate_json_path=resolved_candidate_path,
            sources_loaded=tuple(sources_loaded),
        )

        if not context.has_usable_data():
            raise ConfigurationError(
                "No usable candidate data found. Provide at least one of:\n"
                "  - a PDF resume in the project root (e.g. CV.pdf or Your_Resume.pdf) or via --cv-pdf,\n"
                "  - a populated candidate.json (or via --candidate-json),\n"
                "  - an optional plain-text cv.txt (or via --cv-text)."
            )

        logger.info("Loaded candidate context from: %s", ", ".join(context.sources_loaded))
        return context

    def _resolve_pdf_path(
        self,
        *,
        explicit_path: Path | None,
        configured_path: Path | None,
    ) -> Path | None:
        if explicit_path is not None:
            if not explicit_path.is_file():
                raise ConfigurationError(
                    f"Specified PDF resume not found at '{explicit_path}'."
                )
            return explicit_path

        if configured_path is not None and configured_path.is_file():
            return configured_path

        discovered = discover_resume_pdf(self._search_dir)
        if discovered is not None:
            if configured_path is not None and configured_path != discovered:
                logger.info(
                    "Configured PDF path '%s' not found; auto-discovered '%s'.",
                    configured_path,
                    discovered,
                )
            return discovered

        return None

    @staticmethod
    def _load_optional_text_cv(
        *,
        explicit_path: Path | None,
        configured_path: Path | None,
    ) -> tuple[Path | None, str]:
        if explicit_path is not None:
            if not explicit_path.is_file():
                raise ConfigurationError(
                    f"Specified CV text file not found at '{explicit_path}'."
                )
            text = explicit_path.read_text(encoding="utf-8").strip()
            if not text:
                raise ConfigurationError(
                    f"Specified CV text file '{explicit_path}' is empty."
                )
            return explicit_path, text

        if configured_path is not None and configured_path.is_file():
            text = configured_path.read_text(encoding="utf-8").strip()
            if text:
                return configured_path, text
            logger.debug("Optional CV text file '%s' is empty; ignoring.", configured_path)

        return None, ""

    @staticmethod
    def _load_optional_candidate_profile(
        *,
        explicit_path: Path | None,
        configured_path: Path | None,
    ) -> tuple[Path | None, CandidateProfile | None]:
        if explicit_path is not None:
            if not explicit_path.is_file():
                raise ConfigurationError(
                    f"Specified candidate profile not found at '{explicit_path}'."
                )
            return explicit_path, _read_profile(explicit_path)

        if configured_path is not None and configured_path.is_file():
            return configured_path, _read_profile(configured_path)

        return None, None


def _read_profile(path: Path) -> CandidateProfile:
    try:
        return CandidateProfile.from_json_file(path)
    except Exception as exc:
        raise ConfigurationError(
            f"Invalid candidate profile JSON at '{path}': {exc}"
        ) from exc
