"""Application configuration, constants, and environment loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MIN_SCORE = 70
DEFAULT_MAX_STEPS = 8
DEFAULT_TARGET_MATCHES = 10
DEFAULT_MAX_EVALUATIONS = 50
DEFAULT_MAX_ROUNDS = 4
DEFAULT_MAX_PAGES = 3
DEFAULT_MAX_RESULTS = 50
DEFAULT_MIN_REQUEST_INTERVAL_SECONDS = 4.5
DEFAULT_GEMINI_HTTP_TIMEOUT_SECONDS = 90.0
MIN_GEMINI_HTTP_TIMEOUT_SECONDS = 5.0
DEFAULT_EVALUATION_TEMPERATURE = 0.15
DEFAULT_PLANNER_TEMPERATURE = 0.15

DEFAULT_CV_TEXT_PATH = Path("cv.txt")
DEFAULT_CV_PDF_PATH = Path("CV.pdf")
DEFAULT_CANDIDATE_PATH = Path("candidate.json")
DEFAULT_OPPORTUNITIES_PATH = Path("data/opportunities.sample.json")
DEFAULT_CHROME_PROFILE_DIR = Path("pw_chrome_profile")
DEFAULT_SEEN_DB_PATH = Path(".cache/seen_opportunities.db")
DEFAULT_LOG_DIR = Path("logs")
DEFAULT_VAULT_KEY_PATH = Path("~/.config/job-hunter/vault.key").expanduser()
DEFAULT_VAULT_FILE_PATH = Path("~/.config/job-hunter/credentials.enc").expanduser()
DEFAULT_CHROME_CDP_URL = "http://127.0.0.1:9222"
DEFAULT_AUTO_LAUNCH_CDP_CHROME = True
DEFAULT_REMOTIVE_CATEGORY = "software-dev,product,devops-sysadmin,data"
DEFAULT_DISCOVERY_PROVIDERS: tuple[str, ...] = (
    "remotive",
    "arbeitnow",
    "weworkremotely",
    "web_search",
)

DEFAULT_PAGE_LOAD_WAIT_MS = 1_200
DEFAULT_ACTION_SETTLE_WAIT_MS = 400
DEFAULT_NAVIGATION_WAIT_MS = 1_200
DEFAULT_HTTP_TIMEOUT_SECONDS = 15.0


class ConfigurationError(RuntimeError):
    """Raised when required application configuration or input files are missing or invalid."""


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime settings for a Job Hunter execution."""

    gemini_api_key: str
    gemini_model: str = DEFAULT_GEMINI_MODEL
    min_score: int = DEFAULT_MIN_SCORE
    max_steps: int = DEFAULT_MAX_STEPS
    target_matches: int = DEFAULT_TARGET_MATCHES
    max_evaluations: int = DEFAULT_MAX_EVALUATIONS
    max_rounds: int = DEFAULT_MAX_ROUNDS
    max_pages: int = DEFAULT_MAX_PAGES
    max_results: int = DEFAULT_MAX_RESULTS
    min_request_interval_seconds: float = DEFAULT_MIN_REQUEST_INTERVAL_SECONDS
    cv_text_path: Path | None = DEFAULT_CV_TEXT_PATH
    cv_pdf_path: Path | None = None
    candidate_path: Path | None = DEFAULT_CANDIDATE_PATH
    chrome_profile_dir: Path = DEFAULT_CHROME_PROFILE_DIR
    seen_db_path: Path = DEFAULT_SEEN_DB_PATH
    ignore_seen: bool = False
    discovery_providers: tuple[str, ...] = DEFAULT_DISCOVERY_PROVIDERS
    remotive_category: str = DEFAULT_REMOTIVE_CATEGORY
    tavily_api_key: str = ""
    headless: bool = False
    evaluate_only: bool = False
    vault_key_path: Path = DEFAULT_VAULT_KEY_PATH
    vault_file_path: Path = DEFAULT_VAULT_FILE_PATH
    chrome_cdp_url: str = DEFAULT_CHROME_CDP_URL
    auto_launch_cdp_chrome: bool = DEFAULT_AUTO_LAUNCH_CDP_CHROME
    blocked_domains: tuple[str, ...] = ()
    gemini_http_timeout_seconds: float = DEFAULT_GEMINI_HTTP_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not self.gemini_api_key.strip():
            raise ConfigurationError(
                "GEMINI_API_KEY is missing. Add it to .env or export it in your shell."
            )
        if not (0 <= self.min_score <= 100):
            raise ConfigurationError(
                f"min_score must be between 0 and 100, got {self.min_score}."
            )
        if self.max_steps < 1:
            raise ConfigurationError(f"max_steps must be at least 1, got {self.max_steps}.")
        if self.target_matches < 1:
            raise ConfigurationError(
                f"target_matches must be at least 1, got {self.target_matches}."
            )
        if self.max_evaluations < 1:
            raise ConfigurationError(
                f"max_evaluations must be at least 1, got {self.max_evaluations}."
            )
        if self.max_rounds < 1:
            raise ConfigurationError(f"max_rounds must be at least 1, got {self.max_rounds}.")
        if self.max_pages < 1:
            raise ConfigurationError(f"max_pages must be at least 1, got {self.max_pages}.")
        if self.max_results < 1:
            raise ConfigurationError(
                f"max_results must be at least 1, got {self.max_results}."
            )
        if self.min_request_interval_seconds < 0:
            raise ConfigurationError(
                "min_request_interval_seconds must be >= 0, "
                f"got {self.min_request_interval_seconds}."
            )
        # The chained comparison also rejects NaN and infinity, which would disable the timeout.
        if not MIN_GEMINI_HTTP_TIMEOUT_SECONDS <= self.gemini_http_timeout_seconds < float("inf"):
            raise ConfigurationError(
                "gemini_http_timeout_seconds must be a finite number >= "
                f"{MIN_GEMINI_HTTP_TIMEOUT_SECONDS:g}, got {self.gemini_http_timeout_seconds}."
            )

    @classmethod
    def from_env(
        cls,
        *,
        env_file: Path | None = None,
        min_score: int | None = None,
        max_steps: int | None = None,
        target_matches: int | None = None,
        max_evaluations: int | None = None,
        max_rounds: int | None = None,
        max_pages: int | None = None,
        max_results: int | None = None,
        min_request_interval_seconds: float | None = None,
        cv_text_path: Path | None = None,
        cv_pdf_path: Path | None = None,
        candidate_path: Path | None = None,
        chrome_profile_dir: Path | None = None,
        seen_db_path: Path | None = None,
        ignore_seen: bool = False,
        discovery_providers: tuple[str, ...] | None = None,
        gemini_model: str | None = None,
        evaluate_only: bool = False,
        blocked_domains: tuple[str, ...] | None = None,
        gemini_http_timeout_seconds: float | None = None,
    ) -> AppConfig:
        """Build configuration from .env / environment variables with optional CLI overrides."""
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_file, override=False)

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        resolved_min_score = (
            min_score
            if min_score is not None
            else _parse_int_env("MIN_SCORE", DEFAULT_MIN_SCORE)
        )
        resolved_max_steps = (
            max_steps
            if max_steps is not None
            else _parse_int_env("MAX_STEPS", DEFAULT_MAX_STEPS)
        )
        resolved_target_matches = (
            target_matches
            if target_matches is not None
            else _parse_int_env("TARGET_MATCHES", DEFAULT_TARGET_MATCHES)
        )
        resolved_max_results = (
            max_results
            if max_results is not None
            else _parse_int_env("MAX_RESULTS", DEFAULT_MAX_RESULTS)
        )
        if max_evaluations is not None:
            resolved_max_evaluations = max_evaluations
        elif max_results is not None:
            resolved_max_evaluations = max_results
        else:
            resolved_max_evaluations = _parse_int_env(
                "MAX_EVALUATIONS",
                resolved_max_results,
            )
        resolved_max_rounds = (
            max_rounds
            if max_rounds is not None
            else _parse_int_env("MAX_ROUNDS", DEFAULT_MAX_ROUNDS)
        )
        resolved_max_pages = (
            max_pages
            if max_pages is not None
            else _parse_int_env("MAX_PAGES", DEFAULT_MAX_PAGES)
        )
        resolved_min_interval = (
            min_request_interval_seconds
            if min_request_interval_seconds is not None
            else _parse_float_env(
                "MIN_REQUEST_INTERVAL_SECONDS",
                DEFAULT_MIN_REQUEST_INTERVAL_SECONDS,
            )
        )
        resolved_model = (
            gemini_model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
        )
        resolved_providers = (
            discovery_providers
            if discovery_providers is not None
            else _parse_csv_env("DISCOVERY_PROVIDERS", DEFAULT_DISCOVERY_PROVIDERS)
        )

        env_cv_text = _parse_optional_path_env("CV_TEXT_PATH", DEFAULT_CV_TEXT_PATH)
        env_cv_pdf = _parse_optional_path_env("CV_PDF_PATH", None)
        env_candidate = _parse_optional_path_env("CANDIDATE_PATH", DEFAULT_CANDIDATE_PATH)
        env_seen_db = Path(os.getenv("SEEN_DB_PATH", str(DEFAULT_SEEN_DB_PATH)))

        return cls(
            gemini_api_key=api_key,
            gemini_model=resolved_model,
            min_score=resolved_min_score,
            max_steps=resolved_max_steps,
            target_matches=resolved_target_matches,
            max_evaluations=resolved_max_evaluations,
            max_rounds=resolved_max_rounds,
            max_pages=resolved_max_pages,
            max_results=resolved_max_results,
            min_request_interval_seconds=resolved_min_interval,
            cv_text_path=cv_text_path if cv_text_path is not None else env_cv_text,
            cv_pdf_path=cv_pdf_path if cv_pdf_path is not None else env_cv_pdf,
            candidate_path=candidate_path if candidate_path is not None else env_candidate,
            chrome_profile_dir=chrome_profile_dir
            or Path(os.getenv("CHROME_PROFILE_DIR", str(DEFAULT_CHROME_PROFILE_DIR))),
            seen_db_path=seen_db_path if seen_db_path is not None else env_seen_db,
            ignore_seen=ignore_seen,
            discovery_providers=resolved_providers,
            remotive_category=(
                os.getenv("REMOTIVE_CATEGORY", DEFAULT_REMOTIVE_CATEGORY).strip()
                or DEFAULT_REMOTIVE_CATEGORY
            ),
            tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
            headless=False,
            evaluate_only=evaluate_only,
            vault_key_path=(
                _parse_optional_path_env("VAULT_KEY_PATH", DEFAULT_VAULT_KEY_PATH)
                or DEFAULT_VAULT_KEY_PATH
            ).expanduser(),
            vault_file_path=(
                _parse_optional_path_env("VAULT_FILE_PATH", DEFAULT_VAULT_FILE_PATH)
                or DEFAULT_VAULT_FILE_PATH
            ).expanduser(),
            chrome_cdp_url=os.getenv("CHROME_CDP_URL", DEFAULT_CHROME_CDP_URL).strip(),
            auto_launch_cdp_chrome=_parse_bool_env(
                "AUTO_LAUNCH_CDP_CHROME", DEFAULT_AUTO_LAUNCH_CDP_CHROME
            ),
            blocked_domains=(
                blocked_domains
                if blocked_domains is not None
                else _parse_csv_env("BLOCKED_DOMAINS", ())
            ),
            gemini_http_timeout_seconds=(
                gemini_http_timeout_seconds
                if gemini_http_timeout_seconds is not None
                else _parse_float_env(
                    "GEMINI_HTTP_TIMEOUT_SECONDS", DEFAULT_GEMINI_HTTP_TIMEOUT_SECONDS
                )
            ),
        )


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(
            f"Environment variable {name} must be an integer, got {raw!r}."
        ) from exc


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(
            f"Environment variable {name} must be a number, got {raw!r}."
        ) from exc


def _parse_optional_path_env(name: str, default: Path | None) -> Path | None:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return Path(raw.strip())


def _parse_csv_env(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    parsed = tuple(part.strip().lower() for part in raw.split(",") if part.strip())
    return parsed or default
