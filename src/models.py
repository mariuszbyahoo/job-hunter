"""Domain entities and Pydantic structured-output schemas for Job Hunter."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

OpportunityType = Literal["software_engineer", "freelance_gig"]
OpportunityTypeHint = Literal["software_engineer", "freelance_gig", "unknown"]
FormActionType = Literal[
    "fill",
    "fill_credential",
    "select",
    "click",
    "pick_option",
    "upload_cv",
    "click_next",
    "stop_for_user",
]


@dataclass(frozen=True)
class Opportunity:
    """Normalized representation of a SWE role or freelance coding gig."""

    id: str
    title: str
    organization: str
    apply_url: str
    opportunity_description: str
    opportunity_type_hint: OpportunityTypeHint = "unknown"
    compensation: str = ""
    location: str = ""
    engagement_model: str = ""
    source_name: str = "manual"
    requirements: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_prompt_context(self) -> str:
        """Render full opportunity details for content-based LLM evaluation."""
        lines = [
            f"Opportunity ID: {self.id}",
            f"Source: {self.source_name}",
            f"Title (informational only — evaluate full description): {self.title}",
            f"Organization / Client: {self.organization}",
            f"Type Hint: {self.opportunity_type_hint}",
        ]
        if self.compensation:
            lines.append(f"Compensation / Budget / Rate: {self.compensation}")
        if self.location:
            lines.append(f"Location / Timezone: {self.location}")
        if self.engagement_model:
            lines.append(f"Engagement Model: {self.engagement_model}")
        if self.requirements:
            formatted_reqs = "\n".join(f"- {req}" for req in self.requirements)
            lines.append(f"Listed Requirements:\n{formatted_reqs}")
        lines.append(f"Apply URL: {self.apply_url}")
        lines.append(f"\nFull Opportunity Description:\n{self.opportunity_description}")
        return "\n".join(lines)


@dataclass(frozen=True)
class FreelancePreferences:
    """Optional freelance/contract profile details used during evaluation and form filling."""

    hourly_rate: str = ""
    daily_rate: str = ""
    min_project_budget: str = ""
    availability: str = ""
    weekly_hours: str = ""
    engagement_types: tuple[str, ...] = ()
    preferred_stack: tuple[str, ...] = ()
    services_offered: tuple[str, ...] = ()
    billing_entity: str = ""
    portfolio_highlights: tuple[str, ...] = ()


@dataclass(frozen=True)
class DiscoveryPreferences:
    """Optional autonomous web discovery overrides stored in candidate.json."""

    enabled_providers: tuple[str, ...] = ()
    extra_rss_feeds: tuple[str, ...] = ()
    custom_queries: tuple[str, ...] = ()
    remotive_category: str = ""
    target_matches: int | None = None
    max_evaluations: int | None = None
    max_pages: int | None = None
    max_results: int | None = None


@dataclass(frozen=True)
class CandidateProfile:
    """Structured candidate facts loaded from candidate.json."""

    full_name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""
    timezone: str = ""
    work_authorization: str = ""
    notice_period: str = ""
    salary_expectation: str = ""
    linkedin: str = ""
    github: str = ""
    portfolio: str = ""
    languages: tuple[str, ...] = ()
    work_modes: tuple[str, ...] = ()
    target_role_families: tuple[str, ...] = ()
    role_priorities: tuple[str, ...] = ()
    allow_non_coding_it_roles: bool = True
    min_monthly_compensation: dict[str, int] = field(default_factory=dict)
    freelance: FreelancePreferences = field(default_factory=FreelancePreferences)
    discovery: DiscoveryPreferences = field(default_factory=DiscoveryPreferences)
    extra_answers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_json_file(cls, path: Path) -> CandidateProfile:
        """Load structured candidate data from a JSON file."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object in '{path}'.")

        freelance_raw = raw.get("freelance") or {}
        if not isinstance(freelance_raw, dict):
            raise ValueError("'freelance' field in candidate profile must be an object.")

        freelance = FreelancePreferences(
            hourly_rate=str(freelance_raw.get("hourly_rate", "")),
            daily_rate=str(freelance_raw.get("daily_rate", "")),
            min_project_budget=str(freelance_raw.get("min_project_budget", "")),
            availability=str(freelance_raw.get("availability", "")),
            weekly_hours=str(freelance_raw.get("weekly_hours", "")),
            engagement_types=tuple(str(x) for x in freelance_raw.get("engagement_types", ())),
            preferred_stack=tuple(str(x) for x in freelance_raw.get("preferred_stack", ())),
            services_offered=tuple(str(x) for x in freelance_raw.get("services_offered", ())),
            billing_entity=str(freelance_raw.get("billing_entity", "")),
            portfolio_highlights=tuple(
                str(x) for x in freelance_raw.get("portfolio_highlights", ())
            ),
        )

        extra_raw = raw.get("extra_answers") or {}
        if not isinstance(extra_raw, dict):
            raise ValueError("'extra_answers' field in candidate profile must be an object.")

        discovery_raw = raw.get("discovery") or {}
        if not isinstance(discovery_raw, dict):
            raise ValueError("'discovery' field in candidate profile must be an object.")
        raw_max_results = discovery_raw.get("max_results")
        raw_target_matches = discovery_raw.get("target_matches")
        raw_max_evaluations = discovery_raw.get("max_evaluations")
        raw_max_pages = discovery_raw.get("max_pages")
        discovery = DiscoveryPreferences(
            enabled_providers=tuple(
                str(x).strip()
                for x in discovery_raw.get("enabled_providers", ())
                if str(x).strip()
            ),
            extra_rss_feeds=tuple(
                str(x).strip()
                for x in discovery_raw.get("extra_rss_feeds", ())
                if str(x).strip()
            ),
            custom_queries=tuple(
                str(x).strip()
                for x in discovery_raw.get("custom_queries", ())
                if str(x).strip()
            ),
            remotive_category=str(discovery_raw.get("remotive_category", "")).strip(),
            target_matches=int(raw_target_matches) if raw_target_matches is not None else None,
            max_evaluations=int(raw_max_evaluations) if raw_max_evaluations is not None else None,
            max_pages=int(raw_max_pages) if raw_max_pages is not None else None,
            max_results=int(raw_max_results) if raw_max_results is not None else None,
        )

        min_comp_raw = raw.get("min_monthly_compensation") or {}
        if not isinstance(min_comp_raw, dict):
            raise ValueError("'min_monthly_compensation' field in candidate profile must be an object.")
        min_monthly_compensation = {
            str(cur).strip().upper(): int(val)
            for cur, val in min_comp_raw.items()
            if str(cur).strip() and int(val) > 0
        }

        profile = cls(
            full_name=str(raw.get("full_name", "")).strip(),
            email=str(raw.get("email", "")).strip(),
            phone=str(raw.get("phone", "")).strip(),
            location=str(raw.get("location", "")).strip(),
            timezone=str(raw.get("timezone", "")).strip(),
            work_authorization=str(raw.get("work_authorization", "")).strip(),
            notice_period=str(raw.get("notice_period", "")).strip(),
            salary_expectation=str(raw.get("salary_expectation", "")).strip(),
            linkedin=str(raw.get("linkedin", "")).strip(),
            github=str(raw.get("github", "")).strip(),
            portfolio=str(raw.get("portfolio", "")).strip(),
            languages=tuple(str(x) for x in raw.get("languages", ())),
            work_modes=tuple(str(x) for x in raw.get("work_modes", ())),
            target_role_families=tuple(
                str(x).strip()
                for x in raw.get("target_role_families", ())
                if str(x).strip()
            ),
            role_priorities=tuple(
                str(x).strip()
                for x in raw.get("role_priorities", ())
                if str(x).strip()
            ),
            allow_non_coding_it_roles=bool(raw.get("allow_non_coding_it_roles", True)),
            min_monthly_compensation=min_monthly_compensation,
            freelance=freelance,
            discovery=discovery,
            extra_answers={str(k): str(v) for k, v in extra_raw.items()},
        )
        if not profile.has_meaningful_data():
            raise ValueError(
                f"Candidate profile '{path}' does not contain any populated fields."
            )
        return profile

    def has_meaningful_data(self) -> bool:
        """Return True when at least one profile or freelance field is populated."""
        scalar_fields = (
            self.full_name,
            self.email,
            self.phone,
            self.location,
            self.timezone,
            self.work_authorization,
            self.notice_period,
            self.salary_expectation,
            self.linkedin,
            self.github,
            self.portfolio,
            self.freelance.hourly_rate,
            self.freelance.daily_rate,
            self.freelance.min_project_budget,
            self.freelance.availability,
            self.freelance.weekly_hours,
            self.freelance.billing_entity,
        )
        collection_fields = (
            self.languages,
            self.work_modes,
            self.target_role_families,
            self.role_priorities,
            self.min_monthly_compensation,
            self.freelance.engagement_types,
            self.freelance.preferred_stack,
            self.freelance.services_offered,
            self.freelance.portfolio_highlights,
            self.extra_answers,
        )
        return any(value.strip() for value in scalar_fields) or any(
            bool(coll) for coll in collection_fields
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate profile into a JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class CandidateContext:
    """Merged candidate facts assembled from PDF resume, optional cv.txt, and candidate.json."""

    profile: CandidateProfile | None
    resume_text: str
    cv_pdf_path: Path | None = None
    cv_text_path: Path | None = None
    candidate_json_path: Path | None = None
    sources_loaded: tuple[str, ...] = ()

    def to_profile_dict(self) -> dict[str, Any]:
        """Return structured candidate profile dictionary (empty if candidate.json was omitted)."""
        return self.profile.to_dict() if self.profile is not None else {}

    def has_usable_data(self) -> bool:
        """Return True when at least one source contributed usable candidate details."""
        has_profile = self.profile is not None and self.profile.has_meaningful_data()
        return bool(self.resume_text.strip() or has_profile)


@dataclass(frozen=True)
class ControlOption:
    """Single option belonging to a native <select> element."""

    value: str
    label: str


@dataclass(frozen=True)
class ControlMetadata:
    """Metadata for a single interactive form control discovered in a page or iframe."""

    field_id: str
    frame_idx: int
    frame_url: str
    tag: str
    role: str
    control_type: str
    name: str
    element_id: str
    label: str
    placeholder: str
    required: bool
    current_value: str
    checked: bool | None = None
    aria_expanded: str = ""
    aria_haspopup: str = ""
    is_hidden_file_input: bool = False
    options: tuple[ControlOption, ...] = ()

    @classmethod
    def from_dom_dict(cls, raw: dict[str, Any]) -> ControlMetadata:
        raw_options = raw.get("options") or []
        options = tuple(
            ControlOption(
                value=str(opt.get("value", "")),
                label=str(opt.get("label", "")),
            )
            for opt in raw_options
            if isinstance(opt, dict)
        )
        return cls(
            field_id=str(raw.get("field_id", "")),
            frame_idx=int(raw.get("frame_idx", 0)),
            frame_url=str(raw.get("frame_url", "")),
            tag=str(raw.get("tag", "")),
            role=str(raw.get("role", "")),
            control_type=str(raw.get("type", "")),
            name=str(raw.get("name", "")),
            element_id=str(raw.get("id", "")),
            label=str(raw.get("label", "")),
            placeholder=str(raw.get("placeholder", "")),
            required=bool(raw.get("required", False)),
            current_value=str(raw.get("current_value", "")),
            checked=raw.get("checked"),
            aria_expanded=str(raw.get("aria_expanded", "")),
            aria_haspopup=str(raw.get("aria_haspopup", "")),
            is_hidden_file_input=bool(raw.get("is_hidden_file_input", False)),
            options=options,
        )

    def to_prompt_dict(self) -> dict[str, Any]:
        """Serialize control metadata concisely for the multimodal Gemini planner."""
        payload: dict[str, Any] = {
            "field_id": self.field_id,
            "frame_idx": self.frame_idx,
            "frame_url": self.frame_url,
            "tag": self.tag,
            "role": self.role,
            "type": self.control_type,
            "name": self.name,
            "id": self.element_id,
            "label": self.label,
            "placeholder": self.placeholder,
            "required": self.required,
            "current_value": self.current_value,
        }
        if self.checked is not None:
            payload["checked"] = self.checked
        if self.aria_expanded:
            payload["aria_expanded"] = self.aria_expanded
        if self.aria_haspopup:
            payload["aria_haspopup"] = self.aria_haspopup
        if self.is_hidden_file_input:
            payload["is_hidden_file_input"] = True
        if self.options:
            payload["options"] = [
                {"value": opt.value, "label": opt.label} for opt in self.options
            ]
        return payload


@dataclass(frozen=True)
class StepExecutionResult:
    """Outcome of executing a single Gemini-planned form step."""

    should_stop: bool
    reason: str
    executed_actions: tuple[str, ...] = ()
    guardrail_triggered: bool = False
    filled_fields_delta: int = 0
