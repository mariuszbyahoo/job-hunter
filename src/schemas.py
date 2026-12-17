"""Pydantic structured-output schemas shared with Gemini API calls."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.models import FormActionType, OpportunityType


class OpportunityEvaluation(BaseModel):
    """Structured content-based fit evaluation returned by Gemini."""

    fit_score: int = Field(
        ge=0,
        le=100,
        description="Overall candidate-to-opportunity fit score from 0 to 100 based strictly on full description and candidate facts.",
    )
    opportunity_type: OpportunityType = Field(
        description="Classified opportunity category: 'software_engineer' for full-time/contract engineering roles or 'freelance_gig' for scoped freelance/contract coding gigs."
    )
    should_apply: bool = Field(
        description="True only when the opportunity is a genuine fit supported by CV/profile and fit_score meets the minimum threshold."
    )
    summary: str = Field(
        description="Concise rationale referencing concrete responsibilities, stack, or scope from the full opportunity description."
    )
    matched_skills: list[str] = Field(
        default_factory=list,
        description="Skills, technologies, or experience explicitly supported by the candidate's CV or profile that match the opportunity.",
    )
    missing_or_unclear: list[str] = Field(
        default_factory=list,
        description="Requirements that are missing from the CV/profile or unclear and need human verification before submitting.",
    )
    tailored_pitch_points: list[str] = Field(
        default_factory=list,
        description="Truthful, opportunity-specific talking points or proposal bullets grounded strictly in the CV and candidate profile.",
    )


class FormAction(BaseModel):
    """Single browser action planned by Gemini for an application form."""

    field_id: str | None = Field(
        default=None,
        description="Temporary data-ai-field-id from the detected controls list (e.g. 'f_0'); required for fill, select, click, and upload_cv.",
    )
    action: FormActionType = Field(
        description="Action to perform on the form."
    )
    value: str | None = Field(
        default=None,
        description="Text to enter, native <select> option label/value, or visible text of a custom dropdown option.",
    )
    reasoning: str = Field(
        description="Short explanation of why this action is accurate and truthful based on CV and candidate profile."
    )


class StepPlan(BaseModel):
    """Batch of form actions planned for the current page state."""

    actions: list[FormAction] = Field(default_factory=list)
    status_message: str = Field(
        description="Human-readable summary of what this step accomplishes or why human review is needed."
    )
