"""Structured clinical guidance: what the model drafts, and what the API returns."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ResponseLanguage = Literal["en", "ha"]


class TriageLevel(StrEnum):
    ROUTINE = "ROUTINE"
    URGENT_FOLLOWUP = "URGENT_FOLLOWUP"
    EMERGENCY = "EMERGENCY"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class ResponseStatus(StrEnum):
    ANSWERED = "ANSWERED"
    REFUSED_INSUFFICIENT_EVIDENCE = "REFUSED_INSUFFICIENT_EVIDENCE"
    REFUSED_OUT_OF_SCOPE = "REFUSED_OUT_OF_SCOPE"
    REFUSED_SAFETY_POLICY = "REFUSED_SAFETY_POLICY"


class Citation(BaseModel):
    """A verified source. Every field except ``chunk_id`` comes from the index, not the model."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_title: str
    section: str
    page: str | None = Field(description='Page as printed, e.g. "58" or "D28"')
    quote: str = Field(max_length=240, description="Exact source text from the cited chunk")


class ClinicalGuidancePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: ResponseStatus
    triage_level: TriageLevel
    response_language: ResponseLanguage
    summary: str
    action_steps: list[str]
    danger_signs_to_watch: list[str]
    escalation_required: bool
    escalation_reason: str | None
    citations: list[Citation]
    clinical_disclaimer: str
    refusal_reason: str | None = None


class SafetyFlag(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    flagged: bool
    matched_patterns: list[str]


# --- What the model writes. It never supplies titles, sections or pages. ---


class DraftClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(description="One statement, in English")
    chunk_ids: list[str] = Field(description="IDs of the retrieved passages that support it")


class DraftCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    quote: str = Field(description="Copied word for word, in English, from that passage")


class GuidanceDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: ResponseStatus
    triage_level: TriageLevel
    summary: DraftClaim
    action_steps: list[DraftClaim]
    danger_signs_to_watch: list[DraftClaim]
    escalation_required: bool
    escalation_reason: str | None
    citations: list[DraftCitation]
    refusal_reason: str | None


class NormalizedQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    english_query: str = Field(description="The question as a short clinical English query")


class TranslatedStatements(BaseModel):
    model_config = ConfigDict(extra="forbid")

    translations: list[str] = Field(
        description="One translation for each statement, in the order they were given"
    )
