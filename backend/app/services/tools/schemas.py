"""Inputs and outputs of the clinical tools shared by the agent and the MCP server.

Inputs are strict (unknown fields are rejected), so their JSON schemas can be sent to a model
as tool definitions unchanged.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.clinical import ClinicalGuidancePayload, GuidanceDraft

MAX_TEXT_CHARS = 1000
MAX_QUERY_CHARS = 300
MAX_SEARCH_RESULTS = 8

# The red_flag names check_clinical_thresholds gives urgent findings (thresholds.URGENT_FLAGS).
UrgentFinding = Literal[
    "young_infant_fast_breathing",
    "severe_malnutrition_muac",
    "young_infant_high_temperature",
    "young_infant_low_temperature",
]


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScreenDangerSignsInput(ToolInput):
    text: Annotated[
        str,
        Field(
            min_length=1,
            max_length=MAX_TEXT_CHARS,
            description="The health worker's description of the patient, in English or Hausa",
        ),
    ]


class SearchGuidelinesInput(ToolInput):
    query: Annotated[
        str,
        Field(
            min_length=1,
            max_length=MAX_QUERY_CHARS,
            description=(
                "A short English clinical search phrase for one condition or sign, such as "
                '"fast breathing pneumonia amoxicillin child"'
            ),
        ),
    ]
    doc_slug: str | None = Field(
        default=None,
        description="Search only this manual (see the manifest). Leave empty to search all.",
    )
    top_k: int = Field(default=5, ge=1, le=MAX_SEARCH_RESULTS)


class GetPassageInput(ToolInput):
    chunk_id: str = Field(min_length=1, max_length=80, description="A chunk_id from a search")


class ThresholdInput(ToolInput):
    age_days: int | None = Field(
        default=None, ge=0, le=60, description="Age in days, for an infant up to 2 months old"
    )
    age_months: float | None = Field(
        default=None, ge=0, le=1440, description="Age in months (give this or age_days)"
    )
    breaths_per_minute: int | None = Field(default=None, ge=1, le=200)
    muac_mm: float | None = Field(
        default=None, ge=50, le=500, description="Mid-upper arm circumference in millimetres"
    )
    temperature_c: float | None = Field(default=None, ge=30.0, le=45.0)

    @model_validator(mode="after")
    def _one_age_and_a_measurement(self) -> "ThresholdInput":
        if self.age_days is not None and self.age_months is not None:
            raise ValueError("Give age_days or age_months, not both")
        if self.breaths_per_minute is None and self.muac_mm is None and self.temperature_c is None:
            raise ValueError("Give at least one of breaths_per_minute, muac_mm, temperature_c")
        return self


class VerifyDraftInput(ToolInput):
    question: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_CHARS)]
    draft: GuidanceDraft
    urgent_findings: list[UrgentFinding] = Field(
        default_factory=list,
        description="Every red_flag that check_clinical_thresholds returned for this patient. "
        "Each one forces an emergency, like a danger sign in the question.",
    )


# --- Outputs ---


class DangerSignScreen(BaseModel):
    red_flags_detected: list[str]
    escalation_required: bool
    mandatory_triage: str | None
    note: str


class SearchHit(BaseModel):
    chunk_id: str
    doc_slug: str
    doc_title: str
    section: str
    page: str | None
    dense_score: float
    rrf_score: float
    text: str


class SearchResults(BaseModel):
    results: list[SearchHit]
    low_confidence: bool


class Passage(BaseModel):
    chunk_id: str
    doc_slug: str
    doc_title: str
    section: str
    page: str | None
    text: str


class ThresholdFinding(BaseModel):
    metric: str
    input_value: float
    classification: str
    cutoff_applied: str | None = None
    urgent_flag: bool = False
    red_flag: str | None = None
    """The danger-sign name an urgent finding counts as, such as ``severe_malnutrition_muac``."""
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    note: str | None = None


class ThresholdReport(BaseModel):
    findings: list[ThresholdFinding]


class DraftVerification(BaseModel):
    passed: bool
    """True if no citation or statement was rejected."""
    issues: list[str]
    """Event codes and details, such as ``citation_hallucination_caught:who_x_p1_c001``."""
    verified_citation_count: int
    guidance: ClinicalGuidancePayload
