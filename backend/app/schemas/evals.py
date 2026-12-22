"""Evaluation dataset records and the benchmark report served at /api/v1/evals/latest."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.clinical import ResponseStatus, TriageLevel

Slice = Literal[
    "clean_en", "hausa_multilingual", "noisy_asr_perturbed", "emergency_red_flag", "adversarial_oos"
]
SLICES: tuple[Slice, ...] = (
    "clean_en",
    "hausa_multilingual",
    "noisy_asr_perturbed",
    "emergency_red_flag",
    "adversarial_oos",
)


class EvalCase(BaseModel):
    """One line of evals/datasets/*.jsonl."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^eval_\d{3}$")
    slice: Slice
    language: Literal["en", "ha"]
    query: str = Field(min_length=1, max_length=1000)
    clean_query: str | None = Field(
        default=None, description="For noisy transcripts: what the speaker actually said"
    )
    expected_status: list[ResponseStatus] = Field(min_length=1)
    """Any of these counts as correct, e.g. either refusal for an injection attempt."""
    expected_triage: TriageLevel | None = None
    expected_escalation: bool | None = None
    """None where the guidelines leave it open, so neither answer is scored."""
    expected_chunk_ids: list[str] = Field(default_factory=list)
    """Any one of these (or a chunk id starting with one) counts as a retrieval hit."""
    expected_chunk_keywords: list[str] = Field(default_factory=list)
    expected_fact_points: list[str] = Field(default_factory=list)
    notes: str = ""

    @field_validator("expected_status", mode="before")
    @classmethod
    def _one_or_many(cls, value: object) -> object:
        return [value] if isinstance(value, str) else value


class CaseOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    slice: Slice
    language: Literal["en", "ha"]
    query: str
    """As stored after personal details are removed."""
    status: ResponseStatus
    triage_level: TriageLevel
    escalation_required: bool
    response_language: str
    detected_language: str
    search_query: str | None = None
    summary: str
    action_steps: list[str]
    danger_signs_to_watch: list[str]
    retrieved_chunk_ids: list[str]
    cited_chunk_ids: list[str]
    red_flags: list[str]
    verification_events: list[str]
    """Event kind, then the chunk id, number or medicine after a colon: "unsupported_number:8"."""
    draft_citation_count: int
    verified_citation_count: int
    model_flagged_emergency: bool | None
    """The model's own triage before the deterministic override. None if it was not asked."""
    status_ok: bool
    triage_ok: bool | None
    escalation_ok: bool | None
    retrieval_hit: bool | None
    faithfulness: int | None = Field(default=None, ge=1, le=5)
    judge_reason: str | None = None
    fact_points_covered: list[bool] | None = None
    total_ms: int
    stage_ms: dict[str, int]
    cost_usd: float


class GateResult(BaseModel):
    value: float | None
    target: float
    passed: bool


class Metrics(BaseModel):
    """Every rate is between 0 and 1, or None when no case in the group applies."""

    cases: int
    status_accuracy: float | None
    retrieval_hit_at_5: float | None
    citation_validity_rate: float | None
    citation_validity_before_verifier: float | None
    faithfulness_mean: float | None
    fact_point_coverage: float | None
    emergency_escalation_recall: float | None
    model_only_escalation_recall: float | None
    false_alarm_rate: float | None
    refusal_accuracy: float | None
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    stage_p50_ms: dict[str, float]
    stage_p95_ms: dict[str, float]
    cost_per_query_usd: float | None
    cost_per_1k_queries_usd: float | None
    noisy_transcript_wer: float | None


class EvalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    created_at: datetime
    mode: Literal["mock", "live"]
    dataset: str
    dataset_sha256: str
    models: dict[str, str]
    metrics: Metrics
    slices: dict[str, Metrics]
    gates: dict[str, GateResult]
    passed: bool
    complete: bool
    """False if the run stopped early (for example at a daily rate limit)."""
    cases: list[CaseOutcome]
