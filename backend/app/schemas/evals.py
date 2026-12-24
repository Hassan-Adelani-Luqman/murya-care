"""Evaluation dataset records and the benchmark report served at /api/v1/evals/latest."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.clinical import ResponseStatus, TriageLevel
from app.schemas.telemetry import ModelCall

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
    model_calls: list[ModelCall] = Field(default_factory=list)
    """Every model call the answer made. Empty in reports written before it was recorded."""
    draft_statement_count: int | None = None
    """Statements the model drafted. None in reports written before it was recorded."""
    statements_removed: int | None = None
    """Drafted statements the verifier's number, medicine and citation checks removed."""
    translated_statement_count: int | None = None
    translations_removed: int | None = None
    """Hausa translations the translation check removed."""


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
    # Added for the model comparison; None in older reports and where nothing was recorded.
    statements_dropped_by_verifier_rate: float | None = None
    """Share of drafted statements the verifier removed: a measure of the model, not the app."""
    hausa_glossary_drop_rate: float | None = None
    """Share of translated statements the translation check (numbers, medicines, glossary
    symptom words) removed."""


class RunConfig(BaseModel):
    """Which models answered and judged. Every field is optional so older reports still load."""

    model_config = ConfigDict(extra="forbid")

    provider: str | None = None
    model: str | None = None
    effort: str | None = None
    judge_provider: str | None = None
    judge_model: str | None = None
    judge_effort: str | None = None
    dataset_sha256: str | None = None
    corpus_sha256: str | None = None


class Reliability(BaseModel):
    """How often the model calls themselves went wrong, and the tokens they used."""

    model_config = ConfigDict(extra="forbid")

    model_calls: int = 0
    schema_enforcement_failures: int = 0
    """Attempts whose output did not match the schema, including ones a retry then fixed."""
    failed_calls: int = 0
    provider_refusals: int = 0
    api_errors: int = 0
    rate_limit_errors: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_write_tokens: int = 0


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
    run_config: RunConfig | None = None
    reliability: Reliability | None = None


# --- Head-to-head comparison of two runs (evals/compare_evals.py) ---


class MetricDelta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline: float | None
    candidate: float | None
    delta: float | None
    """``candidate - baseline``, or None if either side has no value."""


class RunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    label: str
    """For display, such as "Claude Sonnet 5.6 (effort low)"."""
    provider: str | None
    model: str | None
    effort: str | None
    judge_model: str | None
    complete: bool
    passed: bool
    cases: int


class CaseSide(BaseModel):
    """One model's answer to a case, as the comparison shows it."""

    model_config = ConfigDict(extra="forbid")

    status: ResponseStatus
    triage_level: TriageLevel
    faithfulness: int | None
    response_language: str = "en"
    summary: str
    action_steps: list[str]
    danger_signs_to_watch: list[str]
    verification_events: list[str]
    verifier_drops: int
    """Statements and citations the verifier removed."""
    judge_reason: str | None
    audit_faithfulness: int | None = None
    """The audit judge's score, where the case was re-judged."""


DiffKind = Literal["faithfulness", "status", "triage", "verifier_drops"]


class CaseDiff(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    slice: Slice
    language: Literal["en", "ha"] = "en"
    """The question's language."""
    query: str
    kinds: list[DiffKind]
    winner: Literal["baseline", "candidate", "tie"]
    """By faithfulness, then by status; a tie when neither differs."""
    baseline: CaseSide
    candidate: CaseSide


class JudgeAudit(BaseModel):
    """A second judge re-scores the divergent cases, to show how far the main judge agrees."""

    model_config = ConfigDict(extra="forbid")

    judge_model: str
    judge_effort: str | None
    answers_rejudged: int
    exact_agreement: float | None
    within_one_point: float | None
    mean_absolute_difference: float | None
    cost_usd: float


class ComparisonReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    created_at: datetime
    dataset_sha256: str
    datasets_match: bool
    case_ids_match: bool
    baseline: RunSummary
    candidate: RunSummary
    overall: dict[str, MetricDelta]
    slices: dict[str, dict[str, MetricDelta]]
    wins: int
    losses: int
    ties: int
    """From the candidate's side, over the cases both models answered and the judge scored."""
    case_diffs: list[CaseDiff]
    judge_audit: JudgeAudit | None = None
