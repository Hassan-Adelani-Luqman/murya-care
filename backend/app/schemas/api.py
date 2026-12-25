"""Request and response bodies for the HTTP API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.agent import AgentTrace, AnswerMode
from app.schemas.clinical import ClinicalGuidancePayload, ResponseLanguage
from app.services.asr.base import TranscriptionResult
from app.services.pipeline import MAX_QUESTION_CHARS, CostEstimate, StageTimings

MAX_FEEDBACK_COMMENT_CHARS = 500
MAX_TTS_CHARS = 1000

IssueType = Literal[
    "hallucination", "missed_danger_sign", "translation_issue", "wrong_citation", "audio_error"
]


class StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# --- Queries ---


class TextQueryRequest(StrictBody):
    query: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    language_hint: ResponseLanguage | None = None
    mode: AnswerMode = Field(
        default="pipeline",
        description="pipeline: fixed retrieve-then-draft. agent: the bounded tool-using agent.",
    )
    session_id: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_-]{1,64}$",
        description="An opaque id chosen by the client, to group a worker's questions",
    )


class RetrievalTelemetry(BaseModel):
    max_dense_score: float
    lexical_coverage: float
    low_retrieval_confidence: bool
    chunk_ids: list[str]


class VerificationEventOut(BaseModel):
    kind: str
    detail: str


class VerificationTelemetry(BaseModel):
    draft_citation_count: int
    verified_citation_count: int
    events: list[VerificationEventOut]


class Telemetry(BaseModel):
    timings: StageTimings
    cost: CostEstimate
    red_flags: list[str]
    prompt_injection_detected: bool
    pii_redactions: list[str]
    retrieval: RetrievalTelemetry | None
    verification: VerificationTelemetry | None
    generation_failed: bool
    asr_notice: str | None = None


class QueryResponse(BaseModel):
    query_id: str
    original_query: str = Field(
        description="The question as received, with personal details removed"
    )
    normalized_query: str | None = Field(description="The English search query, if one was run")
    detected_language: Literal["en", "ha", "other"]
    guidance: ClinicalGuidancePayload
    telemetry: Telemetry
    mode: AnswerMode = "pipeline"
    agent_trace: AgentTrace | None = Field(
        default=None, description="The agent's steps and tool calls, in agent mode"
    )


class VoiceQueryResponse(QueryResponse):
    transcription: TranscriptionResult


class TTSRequest(StrictBody):
    text: str = Field(min_length=1, max_length=MAX_TTS_CHARS)
    language: ResponseLanguage


# --- Guidelines ---


class GuidelineDocument(BaseModel):
    doc_slug: str
    title: str
    version: str
    license: str
    source_url: str
    chunk_count: int


class GuidelinePassage(BaseModel):
    chunk_id: str
    doc_slug: str
    doc_title: str
    section: str
    page: str | None
    text: str
    source_url: str
    clinically_reviewed: bool


# --- Feedback ---


class FeedbackRequest(StrictBody):
    query_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    helpful: bool
    issue_type: IssueType | None = None
    comment: str | None = Field(default=None, max_length=MAX_FEEDBACK_COMMENT_CHARS)


class FeedbackResponse(BaseModel):
    feedback_id: str
    recorded: Literal[True] = True


# --- Service ---


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    corpus_chunks: int
    asr_providers: dict[str, bool]
    tts_languages: dict[str, bool]
    agent_mode: bool = Field(default=False, description="Whether mode=agent is accepted")
    problems: list[str] = Field(description="Why the service is degraded, if it is")


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
