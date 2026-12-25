"""The step-by-step record of one agent answer, returned with the answer and shown in the UI.

Tool arguments are recorded after personal details are scrubbed; prompts, passages and the
model's own text are never recorded here.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

AnswerMode = Literal["pipeline", "agent"]

TerminationReason = Literal[
    # Submitted and passed the verifier, possibly after the one correction.
    "verified_submission",
    # Still had problems once the correction budget was spent: unsupported statements removed.
    "verified_with_removals",
    "step_budget_exhausted",
    "tool_budget_exhausted",
    # The model answered in prose twice instead of calling submit_clinical_guidance.
    "no_submission",
    "timeout",
    "model_refusal",
    "provider_error",
    "output_limit",
]


class ToolCallRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    arguments: dict[str, Any]
    latency_ms: int
    is_error: bool = False
    result_summary: str = Field(max_length=240)
    chunks_added: list[str] = Field(default_factory=list)


class AgentStepRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_number: int
    stop_reason: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)


class AgentTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["agent"] = "agent"
    provider: str
    model: str
    effort: str | None = None
    total_steps: int
    total_tool_calls: int
    unique_chunks_retrieved: int
    correction_attempts: int
    self_correction_succeeded: bool = False
    verifier_feedback: list[str] = Field(default_factory=list)
    """The issue codes sent back to the model for its correction, if any."""
    urgent_findings: list[str] = Field(default_factory=list)
    """Urgent measurements from check_clinical_thresholds, which force an emergency."""
    all_searches_low_confidence: bool = False
    cache_read_ratio: float = 0.0
    """cache_read / (input + cache_read + cache_creation), over every turn."""
    termination_reason: TerminationReason
    steps: list[AgentStepRecord] = Field(default_factory=list)
