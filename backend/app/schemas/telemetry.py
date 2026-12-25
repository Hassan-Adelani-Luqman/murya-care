"""What one model call did, for the audit log and the benchmark. Never holds prompts or answers."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

Stage = Literal["normalize", "draft", "translate", "judge", "agent"]
CallError = Literal["refusal", "schema", "rate_limit", "api"]


class ModelCall(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: Stage
    provider: str
    model: str
    effort: str | None
    stop_reason: str | None
    """``None`` when the call failed before the model finished."""
    latency_ms: int
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cost_usd: float = 0.0
    attempts: int = 1
    schema_enforcement_failures: int = 0
    error: CallError | None = None
