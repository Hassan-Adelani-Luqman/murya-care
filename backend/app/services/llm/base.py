"""What every model provider offers, so the pipeline and the eval judge can switch between them.

A provider makes one structured call: a system prompt and a user prompt in, a validated Pydantic
object out, with the tokens, cost and time it took. Every failure is an ``LLMError``, and
callers must fail closed on it.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Protocol, TypeVar

from pydantic import BaseModel

Parsed = TypeVar("Parsed", bound=BaseModel)


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    """Includes thinking tokens, which are billed as output."""
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_creation_input_tokens + other.cache_creation_input_tokens,
            self.cache_read_input_tokens + other.cache_read_input_tokens,
            self.cost_usd + other.cost_usd,
        )


@dataclass(frozen=True)
class LLMCallResult(Generic[Parsed]):
    parsed: Parsed
    provider: str
    model: str
    effort: str | None
    stop_reason: str
    latency_ms: int
    """Wall time of every attempt the call needed, retries included."""
    usage: TokenUsage
    """Summed over every attempt, since failed attempts are billed too."""
    attempts: int = 1
    schema_enforcement_failures: int = 0
    """Attempts whose output did not match the schema, before one that did."""


class LLMError(Exception):
    """The call failed or returned nothing usable. Callers must fail closed."""

    def __init__(self, message: str, *, usage: TokenUsage | None = None) -> None:
        super().__init__(message)
        self.usage = usage or TokenUsage()
        """What the failed attempts used, so their cost is still counted."""


class SchemaEnforcementError(LLMError):
    """The output never matched the schema, or was cut off, even after a retry."""

    def __init__(
        self, message: str, *, failures: int = 1, attempts: int = 1, usage: TokenUsage | None = None
    ) -> None:
        super().__init__(message, usage=usage)
        self.failures = failures
        """Attempts whose output did not match the schema (0 if it was only cut off)."""
        self.attempts = attempts


class ModelRefusalError(LLMError):
    """The provider declined to answer (Claude's ``refusal`` stop reason)."""

    def __init__(
        self, message: str, *, category: str | None = None, usage: TokenUsage | None = None
    ) -> None:
        super().__init__(message, usage=usage)
        self.category = category


class LLMRateLimitError(LLMError):
    """The provider's rate limit was reached. The message keeps the provider's own wording."""

    def __init__(
        self, message: str, *, retry_after: float | None = None, usage: TokenUsage | None = None
    ) -> None:
        super().__init__(message, usage=usage)
        self.retry_after = retry_after


class LLMProvider(Protocol):
    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def effort(self) -> str | None: ...

    def parse_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Parsed],
        max_tokens: int | None = None,
        effort_override: str | None = None,
    ) -> LLMCallResult[Parsed]:
        """One structured call. ``max_tokens`` of ``None`` means the provider's default."""
        ...


# --- Multi-turn tool calling, for the bounded agent ---

ToolStopReason = Literal["tool_use", "end_turn", "max_tokens", "refusal"]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]
    """JSON Schema of the tool's input object. Kept identical on every turn, so it caches."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]
    arguments_invalid: bool = False
    """The provider sent arguments that were not a JSON object; ``input`` is then empty."""


@dataclass(frozen=True)
class ToolResult:
    tool_call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class ToolTurnResult:
    stop_reason: ToolStopReason
    text: str | None
    """Any prose the model wrote. Thinking is never included."""
    tool_calls: list[ToolCall] = field(default_factory=list)
    latency_ms: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)
    """Summed over every attempt the turn needed."""
    refusal_category: str | None = None


class ToolConversation(Protocol):
    """One agent conversation with a provider. It keeps the provider's own message format,
    including the assistant turns exactly as returned (Claude's thinking blocks among them)."""

    def turn(self) -> ToolTurnResult:
        """Send the conversation and add the model's reply to it. Raises ``LLMError``."""
        ...

    def add_tool_results(self, results: Sequence[ToolResult]) -> None:
        """Answer every tool call of the last turn, in one message."""
        ...

    def add_user_text(self, text: str) -> None: ...


class ToolCallingProvider(Protocol):
    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def effort(self) -> str | None: ...

    def start_tool_conversation(
        self,
        *,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
        user_text: str,
        max_tokens: int = 4096,
        effort_override: str | None = None,
    ) -> ToolConversation: ...
