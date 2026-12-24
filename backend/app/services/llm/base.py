"""What every model provider offers, so the pipeline and the eval judge can switch between them.

A provider makes one structured call: a system prompt and a user prompt in, a validated Pydantic
object out, with the tokens, cost and time it took. Every failure is an ``LLMError``, and
callers must fail closed on it.
"""

from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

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
