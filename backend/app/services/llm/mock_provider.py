"""A deterministic stand-in provider for tests and offline benchmark runs. No network calls."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from app.services.llm.base import LLMCallResult, Parsed, TokenUsage

Responder = Callable[[str, str, type[BaseModel]], BaseModel]


@dataclass(frozen=True)
class MockCall:
    system_prompt: str
    user_prompt: str
    response_model: type[BaseModel]
    max_tokens: int | None
    effort: str | None


class MockLLMProvider:
    """Answers from a function of the prompts, or plays back a list of replies and errors."""

    def __init__(
        self,
        replies: Responder | Iterable[BaseModel | Exception],
        *,
        provider_name: str = "mock",
        model_name: str = "mock",
        effort: str | None = None,
    ) -> None:
        self._responder = replies if callable(replies) else None
        self._queue: list[Any] = [] if callable(replies) else list(replies)
        self._provider_name = provider_name
        self._model_name = model_name
        self._effort = effort
        self.calls: list[MockCall] = []

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def effort(self) -> str | None:
        return self._effort

    def parse_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Parsed],
        max_tokens: int | None = None,
        effort_override: str | None = None,
    ) -> LLMCallResult[Parsed]:
        effort = effort_override or self._effort
        self.calls.append(MockCall(system_prompt, user_prompt, response_model, max_tokens, effort))
        if self._responder is not None:
            reply: Any = self._responder(system_prompt, user_prompt, response_model)
        else:
            reply = self._queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        # Validate against the requested model, so a narrowed schema (such as the chunk ids
        # allowed for one question) is enforced as a real provider would.
        parsed = response_model.model_validate(reply.model_dump(mode="json"))
        return LLMCallResult(
            parsed=parsed,
            provider=self._provider_name,
            model=self._model_name,
            effort=effort,
            stop_reason="end_turn",
            latency_ms=0,
            usage=TokenUsage(),
        )
