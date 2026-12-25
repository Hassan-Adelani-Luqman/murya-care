"""A deterministic stand-in provider for tests and offline benchmark runs. No network calls."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeAlias

from pydantic import BaseModel

from app.services.llm.base import (
    LLMCallResult,
    Parsed,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ToolResult,
    ToolStopReason,
    ToolTurnResult,
)

Responder = Callable[[str, str, type[BaseModel]], BaseModel]


@dataclass(frozen=True)
class MockToolTurn:
    """One scripted agent turn: the tool calls the fake model makes, or its prose."""

    tool_calls: Sequence[tuple[str, dict[str, Any]]] = ()
    text: str | None = None
    stop_reason: ToolStopReason | None = None
    """Defaults to ``tool_use`` when there are tool calls, else ``end_turn``."""
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: int = 0


ToolScript: TypeAlias = (
    "Iterable[MockToolTurn | Exception] | Callable[[MockToolConversation], MockToolTurn]"
)


class MockToolConversation:
    """Plays a tool script and records every message, for tests to inspect."""

    def __init__(
        self,
        script: ToolScript,
        *,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
        user_text: str,
        max_tokens: int,
        effort: str | None,
    ) -> None:
        self._responder = script if callable(script) else None
        self._queue: list[Any] = [] if callable(script) else list(script)
        self.system_prompt = system_prompt
        self.tools = list(tools)
        self.max_tokens = max_tokens
        self.effort = effort
        self.messages: list[tuple[str, Any]] = [("user", user_text)]
        self.turns = 0

    @property
    def last_tool_results(self) -> list[ToolResult]:
        for role, content in reversed(self.messages):
            if role == "tool_results":
                return list(content)
        return []

    def turn(self) -> ToolTurnResult:
        self.turns += 1
        scripted: Any = self._responder(self) if self._responder else self._queue.pop(0)
        if isinstance(scripted, Exception):
            raise scripted
        calls = [
            ToolCall(f"call_{self.turns}_{n}", name, dict(arguments))
            for n, (name, arguments) in enumerate(scripted.tool_calls)
        ]
        stop: ToolStopReason = scripted.stop_reason or ("tool_use" if calls else "end_turn")
        result = ToolTurnResult(
            stop, scripted.text, calls, latency_ms=scripted.latency_ms, usage=scripted.usage
        )
        if stop != "refusal":
            self.messages.append(("assistant", result))
        return result

    def add_tool_results(self, results: Sequence[ToolResult]) -> None:
        self.messages.append(("tool_results", list(results)))

    def add_user_text(self, text: str) -> None:
        self.messages.append(("user", text))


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
        tool_script: "ToolScript | None" = None,
    ) -> None:
        self._responder = replies if callable(replies) else None
        self._queue: list[Any] = [] if callable(replies) else list(replies)
        self._provider_name = provider_name
        self._model_name = model_name
        self._effort = effort
        self.calls: list[MockCall] = []
        self._tool_script: ToolScript | None = tool_script
        self.conversations: list[MockToolConversation] = []

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def effort(self) -> str | None:
        return self._effort

    def start_tool_conversation(
        self,
        *,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
        user_text: str,
        max_tokens: int = 4096,
        effort_override: str | None = None,
    ) -> MockToolConversation:
        if self._tool_script is None:
            raise RuntimeError("This mock provider has no tool script")
        conversation = MockToolConversation(
            self._tool_script,
            system_prompt=system_prompt,
            tools=tools,
            user_text=user_text,
            max_tokens=max_tokens,
            effort=effort_override or self._effort,
        )
        self.conversations.append(conversation)
        return conversation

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
