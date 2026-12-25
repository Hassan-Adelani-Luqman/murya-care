"""Structured calls to Claude through the official Anthropic SDK.

Claude Sonnet 5.6 and Opus 5.6 always think, so the request sends no ``thinking`` and no
sampling parameters (both return 400); ``output_config.effort`` sets how hard it thinks. The
reply is read only after ``stop_reason`` is checked:

* ``refusal``: raise ``ModelRefusalError``. No fallback model is configured, so a benchmark run
  never mixes in another model's answers.
* ``schema_enforcement_failed``, or JSON that does not validate: retry once with a reminder,
  then raise ``SchemaEnforcementError``.
* ``max_tokens``: thinking can use up the budget, so retry once with twice the budget.

The SDK retries rate limits and server errors itself (``max_retries``).

``start_tool_conversation`` runs the agent's multi-turn tool loop. Each assistant turn is
added back exactly as returned, thinking blocks included, so the conversation stays valid.
Tool definitions never change between turns, and cache breakpoints sit on the system prompt,
the last tool and the latest user turn, so later turns read the earlier ones from the cache.
"""

import copy
import logging
import time
from collections.abc import Callable, Sequence
from typing import Any, Final, cast, get_args

import anthropic
from anthropic.types import (
    CacheControlEphemeralParam,
    Message,
    MessageParam,
    OutputConfigParam,
    TextBlockParam,
    ToolParam,
)
from pydantic import ValidationError

from app.config import AnthropicEffort
from app.services.llm.base import (
    LLMCallResult,
    LLMError,
    LLMRateLimitError,
    ModelRefusalError,
    Parsed,
    SchemaEnforcementError,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ToolResult,
    ToolTurnResult,
)
from app.services.llm.pricing import calculate_cost_usd

logger = logging.getLogger(__name__)

EFFORTS: Final = frozenset(get_args(AnthropicEffort))
MAX_RETRY_TOKENS: Final = 16_384
SCHEMA_REMINDER: Final = "Return valid JSON strictly matching the required schema."
MAX_TOOL_TURN_TOKENS: Final = 8192
_CACHE: Final[CacheControlEphemeralParam] = {"type": "ephemeral"}


class AnthropicLLMProvider:
    provider_name: Final = "anthropic"

    def __init__(
        self,
        *,
        model: str = "claude-sonnet-5-6",
        effort: str = "low",
        api_key: str | None = None,
        max_retries: int = 3,
        timeout: float = 120.0,
        max_tokens: int = 4096,
        client: anthropic.Anthropic | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.model_name = model
        self.effort: str | None = _check_effort(effort)
        self._max_tokens = max_tokens
        self._clock = clock
        if client is None:
            options: dict[str, Any] = {"max_retries": max_retries, "timeout": timeout}
            if api_key:
                options["api_key"] = api_key
            # With no key, the SDK finds ANTHROPIC_API_KEY or the `ant auth login` sign-in.
            client = anthropic.Anthropic(**options)
        self._client = client

    def parse_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Parsed],
        max_tokens: int | None = None,
        effort_override: str | None = None,
    ) -> LLMCallResult[Parsed]:
        effort = _check_effort(effort_override) if effort_override else self.effort
        schema = anthropic.transform_schema(response_model)
        budget = max_tokens or self._max_tokens
        prompt = user_prompt
        usage = TokenUsage()
        attempts = failures = 0
        reminded = raised_budget = False
        start = self._clock()

        while True:
            attempts += 1
            response = self._create(system_prompt, prompt, budget, effort, schema, usage)
            usage = usage + self._usage(response)
            stop = response.stop_reason or "unknown"

            if stop == "refusal":
                details = getattr(response, "stop_details", None)
                category = getattr(details, "category", None)
                raise ModelRefusalError(
                    f"The model declined to answer (category: {category or 'none'})",
                    category=category,
                    usage=usage,
                )
            if stop == "max_tokens":
                if not raised_budget and budget < MAX_RETRY_TOKENS:
                    raised_budget = True
                    budget = min(budget * 2, MAX_RETRY_TOKENS)
                    continue
                raise SchemaEnforcementError(
                    f"The model ran out of tokens ({budget}) before finishing",
                    failures=failures,
                    attempts=attempts,
                    usage=usage,
                )
            if stop not in ("end_turn", "schema_enforcement_failed"):
                raise LLMError(f"The model stopped unexpectedly ({stop})", usage=usage)

            parsed = (
                None if stop == "schema_enforcement_failed" else _parse(response, response_model)
            )
            if parsed is None:
                failures += 1
                logger.warning(
                    "Output did not match the schema (%s, attempt %d)", self.model_name, attempts
                )
                if not reminded:
                    reminded = True
                    prompt = f"{user_prompt}\n\n{SCHEMA_REMINDER}"
                    continue
                raise SchemaEnforcementError(
                    "The model's answer did not match the schema",
                    failures=failures,
                    attempts=attempts,
                    usage=usage,
                )
            return LLMCallResult(
                parsed=parsed,
                provider=self.provider_name,
                model=self.model_name,
                effort=effort,
                stop_reason=stop,
                latency_ms=round((self._clock() - start) * 1000),
                usage=usage,
                attempts=attempts,
                schema_enforcement_failures=failures,
            )

    def start_tool_conversation(
        self,
        *,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
        user_text: str,
        max_tokens: int = 4096,
        effort_override: str | None = None,
    ) -> "AnthropicToolConversation":
        effort = _check_effort(effort_override) if effort_override else self.effort
        return AnthropicToolConversation(
            self,
            system_prompt=system_prompt,
            tools=tools,
            user_text=user_text,
            max_tokens=max_tokens,
            effort=effort,
        )

    def _send(self, request: dict[str, Any], usage: TokenUsage) -> Message:
        try:
            return cast(Message, self._client.messages.create(**request))
        except anthropic.RateLimitError as error:
            raise LLMRateLimitError(
                f"The model call failed: {error}", retry_after=_retry_after(error), usage=usage
            ) from error
        except anthropic.BadRequestError as error:
            raise LLMError(f"The model rejected the request: {error}", usage=usage) from error
        except anthropic.APIError as error:
            raise LLMError(f"The model call failed: {error}", usage=usage) from error

    def _create(
        self,
        system_prompt: str,
        prompt: str,
        budget: int,
        effort: str | None,
        schema: dict[str, Any],
        usage: TokenUsage,
    ) -> Message:
        output_config: OutputConfigParam = {"format": {"type": "json_schema", "schema": schema}}
        if effort:
            output_config["effort"] = cast(AnthropicEffort, effort)
        messages: list[MessageParam] = [{"role": "user", "content": prompt}]
        try:
            return self._client.messages.create(
                model=self.model_name,
                max_tokens=budget,
                system=system_prompt,
                messages=messages,
                output_config=output_config,
            )
        except anthropic.RateLimitError as error:
            raise LLMRateLimitError(
                f"The model call failed: {error}", retry_after=_retry_after(error), usage=usage
            ) from error
        except anthropic.BadRequestError as error:
            raise LLMError(f"The model rejected the request: {error}", usage=usage) from error
        except anthropic.APIError as error:
            raise LLMError(f"The model call failed: {error}", usage=usage) from error

    def _usage(self, response: Message) -> TokenUsage:
        raw = response.usage
        input_tokens = raw.input_tokens or 0
        output_tokens = raw.output_tokens or 0
        written = getattr(raw, "cache_creation_input_tokens", None) or 0
        read = getattr(raw, "cache_read_input_tokens", None) or 0
        cost = calculate_cost_usd(
            self.model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_input_tokens=written,
            cache_read_input_tokens=read,
        )
        return TokenUsage(input_tokens, output_tokens, written, read, cost)


def _check_effort(effort: str) -> str:
    if effort not in EFFORTS:
        raise ValueError(f"Unknown effort {effort!r}; use one of {sorted(EFFORTS)}")
    return effort


def _parse(response: Message, response_model: type[Parsed]) -> Parsed | None:
    """Validate the last text block. Thinking blocks come first and are skipped."""
    texts = [block.text for block in response.content if block.type == "text"]
    if not texts:
        return None
    try:
        return response_model.model_validate_json(texts[-1])
    except ValidationError:
        return None


def _retry_after(error: anthropic.APIStatusError) -> float | None:
    value = error.response.headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _with_cache_breakpoint(message: MessageParam) -> MessageParam:
    """A copy of a user message with a cache breakpoint on its last block. Moving a
    breakpoint does not change the conversation, so the stored history stays as it was."""
    marked = copy.copy(message)
    content = message["content"]
    if isinstance(content, str):
        blocks: list[Any] = [{"type": "text", "text": content}]
    else:
        blocks = list(content)
    blocks[-1] = {**cast(dict[str, Any], blocks[-1]), "cache_control": _CACHE}
    marked["content"] = blocks
    return marked


class AnthropicToolConversation:
    def __init__(
        self,
        provider: AnthropicLLMProvider,
        *,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
        user_text: str,
        max_tokens: int,
        effort: str | None,
    ) -> None:
        self._provider = provider
        self._system: list[TextBlockParam] = [
            {"type": "text", "text": system_prompt, "cache_control": _CACHE}
        ]
        definitions: list[ToolParam] = [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in tools
        ]
        if definitions:
            definitions[-1]["cache_control"] = _CACHE
        self._tools = definitions
        self._max_tokens = max_tokens
        self._effort = effort
        self.messages: list[MessageParam] = [{"role": "user", "content": user_text}]

    def _request(self, budget: int) -> dict[str, Any]:
        messages = list(self.messages)
        if len(messages) >= 3:
            messages[-1] = _with_cache_breakpoint(messages[-1])
        request: dict[str, Any] = {
            "model": self._provider.model_name,
            "max_tokens": budget,
            "system": self._system,
            "tools": self._tools,
            "messages": messages,
        }
        if self._effort:
            request["output_config"] = {"effort": self._effort}
        return request

    def turn(self) -> ToolTurnResult:
        provider = self._provider
        start = provider._clock()
        usage = TokenUsage()
        budget = self._max_tokens
        while True:
            response = provider._send(self._request(budget), usage)
            usage = usage + provider._usage(response)
            stop = response.stop_reason or "unknown"
            # Thinking can use up the budget before any tool call: try once with more room.
            if stop == "max_tokens" and budget < MAX_TOOL_TURN_TOKENS:
                budget = min(budget * 2, MAX_TOOL_TURN_TOKENS)
                continue
            break
        latency = round((provider._clock() - start) * 1000)
        if stop == "refusal":
            details = getattr(response, "stop_details", None)
            return ToolTurnResult(
                "refusal",
                None,
                latency_ms=latency,
                usage=usage,
                refusal_category=getattr(details, "category", None),
            )
        if stop not in ("tool_use", "end_turn", "max_tokens"):
            raise LLMError(f"The model stopped unexpectedly ({stop})", usage=usage)
        # The assistant turn goes back exactly as it came, thinking blocks and all.
        self.messages.append({"role": "assistant", "content": response.content})
        texts = [block.text for block in response.content if block.type == "text"]
        calls = [
            ToolCall(block.id, block.name, dict(block.input))
            if isinstance(block.input, dict)
            else ToolCall(block.id, block.name, {}, arguments_invalid=True)
            for block in response.content
            if block.type == "tool_use"
        ]
        return ToolTurnResult(
            cast(Any, stop),
            "\n".join(texts).strip() or None,
            calls,
            latency_ms=latency,
            usage=usage,
        )

    def add_tool_results(self, results: Sequence[ToolResult]) -> None:
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": result.tool_call_id,
                        "content": result.content,
                        "is_error": result.is_error,
                    }
                    for result in results
                ],
            }
        )

    def add_user_text(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
