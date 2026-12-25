"""Structured calls to any OpenAI-compatible service (Groq by default) through the OpenAI SDK.

Error messages keep the provider's own wording, because the eval runner reads Groq's 429 text
to tell a daily limit from a per-minute one.

``start_tool_conversation`` runs the agent's tool loop with OpenAI-style function calling, so
the agent works on Groq as well as on Claude.
"""

import json
import time
from collections.abc import Callable, Sequence
from typing import Any, Final, cast, get_args

from openai import (
    BadRequestError,
    LengthFinishReasonError,
    OpenAI,
    OpenAIError,
    RateLimitError,
    omit,
)
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam, ChatCompletionToolParam
from pydantic import ValidationError

from app.config import ReasoningEffort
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
    ToolStopReason,
    ToolTurnResult,
)
from app.services.llm.pricing import Rates, calculate_cost_usd

EFFORTS: Final[frozenset[str]] = frozenset(get_args(ReasoningEffort))
_FINISH_REASONS: Final[dict[str, ToolStopReason]] = {
    "tool_calls": "tool_use",
    "stop": "end_turn",
    "length": "max_tokens",
    "content_filter": "refusal",
}


class OpenAICompatProvider:
    provider_name: Final = "openai_compat"

    def __init__(
        self,
        client: OpenAI,
        model: str,
        *,
        effort: ReasoningEffort | None = None,
        max_tokens: int = 3000,
        default_rates: Rates | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._client = client
        # Prices for a model missing from the price table (GENERATION_USD_* settings).
        self._default_rates = default_rates
        self.model_name = model
        self.effort: str | None = effort
        # Reasoning tokens count towards this limit, so it is well above the answer length.
        self._max_tokens = max_tokens
        self._clock = clock
        # Some reasoning models reject temperature. The first such error turns it off for good.
        self._send_temperature = True

    def start_tool_conversation(
        self,
        *,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
        user_text: str,
        max_tokens: int = 4096,
        effort_override: str | None = None,
    ) -> "OpenAIToolConversation":
        effort = effort_override or self.effort
        if effort is not None and effort not in EFFORTS:
            raise ValueError(f"Unknown reasoning effort {effort!r}; use one of {sorted(EFFORTS)}")
        return OpenAIToolConversation(
            self,
            system_prompt=system_prompt,
            tools=tools,
            user_text=user_text,
            max_tokens=max_tokens,
            effort=effort,
        )

    def _complete(self, **request: Any) -> ChatCompletion:
        try:
            return cast(ChatCompletion, self._client.chat.completions.create(**request))
        except RateLimitError as error:
            raise LLMRateLimitError(f"The model call failed: {error}") from error
        except BadRequestError as error:
            raise LLMError(f"The model rejected the request: {error}") from error
        except OpenAIError as error:
            raise LLMError(f"The model call failed: {error}") from error

    def _usage(self, response: ChatCompletion) -> TokenUsage:
        raw = response.usage
        input_tokens = raw.prompt_tokens if raw else 0
        output_tokens = raw.completion_tokens if raw else 0
        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=calculate_cost_usd(
                self.model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                default=self._default_rates,
            ),
        )

    def parse_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Parsed],
        max_tokens: int | None = None,
        effort_override: str | None = None,
    ) -> LLMCallResult[Parsed]:
        effort = effort_override or self.effort
        if effort is not None and effort not in EFFORTS:
            raise ValueError(f"Unknown reasoning effort {effort!r}; use one of {sorted(EFFORTS)}")
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        start = self._clock()
        for attempt in (1, 2):
            try:
                response = self._client.chat.completions.parse(
                    model=self.model_name,
                    messages=messages,
                    response_format=response_model,
                    reasoning_effort=effort or omit,  # type: ignore[arg-type]
                    max_completion_tokens=max_tokens or self._max_tokens,
                    temperature=0.0 if self._send_temperature else omit,
                )
            except BadRequestError as error:
                if attempt == 1 and self._send_temperature and "temperature" in str(error).lower():
                    self._send_temperature = False
                    continue
                raise LLMError(f"The model rejected the request: {error}") from error
            except RateLimitError as error:
                raise LLMRateLimitError(f"The model call failed: {error}") from error
            except LengthFinishReasonError as error:
                raise SchemaEnforcementError(
                    f"The model ran out of tokens before finishing: {error}", failures=0
                ) from error
            except OpenAIError as error:
                raise LLMError(f"The model call failed: {error}") from error
            except ValidationError as error:
                raise SchemaEnforcementError(
                    f"The model's answer did not match the schema: {error}"
                ) from error
            choice = response.choices[0] if response.choices else None
            message = choice.message if choice else None
            if message is not None and message.refusal:
                raise ModelRefusalError(f"The model returned no usable answer ({message.refusal})")
            if message is None or message.parsed is None:
                raise SchemaEnforcementError(
                    "The model returned no usable answer (no parsed output)"
                )
            raw = response.usage
            input_tokens = raw.prompt_tokens if raw else 0
            output_tokens = raw.completion_tokens if raw else 0
            usage = TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=calculate_cost_usd(
                    self.model_name,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    default=self._default_rates,
                ),
            )
            return LLMCallResult(
                parsed=message.parsed,
                provider=self.provider_name,
                model=self.model_name,
                effort=effort,
                stop_reason=(choice.finish_reason if choice else None) or "unknown",
                latency_ms=round((self._clock() - start) * 1000),
                usage=usage,
                attempts=attempt,
            )
        raise LLMError("The model call failed")  # pragma: no cover


def _arguments(raw: str | None) -> dict[str, Any] | None:
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


class OpenAIToolConversation:
    def __init__(
        self,
        provider: OpenAICompatProvider,
        *,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
        user_text: str,
        max_tokens: int,
        effort: str | None,
    ) -> None:
        self._provider = provider
        self._tools: list[ChatCompletionToolParam] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in tools
        ]
        self._max_tokens = max_tokens
        self._effort = effort
        self.messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]

    def turn(self) -> ToolTurnResult:
        provider = self._provider
        start = provider._clock()
        response = provider._complete(
            model=provider.model_name,
            messages=self.messages,
            tools=self._tools,
            reasoning_effort=self._effort or omit,
            max_completion_tokens=self._max_tokens,
        )
        usage = provider._usage(response)
        latency = round((provider._clock() - start) * 1000)
        choice = response.choices[0] if response.choices else None
        if choice is None:
            raise LLMError("The model returned no choices", usage=usage)
        message = choice.message
        stop = _FINISH_REASONS.get(choice.finish_reason or "", "end_turn")
        if message.refusal:
            stop = "refusal"
        if stop == "refusal":
            return ToolTurnResult("refusal", None, latency_ms=latency, usage=usage)

        calls: list[ToolCall] = []
        history_calls: list[dict[str, Any]] = []
        for call in message.tool_calls or []:
            function = getattr(call, "function", None)
            if function is None:
                continue
            arguments = _arguments(function.arguments)
            calls.append(
                ToolCall(
                    call.id, function.name, arguments or {}, arguments_invalid=arguments is None
                )
            )
            history_calls.append(
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": function.name, "arguments": function.arguments},
                }
            )
        assistant: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
        if history_calls:
            assistant["tool_calls"] = history_calls
            stop = "tool_use"
        self.messages.append(cast(ChatCompletionMessageParam, assistant))
        return ToolTurnResult(
            stop,
            (message.content or "").strip() or None,
            calls,
            latency_ms=latency,
            usage=usage,
        )

    def add_tool_results(self, results: Sequence[ToolResult]) -> None:
        for result in results:
            content = f"ERROR: {result.content}" if result.is_error else result.content
            self.messages.append(
                {"role": "tool", "tool_call_id": result.tool_call_id, "content": content}
            )

    def add_user_text(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
