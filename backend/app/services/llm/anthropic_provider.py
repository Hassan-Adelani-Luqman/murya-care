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
"""

import logging
import time
from collections.abc import Callable
from typing import Any, Final, cast, get_args

import anthropic
from anthropic.types import Message, MessageParam, OutputConfigParam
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
)
from app.services.llm.pricing import calculate_cost_usd

logger = logging.getLogger(__name__)

EFFORTS: Final = frozenset(get_args(AnthropicEffort))
MAX_RETRY_TOKENS: Final = 16_384
SCHEMA_REMINDER: Final = "Return valid JSON strictly matching the required schema."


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
