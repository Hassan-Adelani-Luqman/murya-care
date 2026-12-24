"""Structured calls to any OpenAI-compatible service (Groq by default) through the OpenAI SDK.

Error messages keep the provider's own wording, because the eval runner reads Groq's 429 text
to tell a daily limit from a per-minute one.
"""

import time
from collections.abc import Callable
from typing import Final, get_args

from openai import (
    BadRequestError,
    LengthFinishReasonError,
    OpenAI,
    OpenAIError,
    RateLimitError,
    omit,
)
from openai.types.chat import ChatCompletionMessageParam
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
)
from app.services.llm.pricing import Rates, calculate_cost_usd

EFFORTS: Final[frozenset[str]] = frozenset(get_args(ReasoningEffort))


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
