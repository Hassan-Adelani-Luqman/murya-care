"""Tests for the OpenAI-compatible provider, the mock provider and the provider factory."""

from types import SimpleNamespace
from typing import Any, cast

import httpx2 as httpx
import pytest
from openai import APIConnectionError, BadRequestError, OpenAI, RateLimitError, omit
from pydantic import ValidationError

from app.config import Settings
from app.schemas.clinical import GuidanceDraft, NormalizedQuery
from app.services.generator import draft_schema
from app.services.llm import (
    LLMError,
    LLMRateLimitError,
    MockLLMProvider,
    ModelRefusalError,
    OpenAICompatProvider,
    SchemaEnforcementError,
    build_llm_provider,
)

REQUEST = httpx.Request("POST", "https://api.example.org/v1/chat/completions")
QUERY = NormalizedQuery(english_query="zinc dose")


def completion(parsed: object = QUERY, *, refusal: str | None = None, usage: bool = True) -> Any:
    message = SimpleNamespace(parsed=parsed, refusal=refusal)
    tokens = SimpleNamespace(prompt_tokens=1000, completion_tokens=200) if usage else None
    choice = SimpleNamespace(message=message, finish_reason="stop")
    return SimpleNamespace(choices=[choice], usage=tokens)


class FakeCompletions:
    def __init__(self, *outcomes: object) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make(fake: FakeCompletions, **options: Any) -> OpenAICompatProvider:
    client = cast(OpenAI, SimpleNamespace(chat=SimpleNamespace(completions=fake)))
    return OpenAICompatProvider(client, "openai/gpt-oss-120b", **options)


def call(provider: OpenAICompatProvider, **options: Any) -> Any:
    return provider.parse_structured(
        system_prompt="system", user_prompt="user", response_model=NormalizedQuery, **options
    )


def bad_request(message: str) -> BadRequestError:
    return BadRequestError(message, response=httpx.Response(400, request=REQUEST), body=None)


def schema_mismatch() -> ValidationError:
    try:
        NormalizedQuery.model_validate_json('{"query": "zinc"}')
    except ValidationError as error:
        return error
    raise AssertionError("expected a validation error")


# --- OpenAI-compatible (Groq) ---


def test_a_call_reports_tokens_cost_and_stop_reason() -> None:
    fake = FakeCompletions(completion())
    result = call(make(fake, effort="low"))

    assert result.parsed == QUERY
    assert (result.provider, result.model, result.effort) == (
        "openai_compat",
        "openai/gpt-oss-120b",
        "low",
    )
    assert result.stop_reason == "stop"
    assert (result.usage.input_tokens, result.usage.output_tokens) == (1000, 200)
    assert result.usage.cost_usd == pytest.approx((1000 * 0.33 + 200 * 0.71) / 1e6)
    sent = fake.calls[0]
    assert sent["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
    ]
    assert sent["response_format"] is NormalizedQuery
    assert (sent["reasoning_effort"], sent["temperature"], sent["max_completion_tokens"]) == (
        "low",
        0.0,
        3000,
    )


def test_effort_and_budget_per_call() -> None:
    fake = FakeCompletions(completion(), completion())
    provider = make(fake)
    call(provider)
    call(provider, effort_override="high", max_tokens=500)
    assert fake.calls[0]["reasoning_effort"] is omit
    assert (fake.calls[1]["reasoning_effort"], fake.calls[1]["max_completion_tokens"]) == (
        "high",
        500,
    )
    with pytest.raises(ValueError, match="Unknown reasoning effort"):
        call(provider, effort_override="xhigh")


def test_a_rejected_temperature_is_dropped_for_good() -> None:
    fake = FakeCompletions(bad_request("temperature is not supported"), completion(), completion())
    provider = make(fake)
    assert call(provider).attempts == 2
    call(provider)
    assert [c["temperature"] for c in fake.calls] == [0.0, omit, omit]


def test_missing_usage_counts_as_zero() -> None:
    result = call(make(FakeCompletions(completion(usage=False))))
    assert (result.usage.input_tokens, result.usage.cost_usd) == (0, 0.0)


@pytest.mark.parametrize(
    ("outcome", "error", "message"),
    [
        (bad_request("Invalid model"), LLMError, "rejected the request"),
        (APIConnectionError(request=REQUEST), LLMError, "call failed"),
        (schema_mismatch(), SchemaEnforcementError, "did not match the schema"),
        (completion(parsed=None), SchemaEnforcementError, "no parsed output"),
        (completion(refusal="I can't help with that."), ModelRefusalError, "can't help"),
    ],
)
def test_failures_raise_llm_errors(outcome: object, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        call(make(FakeCompletions(outcome)))


def test_groqs_rate_limit_message_is_kept_for_the_eval_runner() -> None:
    text = (
        "Rate limit reached ... on requests per day (RPD): Limit 100. Please try again in 14m24s."
    )
    response = httpx.Response(429, request=REQUEST)
    with pytest.raises(LLMRateLimitError, match=r"per day \(RPD\).*14m24s"):
        call(make(FakeCompletions(RateLimitError(text, response=response, body=None))))


def test_running_out_of_tokens_is_a_schema_failure() -> None:
    from openai import LengthFinishReasonError

    error = LengthFinishReasonError(completion=cast(Any, SimpleNamespace(usage=None)))
    with pytest.raises(SchemaEnforcementError, match="ran out of tokens"):
        call(make(FakeCompletions(error)))


# --- Mock ---


def test_the_mock_plays_back_replies_and_errors_and_records_calls() -> None:
    mock = MockLLMProvider([QUERY, LLMError("down")], provider_name="anthropic", model_name="m")
    result = mock.parse_structured(
        system_prompt="s", user_prompt="u", response_model=NormalizedQuery, max_tokens=10
    )
    assert (result.parsed, result.provider, result.usage.cost_usd) == (QUERY, "anthropic", 0.0)
    with pytest.raises(LLMError, match="down"):
        mock.parse_structured(system_prompt="s", user_prompt="u", response_model=NormalizedQuery)
    assert [(c.user_prompt, c.max_tokens) for c in mock.calls] == [("u", 10), ("u", None)]
    assert (mock.provider_name, mock.model_name, mock.effort) == ("anthropic", "m", None)


def test_the_mock_enforces_the_requested_schema() -> None:
    draft = GuidanceDraft.model_validate(
        {
            "status": "ANSWERED",
            "triage_level": "ROUTINE",
            "summary": {"text": "Give zinc.", "chunk_ids": ["invented_id"]},
            "action_steps": [],
            "danger_signs_to_watch": [],
            "escalation_required": False,
            "escalation_reason": None,
            "citations": [],
            "refusal_reason": None,
        }
    )
    mock = MockLLMProvider(lambda system, user, model: draft)
    with pytest.raises(ValidationError):
        mock.parse_structured(
            system_prompt="s", user_prompt="u", response_model=draft_schema(["doc_p001_c001"])
        )


# --- Factory ---


def test_the_factory_builds_the_openai_compatible_provider_from_settings() -> None:
    settings = Settings(_env_file=None, inference_api_key="gsk-test")  # type: ignore[call-arg]
    answers = build_llm_provider(settings)
    judge = build_llm_provider(settings, purpose="judge")
    assert (answers.provider_name, answers.model_name, answers.effort) == (
        "openai_compat",
        "openai/gpt-oss-120b",
        "low",
    )
    assert judge.effort == "high"


def test_the_factory_needs_a_key_or_a_client() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    with pytest.raises(RuntimeError, match="INFERENCE_API_KEY"):
        build_llm_provider(settings)
    client = cast(OpenAI, SimpleNamespace())
    assert build_llm_provider(settings, openai_client=client, model="other").model_name == "other"
    with pytest.raises(ValueError, match="Unknown reasoning effort"):
        build_llm_provider(settings, openai_client=client, effort="xhigh")
