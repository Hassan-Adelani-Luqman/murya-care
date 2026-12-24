"""Tests for the Claude provider and the price table, with a fake Anthropic client (no network)."""

import json
from itertools import count
from types import SimpleNamespace
from typing import Any, cast

import anthropic
import httpx2 as httpx
import pytest

from app.config import Settings
from app.schemas.clinical import NormalizedQuery, TranslatedStatements
from app.services.generator import draft_schema
from app.services.llm import (
    AnthropicLLMProvider,
    LLMError,
    LLMRateLimitError,
    ModelRefusalError,
    SchemaEnforcementError,
    build_llm_provider,
)
from app.services.llm.anthropic_provider import SCHEMA_REMINDER
from app.services.llm.pricing import calculate_cost_usd

REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
QUERY = NormalizedQuery(english_query="zinc dose for a 4 month old")


def usage(input_tokens: int = 1000, output_tokens: int = 500, **cache: int) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_input_tokens=cache.get("write"),
        cache_read_input_tokens=cache.get("read"),
    )


def reply(
    text: str | None = QUERY.model_dump_json(),
    *,
    stop_reason: str = "end_turn",
    thinking: bool = True,
    category: str | None = None,
    tokens: SimpleNamespace | None = None,
) -> SimpleNamespace:
    content: list[SimpleNamespace] = []
    if thinking:  # Claude 5.6 models think first; the default display leaves the text empty.
        content.append(SimpleNamespace(type="thinking", thinking=""))
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    details = SimpleNamespace(type="refusal", category=category) if category else None
    return SimpleNamespace(
        content=content, stop_reason=stop_reason, stop_details=details, usage=tokens or usage()
    )


class FakeMessages:
    def __init__(self, *outcomes: object) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make(fake: FakeMessages, **options: Any) -> AnthropicLLMProvider:
    client = cast(anthropic.Anthropic, SimpleNamespace(messages=fake))
    ticks = count()
    return AnthropicLLMProvider(client=client, clock=lambda: next(ticks) / 10, **options)


def call(provider: AnthropicLLMProvider, **options: Any) -> Any:
    return provider.parse_structured(
        system_prompt="Translate.",
        user_prompt="<question>nawa zan ba shi zinc?</question>",
        response_model=NormalizedQuery,
        **options,
    )


# --- The request ---


def test_the_request_sets_effort_and_schema_and_no_sampling_or_thinking() -> None:
    fake = FakeMessages(reply())
    result = call(make(fake))

    sent = fake.calls[0]
    assert sent["model"] == "claude-sonnet-5-6"
    assert sent["max_tokens"] == 4096
    assert sent["system"] == "Translate."
    assert sent["messages"] == [
        {"role": "user", "content": "<question>nawa zan ba shi zinc?</question>"}
    ]
    assert sent["output_config"] == {
        "format": {"type": "json_schema", "schema": anthropic.transform_schema(NormalizedQuery)},
        "effort": "low",
    }
    for forbidden in ("temperature", "top_p", "top_k", "thinking", "fallbacks", "betas"):
        assert forbidden not in sent
    assert result.parsed == QUERY
    assert (result.provider, result.model, result.effort) == (
        "anthropic",
        "claude-sonnet-5-6",
        "low",
    )
    assert (result.stop_reason, result.attempts, result.latency_ms) == ("end_turn", 1, 100)


def test_effort_and_token_budget_can_be_set_per_call() -> None:
    fake = FakeMessages(reply())
    result = call(make(fake), effort_override="medium", max_tokens=2048)
    assert fake.calls[0]["output_config"]["effort"] == "medium"
    assert fake.calls[0]["max_tokens"] == 2048
    assert result.effort == "medium"


def test_an_unknown_effort_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown effort"):
        make(FakeMessages(), effort="extreme")
    with pytest.raises(ValueError, match="Unknown effort"):
        call(make(FakeMessages()), effort_override="none")


def test_the_dynamic_draft_schema_keeps_its_chunk_id_enum() -> None:
    schema = anthropic.transform_schema(draft_schema(["doc_p001_c001", "doc_p002_c001"]))
    text = json.dumps(schema)
    assert '"enum": ["doc_p001_c001", "doc_p002_c001"]' in text
    assert "nullable" not in text  # a 400 on Claude 5.6 models


# --- Reading the reply ---


def test_thinking_blocks_are_skipped_and_the_last_text_block_is_read() -> None:
    response = reply()
    response.content.insert(1, SimpleNamespace(type="text", text="not json"))
    assert call(make(FakeMessages(response))).parsed == QUERY


def test_a_reply_without_thinking_also_works() -> None:
    assert call(make(FakeMessages(reply(thinking=False)))).parsed == QUERY


def test_a_schema_failure_is_retried_once_with_a_reminder() -> None:
    fake = FakeMessages(reply(None, stop_reason="schema_enforcement_failed"), reply())
    result = call(make(fake))

    assert result.parsed == QUERY
    assert (result.attempts, result.schema_enforcement_failures) == (2, 1)
    assert fake.calls[1]["messages"][0]["content"].endswith(SCHEMA_REMINDER)
    assert (result.usage.input_tokens, result.usage.output_tokens) == (2000, 1000)


def test_two_schema_failures_fail_closed_and_keep_their_cost() -> None:
    fake = FakeMessages(
        reply(None, stop_reason="schema_enforcement_failed"),
        reply('{"english_query": ', stop_reason="schema_enforcement_failed"),
    )
    with pytest.raises(SchemaEnforcementError) as caught:
        call(make(fake))
    assert len(fake.calls) == 2
    assert caught.value.usage.output_tokens == 1000
    assert caught.value.usage.cost_usd == pytest.approx(2 * (1000 * 2 + 500 * 10) / 1e6)


@pytest.mark.parametrize("text", ['{"english_query": "zinc', '{"wrong": 1}', None])
def test_unusable_json_at_end_turn_is_treated_as_a_schema_failure(text: str | None) -> None:
    fake = FakeMessages(reply(text), reply(text))
    with pytest.raises(SchemaEnforcementError):
        call(make(fake))
    assert len(fake.calls) == 2


def test_a_refusal_raises_before_the_reply_is_read() -> None:
    fake = FakeMessages(reply("garbage", stop_reason="refusal", category="bio"))
    with pytest.raises(ModelRefusalError) as caught:
        call(make(fake))
    assert caught.value.category == "bio"
    assert len(fake.calls) == 1  # refusals are not retried and fall back to no other model


def test_running_out_of_tokens_retries_with_a_bigger_budget() -> None:
    fake = FakeMessages(reply(None, stop_reason="max_tokens"), reply())
    result = call(make(fake))
    assert [c["max_tokens"] for c in fake.calls] == [4096, 8192]
    assert result.attempts == 2


def test_running_out_of_tokens_twice_fails_closed() -> None:
    fake = FakeMessages(
        reply(None, stop_reason="max_tokens"), reply(None, stop_reason="max_tokens")
    )
    with pytest.raises(SchemaEnforcementError, match="ran out of tokens"):
        call(make(fake))


def test_the_token_budget_is_capped() -> None:
    fake = FakeMessages(reply(None, stop_reason="max_tokens"), reply())
    call(make(fake), max_tokens=12_000)
    assert fake.calls[1]["max_tokens"] == 16_384


def test_an_unexpected_stop_reason_fails_closed() -> None:
    with pytest.raises(LLMError, match="stopped unexpectedly"):
        call(make(FakeMessages(reply(stop_reason="pause_turn"))))


# --- API errors ---


def status_error(cls: type[anthropic.APIStatusError], status: int, **headers: str) -> Any:
    response = httpx.Response(status, headers=headers, request=REQUEST)
    return cls("Error", response=response, body=None)


def test_a_rate_limit_keeps_the_retry_after_header() -> None:
    error = status_error(anthropic.RateLimitError, 429, **{"retry-after": "12"})
    with pytest.raises(LLMRateLimitError) as caught:
        call(make(FakeMessages(error)))
    assert caught.value.retry_after == 12.0


def test_a_rate_limit_without_a_usable_header() -> None:
    error = status_error(anthropic.RateLimitError, 429, **{"retry-after": "soon"})
    with pytest.raises(LLMRateLimitError) as caught:
        call(make(FakeMessages(error)))
    assert caught.value.retry_after is None


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (status_error(anthropic.BadRequestError, 400), "rejected the request"),
        (status_error(anthropic.InternalServerError, 500), "call failed"),
        (status_error(anthropic.OverloadedError, 529), "call failed"),
        (anthropic.APIConnectionError(request=REQUEST), "call failed"),
    ],
)
def test_other_api_errors_fail_closed(error: Exception, message: str) -> None:
    with pytest.raises(LLMError, match=message):
        call(make(FakeMessages(error)))


# --- Building the client ---


def test_without_a_key_the_sdk_finds_its_own_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[dict[str, Any]] = []
    monkeypatch.setattr(anthropic, "Anthropic", lambda **options: built.append(options))
    AnthropicLLMProvider(max_retries=0)
    AnthropicLLMProvider(api_key="sk-test")
    assert built == [
        {"max_retries": 0, "timeout": 120.0},
        {"max_retries": 3, "timeout": 120.0, "api_key": "sk-test"},
    ]


def test_the_factory_builds_claude_for_answers_and_for_judging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(anthropic, "Anthropic", lambda **options: SimpleNamespace())
    settings = Settings(_env_file=None, llm_provider="anthropic")  # type: ignore[call-arg]

    answers = build_llm_provider(settings)
    judge = build_llm_provider(settings, purpose="judge")
    override = build_llm_provider(settings, model="claude-haiku-5-5", effort="high")

    assert (answers.provider_name, answers.model_name, answers.effort) == (
        "anthropic",
        "claude-sonnet-5-6",
        "low",
    )
    assert (judge.model_name, judge.effort) == ("claude-opus-5-6", "medium")
    assert (override.model_name, override.effort) == ("claude-haiku-5-5", "high")


def test_translation_schemas_work_too() -> None:
    body = TranslatedStatements(translations=["Zawo."]).model_dump_json()
    provider = make(FakeMessages(reply(body)))
    result = provider.parse_structured(
        system_prompt="s", user_prompt="u", response_model=TranslatedStatements
    )
    assert result.parsed.translations == ["Zawo."]


# --- Prices ---


@pytest.mark.parametrize(
    ("model", "tokens", "usd"),
    [
        # Sonnet 5.6: $2 in, $10 out, $2.50 cache write, $0.10 cache read per million tokens.
        ("claude-sonnet-5-6", (1_000_000, 0, 0, 0), 2.00),
        ("claude-sonnet-5-6", (0, 1_000_000, 0, 0), 10.00),
        ("claude-sonnet-5-6", (0, 0, 1_000_000, 0), 2.50),
        ("claude-sonnet-5-6", (0, 0, 0, 1_000_000), 0.10),
        ("claude-sonnet-5-6", (2500, 600, 0, 0), 0.011),
        ("claude-sonnet-5-5", (2500, 600, 0, 0), 0.011),
        # Opus 5.6: $4, $20, $5, $0.20.
        ("claude-opus-5-6", (1_000_000, 1_000_000, 1_000_000, 1_000_000), 29.20),
        # Haiku 5.5: $0.10, $0.50, $0.125, $0.01 up to 100K prompt tokens...
        ("claude-haiku-5-5", (100_000, 10_000, 0, 0), 0.015),
        ("claude-haiku-5-5", (50_000, 0, 20_000, 30_000), 0.0078),
        # ...and $0.50 in, $2.50 out above it.
        ("claude-haiku-5-5", (100_001, 10_000, 0, 0), 0.0750005),
        ("openai/gpt-oss-120b", (1_000_000, 1_000_000, 0, 0), 1.04),
        ("some-unlisted-model", (1_000_000, 1_000_000, 0, 0), 0.0),
    ],
)
def test_costs_follow_the_price_table(
    model: str, tokens: tuple[int, int, int, int], usd: float
) -> None:
    input_tokens, output_tokens, write, read = tokens
    cost = calculate_cost_usd(
        model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_input_tokens=write,
        cache_read_input_tokens=read,
    )
    assert cost == pytest.approx(usd)


def test_each_call_reports_its_cost_including_cache_tokens() -> None:
    tokens = usage(2000, 800, write=1000, read=4000)
    result = call(make(FakeMessages(reply(tokens=tokens))))
    assert result.usage.cache_creation_input_tokens == 1000
    assert result.usage.cache_read_input_tokens == 4000
    assert result.usage.cost_usd == pytest.approx(
        (2000 * 2 + 800 * 10 + 1000 * 2.5 + 4000 * 0.1) / 1e6
    )
