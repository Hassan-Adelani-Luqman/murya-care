"""Tests for language detection and the model calls, using a fake OpenAI client."""

import json
from types import SimpleNamespace
from typing import Any, cast

import httpx2 as httpx
import pytest
from openai import APIConnectionError, BadRequestError, OpenAI, omit
from openai.lib._pydantic import to_strict_json_schema
from pydantic import ValidationError

from app.schemas.clinical import (
    DraftClaim,
    GuidanceDraft,
    NormalizedQuery,
    ResponseStatus,
    TranslatedStatements,
    TriageLevel,
)
from app.schemas.corpus import Chunk
from app.services.generator import (
    GenerationError,
    GuidanceGenerator,
    detect_language,
    draft_schema,
    response_language,
)
from app.services.llm import OpenAICompatProvider

REQUEST = httpx.Request("POST", "https://api.example.org/v1/chat/completions")

DRAFT = GuidanceDraft(
    status=ResponseStatus.ANSWERED,
    triage_level=TriageLevel.ROUTINE,
    summary=DraftClaim(text="Give zinc.", chunk_ids=["x"]),
    action_steps=[],
    danger_signs_to_watch=[],
    escalation_required=False,
    escalation_reason=None,
    citations=[],
    refusal_reason=None,
)


def reply(parsed: object = DRAFT, refusal: str | None = None, usage: bool = True) -> Any:
    message = SimpleNamespace(parsed=parsed, refusal=refusal)
    tokens = SimpleNamespace(prompt_tokens=120, completion_tokens=30) if usage else None
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=tokens
    )


def bad_request(message: str) -> BadRequestError:
    return BadRequestError(message, response=httpx.Response(400, request=REQUEST), body=None)


def schema_mismatch() -> ValidationError:
    try:
        NormalizedQuery.model_validate_json('{"query": "zinc"}')
    except ValidationError as error:
        return error
    raise AssertionError("expected a validation error")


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


def make(fake: FakeCompletions, reasoning_effort: str | None = None) -> GuidanceGenerator:
    client = cast(OpenAI, SimpleNamespace(chat=SimpleNamespace(completions=fake)))
    effort = cast(Any, reasoning_effort)
    return GuidanceGenerator(OpenAICompatProvider(client, "gpt-test", effort=effort))


# --- Language ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A 9-month-old baby has had fever for 2 days", "en"),
        ("Yaro dan wata tara yana zazzabi kwana biyu", "ha"),
        ("Yaro yana da diarrhea, what dose of zinc?", "ha"),
        ("ɗana yana tari", "ha"),
        # A MUAC reading: no symptom words, only "measure", "show" and "mean".
        ("Na auna MUAC sai ya nuna ja. Me hakan ke nufi?", "ha"),
        ("MUAC ya nuna rawaya, me zan yi?", "ha"),
        ("My child has zazzabi", "en"),
        ("zinc dose", "en"),
        ("Mon enfant a de la fièvre depuis deux jours", "other"),
        ("Umwana afite umuriro", "other"),
        ("Mtoto ana homa", "other"),
        ("Как дать ORS ребенку?", "other"),
    ],
)
def test_detect_language(text: str, expected: str) -> None:
    assert detect_language(text) == expected


def test_response_language() -> None:
    assert response_language("ha", None) == "ha"
    assert response_language("ha", "en") == "en"
    assert response_language("other", "en") is None


# --- Schemas ---


@pytest.mark.parametrize("schema", [GuidanceDraft, NormalizedQuery])
def test_schemas_are_valid_for_structured_outputs(schema: type[Any]) -> None:
    strict = to_strict_json_schema(schema)
    assert strict["additionalProperties"] is False
    assert set(strict["required"]) == set(strict["properties"])
    # Groq's strict mode does not list these keywords, so the model schemas must not need them.
    text = json.dumps(strict)
    for keyword in ("maxLength", "minLength", "pattern", "format", "default"):
        assert f'"{keyword}"' not in text


def test_draft_schema_only_allows_retrieved_chunk_ids() -> None:
    schema = draft_schema(["doc_p001_c001", "doc_p002_c001", "doc_p001_c001"])
    strict = json.dumps(to_strict_json_schema(schema))
    assert '"enum": ["doc_p001_c001", "doc_p002_c001"]' in strict
    assert '"const"' not in strict
    valid = DRAFT.model_dump(mode="json")
    valid["summary"]["chunk_ids"] = ["doc_p002_c001"]
    assert schema.model_validate(valid).summary.chunk_ids[0] == "doc_p002_c001"
    for bad_id in ("doc_p003_c001", "1", "doc_c001"):
        invalid = {**valid, "citations": [{"chunk_id": bad_id, "quote": "q"}]}
        with pytest.raises(ValidationError):
            schema.model_validate(invalid)


def test_draft_schema_without_passages_is_the_plain_schema() -> None:
    assert draft_schema([]) is GuidanceDraft


# --- Drafting ---


def test_draft_sends_passages_and_question(corpus: dict[str, Chunk]) -> None:
    fake = FakeCompletions(reply())
    chunk = corpus["who_chw_2011_p072_c001"]
    result = make(fake).draft("How much zinc?", [chunk])

    assert (result.value, result.input_tokens, result.output_tokens) == (DRAFT, 120, 30)
    call = fake.calls[0]
    assert call["model"] == "gpt-test"
    assert call["response_format"].__name__ == "GuidanceDraft"
    assert issubclass(call["response_format"], GuidanceDraft)
    assert type(result.value) is GuidanceDraft
    assert call["temperature"] == 0.0
    assert call["reasoning_effort"] is omit
    assert call["max_completion_tokens"] == 3000
    system, user = call["messages"]
    assert "Write everything in English, even if the question is in Hausa" in system["content"]
    assert "Do not add advice, first aid, reasons or reassurance" in system["content"]
    assert "A symptom in the question is not a danger" in system["content"]
    assert f'<passage chunk_id="{chunk.chunk_id}">' in user["content"]
    assert "[1]" not in user["content"]
    assert "page 70" in user["content"]
    assert "<question>\nHow much zinc?\n</question>" in user["content"]


def test_draft_without_passages_says_so() -> None:
    fake = FakeCompletions(reply())
    make(fake).draft("Anything?", [])
    assert "(no passages were found)" in fake.calls[0]["messages"][1]["content"]


def test_reasoning_effort_is_sent_with_temperature_when_set() -> None:
    fake = FakeCompletions(reply())
    make(fake, reasoning_effort="low").draft("q", [])
    assert fake.calls[0]["reasoning_effort"] == "low"
    assert fake.calls[0]["temperature"] == 0.0


def test_a_rejected_temperature_is_dropped_for_good() -> None:
    fake = FakeCompletions(bad_request("Unsupported parameter: 'temperature'"), reply(), reply())
    generator = make(fake)
    generator.draft("q", [])
    generator.draft("q", [])
    assert [call["temperature"] for call in fake.calls] == [0.0, omit, omit]


@pytest.mark.parametrize(
    "outcome",
    [
        bad_request("Invalid model"),
        APIConnectionError(request=REQUEST),
        reply(parsed=None),
        reply(refusal="I can't help with that."),
        schema_mismatch(),
    ],
)
def test_failures_raise_generation_error(outcome: object) -> None:
    with pytest.raises(GenerationError):
        make(FakeCompletions(outcome)).draft("q", [])


def test_missing_usage_counts_as_zero() -> None:
    result = make(FakeCompletions(reply(usage=False))).draft("q", [])
    assert (result.input_tokens, result.output_tokens) == (0, 0)


# --- Query translation ---


def test_normalize_query_returns_the_english_query() -> None:
    fake = FakeCompletions(reply(NormalizedQuery(english_query="  zinc dose for a 9 month old  ")))
    result = make(fake).normalize_query("nawa zan ba yaro dan wata tara zinc?")
    assert result.value == "zinc dose for a 9 month old"
    assert fake.calls[0]["response_format"] is NormalizedQuery
    assert (
        "<question>\nnawa zan ba yaro dan wata tara zinc?\n</question>"
        in (fake.calls[0]["messages"][1]["content"])
    )


def test_an_empty_translation_is_an_error() -> None:
    with pytest.raises(GenerationError, match="empty"):
        make(FakeCompletions(reply(NormalizedQuery(english_query=" ")))).normalize_query("q")


# --- Answer translation ---


def test_translate_sends_numbered_statements_and_the_glossary() -> None:
    fake = FakeCompletions(reply(TranslatedStatements(translations=["A ba da zinc.", "Zawo."])))
    result = make(fake).translate(["Give zinc.", "Diarrhoea."], "ha")

    assert result.value == ["A ba da zinc.", "Zawo."]
    assert (result.input_tokens, result.output_tokens) == (120, 30)
    call = fake.calls[0]
    assert call["response_format"] is TranslatedStatements
    system, user = call["messages"]
    assert "into Hausa" in system["content"]
    assert '"zawo" for diarrhoea' in system["content"]
    assert user["content"] == (
        '<statement n="1">Give zinc.</statement>\n<statement n="2">Diarrhoea.</statement>'
    )


def test_a_translation_with_the_wrong_count_is_an_error() -> None:
    fake = FakeCompletions(reply(TranslatedStatements(translations=["A ba da zinc."])))
    with pytest.raises(GenerationError, match="Expected 2 translations, got 1"):
        make(fake).translate(["Give zinc.", "Diarrhoea."], "ha")


# --- Telemetry through the provider ---


def test_each_stage_reports_its_model_call() -> None:
    fake = FakeCompletions(reply(NormalizedQuery(english_query="zinc dose")))
    result = make(fake, reasoning_effort="low").normalize_query("nawa zinc?")
    assert result.call is not None
    assert (result.call.stage, result.call.provider, result.call.model) == (
        "normalize",
        "openai_compat",
        "gpt-test",
    )
    assert (result.call.effort, result.call.stop_reason, result.call.error) == ("low", "stop", None)
    assert (result.call.input_tokens, result.call.output_tokens) == (120, 30)


def test_a_failed_call_keeps_its_telemetry() -> None:
    from app.services.llm import MockLLMProvider, SchemaEnforcementError, TokenUsage

    error = SchemaEnforcementError("no match", failures=2, attempts=2, usage=TokenUsage(900, 40))
    provider = MockLLMProvider([error], provider_name="anthropic", model_name="claude-x")
    with pytest.raises(GenerationError, match="no match") as caught:
        GuidanceGenerator(provider).draft("q", [])
    call = caught.value.call
    assert call is not None
    assert (call.stage, call.error, call.provider, call.model) == (
        "draft",
        "schema",
        "anthropic",
        "claude-x",
    )
    assert (call.schema_enforcement_failures, call.attempts, call.input_tokens) == (2, 2, 900)


def test_an_unusable_reply_still_reports_the_call() -> None:
    fake = FakeCompletions(reply(NormalizedQuery(english_query=" ")))
    with pytest.raises(GenerationError, match="empty") as caught:
        make(fake).normalize_query("q")
    assert caught.value.call is not None and caught.value.call.stop_reason == "stop"
