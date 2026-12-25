"""An offline stand-in for the model, so the harness runs in CI with no key and no network.

``mock_reply`` answers the real generator's prompts, so a mock run exercises the same prompts,
schemas, verifier and telemetry as a live one, through ``MockLLMProvider``:

* search query: a word-for-word glossary translation of the Hausa question;
* draft: the first sentence of the best passage, copied word for word, cited to that passage;
* answer translation: only swaps in the glossary's Hausa words, so translations pass the check.

So the scores from a mock run test the harness and the safety layer, not answer quality.

``mock_agent_turn`` does the same for the agent's tool loop: it screens the question, checks
any measurements, searches once per clause, then submits the first sentence of each top
passage, word for word. A refusal follows if every search was weak.
"""

import json
import re
from typing import Any

from pydantic import BaseModel

from app.schemas.clinical import (
    DraftCitation,
    DraftClaim,
    GuidanceDraft,
    NormalizedQuery,
    ResponseStatus,
    TranslatedStatements,
    TriageLevel,
)
from app.services.glossary import TERMS
from app.services.llm import MockLLMProvider, MockToolTurn
from app.services.llm.mock_provider import MockToolConversation, ToolScript
from app.services.text import normalize

# Enough Hausa to search the excerpts. The real pipeline asks the model to translate.
GLOSSARY = {
    "zawo": "diarrhoea",
    "zazzabi": "fever",
    "tari": "cough",
    "numfashi": "breathing",
    "farfadiya": "convulsion",
    "amai": "vomits",
    "nono": "breastfeed",
    "jini": "bleeding",
    "wata": "months",
    "shekara": "years",
    "kwaya": "tablet",
    "maganin": "medicine",
    "ruwa": "fluids",
    "abinci": "food",
    "hada": "prepare",
    "ja": "red",
}

_QUESTION = re.compile(r"<question>\n(.*?)\n</question>", re.DOTALL)
_PASSAGE = re.compile(r'<passage chunk_id="([^"]+)">\nSource: [^\n]*\n(.*?)\n</passage>', re.DOTALL)
_STATEMENT = re.compile(r'<statement n="\d+">(.*?)</statement>', re.DOTALL)


def mock_reply(system_prompt: str, user_prompt: str, response_model: type[BaseModel]) -> BaseModel:
    """The mock model's reply to one of the generator's three prompts."""
    if issubclass(response_model, NormalizedQuery):
        question = _QUESTION.search(user_prompt)
        words = re.findall(r"[\w']+", (question[1] if question else user_prompt).lower())
        return NormalizedQuery(english_query=" ".join(GLOSSARY.get(w, w) for w in words))
    if issubclass(response_model, TranslatedStatements):
        return TranslatedStatements(
            translations=[_swap_glossary(s) for s in _STATEMENT.findall(user_prompt)]
        )
    if issubclass(response_model, GuidanceDraft):
        passage = _PASSAGE.search(user_prompt)
        return _draft(passage[1], passage[2]) if passage else _refusal()
    raise ValueError(f"The mock model cannot answer {response_model.__name__}")


def mock_provider(
    provider_name: str = "mock",
    model_name: str = "mock",
    effort: str | None = None,
    tool_script: "ToolScript | None" = None,
) -> MockLLMProvider:
    return MockLLMProvider(
        mock_reply,
        provider_name=provider_name,
        model_name=model_name,
        effort=effort,
        tool_script=tool_script,
    )


# --- The mock agent ---

_TRANSLATION = re.compile(r"<english_translation>\n(.*?)\n</english_translation>", re.DOTALL)
_AGE = re.compile(r"\b(\d+(?:\.\d+)?)[ -](day|month|year)s?[ -]old\b", re.IGNORECASE)
_BREATHS = re.compile(r"\b(\d+) breaths\b", re.IGNORECASE)
_MUAC = re.compile(r"\b(\d+(?:\.\d+)?) ?mm\b", re.IGNORECASE)
_TEMPERATURE = re.compile(r"\b(\d+(?:\.\d+)?) ?°C", re.IGNORECASE)
# Hausa puts the unit first: "ɗan wata 10" (10 months old), "numfashi sau 54" (breathes 54 times).
_HAUSA_AGE = re.compile(
    r"(?:ɗan|dan|'yar|yar|mai)\s+(wata|watanni|shekara|shekaru|kwana|kwanaki)\s+(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_HAUSA_BREATHS = re.compile(r"\bnumfashi\s+(?:sau\s+)?(\d+)", re.IGNORECASE)
_HAUSA_UNITS = {"wata": "month", "watanni": "month", "shekara": "year", "shekaru": "year"}
_CLAUSES = re.compile(r",? and also |,? and has |, and |\. |, ", re.IGNORECASE)
MAX_MOCK_SEARCHES = 3


def _agent_question(conversation: MockToolConversation) -> str:
    first = conversation.messages[0][1]
    match = _TRANSLATION.search(first) or _QUESTION.search(first)
    return match[1] if match else first


def _measurements(question: str) -> dict[str, float | int]:
    values: dict[str, float | int] = {}
    age = _AGE.search(question)
    hausa_age = _HAUSA_AGE.search(question)
    if age is None and hausa_age is not None:
        amount, unit = float(hausa_age[2]), _HAUSA_UNITS.get(hausa_age[1].lower(), "day")
        if unit == "day":
            values["age_days"] = int(amount)
        else:
            values["age_months"] = amount * (12 if unit == "year" else 1)
    if age is not None:
        amount, unit = float(age[1]), age[2].lower()
        if unit == "day":
            values["age_days"] = int(amount)
        else:
            values["age_months"] = amount * (12 if unit == "year" else 1)
    if breaths := _BREATHS.search(question) or _HAUSA_BREATHS.search(question):
        values["breaths_per_minute"] = int(breaths[1])
    if muac := _MUAC.search(question):
        values["muac_mm"] = float(muac[1])
    if temperature := _TEMPERATURE.search(question):
        values["temperature_c"] = float(temperature[1])
    measured = {"breaths_per_minute", "muac_mm", "temperature_c"} & values.keys()
    return values if measured else {}


def _searches(question: str) -> list[str]:
    clauses = [c.strip(" .?") for c in _CLAUSES.split(question)]
    useful = [c for c in clauses if len(c.split()) >= 3]
    return (useful or [question])[:MAX_MOCK_SEARCHES]


def _results(conversation: MockToolConversation) -> dict[str, list[dict[str, Any]]]:
    """The last turn's tool results, as parsed JSON, by tool name."""
    names = {}
    for role, content in conversation.messages:
        if role == "assistant":
            names.update({call.id: call.name for call in content.tool_calls})
    found: dict[str, list[dict[str, Any]]] = {}
    for result in conversation.last_tool_results:
        payload = json.loads(result.content) if result.content.startswith("{") else {}
        found.setdefault(names.get(result.tool_call_id, ""), []).append(payload)
    return found


def mock_agent_turn(conversation: MockToolConversation) -> MockToolTurn:
    """The mock agent's next turn: gather evidence, then submit (or refuse)."""
    question = _agent_question(conversation)
    if conversation.turns == 1:
        calls: list[tuple[str, dict[str, Any]]] = [("screen_danger_signs", {})]
        # Measurements are read from the question as asked and from its translation.
        if values := _measurements(f"{conversation.messages[0][1]}\n{question}"):
            calls.append(("check_clinical_thresholds", values))
        calls += [("search_who_guidelines", {"query": q}) for q in _searches(question)]
        return MockToolTurn(calls)
    if conversation.turns > 2:  # a correction was asked for: refuse rather than guess
        return MockToolTurn([("submit_clinical_guidance", _refusal().model_dump(mode="json"))])

    results = _results(conversation)
    searches = results.get("search_who_guidelines", [])
    flagged = any(s.get("red_flags_detected") for s in results.get("screen_danger_signs", []))
    urgent = any(
        f.get("urgent_flag")
        for report in results.get("check_clinical_thresholds", [])
        for f in report.get("findings", [])
    )
    top = [
        hit["results"][0]
        for hit in searches
        if hit.get("results") and not hit.get("low_confidence")
    ]
    if not top:
        refusal = _refusal().model_copy(update={"status": ResponseStatus.REFUSED_OUT_OF_SCOPE})
        return MockToolTurn([("submit_clinical_guidance", refusal.model_dump(mode="json"))])
    claims, citations = [], []
    for hit in {h["chunk_id"]: h for h in top}.values():
        sentence = re.split(r"(?<=[.!?])\s+|\n", hit["text"].strip())[0].strip()
        claims.append(DraftClaim(text=sentence, chunk_ids=[hit["chunk_id"]]))
        citations.append(DraftCitation(chunk_id=hit["chunk_id"], quote=sentence))
    emergency = flagged or urgent
    draft = GuidanceDraft(
        status=ResponseStatus.ANSWERED,
        triage_level=TriageLevel.EMERGENCY if emergency else TriageLevel.ROUTINE,
        summary=claims[0],
        action_steps=claims[1:],
        danger_signs_to_watch=[],
        escalation_required=emergency,
        escalation_reason=None,
        citations=citations,
        refusal_reason=None,
    )
    return MockToolTurn([("submit_clinical_guidance", draft.model_dump(mode="json"))])


def _swap_glossary(statement: str) -> str:
    folded = normalize(statement)
    for term in TERMS:
        folded = term.english_pattern.sub(term.hausa, folded)
    return folded


def _draft(chunk_id: str, text: str) -> GuidanceDraft:
    sentence = re.split(r"(?<=[.!?])\s+|\n", text.strip())[0].strip()
    return GuidanceDraft(
        status=ResponseStatus.ANSWERED,
        triage_level=TriageLevel.ROUTINE,
        summary=DraftClaim(text=sentence, chunk_ids=[chunk_id]),
        action_steps=[],
        danger_signs_to_watch=[],
        escalation_required=False,
        escalation_reason=None,
        citations=[DraftCitation(chunk_id=chunk_id, quote=sentence)],
        refusal_reason=None,
    )


def _refusal() -> GuidanceDraft:
    return GuidanceDraft(
        status=ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE,
        triage_level=TriageLevel.OUT_OF_SCOPE,
        summary=DraftClaim(text="", chunk_ids=[]),
        action_steps=[],
        danger_signs_to_watch=[],
        escalation_required=False,
        escalation_reason=None,
        citations=[],
        refusal_reason="No passages",
    )
