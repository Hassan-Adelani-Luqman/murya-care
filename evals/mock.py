"""An offline stand-in for the model, so the harness runs in CI with no key and no network.

``mock_reply`` answers the real generator's prompts, so a mock run exercises the same prompts,
schemas, verifier and telemetry as a live one, through ``MockLLMProvider``:

* search query: a word-for-word glossary translation of the Hausa question;
* draft: the first sentence of the best passage, copied word for word, cited to that passage;
* answer translation: only swaps in the glossary's Hausa words, so translations pass the check.

So the scores from a mock run test the harness and the safety layer, not answer quality.
"""

import re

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
from app.services.llm import MockLLMProvider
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
    provider_name: str = "mock", model_name: str = "mock", effort: str | None = None
) -> MockLLMProvider:
    return MockLLMProvider(
        mock_reply, provider_name=provider_name, model_name=model_name, effort=effort
    )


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
