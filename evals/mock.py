"""An offline stand-in for the model, so the harness runs in CI with no key and no network.

It answers with the first sentence of the best passage, copied word for word, so the scores
from a mock run test the harness and the safety layer, not answer quality. Its "translation"
only swaps in the glossary's Hausa words, so translated answers pass the translation check.
"""

import re
from collections.abc import Sequence

from app.schemas.clinical import (
    DraftCitation,
    DraftClaim,
    GuidanceDraft,
    ResponseLanguage,
    ResponseStatus,
    TriageLevel,
)
from app.schemas.corpus import Chunk
from app.services.generator import Completion
from app.services.glossary import TERMS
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


class MockGenerator:
    def normalize_query(self, question: str) -> Completion[str]:
        words = re.findall(r"[\w']+", question.lower())
        return Completion(" ".join(GLOSSARY.get(w, w) for w in words), 0, 0)

    def draft(self, question: str, chunks: Sequence[Chunk]) -> Completion[GuidanceDraft]:
        if not chunks:
            return Completion(_refusal(), 0, 0)
        best = chunks[0]
        sentence = re.split(r"(?<=[.!?])\s+|\n", best.text.strip())[0].strip()
        claim = DraftClaim(text=sentence, chunk_ids=[best.chunk_id])
        draft = GuidanceDraft(
            status=ResponseStatus.ANSWERED,
            triage_level=TriageLevel.ROUTINE,
            summary=claim,
            action_steps=[],
            danger_signs_to_watch=[],
            escalation_required=False,
            escalation_reason=None,
            citations=[DraftCitation(chunk_id=best.chunk_id, quote=sentence)],
            refusal_reason=None,
        )
        return Completion(draft, 0, 0)

    def translate(
        self, statements: Sequence[str], language: ResponseLanguage
    ) -> Completion[list[str]]:
        translated = []
        for statement in statements:
            folded = normalize(statement)
            for term in TERMS:
                folded = term.english_pattern.sub(term.hausa, folded)
            translated.append(folded)
        return Completion(translated, 0, 0)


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
