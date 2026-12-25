"""Fakes shared by the pipeline and API tests: a scripted model client and answer drafts."""

from itertools import count
from types import SimpleNamespace
from typing import Any, cast

import httpx2 as httpx
from openai import OpenAI

from app.config import ASRProviderName
from app.schemas.clinical import (
    DraftCitation,
    DraftClaim,
    GuidanceDraft,
    ResponseStatus,
    TriageLevel,
)
from app.services.agent import ClinicalAgent
from app.services.asr.base import ASRProvider
from app.services.asr.mock_asr import MockASRProvider
from app.services.embeddings import HashEmbedder
from app.services.generator import GuidanceGenerator
from app.services.llm import LLMProvider, OpenAICompatProvider
from app.services.llm.pricing import Rates
from app.services.pipeline import ClinicalPipeline, Prices
from app.services.retrieval import CorpusIndex, HybridRetriever

ZINC = "who_chw_2011_p072_c001"
DANGER = "who_chw_2011_p041_c001"
ZINC_QUOTE = "Give zinc supplement. Give 1 dose daily for 10 days:"
REQUEST = httpx.Request("POST", "https://api.example.org/v1/chat/completions")
PRICES = Prices(asr_usd_per_hour=3.6)
# "model-x" is not in the price table, so calls use these prices (per million tokens).
MODEL_RATES = Rates(input=1.0, output=2.0)


def reply(parsed: object) -> Any:
    message = SimpleNamespace(parsed=parsed, refusal=None)
    usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=200)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=usage
    )


class FakeCompletions:
    """Plays back scripted model replies and records what the model was sent."""

    def __init__(self, *outcomes: object) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return reply(outcome)

    def sent_text(self) -> str:
        return "\n".join(m["content"] for call in self.calls for m in call["messages"])


def draft(
    summary: str,
    steps: list[str],
    chunk_id: str,
    quote: str,
    *,
    triage: TriageLevel = TriageLevel.ROUTINE,
    status: ResponseStatus = ResponseStatus.ANSWERED,
) -> GuidanceDraft:
    return GuidanceDraft(
        status=status,
        triage_level=triage,
        summary=DraftClaim(text=summary, chunk_ids=[chunk_id]),
        action_steps=[DraftClaim(text=step, chunk_ids=[chunk_id]) for step in steps],
        danger_signs_to_watch=[],
        escalation_required=triage is TriageLevel.EMERGENCY,
        escalation_reason=None,
        citations=[DraftCitation(chunk_id=chunk_id, quote=quote)],
        refusal_reason=None,
    )


ZINC_DRAFT = draft(
    "A 4 month old needs zinc once a day for 10 days.",
    ["Give ½ tablet daily for 10 days."],
    ZINC,
    ZINC_QUOTE,
)


def make_pipeline(
    index: CorpusIndex,
    fake: FakeCompletions,
    *,
    min_dense_score: float = 0.32,
    mms_kenlm: ASRProvider | None = None,
    llm: LLMProvider | None = None,
    agent: ClinicalAgent | None = None,
) -> ClinicalPipeline:
    client = cast(OpenAI, SimpleNamespace(chat=SimpleNamespace(completions=fake)))
    ticks = count()
    providers: dict[ASRProviderName, ASRProvider] = {"mock": MockASRProvider()}
    if mms_kenlm is not None:
        providers["mms_kenlm"] = mms_kenlm
    return ClinicalPipeline(
        # The hash embedder's own calibrated threshold, as in test_retrieval.py.
        retriever=HybridRetriever(
            index, HashEmbedder(), min_dense_score=min_dense_score, min_lexical_coverage=0.3
        ),
        generator=GuidanceGenerator(
            llm or OpenAICompatProvider(client, "model-x", effort="low", default_rates=MODEL_RATES)
        ),
        asr_providers=providers,
        default_asr="mock",
        prices=PRICES,
        agent=agent,
        clock=lambda: next(ticks) / 1000,  # each reading is 1 ms later
    )
