"""The end-to-end question flow: ASR, safety, retrieval, generation, verification, telemetry.

Order matters. Red flags are found first, on the raw question, so no later refusal can hide an
emergency. Personal details are scrubbed before the model sees the text. Answers are drafted
in English and checked by ``verifier.check_draft``; for Hausa, only the statements that passed
are translated, and ``verifier.localize`` checks the translation. Every answer then goes
through ``verifier.assemble``, and every early exit through ``verifier.build_refusal``, so the
safety overrides always apply.

In agent mode (``mode="agent"``), a bounded tool-using agent replaces the fixed
retrieve-then-draft step. Everything around it stays the same: the safety checks before it,
the Hausa translation and checks after it, and ``assemble`` with every override. Urgent
measurements the agent's threshold tool finds count as danger signs.
"""

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import OpenAI
from pydantic import BaseModel, ConfigDict

from app.config import PROCESSED_DIR, ASRProviderName, Settings
from app.schemas.agent import AgentTrace, AnswerMode
from app.schemas.clinical import (
    ClinicalGuidancePayload,
    GuidanceDraft,
    ResponseLanguage,
    ResponseStatus,
    SafetyFlag,
)
from app.schemas.corpus import Chunk, RetrievalResult
from app.schemas.telemetry import ModelCall
from app.services.agent import AgentConfig, ClinicalAgent
from app.services.asr.base import ASRError, ASRProvider, ASRUnavailableError, TranscriptionResult
from app.services.asr.mms_kenlm import MMSKenLMProvider
from app.services.asr.mock_asr import MockASRProvider
from app.services.asr.whisper_asr import WhisperASRProvider
from app.services.embeddings import load_local_embedder
from app.services.generator import (
    Completion,
    DetectedLanguage,
    GenerationError,
    GuidanceGenerator,
    detect_language,
    response_language,
)
from app.services.llm import (
    LLMProvider,
    ToolCallingProvider,
    build_llm_provider,
    build_tool_provider,
)
from app.services.messages import Message, text
from app.services.retrieval import CorpusIndex, HybridRetriever
from app.services.safety import detect_prompt_injection, detect_red_flags, scrub_pii
from app.services.tools import ClinicalToolRegistry
from app.services.verifier import (
    CheckedDraft,
    VerificationResult,
    assemble,
    build_language_refusal,
    build_refusal,
    check_draft,
    localize,
)

MAX_QUESTION_CHARS = 1000
_REDACTION = re.compile(r"\[REDACTED_[A-Z]+\]")
# Groq bills every transcription as at least 10 seconds.
MIN_BILLED_AUDIO_SECONDS = 10.0


class InvalidQuestionError(ValueError):
    """The question is empty or too long. The message is safe to show to the user."""


class AgentModeDisabledError(RuntimeError):
    """Agent mode was requested but is not enabled on this server."""


class Retriever(Protocol):
    def search(self, query: str) -> RetrievalResult: ...


class Generator(Protocol):
    def normalize_query(self, question: str) -> Completion[str]: ...

    def draft(self, question: str, chunks: Sequence[Chunk]) -> Completion[GuidanceDraft]: ...

    def translate(
        self, statements: Sequence[str], language: ResponseLanguage
    ) -> Completion[list[str]]: ...


class StageTimings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asr_ms: int | None
    safety_ms: int
    retrieval_ms: int
    generation_ms: int
    verification_ms: int
    total_ms: int


class CostEstimate(BaseModel):
    """What the turn would cost at the configured list prices (the free tier costs nothing)."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: int
    output_tokens: int
    billed_audio_seconds: float
    usd: float


@dataclass(frozen=True)
class Prices:
    """Speech recognition price. Model calls carry their own cost (``app.services.llm``)."""

    asr_usd_per_hour: float

    @classmethod
    def from_settings(cls, settings: Settings) -> "Prices":
        return cls(settings.asr_usd_per_hour)

    def estimate(
        self, input_tokens: int, output_tokens: int, model_usd: float, audio_seconds: float
    ) -> CostEstimate:
        usd = model_usd + audio_seconds * self.asr_usd_per_hour / 3600
        return CostEstimate(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            billed_audio_seconds=audio_seconds,
            usd=round(usd, 6),
        )


@dataclass(frozen=True)
class PipelineResult:
    guidance: ClinicalGuidancePayload
    question: str
    """The question with personal details removed. Safe to log."""
    detected_language: DetectedLanguage
    red_flags: list[str]
    prompt_injection: SafetyFlag
    pii_redactions: list[str]
    search_query: str | None
    retrieval: RetrievalResult | None
    verification: VerificationResult | None
    generation_error: str | None
    transcription: TranscriptionResult | None
    asr_notice: str | None
    timings: StageTimings
    cost: CostEstimate
    model_calls: list[ModelCall] = field(default_factory=list)
    """Every model call the answer made, failed ones included, in order."""
    mode: AnswerMode = "pipeline"
    agent_trace: AgentTrace | None = None


class _Stopwatch:
    def __init__(self, clock: Callable[[], float]) -> None:
        self._clock = clock
        self._start = clock()
        self._mark = self._start

    def lap(self) -> int:
        now = self._clock()
        elapsed, self._mark = now - self._mark, now
        return round(elapsed * 1000)

    def total(self) -> int:
        return round((self._clock() - self._start) * 1000)


class ClinicalPipeline:
    def __init__(
        self,
        *,
        retriever: Retriever,
        generator: Generator,
        asr_providers: Mapping[ASRProviderName, ASRProvider],
        default_asr: ASRProviderName,
        prices: Prices,
        agent: ClinicalAgent | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if default_asr not in asr_providers:
            raise ValueError(f"No ASR provider named {default_asr!r}")
        self._retriever = retriever
        self._generator = generator
        self._asr = dict(asr_providers)
        self._default_asr = default_asr
        self._prices = prices
        self._agent = agent
        self._clock = clock

    @property
    def agent_enabled(self) -> bool:
        return self._agent is not None

    def _check_mode(self, mode: AnswerMode) -> None:
        if mode == "agent" and self._agent is None:
            raise AgentModeDisabledError("Agent mode is not enabled on this server.")

    def asr_status(self) -> dict[ASRProviderName, bool]:
        """Which speech recognisers are ready, for the health check."""
        return {name: provider.is_available() for name, provider in self._asr.items()}

    def answer_text(
        self,
        question: str,
        language_hint: ResponseLanguage | None = None,
        mode: AnswerMode = "pipeline",
    ) -> PipelineResult:
        self._check_mode(mode)
        return self._answer(
            question, language_hint, _Stopwatch(self._clock), None, None, None, mode
        )

    def answer_voice(
        self,
        audio: bytes,
        *,
        filename: str,
        language_hint: ResponseLanguage | None = None,
        asr_provider: ASRProviderName | None = None,
        mode: AnswerMode = "pipeline",
    ) -> PipelineResult:
        """Transcribe in memory, then answer. Raises ``ASRError`` if nothing usable was heard."""
        self._check_mode(mode)
        watch = _Stopwatch(self._clock)
        transcription, notice = self._transcribe(audio, filename, language_hint, asr_provider)
        asr_ms = watch.lap()
        if not transcription.text:
            raise ASRError(transcription.confidence_warning or "No speech was recognised.")
        return self._answer(
            transcription.text, language_hint, watch, transcription, notice, asr_ms, mode
        )

    def _transcribe(
        self,
        audio: bytes,
        filename: str,
        language_hint: ResponseLanguage | None,
        requested: ASRProviderName | None,
    ) -> tuple[TranscriptionResult, str | None]:
        name = requested or self._default_asr
        provider = self._asr.get(name)
        if provider is None:
            raise ASRError(f"Unknown speech recogniser {name!r}.")
        fallback = self._asr[self._default_asr]
        notice_language: ResponseLanguage = language_hint or "en"
        if not provider.is_available() and provider is not fallback:
            notice = text(Message.ASR_FALLBACK, notice_language)
            return fallback.transcribe(
                audio, filename=filename, language_hint=language_hint
            ), notice
        try:
            return provider.transcribe(audio, filename=filename, language_hint=language_hint), None
        except ASRUnavailableError:
            if provider is fallback:
                raise
            notice = text(Message.ASR_FALLBACK, notice_language)
            return fallback.transcribe(
                audio, filename=filename, language_hint=language_hint
            ), notice

    def _answer(
        self,
        question: str,
        language_hint: ResponseLanguage | None,
        watch: _Stopwatch,
        transcription: TranscriptionResult | None,
        asr_notice: str | None,
        asr_ms: int | None,
        mode: AnswerMode = "pipeline",
    ) -> PipelineResult:
        question = question.strip()
        if not question:
            raise InvalidQuestionError("The question is empty.")
        if len(question) > MAX_QUESTION_CHARS:
            raise InvalidQuestionError(f"Questions are limited to {MAX_QUESTION_CHARS} characters.")

        # 1. Safety first, on the raw text, then scrub before anything else sees it.
        red_flags = detect_red_flags(question)
        injection = detect_prompt_injection(question)
        scrubbed, redactions = scrub_pii(question)
        detected = detect_language(scrubbed)
        language = response_language(detected, language_hint)
        safety_ms = watch.lap()

        calls: list[ModelCall] = []
        input_tokens = output_tokens = 0

        def spend(completion: Completion[Any]) -> None:
            nonlocal input_tokens, output_tokens
            input_tokens += completion.input_tokens
            output_tokens += completion.output_tokens
            if completion.call is not None:
                calls.append(completion.call)

        search_query: str | None = None
        agent_trace: AgentTrace | None = None
        retrieval: RetrievalResult | None = None
        verification: VerificationResult | None = None
        generation_error: str | None = None
        retrieval_ms = generation_ms = verification_ms = 0

        if language is None:
            guidance = build_language_refusal(red_flags)
        elif injection.flagged:
            guidance = build_refusal(ResponseStatus.REFUSED_SAFETY_POLICY, language, red_flags)
        else:
            try:
                # 2. Search in English, because the manuals are in English. Redaction markers
                # are noise to the search, so they are left out of the query.
                search_query = " ".join(_REDACTION.sub(" ", scrubbed).split())
                if detected == "ha":
                    translation = self._generator.normalize_query(search_query)
                    spend(translation)
                    search_query = translation.value
                    generation_ms += watch.lap()
                checked: CheckedDraft | None = None
                if mode == "agent" and self._agent is not None:
                    # 3a. The agent searches, checks thresholds and drafts with its tools; its
                    # submission is checked against the passages its tools returned.
                    outcome = self._agent.run(
                        question=scrubbed, english_query=search_query if detected == "ha" else None
                    )
                    calls.extend(outcome.model_calls)
                    input_tokens += outcome.usage.input_tokens
                    output_tokens += outcome.usage.output_tokens
                    agent_trace = outcome.trace
                    generation_ms += watch.lap()
                    # Urgent measurements count as danger signs, after those in the question.
                    red_flags = red_flags + [
                        flag for flag in outcome.urgent_flags if flag not in red_flags
                    ]
                    checked = outcome.checked
                    if checked is None:
                        generation_error = outcome.error
                        message = outcome.refusal_message
                        guidance = build_refusal(
                            outcome.refusal_status,
                            language,
                            red_flags,
                            message=text(message, language) if message else None,
                        )
                else:
                    retrieval = self._retriever.search(search_query)
                    retrieval_ms = watch.lap()
                    if retrieval.low_retrieval_confidence:
                        guidance = build_refusal(
                            ResponseStatus.REFUSED_OUT_OF_SCOPE, language, red_flags
                        )
                    else:
                        # 3. Draft in English from the passages, then check every claim.
                        chunks = [found.chunk for found in retrieval.chunks]
                        draft = self._generator.draft(scrubbed, chunks)
                        spend(draft)
                        generation_ms += watch.lap()
                        checked = check_draft(draft.value, chunks, question=scrubbed)
                        verification_ms += watch.lap()
                if checked is not None:
                    # 4. Translate only what passed, and check the translation too.
                    statements = checked.statements()
                    if language != "en" and statements:
                        translated = self._generator.translate(statements, language)
                        spend(translated)
                        generation_ms += watch.lap()
                        checked = localize(checked, translated.value)
                    verification = assemble(checked, language=language, red_flags=red_flags)
                    guidance = verification.guidance
                    verification_ms += watch.lap()
            except GenerationError as error:
                # Fail closed: no answer, but danger signs still make it an emergency. A model
                # refusal or a schema failure ends here too, never in another model's answer.
                generation_error = str(error)
                if error.call is not None:
                    calls.append(error.call)
                    input_tokens += error.call.input_tokens
                    output_tokens += error.call.output_tokens
                generation_ms += watch.lap()
                guidance = build_refusal(
                    ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE,
                    language,
                    red_flags,
                    message=text(Message.SERVICE_UNAVAILABLE, language),
                )

        audio_seconds = 0.0
        if transcription is not None and transcription.provider == "whisper":
            audio_seconds = max(transcription.duration_seconds or 0.0, MIN_BILLED_AUDIO_SECONDS)
        timings = StageTimings(
            asr_ms=asr_ms,
            safety_ms=safety_ms,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            verification_ms=verification_ms,
            total_ms=watch.total(),
        )
        return PipelineResult(
            guidance=guidance,
            question=scrubbed,
            detected_language=detected,
            red_flags=red_flags,
            prompt_injection=injection,
            pii_redactions=redactions,
            search_query=search_query,
            retrieval=retrieval,
            verification=verification,
            generation_error=generation_error,
            transcription=transcription,
            asr_notice=asr_notice,
            timings=timings,
            cost=self._prices.estimate(
                input_tokens, output_tokens, sum(c.cost_usd for c in calls), audio_seconds
            ),
            model_calls=calls,
            mode=mode,
            agent_trace=agent_trace,
        )


def create_pipeline(
    settings: Settings,
    index: CorpusIndex | None = None,
    *,
    max_retries: int = 3,
    llm: LLMProvider | None = None,
    agent_llm: ToolCallingProvider | None = None,
    agent_config: AgentConfig | None = None,
) -> ClinicalPipeline:
    """Build the pipeline from settings: the index on disk, the local model, the remote API."""
    if settings.inference_api_key is None:
        raise RuntimeError("Set INFERENCE_API_KEY in .env (see .env.example)")
    client = OpenAI(
        api_key=settings.inference_api_key.get_secret_value(),
        base_url=str(settings.inference_base_url),
        # The SDK backs off exponentially on 429 and 5xx. The eval runner turns this off and
        # waits itself, so waiting is not counted as latency.
        max_retries=max_retries,
        timeout=60.0,
    )
    index = index or CorpusIndex.load(PROCESSED_DIR)
    retriever = HybridRetriever(
        index,
        load_local_embedder(settings.embedding_model, settings.model_cache_dir),
        min_dense_score=settings.min_retrieval_score,
        min_lexical_coverage=settings.min_lexical_coverage,
    )
    # Answers come from LLM_PROVIDER (Groq unless set), unless a provider is passed in. Speech
    # recognition always uses the OpenAI-compatible service.
    generator = GuidanceGenerator(
        llm or build_llm_provider(settings, max_retries=max_retries, openai_client=client)
    )
    mms_url = str(settings.mms_asr_endpoint_url) if settings.mms_asr_endpoint_url else None
    providers: dict[ASRProviderName, ASRProvider] = {
        "whisper": WhisperASRProvider(client, settings.asr_model),
        "mms_kenlm": MMSKenLMProvider(mms_url),
    }
    if settings.asr_provider == "mock":  # only when asked for: it treats uploads as text
        providers["mock"] = MockASRProvider()
    default: ASRProviderName = settings.asr_provider
    if not providers[default].is_available():
        default = "whisper"
    # Agent mode only if enabled (or a provider is passed in, as the eval runner does). Its
    # provider comes from AGENT_* settings, falling back to the answer provider's.
    agent = None
    if settings.enable_agent_mode or agent_llm is not None:
        agent = ClinicalAgent(
            agent_llm
            or build_tool_provider(settings, max_retries=max_retries, openai_client=client),
            ClinicalToolRegistry(retriever, index.chunks),
            agent_config or AgentConfig.from_settings(settings),
        )
    return ClinicalPipeline(
        retriever=retriever,
        generator=generator,
        asr_providers=providers,
        default_asr=default,
        prices=Prices.from_settings(settings),
        agent=agent,
    )
