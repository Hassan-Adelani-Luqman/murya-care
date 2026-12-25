"""/api/v1/query/text, /api/v1/query/voice and /api/v1/tts."""

import logging
from pathlib import PurePath
from typing import Annotated, cast, get_args

from fastapi import APIRouter, Depends, Request, Response
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.exc import SQLAlchemyError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from app.config import ASRProviderName
from app.dependencies import Services, get_services
from app.errors import ApiError
from app.limits import check_agent_limit, limiter, write_limit
from app.schemas.agent import AnswerMode
from app.schemas.api import (
    QueryResponse,
    RetrievalTelemetry,
    Telemetry,
    TextQueryRequest,
    TTSRequest,
    VerificationEventOut,
    VerificationTelemetry,
    VoiceQueryResponse,
)
from app.schemas.clinical import ResponseLanguage
from app.services.asr.base import ALLOWED_AUDIO_EXTENSIONS, MAX_AUDIO_BYTES
from app.services.audit import Channel, new_id
from app.services.pipeline import ClinicalPipeline, PipelineResult
from app.services.tts import ATTRIBUTION

router = APIRouter(prefix="/api/v1", tags=["query"])
logger = logging.getLogger(__name__)
ServicesDep = Annotated[Services, Depends(get_services)]

# What browsers send for recordings, and the file extension the recogniser expects.
AUDIO_TYPES = {
    "audio/webm": "webm",
    "video/webm": "webm",
    "audio/ogg": "ogg",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mp4": "mp4",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/wav": "wav",
    "audio/wave": "wav",
    "audio/x-wav": "wav",
}
_LANGUAGES: tuple[str, ...] = get_args(ResponseLanguage)
_ASR_PROVIDERS: tuple[str, ...] = get_args(ASRProviderName)
_MODES: tuple[str, ...] = get_args(AnswerMode)


def _allow_mode(request: Request, pipeline: ClinicalPipeline, mode: AnswerMode) -> None:
    if mode != "agent":
        return
    if not pipeline.agent_enabled:
        raise ApiError(
            400,
            "agent_mode_disabled",
            "Agent mode is not enabled on this server. Use the standard mode.",
        )
    check_agent_limit(request)


def _record(
    services: Services, result: PipelineResult, channel: Channel, session_id: str | None
) -> str:
    try:
        return services.audit.record_query(result, channel=channel, session_id=session_id)
    except SQLAlchemyError:
        # The answer matters more than the log. Only the error type is logged, never text.
        logger.exception("Could not write the audit record")
        return new_id()


def _telemetry(result: PipelineResult) -> Telemetry:
    retrieval, verification = result.retrieval, result.verification
    return Telemetry(
        timings=result.timings,
        cost=result.cost,
        red_flags=result.red_flags,
        prompt_injection_detected=result.prompt_injection.flagged,
        pii_redactions=result.pii_redactions,
        retrieval=RetrievalTelemetry(
            max_dense_score=retrieval.max_dense_score,
            lexical_coverage=retrieval.lexical_coverage,
            low_retrieval_confidence=retrieval.low_retrieval_confidence,
            chunk_ids=[found.chunk.chunk_id for found in retrieval.chunks],
        )
        if retrieval
        else None,
        verification=VerificationTelemetry(
            draft_citation_count=verification.draft_citation_count,
            verified_citation_count=verification.verified_citation_count,
            events=[
                VerificationEventOut(kind=event.kind.value, detail=event.detail)
                for event in verification.events
            ],
        )
        if verification
        else None,
        generation_failed=result.generation_error is not None,
        asr_notice=result.asr_notice,
    )


def _response_fields(result: PipelineResult, query_id: str) -> dict[str, object]:
    return {
        "query_id": query_id,
        "original_query": result.question,
        "normalized_query": result.search_query,
        "detected_language": result.detected_language,
        "guidance": result.guidance,
        "telemetry": _telemetry(result),
        "mode": result.mode,
        "agent_trace": result.agent_trace,
    }


@router.post("/query/text", response_model=QueryResponse)
@limiter.limit(write_limit)
async def query_text(
    request: Request, body: TextQueryRequest, services: ServicesDep
) -> QueryResponse:
    pipeline = services.require_pipeline()
    _allow_mode(request, pipeline, body.mode)
    result = await run_in_threadpool(
        pipeline.answer_text, body.query, body.language_hint, body.mode
    )
    query_id = _record(services, result, "text", body.session_id)
    return QueryResponse.model_validate(_response_fields(result, query_id))


async def _read_voice_form(
    request: Request,
) -> tuple[bytes, str, ResponseLanguage | None, ASRProviderName | None, AnswerMode]:
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        raise ApiError(415, "unsupported_media_type", "Send the recording as multipart/form-data.")
    parser = MultiPartParser(
        request.headers, request.stream(), max_files=1, max_fields=5, max_part_size=1024
    )
    # Keep the whole recording in memory: by default Starlette spills uploads over 1 MB into a
    # temporary file, and raw audio must never be written to disk.
    parser.spool_max_size = MAX_AUDIO_BYTES + 1
    try:
        form = await parser.parse()
    except MultiPartException as error:
        raise ApiError(400, "invalid_form", "The form could not be read.") from error
    try:
        upload = form.get("audio")
        if not isinstance(upload, UploadFile):
            raise ApiError(422, "missing_audio", "Attach the recording as the 'audio' field.")
        audio = await upload.read(MAX_AUDIO_BYTES + 1)
        media_type = (upload.content_type or "").split(";")[0].strip().lower()
        hint = form.get("language_hint") or None
        provider = form.get("asr_provider") or None
        mode = form.get("mode") or "pipeline"
    finally:
        await form.close()

    if len(audio) > MAX_AUDIO_BYTES:
        raise ApiError(413, "audio_too_large", "The recording is larger than 10 MB.")
    if media_type not in AUDIO_TYPES:
        raise ApiError(
            415, "unsupported_audio", "Unsupported audio type. Record webm, ogg, mp4, mp3 or wav."
        )
    extension = PurePath(upload.filename or "").suffix.lower().lstrip(".")
    filename = upload.filename if extension in ALLOWED_AUDIO_EXTENSIONS else None
    filename = PurePath(filename).name if filename else f"recording.{AUDIO_TYPES[media_type]}"
    if hint is not None and hint not in _LANGUAGES:
        raise ApiError(422, "invalid_language_hint", "language_hint must be 'en' or 'ha'.")
    if provider is not None and provider not in _ASR_PROVIDERS:
        raise ApiError(422, "invalid_asr_provider", "Unknown asr_provider.")
    if mode not in _MODES:
        raise ApiError(422, "invalid_mode", "mode must be 'pipeline' or 'agent'.")
    return (
        audio,
        filename,
        cast(ResponseLanguage | None, hint),
        cast(ASRProviderName | None, provider),
        cast(AnswerMode, mode),
    )


@router.post(
    "/query/voice",
    response_model=VoiceQueryResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["audio"],
                        "properties": {
                            "audio": {"type": "string", "format": "binary"},
                            "language_hint": {"type": "string", "enum": list(_LANGUAGES)},
                            "asr_provider": {"type": "string", "enum": list(_ASR_PROVIDERS)},
                            "mode": {"type": "string", "enum": list(_MODES)},
                        },
                    }
                }
            },
        }
    },
)
@limiter.limit(write_limit)
async def query_voice(request: Request, services: ServicesDep) -> VoiceQueryResponse:
    pipeline = services.require_pipeline()
    audio, filename, hint, provider, mode = await _read_voice_form(request)
    _allow_mode(request, pipeline, mode)
    result = await run_in_threadpool(
        lambda: pipeline.answer_voice(
            audio, filename=filename, language_hint=hint, asr_provider=provider, mode=mode
        )
    )
    if result.transcription is None:  # pragma: no cover - answer_voice always sets it
        raise ApiError(500, "internal_error", "The recording was not transcribed.")
    query_id = _record(services, result, "voice", None)
    return VoiceQueryResponse.model_validate(
        {**_response_fields(result, query_id), "transcription": result.transcription}
    )


@router.post(
    "/tts",
    response_class=Response,
    responses={200: {"content": {"audio/wav": {}}, "description": "WAV audio"}},
)
@limiter.limit(write_limit)
async def text_to_speech(request: Request, body: TTSRequest, services: ServicesDep) -> Response:
    result = await run_in_threadpool(services.speech.speak, body.text, body.language)
    headers = {"X-Audio-Attribution": ATTRIBUTION, "Cache-Control": "no-store"}
    if result.notice:
        headers["X-Audio-Notice"] = result.notice
    return Response(content=result.wav, media_type="audio/wav", headers=headers)
