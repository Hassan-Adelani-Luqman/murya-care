"""Adapter for an external MMS-1B + KenLM Hausa recogniser, reached over HTTP.

The endpoint contract (any server that follows it will work):

    POST {MMS_ASR_ENDPOINT_URL}
    multipart/form-data: file=<audio>, language=<"ha" or "en", optional>
    200 -> {"text": str, "language": str | null, "duration_seconds": float | null,
            "confidence": float | null}

``confidence`` is between 0 and 1. The audio is sent in memory and never stored here.
"""

import time

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.schemas.clinical import ResponseLanguage
from app.services.asr.base import (
    ASRError,
    ASRProviderName,
    ASRUnavailableError,
    TranscriptionResult,
    check_audio,
    check_duration,
    short_transcript_warning,
)

LOW_CONFIDENCE = 0.5


class _EndpointReply(BaseModel):
    text: str
    language: str | None = None
    duration_seconds: float | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class MMSKenLMProvider:
    def __init__(self, endpoint_url: str | None, client: httpx.Client | None = None) -> None:
        self._endpoint_url = endpoint_url
        self._client = client or httpx.Client(timeout=30.0)

    @property
    def name(self) -> ASRProviderName:
        return "mms_kenlm"

    def is_available(self) -> bool:
        return bool(self._endpoint_url)

    def transcribe(
        self, audio: bytes, *, filename: str, language_hint: ResponseLanguage | None
    ) -> TranscriptionResult:
        if not self._endpoint_url:
            raise ASRUnavailableError("The Hausa speech recogniser is not configured.")
        check_audio(audio, filename)
        started = time.perf_counter()
        try:
            response = self._client.post(
                self._endpoint_url,
                files={"file": (filename, audio)},
                data={"language": language_hint} if language_hint else {},
            )
            response.raise_for_status()
            reply = _EndpointReply.model_validate_json(response.content)
        except httpx.HTTPStatusError as error:
            if error.response.status_code < 500:
                raise ASRError(
                    "The Hausa speech recogniser could not read the recording."
                ) from error
            raise ASRUnavailableError("The Hausa speech recogniser is not working.") from error
        except httpx.HTTPError as error:
            raise ASRUnavailableError("The Hausa speech recogniser cannot be reached.") from error
        except ValidationError as error:
            raise ASRError("The Hausa speech recogniser sent an unexpected reply.") from error
        latency_ms = round((time.perf_counter() - started) * 1000)

        check_duration(reply.duration_seconds)
        text = reply.text.strip()
        warning = short_transcript_warning(text)
        if warning is None and reply.confidence is not None and reply.confidence < LOW_CONFIDENCE:
            warning = "The recogniser was unsure. Check the transcript before relying on it."
        return TranscriptionResult(
            text=text,
            detected_language=(reply.language or language_hint or "unknown").lower(),
            provider="mms_kenlm",
            duration_seconds=reply.duration_seconds,
            latency_ms=latency_ms,
            confidence_warning=warning,
        )
