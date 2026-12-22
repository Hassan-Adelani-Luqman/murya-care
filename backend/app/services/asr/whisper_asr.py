"""Whisper through any OpenAI-compatible transcription API (Groq by default)."""

import time
from statistics import fmean

from openai import APIConnectionError, APIStatusError, OpenAI, OpenAIError, RateLimitError, omit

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

# Whisper reports the language by name.
_LANGUAGE_CODES = {
    "english": "en",
    "hausa": "ha",
    "french": "fr",
    "arabic": "ar",
    "swahili": "sw",
    "yoruba": "yo",
    "igbo": "ig",
    "kinyarwanda": "rw",
}
# Whisper's own defaults for deciding that a segment is silence or guesswork.
_NO_SPEECH_LIMIT = 0.6
_AVG_LOGPROB_LIMIT = -1.0


def language_code(reported: str | None) -> str:
    value = (reported or "").strip().lower()
    if len(value) == 2 and value.isalpha():
        return value
    return _LANGUAGE_CODES.get(value, "unknown")


class WhisperASRProvider:
    def __init__(self, client: OpenAI, model: str) -> None:
        self._client = client
        self._model = model

    @property
    def name(self) -> ASRProviderName:
        return "whisper"

    def is_available(self) -> bool:
        return True

    def transcribe(
        self, audio: bytes, *, filename: str, language_hint: ResponseLanguage | None
    ) -> TranscriptionResult:
        check_audio(audio, filename)
        started = time.perf_counter()
        try:
            response = self._client.audio.transcriptions.create(
                model=self._model,
                file=(filename, audio),
                language=language_hint or omit,
                response_format="verbose_json",
                temperature=0.0,
            )
        except (APIConnectionError, RateLimitError) as error:
            raise ASRUnavailableError(
                "Speech recognition is busy or unreachable. Please type the question."
            ) from error
        except APIStatusError as error:
            if error.status_code == 400:
                raise ASRError("The recording could not be read. Please try again.") from error
            raise ASRUnavailableError(
                "Speech recognition is not working right now. Please type the question."
            ) from error
        except OpenAIError as error:
            raise ASRError("Speech recognition failed. Please type the question.") from error
        latency_ms = round((time.perf_counter() - started) * 1000)

        duration = float(response.duration) if response.duration is not None else None
        check_duration(duration)
        text = response.text.strip()
        warning = short_transcript_warning(text)
        segments = response.segments or []
        if warning is None and segments:
            no_speech = fmean(segment.no_speech_prob for segment in segments)
            avg_logprob = fmean(segment.avg_logprob for segment in segments)
            if no_speech > _NO_SPEECH_LIMIT or avg_logprob < _AVG_LOGPROB_LIMIT:
                warning = (
                    "The recording may be noisy or unclear. Check the transcript before "
                    "relying on it."
                )
        return TranscriptionResult(
            text=text,
            detected_language=language_code(response.language)
            if response.language
            else (language_hint or "unknown"),
            provider="whisper",
            duration_seconds=duration,
            latency_ms=latency_ms,
            confidence_warning=warning,
        )
