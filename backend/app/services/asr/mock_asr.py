"""A deterministic provider for tests: the "audio" is the transcript as UTF-8 text."""

from app.schemas.clinical import ResponseLanguage
from app.services.asr.base import (
    ASRError,
    ASRProviderName,
    TranscriptionResult,
    check_audio,
    short_transcript_warning,
)


class MockASRProvider:
    def __init__(self, *, available: bool = True, language: str | None = None) -> None:
        self._available = available
        self._language = language
        self.calls = 0

    @property
    def name(self) -> ASRProviderName:
        return "mock"

    def is_available(self) -> bool:
        return self._available

    def transcribe(
        self, audio: bytes, *, filename: str, language_hint: ResponseLanguage | None
    ) -> TranscriptionResult:
        check_audio(audio, filename)
        self.calls += 1
        try:
            text = audio.decode("utf-8").strip()
        except UnicodeDecodeError as error:
            raise ASRError("The mock provider needs UTF-8 text as audio.") from error
        return TranscriptionResult(
            text=text,
            detected_language=self._language or language_hint or "unknown",
            provider="mock",
            duration_seconds=None,
            latency_ms=0,
            confidence_warning=short_transcript_warning(text),
        )
