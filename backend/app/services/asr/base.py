"""The ASR provider interface and the checks every provider shares."""

from pathlib import PurePath
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from app.config import ASRProviderName
from app.schemas.clinical import ResponseLanguage

__all__ = ["ASRProviderName"]

MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_AUDIO_SECONDS = 60
ALLOWED_AUDIO_EXTENSIONS = frozenset({"webm", "mp3", "mp4", "mpeg", "mpga", "m4a", "wav", "ogg"})
# Transcripts shorter than this are probably a misheard click or cough.
MIN_TRANSCRIPT_WORDS = 3


class TranscriptionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    detected_language: str
    """ISO 639-1 code, such as "en" or "ha", or "unknown"."""
    provider: ASRProviderName
    duration_seconds: float | None
    latency_ms: int
    confidence_warning: str | None
    """Set when the transcript is empty, very short or probably noisy."""


class ASRError(Exception):
    """Transcription failed. The message is safe to show to the user."""


class AudioRejectedError(ASRError):
    """The upload is empty, too large, too long or not a supported audio format."""


class ASRUnavailableError(ASRError):
    """The provider is not configured or cannot be reached."""


class ASRProvider(Protocol):
    @property
    def name(self) -> ASRProviderName: ...

    def is_available(self) -> bool: ...

    def transcribe(
        self, audio: bytes, *, filename: str, language_hint: ResponseLanguage | None
    ) -> TranscriptionResult: ...


def check_audio(audio: bytes, filename: str) -> None:
    """Reject uploads that no provider should receive."""
    if not audio:
        raise AudioRejectedError("The recording is empty.")
    if len(audio) > MAX_AUDIO_BYTES:
        raise AudioRejectedError("The recording is larger than 10 MB.")
    extension = PurePath(filename).suffix.lower().lstrip(".")
    if extension not in ALLOWED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise AudioRejectedError(f"Unsupported audio format. Use one of: {allowed}.")


def check_duration(duration_seconds: float | None) -> None:
    if duration_seconds is not None and duration_seconds > MAX_AUDIO_SECONDS:
        raise AudioRejectedError("The recording is longer than 60 seconds.")


def short_transcript_warning(text: str) -> str | None:
    words = len(text.split())
    if words == 0:
        return "No speech was recognised. Please try again or type the question."
    if words < MIN_TRANSCRIPT_WORDS:
        return "Only a few words were recognised. Check the transcript before relying on it."
    return None
