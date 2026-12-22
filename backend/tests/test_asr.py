"""Tests for the speech recognition providers. No audio leaves the test: clients are fakes."""

from types import SimpleNamespace
from typing import Any, cast

import httpx
import httpx2
import pytest
from openai import (
    APIConnectionError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
    omit,
)

from app.services.asr.base import (
    MAX_AUDIO_BYTES,
    ASRError,
    ASRUnavailableError,
    AudioRejectedError,
    check_audio,
)
from app.services.asr.mms_kenlm import MMSKenLMProvider
from app.services.asr.mock_asr import MockASRProvider
from app.services.asr.whisper_asr import WhisperASRProvider, language_code

REQUEST = httpx2.Request("POST", "https://api.example.org/v1/audio/transcriptions")
SPOKEN = "How much zinc do I give a four month old?"


# --- Shared checks ---


@pytest.mark.parametrize(
    ("audio", "filename", "message"),
    [
        (b"", "q.webm", "empty"),
        (b"x" * (MAX_AUDIO_BYTES + 1), "q.webm", "10 MB"),
        (b"x", "q.exe", "Unsupported"),
        (b"x", "noextension", "Unsupported"),
    ],
)
def test_bad_uploads_are_rejected(audio: bytes, filename: str, message: str) -> None:
    with pytest.raises(AudioRejectedError, match=message):
        check_audio(audio, filename)


@pytest.mark.parametrize("filename", ["q.webm", "Q.MP4", "voice.m4a", "a.wav", "b.ogg", "c.mp3"])
def test_supported_formats_are_accepted(filename: str) -> None:
    check_audio(b"x", filename)


# --- Whisper ---


def segment(no_speech: float = 0.05, logprob: float = -0.3) -> SimpleNamespace:
    return SimpleNamespace(no_speech_prob=no_speech, avg_logprob=logprob)


def transcription(
    text: str = SPOKEN,
    language: str | None = "english",
    duration: float | None = 4.2,
    segments: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        language=language,
        duration=duration,
        segments=[segment()] if segments is None else segments,
    )


class FakeTranscriptions:
    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def whisper(outcome: object) -> tuple[WhisperASRProvider, FakeTranscriptions]:
    fake = FakeTranscriptions(outcome)
    client = cast(OpenAI, SimpleNamespace(audio=SimpleNamespace(transcriptions=fake)))
    return WhisperASRProvider(client, "whisper-large-v3"), fake


def test_whisper_sends_the_audio_in_memory_with_the_hint() -> None:
    provider, fake = whisper(transcription(language="Hausa"))
    result = provider.transcribe(b"audio-bytes", filename="q.webm", language_hint="ha")

    call = fake.calls[0]
    assert call["model"] == "whisper-large-v3"
    assert call["file"] == ("q.webm", b"audio-bytes")
    assert call["language"] == "ha"
    assert call["response_format"] == "verbose_json"
    assert result.text == SPOKEN
    assert result.detected_language == "ha"
    assert result.provider == "whisper"
    assert result.duration_seconds == 4.2
    assert result.confidence_warning is None


def test_without_a_hint_whisper_detects_the_language() -> None:
    provider, fake = whisper(transcription())
    result = provider.transcribe(b"a", filename="q.webm", language_hint=None)
    assert fake.calls[0]["language"] is omit
    assert result.detected_language == "en"


@pytest.mark.parametrize(
    ("reported", "code"),
    [("english", "en"), ("Hausa", "ha"), ("ha", "ha"), ("klingon", "unknown"), (None, "unknown")],
)
def test_language_names_become_codes(reported: str | None, code: str) -> None:
    assert language_code(reported) == code


@pytest.mark.parametrize(
    ("result", "warning"),
    [
        (transcription(text="  "), "No speech"),
        (transcription(text="zinc"), "few words"),
        (transcription(segments=[segment(no_speech=0.9)]), "noisy"),
        (transcription(segments=[segment(logprob=-1.4), segment(logprob=-0.9)]), "noisy"),
    ],
)
def test_doubtful_transcripts_carry_a_warning(result: SimpleNamespace, warning: str) -> None:
    provider, _ = whisper(result)
    found = provider.transcribe(b"a", filename="q.webm", language_hint=None)
    assert found.confidence_warning is not None and warning in found.confidence_warning


def test_recordings_over_a_minute_are_rejected() -> None:
    provider, _ = whisper(transcription(duration=75.0))
    with pytest.raises(AudioRejectedError, match="60 seconds"):
        provider.transcribe(b"a", filename="q.webm", language_hint=None)


def status_error(cls: type[Any], status: int) -> Any:
    return cls("error", response=httpx2.Response(status, request=REQUEST), body=None)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (APIConnectionError(request=REQUEST), ASRUnavailableError),
        (status_error(RateLimitError, 429), ASRUnavailableError),
        (status_error(InternalServerError, 500), ASRUnavailableError),
        (status_error(BadRequestError, 400), ASRError),
    ],
)
def test_whisper_errors_are_translated(error: Exception, expected: type[ASRError]) -> None:
    provider, _ = whisper(error)
    with pytest.raises(expected) as caught:
        provider.transcribe(b"a", filename="q.webm", language_hint=None)
    if expected is ASRError:
        assert not isinstance(caught.value, ASRUnavailableError)


def test_bad_uploads_never_reach_whisper() -> None:
    provider, fake = whisper(transcription())
    with pytest.raises(AudioRejectedError):
        provider.transcribe(b"", filename="q.webm", language_hint=None)
    assert fake.calls == []


# --- MMS + KenLM over HTTP ---


def mms(handler: Any) -> MMSKenLMProvider:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return MMSKenLMProvider("https://asr.example.org/transcribe", client)


def test_mms_follows_the_endpoint_contract() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = {"text": "Nawa zan ba shi zinc?", "language": "HA", "confidence": 0.92}
        return httpx.Response(200, json=body)

    result = mms(handler).transcribe(b"audio", filename="q.wav", language_hint="ha")

    content = seen[0].read()
    assert b'name="file"; filename="q.wav"' in content
    assert b'name="language"' in content and b"\r\n\r\nha\r\n" in content
    assert result.text == "Nawa zan ba shi zinc?"
    assert result.detected_language == "ha"
    assert result.provider == "mms_kenlm"
    assert result.confidence_warning is None


def test_mms_low_confidence_is_flagged() -> None:
    provider = mms(lambda _: httpx.Response(200, json={"text": SPOKEN, "confidence": 0.3}))
    result = provider.transcribe(b"a", filename="q.wav", language_hint=None)
    assert result.confidence_warning is not None and "unsure" in result.confidence_warning


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (httpx.Response(503), ASRUnavailableError),
        (httpx.Response(422), ASRError),
        (httpx.Response(200, text="not json"), ASRError),
        (httpx.Response(200, json={"text": "x", "confidence": 7}), ASRError),
    ],
)
def test_mms_errors_are_translated(response: httpx.Response, expected: type[ASRError]) -> None:
    provider = mms(lambda _: response)
    with pytest.raises(expected):
        provider.transcribe(b"a", filename="q.wav", language_hint=None)


def test_mms_unreachable_is_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ASRUnavailableError):
        mms(handler).transcribe(b"a", filename="q.wav", language_hint=None)


def test_unconfigured_mms_is_unavailable() -> None:
    provider = MMSKenLMProvider(None)
    assert not provider.is_available()
    with pytest.raises(ASRUnavailableError, match="not configured"):
        provider.transcribe(b"a", filename="q.wav", language_hint=None)


# --- Mock ---


def test_the_mock_reads_the_audio_as_text() -> None:
    result = MockASRProvider().transcribe(SPOKEN.encode(), filename="q.webm", language_hint="en")
    assert (result.text, result.detected_language, result.provider) == (SPOKEN, "en", "mock")


def test_the_mock_rejects_binary_audio() -> None:
    with pytest.raises(ASRError):
        MockASRProvider().transcribe(b"\xff\xfe\x00", filename="q.webm", language_hint=None)
