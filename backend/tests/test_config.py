"""Tests for settings loading and for the offline guard in ``conftest.py``."""

import re
import socket

import httpx
import pytest
from pydantic import ValidationError

from app.config import REPO_ROOT, Settings, get_settings


def test_defaults_match_the_spec() -> None:
    settings = Settings()

    assert settings.inference_api_key is None
    assert str(settings.inference_base_url) == "https://api.groq.com/openai/v1"
    assert settings.generation_model == "openai/gpt-oss-120b"
    assert settings.reasoning_effort == "low"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.asr_provider == "whisper"
    assert settings.mms_asr_endpoint_url is None
    assert settings.min_retrieval_score == 0.69
    assert settings.allowed_origins == ["http://localhost:3000"]


def test_values_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASR_PROVIDER", "mms_kenlm")
    monkeypatch.setenv("MMS_ASR_ENDPOINT_URL", "https://asr.example.org/transcribe")
    monkeypatch.setenv("MIN_RETRIEVAL_SCORE", "0.5")
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://a.example.org/, http://localhost:3000")

    settings = Settings()

    assert settings.asr_provider == "mms_kenlm"
    assert str(settings.mms_asr_endpoint_url) == "https://asr.example.org/transcribe"
    assert settings.min_retrieval_score == 0.5
    assert settings.allowed_origins == ["https://a.example.org", "http://localhost:3000"]


def test_blank_values_fall_back_to_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_API_KEY", "")
    monkeypatch.setenv("REASONING_EFFORT", "")
    monkeypatch.setenv("MMS_ASR_ENDPOINT_URL", "")

    settings = Settings()

    assert settings.inference_api_key is None
    assert settings.reasoning_effort == "low"
    assert settings.mms_asr_endpoint_url is None


def test_api_key_is_not_shown_when_settings_are_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_API_KEY", "sk-test-value")

    settings = Settings()

    assert settings.inference_api_key is not None
    assert settings.inference_api_key.get_secret_value() == "sk-test-value"
    assert "sk-test-value" not in repr(settings)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ASR_PROVIDER", "unknown"),
        ("ASR_PROVIDER", "openai"),
        ("REASONING_EFFORT", "maximum"),
        ("INFERENCE_BASE_URL", "not-a-url"),
        ("MIN_RETRIEVAL_SCORE", "1.5"),
        ("MIN_RETRIEVAL_SCORE", "-0.1"),
        ("MMS_ASR_ENDPOINT_URL", "not-a-url"),
        ("ALLOWED_ORIGINS", "*"),
        ("ALLOWED_ORIGINS", "https://*.example.org"),
        ("ALLOWED_ORIGINS", "example.org"),
        ("ALLOWED_ORIGINS", " , "),
    ],
)
def test_invalid_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings()


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()


def test_env_example_documents_every_setting() -> None:
    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    documented = set(re.findall(r"^#?\s?([A-Z][A-Z0-9_]+)=", text, flags=re.MULTILINE))

    assert documented == {name.upper() for name in Settings.model_fields} | {"NEXT_PUBLIC_API_URL"}


def test_direct_connections_are_blocked() -> None:
    with socket.socket() as sock, pytest.raises(RuntimeError, match="tried to connect"):
        sock.connect(("127.0.0.1", 9))


async def test_http_requests_are_blocked() -> None:
    async with httpx.AsyncClient() as client:
        with pytest.raises(RuntimeError, match="tried to look up"):
            await client.get("https://example.org")
