"""Application settings, read from the environment and the repo-root ``.env`` file."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, HttpUrl, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
RAW_GUIDELINES_DIR = REPO_ROOT / "data" / "raw_guidelines"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

ASRProviderName = Literal["openai", "mms_kenlm", "mock"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high"]


class Settings(BaseSettings):
    """Typed runtime configuration. See ``.env.example`` for what each value means."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    openai_api_key: SecretStr | None = None

    # Model names live here, not in code, because OpenAI retires them on short notice.
    openai_generation_model: str = "gpt-6-luna"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_asr_model: str = "gpt-transcribe"
    openai_tts_model: str = "gpt-realtime-2.1-mini"
    # "none" keeps answers fast and allows temperature 0. Some models reject it.
    openai_reasoning_effort: ReasoningEffort = "none"

    asr_provider: ASRProviderName = "openai"
    mms_asr_endpoint_url: HttpUrl | None = None

    # A query is out of scope only when it falls below both of these.
    min_retrieval_score: float = Field(default=0.32, ge=0.0, le=1.0)
    min_lexical_coverage: float = Field(default=0.3, ge=0.0, le=1.0)

    database_url: str = f"sqlite:///{REPO_ROOT / 'muryacare.db'}"

    # NoDecode: the value is a comma-separated string, not JSON.
    allowed_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000"]

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip().rstrip("/") for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("allowed_origins")
    @classmethod
    def _require_explicit_origins(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("ALLOWED_ORIGINS must list at least one origin")
        for origin in value:
            if "*" in origin or not origin.startswith(("http://", "https://")):
                raise ValueError(
                    f"ALLOWED_ORIGINS entries must be full http(s) origins, not {origin!r}"
                )
        return value


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, loaded once."""
    return Settings()
