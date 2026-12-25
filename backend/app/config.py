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
MODEL_CACHE_DIR = REPO_ROOT / "data" / "models"

ASRProviderName = Literal["whisper", "mms_kenlm", "mock"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high"]
LLMProviderName = Literal["openai_compat", "anthropic"]
AnthropicEffort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    """Typed runtime configuration. See ``.env.example`` for what each value means."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # Any service with an OpenAI-compatible API. The default is Groq's free tier.
    inference_api_key: SecretStr | None = None
    inference_base_url: HttpUrl = HttpUrl("https://api.groq.com/openai/v1")

    # Model names live here, not in code, because providers retire them on short notice.
    generation_model: str = "openai/gpt-oss-120b"
    # Unset means the parameter is not sent. gpt-oss on Groq accepts low, medium and high.
    reasoning_effort: ReasoningEffort | None = "low"
    asr_model: str = "whisper-large-v3"
    # The eval judge (evals/judge.py). Groq's free tier has no stronger model than the
    # generator, so the judge thinks harder instead.
    judge_model: str = "openai/gpt-oss-120b"
    judge_reasoning_effort: ReasoningEffort | None = "high"

    # Which service answers questions. Public traffic stays on the free OpenAI-compatible
    # service, so visitors cannot spend paid Anthropic credit; Claude is for the benchmark.
    llm_provider: LLMProviderName = "openai_compat"
    # Leave the key unset to use the sign-in from `ant auth login`.
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-sonnet-5-6"
    anthropic_effort: AnthropicEffort = "low"
    anthropic_judge_model: str = "claude-opus-5-6"
    anthropic_judge_effort: AnthropicEffort = "medium"
    anthropic_max_retries: int = Field(default=3, ge=0)

    # Agent mode: a bounded tool-using agent instead of the fixed retrieve-then-draft step.
    # Off unless enabled: each agent answer makes several model calls, more than Groq's free
    # tier allows the public demo. Unset provider, model or effort inherit the settings above.
    enable_agent_mode: bool = False
    agent_llm_provider: LLMProviderName | None = None
    agent_model: str | None = None
    agent_effort: str | None = None
    max_agent_steps: int = Field(default=5, ge=1, le=10)
    max_tool_calls: int = Field(default=8, ge=1, le=20)
    max_agent_correction_attempts: int = Field(default=1, ge=0, le=2)
    agent_timeout_seconds: float = Field(default=25.0, gt=0, le=300)
    agent_rate_limit_per_minute: int = Field(default=10, ge=1)

    # Runs locally through fastembed. Changing it means rebuilding the index.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    model_cache_dir: Path = MODEL_CACHE_DIR

    # Local Meta MMS voices for spoken answers (CC BY-NC 4.0). Needs: uv sync --extra voice
    tts_model_en: str = "facebook/mms-tts-eng"
    tts_model_ha: str = "facebook/mms-tts-hau"

    # List prices in USD, for the cost estimate shown with each answer. Groq's free tier costs
    # nothing, so these show what the same traffic would cost on its paid tier. Models in the
    # price table (app/services/llm/pricing.py) use its prices; these cover any other model.
    generation_usd_per_million_input_tokens: float = Field(default=0.33, ge=0.0)
    generation_usd_per_million_output_tokens: float = Field(default=0.71, ge=0.0)
    asr_usd_per_hour: float = Field(default=0.111, ge=0.0)

    asr_provider: ASRProviderName = "whisper"
    mms_asr_endpoint_url: HttpUrl | None = None

    # A query is out of scope only when it falls below both of these. 0.69 was calibrated for
    # bge-small-en-v1.5 (see data/README.md). Recalibrate if EMBEDDING_MODEL changes.
    min_retrieval_score: float = Field(default=0.69, ge=0.0, le=1.0)
    min_lexical_coverage: float = Field(default=0.3, ge=0.0, le=1.0)

    database_url: str = f"sqlite:///{REPO_ROOT / 'muryacare.db'}"

    # Requests per minute from one IP address to each endpoint that runs the model or a voice.
    # Read-only endpoints allow four times as many.
    rate_limit_per_minute: int = Field(default=30, ge=1)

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
