"""Model providers behind one interface (``LLMProvider``), chosen by settings or per call."""

from typing import Literal

from openai import OpenAI

from app.config import LLMProviderName, ReasoningEffort, Settings
from app.services.llm.anthropic_provider import AnthropicLLMProvider
from app.services.llm.base import (
    LLMCallResult,
    LLMError,
    LLMProvider,
    LLMRateLimitError,
    ModelRefusalError,
    SchemaEnforcementError,
    TokenUsage,
    ToolCall,
    ToolCallingProvider,
    ToolConversation,
    ToolDefinition,
    ToolResult,
    ToolTurnResult,
)
from app.services.llm.mock_provider import MockLLMProvider, MockToolTurn
from app.services.llm.openai_compat import OpenAICompatProvider
from app.services.llm.pricing import Rates

Purpose = Literal["generation", "judge"]

__all__ = [
    "AnthropicLLMProvider",
    "LLMCallResult",
    "LLMError",
    "LLMProvider",
    "LLMRateLimitError",
    "MockLLMProvider",
    "MockToolTurn",
    "ModelRefusalError",
    "OpenAICompatProvider",
    "SchemaEnforcementError",
    "TokenUsage",
    "ToolCall",
    "ToolCallingProvider",
    "ToolConversation",
    "ToolDefinition",
    "ToolResult",
    "ToolTurnResult",
    "build_llm_provider",
    "build_tool_provider",
]


def build_tool_provider(
    settings: Settings, *, max_retries: int | None = None, openai_client: OpenAI | None = None
) -> "ToolCallingProvider":
    """The agent's provider: AGENT_* settings, falling back to the answer provider's."""
    provider = build_llm_provider(
        settings,
        provider=settings.agent_llm_provider,
        model=settings.agent_model,
        effort=settings.agent_effort,
        max_retries=max_retries,
        openai_client=openai_client,
    )
    if not isinstance(provider, AnthropicLLMProvider | OpenAICompatProvider):  # pragma: no cover
        raise TypeError(f"{provider.provider_name} cannot call tools")
    return provider


def build_llm_provider(
    settings: Settings,
    *,
    purpose: Purpose = "generation",
    provider: LLMProviderName | None = None,
    model: str | None = None,
    effort: str | None = None,
    max_retries: int | None = None,
    openai_client: OpenAI | None = None,
) -> LLMProvider:
    """Build the provider for answers or for the eval judge. Arguments override settings."""
    name = provider or settings.llm_provider
    judge = purpose == "judge"
    if name == "anthropic":
        key = settings.anthropic_api_key
        return AnthropicLLMProvider(
            model=model or (settings.anthropic_judge_model if judge else settings.anthropic_model),
            effort=effort
            or (settings.anthropic_judge_effort if judge else settings.anthropic_effort),
            api_key=key.get_secret_value() if key else None,
            max_retries=settings.anthropic_max_retries if max_retries is None else max_retries,
        )
    if openai_client is None:
        if settings.inference_api_key is None:
            raise RuntimeError("Set INFERENCE_API_KEY in .env (see .env.example)")
        openai_client = OpenAI(
            api_key=settings.inference_api_key.get_secret_value(),
            base_url=str(settings.inference_base_url),
            max_retries=3 if max_retries is None else max_retries,
            timeout=60.0,
        )
    default_effort = settings.judge_reasoning_effort if judge else settings.reasoning_effort
    chosen = effort or default_effort
    if chosen is not None and chosen not in _OPENAI_EFFORTS:
        raise ValueError(f"Unknown reasoning effort {chosen!r}")
    return OpenAICompatProvider(
        openai_client,
        model or (settings.judge_model if judge else settings.generation_model),
        effort=chosen,
        default_rates=Rates(
            settings.generation_usd_per_million_input_tokens,
            settings.generation_usd_per_million_output_tokens,
        ),
    )


_OPENAI_EFFORTS: frozenset[ReasoningEffort | None] = frozenset(
    ["none", "minimal", "low", "medium", "high"]
)
