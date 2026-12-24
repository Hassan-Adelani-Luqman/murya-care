"""List prices per million tokens, for the cost reported with each call and in the benchmark.

Anthropic prices are first-party API rates (December 2026). Cache writes are the 5-minute
rate. The gpt-oss-120b price is Groq's paid tier; the free tier the demo runs on costs nothing.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rates:
    input: float
    output: float
    cache_write: float = 0.0
    cache_read: float = 0.0


@dataclass(frozen=True)
class ModelPrice:
    rates: Rates
    long_prompt_tokens: int | None = None
    """Prompts longer than this many tokens are billed at ``long_rates``."""
    long_rates: Rates | None = None

    def rates_for(self, prompt_tokens: int) -> Rates:
        if self.long_rates and self.long_prompt_tokens and prompt_tokens > self.long_prompt_tokens:
            return self.long_rates
        return self.rates


_SONNET = ModelPrice(Rates(2.00, 10.00, 2.50, 0.10))

PRICES: dict[str, ModelPrice] = {
    "claude-sonnet-5-6": _SONNET,
    "claude-sonnet-5-5": _SONNET,
    "claude-opus-5-6": ModelPrice(Rates(4.00, 20.00, 5.00, 0.20)),
    # Haiku 5.5 costs more above 100K prompt tokens. The cache rates there apply the usual
    # multipliers (1.25x to write, 0.1x to read) to the higher input rate.
    "claude-haiku-5-5": ModelPrice(
        Rates(0.10, 0.50, 0.125, 0.01),
        long_prompt_tokens=100_000,
        long_rates=Rates(0.50, 2.50, 0.625, 0.05),
    ),
    "openai/gpt-oss-120b": ModelPrice(Rates(0.33, 0.71)),
}


def calculate_cost_usd(
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    default: Rates | None = None,
) -> float:
    """The list price of one call. A model missing from ``PRICES`` uses ``default``, or 0.0."""
    price = PRICES.get(model) or (ModelPrice(default) if default else None)
    if price is None:
        return 0.0
    prompt = input_tokens + cache_creation_input_tokens + cache_read_input_tokens
    rates = price.rates_for(prompt)
    usd = (
        input_tokens * rates.input
        + output_tokens * rates.output
        + cache_creation_input_tokens * rates.cache_write
        + cache_read_input_tokens * rates.cache_read
    ) / 1_000_000
    return round(usd, 8)
