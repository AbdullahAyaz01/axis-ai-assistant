"""Approximate Gemini API cost estimation from usage tokens.

Prices are per 1M tokens, paid-tier snapshot at implementation time
(Dec 2026) -- documented as approximate; re-check
https://ai.google.dev/gemini-api/docs/pricing before citing these numbers as
current. This assessment is run on the Gemini API *free tier* (requests
within free-tier rate limits cost $0), so these figures are reported as an
"if this were paid-tier" cost estimate for comparison purposes only.
"""
from __future__ import annotations

PRICING_PER_1M = {
    "gemini-3.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-3.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-embedding-001": {"input": 0.15, "output": 0.0},
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Simple price-per-token multiplication: looks up this model's price
    table (falling back to the flash price if the model name isn't listed),
    then multiplies tokens-in and tokens-out by their respective per-token
    prices and adds them together."""
    prices = PRICING_PER_1M.get(model, PRICING_PER_1M["gemini-3.5-flash"])
    return (prompt_tokens / 1_000_000) * prices["input"] + (
        completion_tokens / 1_000_000
    ) * prices["output"]
