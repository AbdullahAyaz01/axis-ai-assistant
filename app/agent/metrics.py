"""Approximate Gemini API cost estimation from usage tokens.

Prices are per 1M tokens, standard (non-batch) paid-tier, re-verified live
against https://ai.google.dev/gemini-api/docs/pricing on 2026-12-26 --
documented as approximate regardless; re-check that page again before citing
these numbers as current, since Google changes them without notice. This
assessment is run on the Gemini API *free tier* (requests within free-tier
rate limits cost $0), so these figures are reported as an "if this were
paid-tier" cost estimate for comparison purposes only.

CORRECTED 2026-12-26: the previous snapshot in this table had gemini-3.5-flash
and gemini-3.5-flash-lite's prices effectively swapped/stale (flash was listed
at $0.30/$2.50, flash-lite at $0.10/$0.40) -- re-verified against the live
pricing page, the real numbers are the reverse relationship shown below.
Any `est_cost` figures recorded earlier (e.g. in eval/evaluation_results.csv
or research/experiment_results.csv from a prior run) were computed under the
OLD, incorrect table and are understated for flash / overstated for
flash-lite -- see docs/LIMITATIONS.md.
"""
from __future__ import annotations

PRICING_PER_1M = {
    # Standard tier is $0.75/$3.75 through 2026-12-31; rises to $1.50/$7.50
    # on 2027-01-01 per the live pricing page -- re-check before relying on
    # this number past that date.
    "gemini-3.5-flash": {"input": 0.75, "output": 3.75},
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash": {"input": 0.10, "output": 0.40},
    # Not listed on the live pricing page as of this check (embeddings
    # pricing isn't published alongside the generative-model table) --
    # left at its original, unverified snapshot value.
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
