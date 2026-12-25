"""Centralized configuration loaded from environment variables / .env.

Every other file in the app reads settings from HERE instead of calling
os.getenv() directly -- that way there's exactly one place that knows the
default model name, the database path, etc.
"""
from __future__ import annotations

import os  # standard library: read environment variables (os.getenv)
from datetime import datetime  # standard library: represents a date+time value
from pathlib import Path  # standard library: file/folder paths that work on both Windows and Linux
from zoneinfo import ZoneInfo  # standard library: look up a named timezone, e.g. "Asia/Karachi"

from dotenv import load_dotenv  # python-dotenv: reads a ".env" file and loads it as environment variables

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# Measured trade-off (see research/model_comparison.py): flash-lite is
# ~5-10x faster per call but was observed to skip the approval-gate
# question and loop out on a follow-up "yes" in manual testing; flash (with
# thinking disabled below) was reliable in the same scenarios at higher
# latency. Reliability is weighted over speed per the assessment brief, so
# flash is the default; set GEMINI_MODEL=gemini-3.5-flash-lite to trade back.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
# Only non-"lite" gemini-3.x models support/require thinking_config; None
# means "omit thinking_config entirely" (required for flash-lite, which
# rejects the field with INVALID_ARGUMENT).
_thinking_budget_env = os.getenv("GEMINI_THINKING_BUDGET")
if _thinking_budget_env is not None:
    GEMINI_THINKING_BUDGET: int | None = int(_thinking_budget_env)
elif "lite" in GEMINI_MODEL:
    GEMINI_THINKING_BUDGET = None
else:
    GEMINI_THINKING_BUDGET = 0

# Hard cap on how long we'll wait for a single Gemini call before giving up
# and reporting a timeout (see LLMTimeoutError in llm_router.py). 100s
# tolerates the normal slow range observed in testing (most calls: a few
# seconds to ~90s) while still bounding the worst case to roughly this many
# seconds instead of the ~215s-and-climbing hang observed once when Gemini's
# servers were under heavy load.
GEMINI_CALL_TIMEOUT_SECONDS = float(os.getenv("GEMINI_CALL_TIMEOUT_SECONDS", "100"))

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
# APP_DB_PATH override lets tests point at an isolated throwaway SQLite file
# instead of the real dev database.
DB_PATH = Path(os.getenv("APP_DB_PATH", str(DATA_DIR / "app.db")))

APP_TIMEZONE = os.getenv("APP_TIMEZONE", "Asia/Karachi")


def reference_now() -> datetime:
    """Returns what the whole app treats as 'right now'.

    By default this is the REAL current date/time (in APP_TIMEZONE) --
    computed fresh on every call, so the assistant behaves like a normal,
    live assistant that knows today's actual date, which is what you want
    for a demo or interview.

    If the REFERENCE_NOW environment variable is set, that FIXED value is
    returned instead and never changes -- this is what eval/run_eval.py and
    research/experiment.py set internally (pinned to 2030-04-15, matching
    fixtures/seed_data.json's own dates), so date-math tests stay fully
    reproducible run after run. Set it yourself the same way if you want
    that reproducible behavior interactively too.
    """
    raw = os.getenv("REFERENCE_NOW")
    if raw:
        return datetime.fromisoformat(raw)
    return datetime.now(ZoneInfo(APP_TIMEZONE))


def has_gemini_key() -> bool:
    """True if a Gemini API key is configured. Used to decide whether to
    call the real embeddings API or fall back to the offline hashing-trick
    embedding in app/agent/rag.py."""
    return bool(GEMINI_API_KEY)
