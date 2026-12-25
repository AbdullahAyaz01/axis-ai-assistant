"""Centralized configuration loaded from environment variables / .env."""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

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

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
# APP_DB_PATH override lets tests point at an isolated throwaway SQLite file
# instead of the real dev database.
DB_PATH = Path(os.getenv("APP_DB_PATH", str(DATA_DIR / "app.db")))

_reference_now_raw = os.getenv("REFERENCE_NOW", "2030-04-15T09:00:00+05:00")
APP_TIMEZONE = os.getenv("APP_TIMEZONE", "Asia/Karachi")


def reference_now() -> datetime:
    """Fixed 'now' for reproducible date tests, matching sample_data/seed_data.json.

    Kept as a function (not a module-level constant) so tests can monkeypatch
    REFERENCE_NOW via environment variable before this is first called.
    """
    return datetime.fromisoformat(os.getenv("REFERENCE_NOW", _reference_now_raw))


def has_gemini_key() -> bool:
    return bool(GEMINI_API_KEY)
