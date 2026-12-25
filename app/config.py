"""Centralized configuration loaded from environment variables / .env."""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004")

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "app.db"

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
