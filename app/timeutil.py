"""Datetime normalization helpers.

SQLite (via SQLAlchemy's DateTime(timezone=True)) does not actually persist
tzinfo -- values come back naive on read. To avoid "can't compare
offset-naive and offset-aware datetimes" crashes, every datetime is stored
as naive UTC, and re-attached to APP_TIMEZONE only when formatting for
display back to the user/LLM.
"""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from app.config import APP_TIMEZONE


def to_utc_naive(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def parse_iso_to_utc_naive(value: str) -> datetime:
    return to_utc_naive(datetime.fromisoformat(value))


def to_app_tz_isoformat(dt_naive_utc: datetime) -> str:
    aware_utc = dt_naive_utc.replace(tzinfo=timezone.utc)
    return aware_utc.astimezone(ZoneInfo(APP_TIMEZONE)).isoformat()
