"""Datetime normalization helpers.

SQLite (via SQLAlchemy's DateTime(timezone=True)) does not actually persist
tzinfo -- values come back naive on read. To avoid "can't compare
offset-naive and offset-aware datetimes" crashes, every datetime is stored
as naive UTC, and re-attached to APP_TIMEZONE only when formatting for
display back to the user/LLM.
"""
from __future__ import annotations

from datetime import datetime, timezone  # standard library: date/time values and UTC
from zoneinfo import ZoneInfo  # standard library: look up a named timezone, e.g. "Asia/Karachi"

from app.config import APP_TIMEZONE


def to_utc_naive(dt: datetime) -> datetime:
    """If `dt` has timezone info attached, converts it to UTC and then
    strips the timezone info off (makes it 'naive'). If it's already naive,
    leaves it alone. Every datetime we store in the database goes through
    this first -- see the module docstring for why.
    """
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def parse_iso_to_utc_naive(value: str) -> datetime:
    """Parses a text date like '2030-04-16T10:00:00+05:00' and immediately
    normalizes it with to_utc_naive(), in one step."""
    return to_utc_naive(datetime.fromisoformat(value))


def to_app_tz_isoformat(dt_naive_utc: datetime) -> str:
    """The reverse direction: takes a naive-UTC datetime straight out of the
    database and turns it into a human-readable text string in the app's
    configured timezone (APP_TIMEZONE, e.g. Asia/Karachi) -- used whenever we
    show a date back to the user or the AI model.
    """
    aware_utc = dt_naive_utc.replace(tzinfo=timezone.utc)
    return aware_utc.astimezone(ZoneInfo(APP_TIMEZONE)).isoformat()
