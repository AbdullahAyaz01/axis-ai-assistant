"""Reminder tool (Feature 6). Simple and un-gated: unlike booking a meeting,
creating a reminder never touches anyone else's calendar or sends anything
externally, so it doesn't need the user's explicit approval first.
"""
from __future__ import annotations

from datetime import datetime  # standard library: represents a date+time value

from sqlalchemy.orm import Session  # SQLAlchemy: type of one DB connection/transaction

from app.models import Reminder
from app.timeutil import to_app_tz_isoformat, to_utc_naive
from app.tools._failure import ToolFailure, should_fail

TOOL_NAME = "create_reminder"


def _serialize(r: Reminder) -> dict:
    """Turns one Reminder database row into a plain dict (the shape the AI
    model and the CLI/GUI actually read). Keeps the raw SQLAlchemy object
    out of the rest of the app."""
    return {
        "id": r.id,
        "text": r.text,
        "remind_at": to_app_tz_isoformat(r.remind_at),
        "related_meeting_id": r.related_meeting_id,
        "status": r.status,
    }


def create_reminder(
    session: Session,
    user_id: str,
    text: str,
    remind_at: datetime,
    related_meeting_id: int | None = None,
) -> dict:
    """Saves a new reminder for this user. No approval step -- reminders are
    harmless, so the orchestrator calls this directly as soon as the AI model
    asks for it.
    """
    if should_fail(session, TOOL_NAME):
        raise ToolFailure(TOOL_NAME, "Simulated failure: reminder service unavailable.")

    remind_at = to_utc_naive(remind_at)
    r = Reminder(
        user_id=user_id, text=text, remind_at=remind_at, related_meeting_id=related_meeting_id
    )
    session.add(r)
    session.flush()
    return {"status": "created", "reminder": _serialize(r)}
