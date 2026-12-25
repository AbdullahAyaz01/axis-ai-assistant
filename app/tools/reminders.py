from __future__ import annotations

from datetime import datetime

from sqlalchemy.orm import Session

from app.models import Reminder
from app.timeutil import to_app_tz_isoformat, to_utc_naive
from app.tools._failure import ToolFailure, should_fail

TOOL_NAME = "create_reminder"


def _serialize(r: Reminder) -> dict:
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
    if should_fail(session, TOOL_NAME):
        raise ToolFailure(TOOL_NAME, "Simulated failure: reminder service unavailable.")

    remind_at = to_utc_naive(remind_at)
    r = Reminder(
        user_id=user_id, text=text, remind_at=remind_at, related_meeting_id=related_meeting_id
    )
    session.add(r)
    session.flush()
    return {"status": "created", "reminder": _serialize(r)}
