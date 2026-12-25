"""Calendar tools (Feature 6). `propose_meeting` never mutates the calendar --
it only computes availability and stages a proposal; `create_or_update_meeting`
performs the actual mutation and is only invoked by the orchestrator after
explicit user approval (Feature 6 approval-gate requirement).
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Contact, Meeting
from app.timeutil import to_app_tz_isoformat, to_utc_naive
from app.tools._failure import ToolFailure, should_fail

TOOL_NAME = "create_or_update_meeting"
CHECK_AVAILABILITY_TOOL_NAME = "check_availability"


def _serialize(m: Meeting) -> dict:
    return {
        "id": m.id,
        "title": m.title,
        "start": to_app_tz_isoformat(m.start),
        "end": to_app_tz_isoformat(m.end),
        "attendees": [int(x) for x in m.attendees.split(",") if x],
        "status": m.status,
    }


def check_availability(session: Session, user_id: str, start: datetime, end: datetime) -> dict:
    """Read-only: does this user already have a meeting that overlaps the
    given time window? Two time ranges overlap if one starts before the
    other ends AND ends after the other starts -- that's the whole
    `m.start < end and m.end > start` check below.
    """
    if should_fail(session, CHECK_AVAILABILITY_TOOL_NAME):
        raise ToolFailure(CHECK_AVAILABILITY_TOOL_NAME, "Simulated failure: calendar service unavailable.")
    start, end = to_utc_naive(start), to_utc_naive(end)
    rows = session.scalars(
        select(Meeting).where(Meeting.user_id == user_id, Meeting.status == "confirmed")
    ).all()
    conflicts = [m for m in rows if m.start < end and m.end > start]
    return {"available": len(conflicts) == 0, "conflicts": [_serialize(m) for m in conflicts]}


def validate_attendee_ids(session: Session, user_id: str, attendee_contact_ids: list[int]) -> dict:
    """Confirms every attendee id belongs to this user -- prevents a plan
    from referencing another user's contact id (isolation defense-in-depth).
    """
    valid, invalid = [], []
    for cid in attendee_contact_ids:
        c = session.get(Contact, cid)
        if c is not None and c.user_id == user_id:
            valid.append(cid)
        else:
            invalid.append(cid)
    return {"valid": valid, "invalid": invalid}


def create_or_update_meeting(
    session: Session,
    user_id: str,
    title: str,
    start: datetime,
    end: datetime,
    attendee_contact_ids: list[int],
    meeting_id: int | None = None,
) -> dict:
    """THE ONLY FUNCTION THAT WRITES TO THE MEETING TABLE. It is never called
    directly by the AI model -- only orchestrator.py's _handle_confirm calls
    it, and only after the user has explicitly said yes. If `meeting_id` is
    given, we UPDATE that existing meeting (used when the user changes a
    meeting they already booked); if it's None, we INSERT a brand new one.
    Mixing these two up is exactly what caused the duplicate-meeting bug
    documented in docs/LIMITATIONS.md -- so if `meeting_id` isn't passed
    correctly here, you get a second meeting instead of an update.
    """
    if should_fail(session, TOOL_NAME):
        raise ToolFailure(TOOL_NAME, "Simulated failure: calendar service unavailable.")

    start, end = to_utc_naive(start), to_utc_naive(end)
    check = validate_attendee_ids(session, user_id, attendee_contact_ids)
    if check["invalid"]:
        raise ValueError(f"Attendee ids not owned by this user: {check['invalid']}")

    attendees_str = ",".join(str(c) for c in attendee_contact_ids)

    if meeting_id is not None:
        m = session.get(Meeting, meeting_id)
        if m is None or m.user_id != user_id:
            raise ValueError("Meeting not found for this user.")
        m.title, m.start, m.end, m.attendees = title, start, end, attendees_str
        session.flush()
        return {"status": "updated", "meeting": _serialize(m)}

    m = Meeting(user_id=user_id, title=title, start=start, end=end, attendees=attendees_str)
    session.add(m)
    session.flush()
    return {"status": "created", "meeting": _serialize(m)}
