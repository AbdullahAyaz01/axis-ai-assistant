"""Persistent preference memory (Feature 3). Explicitly NOT "resend the whole
conversation history" -- preferences are structured rows, loaded fresh each
turn and injected into the system prompt as constraints, independent of
conversation length or process restarts.
"""
from __future__ import annotations

from sqlalchemy import select  # SQLAlchemy: build a "SELECT ... WHERE ..." database query
from sqlalchemy.orm import Session  # SQLAlchemy: type of one DB connection/transaction

from app.models import Preference


def set_preference(session: Session, user_id: str, key: str, value: str) -> dict:
    """Saves a new preference value. If this user already has an ACTIVE
    preference with the same key, it's marked inactive first (not deleted --
    this keeps a full history/audit trail) so only the newest value counts.
    This is how "conflicting preference resolution" (Feature 3) works: newest
    write always wins.
    """
    existing = session.scalars(
        select(Preference).where(
            Preference.user_id == user_id, Preference.key == key, Preference.active.is_(True)
        )
    ).all()
    for row in existing:
        row.active = False
    new_row = Preference(user_id=user_id, key=key, value=value, active=True)
    session.add(new_row)
    session.flush()
    return {"status": "set", "key": key, "value": value, "superseded": len(existing)}


def remove_preference(session: Session, user_id: str, key: str) -> dict:
    """Turns off a preference (marks it inactive) without deleting its row
    -- same audit-trail idea as set_preference above."""
    existing = session.scalars(
        select(Preference).where(
            Preference.user_id == user_id, Preference.key == key, Preference.active.is_(True)
        )
    ).all()
    for row in existing:
        row.active = False
    return {"status": "removed", "key": key, "count": len(existing)}


def get_active_preferences(session: Session, user_id: str) -> dict[str, str]:
    """Reads every currently-active preference for this user, as a simple
    {key: value} dict. Called fresh every turn by the orchestrator's system
    prompt builder -- this IS the "memory" the AI model sees.
    """
    rows = session.scalars(
        select(Preference).where(Preference.user_id == user_id, Preference.active.is_(True))
    ).all()
    return {r.key: r.value for r in rows}
