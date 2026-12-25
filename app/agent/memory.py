"""Persistent preference memory (Feature 3). Explicitly NOT "resend the whole
conversation history" -- preferences are structured rows, loaded fresh each
turn and injected into the system prompt as constraints, independent of
conversation length or process restarts.
"""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Preference


def set_preference(session: Session, user_id: str, key: str, value: str) -> dict:
    """Supersedes any existing active preference with the same key (newest
    wins), keeping the old row for an audit trail instead of deleting it.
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
    existing = session.scalars(
        select(Preference).where(
            Preference.user_id == user_id, Preference.key == key, Preference.active.is_(True)
        )
    ).all()
    for row in existing:
        row.active = False
    return {"status": "removed", "key": key, "count": len(existing)}


def get_active_preferences(session: Session, user_id: str) -> dict[str, str]:
    rows = session.scalars(
        select(Preference).where(Preference.user_id == user_id, Preference.active.is_(True))
    ).all()
    return {r.key: r.value for r in rows}
