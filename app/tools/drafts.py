"""Draft-email tool (Feature 6). A draft is persisted but never sent -- there
is no 'send' tool anywhere in this system, matching the brief's "a draft is
not a sent message" rule.
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from app.models import Contact, Draft
from app.tools._failure import ToolFailure, should_fail

TOOL_NAME = "draft_email"


def _serialize(d: Draft) -> dict:
    return {
        "id": d.id,
        "to_contact_id": d.to_contact_id,
        "subject": d.subject,
        "body": d.body,
        "status": d.status,
    }


def draft_email(
    session: Session, user_id: str, to_contact_id: int, subject: str, body: str
) -> dict:
    if should_fail(session, TOOL_NAME):
        raise ToolFailure(TOOL_NAME, "Simulated failure: draft service unavailable.")

    contact = session.get(Contact, to_contact_id)
    if contact is None or contact.user_id != user_id:
        raise ValueError("Recipient contact not found for this user.")

    d = Draft(user_id=user_id, to_contact_id=to_contact_id, subject=subject, body=body)
    session.add(d)
    session.flush()
    return {"status": "draft_created", "draft": _serialize(d)}
