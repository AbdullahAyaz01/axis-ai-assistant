"""Draft-email tool (Feature 6). A draft is persisted but never sent -- there
is no 'send' tool anywhere in this system, matching the brief's "a draft is
not a sent message" rule.
"""
from __future__ import annotations

from sqlalchemy.orm import Session  # SQLAlchemy: type of one DB connection/transaction

from app.models import Contact, Draft
from app.tools._failure import ToolFailure, should_fail

TOOL_NAME = "draft_email"


def _serialize(d: Draft) -> dict:
    """Turns one Draft database row into a plain dict."""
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
    """Saves an email draft for the user to review later. This function
    NEVER sends anything -- there is no email-sending code anywhere in this
    project, on purpose, matching the brief's "a draft is not a sent
    message" rule. No approval needed since nothing external happens.
    """
    if should_fail(session, TOOL_NAME):
        raise ToolFailure(TOOL_NAME, "Simulated failure: draft service unavailable.")

    # Make sure the recipient contact actually belongs to THIS user
    # (isolation -- can't draft an email "to" someone else's contact).
    contact = session.get(Contact, to_contact_id)
    if contact is None or contact.user_id != user_id:
        raise ValueError("Recipient contact not found for this user.")

    d = Draft(user_id=user_id, to_contact_id=to_contact_id, subject=subject, body=body)
    session.add(d)
    session.flush()
    return {"status": "draft_created", "draft": _serialize(d)}
