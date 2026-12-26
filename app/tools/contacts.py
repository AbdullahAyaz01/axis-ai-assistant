"""Contact search/create tool (Feature 6). Handles the ambiguous-name case
from the brief (e.g. "Ahmed" matching both Ahmed Raza and Ahmed Khan) by
returning an explicit ambiguous status instead of guessing.
"""
from __future__ import annotations

import difflib  # standard library: fuzzy string similarity, used below for typo-tolerant name matching

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Contact
from app.tools._failure import ToolFailure, should_fail

TOOL_NAME = "search_or_create_contact"

# How similar a typed name must be to an existing contact's name (0-1 scale,
# via difflib.SequenceMatcher) to treat it as "probably the same person"
# rather than silently creating a new contact. High enough to not misfire on
# genuinely different short names, low enough to catch a one-letter typo
# like "Ahmad Khan" typed for an existing "Ahmed Khan".
_FUZZY_MATCH_THRESHOLD = 0.82


def _serialize(c: Contact) -> dict:
    return {
        "id": c.id,
        "name": c.name,
        "email": c.email,
        "phone": c.phone,
        "type": c.type,
        "source": c.source,
    }


def search_or_create_contact(
    session: Session,
    user_id: str,
    name: str,
    email: str | None = None,
    phone: str | None = None,
    contact_type: str | None = None,
) -> dict:
    if should_fail(session, TOOL_NAME):
        raise ToolFailure(TOOL_NAME, "Simulated failure: contact service unavailable.")

    # Only ever look at THIS user's own contacts (isolation).
    name_norm = name.strip().lower()
    rows = list(session.scalars(select(Contact).where(Contact.user_id == user_id)).all())

    # Step 1: exact full-name match, e.g. user typed "Ahmed Raza" exactly.
    exact = [c for c in rows if c.name.lower() == name_norm]
    if len(exact) == 1:
        return {"status": "found", "contact": _serialize(exact[0])}
    if len(exact) > 1:
        # Two contacts share the exact same full name -- can't tell them
        # apart, so ask instead of guessing.
        return {"status": "ambiguous", "candidates": [_serialize(c) for c in exact]}

    # Step 2: partial match, e.g. user just said "Ahmed" and we have both
    # "Ahmed Raza" and "Ahmed Khan". This is the AMBIGUOUS NAME case from the
    # assessment brief -- more than one possible match means we must ask the
    # user which one they mean, never silently pick one.
    partial = [c for c in rows if name_norm in c.name.lower()]
    if len(partial) > 1:
        return {"status": "ambiguous", "candidates": [_serialize(c) for c in partial]}
    if len(partial) == 1:
        return {"status": "found", "contact": _serialize(partial[0])}

    # Step 2.5: fuzzy match -- catches a typo like "Ahmad Khan" typed for an
    # existing "Ahmed Khan", which exact/substring matching above would miss
    # entirely (neither string contains the other), silently creating an
    # unwanted duplicate contact instead of finding the real person. Still
    # surfaces multiple close matches as ambiguous rather than guessing.
    fuzzy = [
        c
        for c in rows
        if difflib.SequenceMatcher(None, name_norm, c.name.lower()).ratio() >= _FUZZY_MATCH_THRESHOLD
    ]
    if len(fuzzy) > 1:
        return {"status": "ambiguous", "candidates": [_serialize(c) for c in fuzzy]}
    if len(fuzzy) == 1:
        return {"status": "found", "contact": _serialize(fuzzy[0])}

    # Step 3: no match at all by name. Before creating a brand new contact,
    # check if this email already belongs to someone else (duplicate
    # detection -- important for the business-card feature, where OCR might
    # read a slightly different name for someone already in our contacts).
    if email:
        dup = next((c for c in rows if c.email and c.email.lower() == email.strip().lower()), None)
        if dup:
            return {"status": "duplicate", "contact": _serialize(dup)}

    contact = Contact(
        user_id=user_id,
        name=name.strip(),
        email=email,
        phone=phone,
        type=contact_type or "external",
        source="manual",
    )
    session.add(contact)
    session.flush()
    return {"status": "created", "contact": _serialize(contact)}


def get_contact(session: Session, user_id: str, contact_id: int) -> Contact | None:
    c = session.get(Contact, contact_id)
    if c is None or c.user_id != user_id:
        return None
    return c
