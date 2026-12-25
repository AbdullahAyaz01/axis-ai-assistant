"""Feature 2: ambiguous contact names must be surfaced, never guessed."""
from __future__ import annotations

from app.models import Contact
from app.tools.contacts import search_or_create_contact


def test_ambiguous_first_name_returns_candidates(db_session):
    db_session.add(Contact(user_id="user_a", name="Ahmed Raza", email="raza@x.com", type="internal"))
    db_session.add(Contact(user_id="user_a", name="Ahmed Khan", email="khan@x.com", type="external"))
    db_session.commit()

    result = search_or_create_contact(db_session, "user_a", "Ahmed")
    assert result["status"] == "ambiguous"
    names = {c["name"] for c in result["candidates"]}
    assert names == {"Ahmed Raza", "Ahmed Khan"}


def test_exact_full_name_is_unambiguous(db_session):
    db_session.add(Contact(user_id="user_a", name="Ahmed Raza", email="raza@x.com"))
    db_session.add(Contact(user_id="user_a", name="Ahmed Khan", email="khan@x.com"))
    db_session.commit()

    result = search_or_create_contact(db_session, "user_a", "Ahmed Raza")
    assert result["status"] == "found"
    assert result["contact"]["email"] == "raza@x.com"


def test_unknown_name_creates_new_contact(db_session):
    result = search_or_create_contact(db_session, "user_a", "Usman Tariq", email="usman@x.com")
    assert result["status"] == "created"
    assert result["contact"]["name"] == "Usman Tariq"


def test_duplicate_email_is_detected(db_session):
    db_session.add(Contact(user_id="user_a", name="Existing Person", email="dup@x.com"))
    db_session.commit()
    result = search_or_create_contact(db_session, "user_a", "New Name", email="dup@x.com")
    assert result["status"] == "duplicate"
