"""Feature 8: one user must never see or affect another user's data."""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from app.agent import memory
from app.agent.rag import search_policies
from app.models import Contact
from app.tools.calendar import create_or_update_meeting, validate_attendee_ids
from app.tools.contacts import search_or_create_contact


def test_contact_search_is_scoped_to_owner(db_session):
    db_session.add(Contact(user_id="user_a", name="Sana Malik", email="a@x.com"))
    db_session.add(Contact(user_id="user_b", name="Sana Malik", email="b@x.com"))
    db_session.commit()

    result_a = search_or_create_contact(db_session, "user_a", "Sana Malik")
    assert result_a["status"] == "found"
    assert result_a["contact"]["email"] == "a@x.com"


def test_cannot_book_meeting_with_another_users_contact(db_session):
    other_contact = Contact(user_id="user_b", name="Private Contact", email="p@x.com")
    db_session.add(other_contact)
    db_session.commit()

    check = validate_attendee_ids(db_session, "user_a", [other_contact.id])
    assert check["invalid"] == [other_contact.id]

    with pytest.raises(ValueError):
        create_or_update_meeting(
            db_session,
            "user_a",
            title="Sneaky meeting",
            start=datetime(2030, 4, 16, 10, 0),
            end=datetime(2030, 4, 16, 10, 30),
            attendee_contact_ids=[other_contact.id],
        )


def test_private_policy_never_visible_to_other_user(db_session, monkeypatch):
    # Force the offline fallback embedding so this test needs no API key.
    monkeypatch.setattr("app.config.GEMINI_API_KEY", "")
    from app.agent.rag import ingest_policy_file
    from app.config import BASE_DIR

    private_doc = BASE_DIR / "fixtures" / "policies" / "private_user_b.txt"
    ingest_policy_file(db_session, private_doc, default_owner="user_b")

    results_b = search_policies(db_session, "user_b", "private planning reference")
    assert any("ORCHID-472" in r.text for r in results_b)

    results_a = search_policies(db_session, "user_a", "private planning reference")
    assert results_a == []


def test_preferences_are_not_shared_between_users(db_session):
    memory.set_preference(db_session, "user_a", "internal_meeting_earliest_time", "11:00")
    prefs_a = memory.get_active_preferences(db_session, "user_a")
    prefs_b = memory.get_active_preferences(db_session, "user_b")
    assert prefs_a == {"internal_meeting_earliest_time": "11:00"}
    assert prefs_b == {}
