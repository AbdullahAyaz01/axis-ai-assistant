"""Feature 3: preferences persist, update, and resolve conflicts (newest wins)."""
from __future__ import annotations

from app.agent import memory
from app.db import SessionLocal
from app.models import Preference


def test_set_preference_supersedes_old_value_with_audit_trail(db_session):
    memory.set_preference(db_session, "user_a", "internal_meeting_duration_min", "30")
    memory.set_preference(db_session, "user_a", "internal_meeting_duration_min", "45")

    active = memory.get_active_preferences(db_session, "user_a")
    assert active["internal_meeting_duration_min"] == "45"

    all_rows = db_session.query(Preference).filter_by(user_id="user_a").all()
    assert len(all_rows) == 2
    assert sum(1 for r in all_rows if r.active) == 1


def test_remove_preference_deactivates_without_deleting(db_session):
    memory.set_preference(db_session, "user_a", "key1", "value1")
    memory.remove_preference(db_session, "user_a", "key1")
    assert memory.get_active_preferences(db_session, "user_a") == {}
    assert db_session.query(Preference).filter_by(user_id="user_a").count() == 1


def test_preferences_survive_a_simulated_process_restart(db_session):
    memory.set_preference(db_session, "user_a", "internal_meeting_earliest_time", "11:00")
    db_session.commit()

    # Simulate an app restart: open a brand-new session against the same
    # on-disk SQLite file (db_session's engine is process-wide, same as
    # SessionLocal would be after a real restart).
    with SessionLocal() as fresh_session:
        active = memory.get_active_preferences(fresh_session, "user_a")
        assert active["internal_meeting_earliest_time"] == "11:00"
