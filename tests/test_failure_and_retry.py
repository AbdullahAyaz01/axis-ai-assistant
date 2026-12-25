"""Feature 7: failures are reported truthfully, are retryable, and a retry
after failure must never create a duplicate record.
"""
from __future__ import annotations

from app.agent.orchestrator import _get_actionable_pending, _handle_confirm, _open_or_update_pending
from app.auth import SessionContext
from app.models import Contact, Meeting, ToolCallLog
from app.tools._failure import ToolFailure, arm_failure, should_fail
from app.tools.reminders import create_reminder


def test_armed_failure_fires_once_then_stops(db_session):
    arm_failure(db_session, "create_reminder", times=1)
    assert should_fail(db_session, "create_reminder") is True
    assert should_fail(db_session, "create_reminder") is False


def test_reminder_tool_raises_simulated_failure_when_armed(db_session):
    arm_failure(db_session, "create_reminder", times=1)
    try:
        create_reminder(db_session, "user_a", text="x", remind_at=__import__("datetime").datetime(2030, 4, 16, 13, 0))
        assert False, "expected ToolFailure"
    except ToolFailure:
        pass
    # second attempt (retry) succeeds since the toggle was consumed
    result = create_reminder(db_session, "user_a", text="x", remind_at=__import__("datetime").datetime(2030, 4, 16, 13, 0))
    assert result["status"] == "created"


def test_meeting_approval_failure_is_retryable_without_duplicate(db_session):
    contact = Contact(user_id="user_a", name="Ahmed Raza", email="a@x.com")
    db_session.add(contact)
    db_session.commit()

    ctx = SessionContext(user_id="user_a", session_id="s1")
    payload = {
        "title": "Sync",
        "start": "2030-04-16T15:00:00+05:00",
        "end": "2030-04-16T15:30:00+05:00",
        "attendee_contact_ids": [contact.id],
        "meeting_id": None,
    }
    _open_or_update_pending(db_session, ctx, "create_meeting", payload)

    arm_failure(db_session, "create_or_update_meeting", times=1)
    first = _handle_confirm(db_session, ctx, approve=True)
    assert first["status"] == "failed"

    pending = _get_actionable_pending(db_session, ctx.session_id)
    assert pending.status == "failed"

    # Retry: no failure armed this time -> should succeed exactly once.
    second = _handle_confirm(db_session, ctx, approve=True)
    assert second["status"] == "executed"

    meetings = db_session.query(Meeting).filter_by(user_id="user_a", title="Sync").all()
    assert len(meetings) == 1

    # A further confirm (e.g. the user says "yes" again) must not re-execute.
    third = _handle_confirm(db_session, ctx, approve=True)
    assert third["status"] == "already_executed"
    meetings_after = db_session.query(Meeting).filter_by(user_id="user_a", title="Sync").all()
    assert len(meetings_after) == 1

    success_logs = (
        db_session.query(ToolCallLog)
        .filter_by(tool_name="create_meeting", status="success")
        .count()
    )
    assert success_logs == 1
