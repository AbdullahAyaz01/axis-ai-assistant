"""This file defines every database table as a Python class (SQLAlchemy
"ORM models"). Think of each class below as one spreadsheet/table, and each
field (e.g. `name: Mapped[str]`) as one column. SQLAlchemy turns these into
real SQLite tables (see app/db.py) and lets the rest of the code read/write
rows as normal Python objects instead of writing raw SQL.

IMPORTANT RULE (this is how user isolation / Feature 8 is actually enforced):
every user-owned table has a `user_id` column, and every query against these
tables MUST filter by the authenticated session's user_id (see app/auth.py)
-- never by a value taken from the AI model's output or typed chat text.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String)


class Contact(Base):
    __tablename__ = "contacts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    name: Mapped[str] = mapped_column(String)
    email: Mapped[str | None] = mapped_column(String, nullable=True)
    phone: Mapped[str | None] = mapped_column(String, nullable=True)
    type: Mapped[str] = mapped_column(String, default="external")  # internal|external
    source: Mapped[str] = mapped_column(String, default="manual")  # manual|seed|business_card
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Meeting(Base):
    __tablename__ = "meetings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    title: Mapped[str] = mapped_column(String)
    start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    attendees: Mapped[str] = mapped_column(Text, default="")  # comma-separated contact ids
    status: Mapped[str] = mapped_column(String, default="confirmed")  # confirmed|cancelled
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class Reminder(Base):
    __tablename__ = "reminders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    text: Mapped[str] = mapped_column(String)
    remind_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    related_meeting_id: Mapped[int | None] = mapped_column(
        ForeignKey("meetings.id"), nullable=True
    )
    status: Mapped[str] = mapped_column(String, default="scheduled")  # scheduled|cancelled
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Draft(Base):
    __tablename__ = "drafts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    to_contact_id: Mapped[int | None] = mapped_column(ForeignKey("contacts.id"), nullable=True)
    subject: Mapped[str] = mapped_column(String)
    body: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String, default="draft")  # draft only -- never "sent"
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Preference(Base):
    __tablename__ = "preferences"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    key: Mapped[str] = mapped_column(String, index=True)
    value: Mapped[str] = mapped_column(Text)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ConversationMessage(Base):
    __tablename__ = "conversation_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    session_id: Mapped[str] = mapped_column(String, index=True)
    role: Mapped[str] = mapped_column(String)  # user|assistant|tool
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class PendingAction(Base):
    """In plain words: this is the "draft meeting waiting for a yes/no"
    table. One row = one proposed meeting that hasn't been booked for real
    yet. If the user changes a detail ("actually make it 3pm"), we edit this
    SAME row instead of making a new one. Once the user says yes, we book
    the real meeting and flip this row's status to "executed".

    In-progress multi-turn action slots (Feature 2) and the single-step
    approval gate (Feature 6). One row per session+action; updated in place
    as the user corrects details, so follow-ups don't need full history.
    """

    __tablename__ = "pending_actions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    session_id: Mapped[str] = mapped_column(String, index=True)
    action_type: Mapped[str] = mapped_column(String)  # create_meeting|draft_email|...
    payload_json: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(
        String, default="collecting"
    )  # collecting|awaiting_approval|approved|rejected|executed|failed
    idempotency_key: Mapped[str] = mapped_column(String, unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class ToolCallLog(Base):
    """In plain words: this is a "receipt book" -- every time we actually try
    to book/update a meeting, we tear off one receipt saying either
    "success" or "failed". Before trying again, we check this book first: if
    there's already a "success" receipt for this exact attempt, we don't
    book it a second time. This is what stops a retry (or an accidental
    double "yes") from creating a duplicate meeting.

    Executed-tool ledger used to prevent duplicate side effects on retry
    after a simulated/real failure (Feature 7). Deliberately NOT unique on
    idempotency_key: a failed attempt and a later successful retry both log
    under the same key. The "never execute twice" guarantee is enforced in
    app.agent.orchestrator, which checks for an existing status='success'
    row before executing -- not by a DB constraint.
    """

    __tablename__ = "tool_call_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    idempotency_key: Mapped[str] = mapped_column(String, index=True)
    tool_name: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)  # success|failed
    result_json: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class PolicyChunk(Base):
    """Knowledge-base chunk for Feature 5. owner_user_id restricts visibility:
    a chunk is only retrievable by the user it belongs to.
    """

    __tablename__ = "policy_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    owner_user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    source_file: Mapped[str] = mapped_column(String)
    version: Mapped[str] = mapped_column(String, default="")
    status: Mapped[str] = mapped_column(String, default="active")  # active|superseded
    chunk_index: Mapped[int] = mapped_column(Integer, default=0)
    text: Mapped[str] = mapped_column(Text)
    embedding_json: Mapped[str] = mapped_column(Text)  # JSON list[float]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class FailureToggle(Base):
    """In plain words: a light switch for "make this tool pretend to break."
    The CLI's /simulate-fail command sets `remaining` to 1 for a tool name;
    the next time that tool is called it throws an error on purpose (and
    `remaining` goes back to 0), so we can demo failure-handling on demand,
    the same way every time.

    Reproducible failure injection (Feature 7): when remaining > 0 for a
    tool_name, the next matching call raises a simulated ToolFailure and
    `remaining` is decremented.
    """

    __tablename__ = "failure_toggles"

    tool_name: Mapped[str] = mapped_column(String, primary_key=True)
    remaining: Mapped[int] = mapped_column(Integer, default=0)
