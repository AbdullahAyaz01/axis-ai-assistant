"""Reproducible tool-failure injection (Feature 7).

A failure is armed explicitly (via CLI `/simulate-fail <tool>` or the
`arm_failure` API) and fires exactly `times` times on the next matching
tool calls, then stops -- so the same demo script is repeatable on every run
without leaving the tool permanently broken.
"""
from __future__ import annotations

from sqlalchemy.orm import Session  # SQLAlchemy: type of one DB connection/transaction

from app.models import FailureToggle


class ToolFailure(Exception):
    """A custom exception class -- inherits from Python's built-in
    `Exception` (OOP: INHERITANCE). We raise THIS specific type (instead of
    a generic Exception) so the orchestrator's `except ToolFailure` can catch
    exactly our simulated/real tool failures and turn them into a clean
    {"status": "failed", ...} result, without accidentally swallowing some
    other, unrelated bug.
    """

    def __init__(self, tool_name: str, message: str):
        super().__init__(message)  # let the normal Exception machinery store the message
        self.tool_name = tool_name  # extra field so callers know WHICH tool failed


def arm_failure(session: Session, tool_name: str, times: int = 1) -> None:
    """Sets up a tool to fail on its next `times` call(s). Called by the
    CLI's /simulate-fail command and by eval test cases."""
    row = session.get(FailureToggle, tool_name)
    if row is None:
        session.add(FailureToggle(tool_name=tool_name, remaining=times))
    else:
        row.remaining = times


def should_fail(session: Session, tool_name: str) -> bool:
    """Checked at the very top of every real tool function. Returns True
    (and uses up one 'charge') if this tool was armed to fail; otherwise
    returns False and the tool runs normally."""
    row = session.get(FailureToggle, tool_name)
    if row and row.remaining > 0:
        row.remaining -= 1
        return True
    return False
