"""Reproducible tool-failure injection (Feature 7).

A failure is armed explicitly (via CLI `/simulate-fail <tool>` or the
`arm_failure` API) and fires exactly `times` times on the next matching
tool calls, then stops -- so the same demo script is repeatable on every run
without leaving the tool permanently broken.
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from app.models import FailureToggle


class ToolFailure(Exception):
    def __init__(self, tool_name: str, message: str):
        super().__init__(message)
        self.tool_name = tool_name


def arm_failure(session: Session, tool_name: str, times: int = 1) -> None:
    row = session.get(FailureToggle, tool_name)
    if row is None:
        session.add(FailureToggle(tool_name=tool_name, remaining=times))
    else:
        row.remaining = times


def should_fail(session: Session, tool_name: str) -> bool:
    row = session.get(FailureToggle, tool_name)
    if row and row.remaining > 0:
        row.remaining -= 1
        return True
    return False
