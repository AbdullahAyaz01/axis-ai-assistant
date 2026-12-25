"""Approach B (comparison baseline): a deterministic regex/keyword intent
router. Used ONLY by research/experiment.py to produce a measured comparison
against Approach A (Gemini function-calling) on the same test utterances --
it is not wired into the live orchestrator, since it cannot generate email
bodies, resolve dates with real judgment, or hold a multi-turn plan the way
the LLM router does. That gap is itself part of the documented trade-off.

Returns one of the same intent labels used to normalize the LLM router's
tool-call choice in research/experiment.py, so both approaches are scored
on a common scale.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_RULES: list[tuple[str, re.Pattern]] = [
    ("set_preference", re.compile(r"\b(never|always|by default|from now on|default(s)? to)\b", re.I)),
    ("search_knowledge", re.compile(r"\b(polic(y|ies)|guideline|rule)s?\b", re.I)),
    ("create_reminder", re.compile(r"\bremind(er)?\b", re.I)),
    ("draft_email", re.compile(r"\b(draft|follow[- ]?up (message|email)|write (an|a) email)\b", re.I)),
    ("check_availability", re.compile(r"\b(am i free|available|availability|any conflicts?)\b", re.I)),
    (
        "create_meeting",
        re.compile(r"\b(schedule|book|set up|arrange|meeting|meet with)\b", re.I),
    ),
    ("search_contact", re.compile(r"\b(find|look ?up|who is|contact (info|details)? for)\b", re.I)),
]


@dataclass
class RuleResult:
    intent: str
    matched_rule: str | None


def classify(text: str) -> RuleResult:
    for intent, pattern in _RULES:
        if pattern.search(text):
            return RuleResult(intent=intent, matched_rule=pattern.pattern)
    return RuleResult(intent="unknown", matched_rule=None)
