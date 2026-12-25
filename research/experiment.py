"""Required research experiment: implement and compare two approaches to one
technical problem (tool routing) on the SAME fixed test inputs, reporting
measured accuracy, latency, call count and cost -- not a theoretical
comparison.

Approach A: Gemini native function-calling (app.agent.llm_router), one call
per utterance, scored by its first tool call mapped to an intent label.
Approach B: deterministic regex/keyword router (app.agent.rule_router).

Usage:
    python -m research.experiment
Writes research/experiment_results.csv and prints a summary table.
"""
from __future__ import annotations

import csv  # standard library: write the results table to a .csv file
import sys  # standard library: used below to add the project root to Python's import path
from dataclasses import dataclass  # standard library: quick way to build a simple "value" class
from pathlib import Path  # standard library: file/folder paths

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.llm_router import QuotaExceededError, call_llm
from app.agent.metrics import estimate_cost_usd
from app.agent.orchestrator import TOOLS
from app.agent.rule_router import classify as rule_classify
from app.config import GEMINI_MODEL

TOOL_NAME_TO_INTENT = {
    "search_or_create_contact": "search_contact",
    "check_availability": "check_availability",
    "propose_meeting": "create_meeting",
    "confirm_pending_action": "create_meeting",
    "create_reminder": "create_reminder",
    "draft_email": "draft_email",
    "search_knowledge_base": "search_knowledge",
    "set_preference": "set_preference",
}

MINIMAL_SYSTEM_PROMPT = (
    "You are a routing component. For the user's message, call exactly the one tool "
    "that best represents the primary action requested. Do not ask clarifying questions; "
    "make your best single tool call given the information available."
)


@dataclass
class Case:
    utterance: str
    expected_intent: str


TEST_CASES: list[Case] = [
    Case("Schedule a meeting with Ahmed Raza tomorrow at 2pm.", "create_meeting"),
    Case("Check if I'm free tomorrow afternoon.", "check_availability"),
    Case("Remind me to call the client in an hour.", "create_reminder"),
    Case("Draft a follow-up email to Sana about the proposal.", "draft_email"),
    Case("What is our policy for scheduling external client meetings?", "search_knowledge"),
    Case("Find the contact details for Usman Tariq.", "search_contact"),
    Case("Never schedule my internal meetings before 11 AM.", "set_preference"),
    Case("Book a meeting with the development team next week.", "create_meeting"),
    Case("Am I available on Thursday morning?", "check_availability"),
    Case("Set a reminder for the quarterly review next Friday.", "create_reminder"),
    Case("Write a follow-up message to Ahmed Khan.", "draft_email"),
    Case("What's our guideline on external meeting durations?", "search_knowledge"),
    Case("Who is Ahmed in my contacts?", "search_contact"),
    Case("By default, keep my meetings to 30 minutes.", "set_preference"),
    Case("Arrange a meeting with this client according to our policy.", "create_meeting"),
    Case("Can you look up Sana Malik's email?", "search_contact"),
    Case("Set up a sync with Ahmed Raza and Usman Tariq tomorrow.", "create_meeting"),
    Case("I'd like a reminder one hour before my next meeting.", "create_reminder"),
    Case("Please check for conflicts before booking anything.", "check_availability"),
    Case("From now on, always draft emails in a formal tone.", "set_preference"),
]


def run_llm_case(case: Case) -> dict:
    """Runs ONE test utterance through Approach A (Gemini function-calling):
    one call_llm() call, taking whatever tool it picked first as its
    predicted intent, and recording real latency/tokens/cost."""
    messages = [
        {"role": "system", "content": MINIMAL_SYSTEM_PROMPT},
        {"role": "user", "content": case.utterance},
    ]
    result = call_llm(messages, TOOLS)
    predicted = "unknown"
    if result.tool_calls:
        predicted = TOOL_NAME_TO_INTENT.get(result.tool_calls[0]["name"], "unknown")
    cost = estimate_cost_usd(GEMINI_MODEL, result.prompt_tokens, result.completion_tokens)
    return {
        "approach": "llm_function_calling",
        "utterance": case.utterance,
        "expected_intent": case.expected_intent,
        "predicted_intent": predicted,
        "correct": predicted == case.expected_intent,
        "latency_ms": round(result.latency_ms, 1),
        "llm_calls": 1,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "estimated_cost_usd": round(cost, 6),
    }


def run_rule_case(case: Case) -> dict:
    """Runs ONE test utterance through Approach B (the regex router) --
    no network call, so latency is just how long the regex matching itself
    took (microseconds), and cost is always $0."""
    import time  # standard library: high-precision timer, used to measure the rule-router's latency

    start = time.perf_counter()
    result = rule_classify(case.utterance)
    latency_ms = (time.perf_counter() - start) * 1000
    return {
        "approach": "rule_based",
        "utterance": case.utterance,
        "expected_intent": case.expected_intent,
        "predicted_intent": result.intent,
        "correct": result.intent == case.expected_intent,
        "latency_ms": round(latency_ms, 3),
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "estimated_cost_usd": 0.0,
    }


def main() -> None:
    """Runs every test case through BOTH approaches, writes all the rows to
    experiment_results.csv, and prints a short accuracy/latency/cost summary
    for each approach."""
    rows: list[dict] = []
    quota_hit = False
    for case in TEST_CASES:
        rows.append(run_rule_case(case))
        try:
            rows.append(run_llm_case(case))
        except QuotaExceededError as e:
            print(f"QUOTA EXCEEDED on '{case.utterance}', stopping LLM-side runs: {e}")
            quota_hit = True
            break

    if quota_hit:
        print(f"Completed {sum(1 for r in rows if r['approach']=='llm_function_calling')} of "
              f"{len(TEST_CASES)} llm_function_calling cases before quota exhaustion.")

    out_path = Path(__file__).resolve().parent / "experiment_results.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for approach in ("rule_based", "llm_function_calling"):
        subset = [r for r in rows if r["approach"] == approach]
        n = len(subset)
        accuracy = sum(r["correct"] for r in subset) / n
        avg_latency = sum(r["latency_ms"] for r in subset) / n
        total_cost = sum(r["estimated_cost_usd"] for r in subset)
        total_calls = sum(r["llm_calls"] for r in subset)
        print(
            f"{approach:22s} accuracy={accuracy:.2%} avg_latency_ms={avg_latency:8.2f} "
            f"llm_calls={total_calls:3d} total_cost_usd={total_cost:.6f}"
        )
    print(f"\nWrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
