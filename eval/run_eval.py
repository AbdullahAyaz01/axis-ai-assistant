"""Runs eval/cases.py against the live orchestrator (real Gemini calls, real
DB) and writes actual results into evaluation_results.csv, matching the
assessment package's template header plus the brief's required measures.

Usage:
    python -m scripts.seed --reset   # fresh DB first
    python -m eval.run_eval
"""
from __future__ import annotations

import csv
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.llm_router import QuotaExceededError
from app.agent.orchestrator import handle_turn
from app.auth import SessionContext, resolve_user
from app.db import get_session
from app.models import User
from eval.cases import CASES

FIELDNAMES = [
    "case_id",
    "feature",
    "initial_state",
    "input_or_steps",
    "expected_outcome",
    "actual_outcome",
    "status_pass_fail_not_run",
    "latency_ms",
    "llm_calls",
    "estimated_cost_usd",
    "evidence_or_notes",
]


def run_case(case) -> dict:
    user_id = resolve_user(case.user_token)
    ctx = SessionContext(user_id=user_id, session_id=case.session_id)

    total_latency = 0.0
    total_llm_calls = 0
    total_cost = 0.0
    results = []

    try:
        with get_session() as db:
            user_row = db.get(User, user_id)
            user_name = user_row.name if user_row else user_id
            if case.setup:
                case.setup(db, ctx)

        for turn in case.turns:
            with get_session() as db:
                result = handle_turn(db, ctx, user_name, turn)
            results.append(result)
            total_latency += result.metrics.latency_ms
            total_llm_calls += result.metrics.llm_calls
            total_cost += result.metrics.estimated_cost_usd

        with get_session() as db:
            passed, evidence = case.check(db, ctx, results)

        status = "pass" if passed else "fail"
        actual_outcome = results[-1].reply if results else "(no reply)"
    except QuotaExceededError:
        raise
    except Exception as e:  # noqa: BLE001 -- eval harness must never crash mid-run
        status = "fail"
        actual_outcome = f"EXCEPTION: {e}"
        evidence = traceback.format_exc(limit=3)

    return {
        "case_id": case.case_id,
        "feature": case.feature,
        "initial_state": case.initial_state,
        "input_or_steps": " | ".join(case.turns),
        "expected_outcome": case.expected_outcome,
        "actual_outcome": actual_outcome.replace("\n", " ")[:500],
        "status_pass_fail_not_run": status,
        "latency_ms": round(total_latency, 1),
        "llm_calls": total_llm_calls,
        "estimated_cost_usd": round(total_cost, 6),
        "evidence_or_notes": evidence,
    }


def main() -> None:
    rows = []
    quota_hit_at = None
    for case in CASES:
        print(f"Running {case.case_id}: {case.feature} ...", flush=True)
        try:
            row = run_case(case)
        except QuotaExceededError as e:
            print(f"  -> QUOTA EXCEEDED, stopping run: {e}", flush=True)
            quota_hit_at = case.case_id
            break
        print(f"  -> {row['status_pass_fail_not_run']}: {row['evidence_or_notes'][:150]}", flush=True)
        rows.append(row)

    if quota_hit_at:
        run_case_ids = {r["case_id"] for r in rows}
        for case in CASES:
            if case.case_id not in run_case_ids:
                rows.append(
                    {
                        "case_id": case.case_id,
                        "feature": case.feature,
                        "initial_state": case.initial_state,
                        "input_or_steps": " | ".join(case.turns),
                        "expected_outcome": case.expected_outcome,
                        "actual_outcome": "(not run)",
                        "status_pass_fail_not_run": "not_run",
                        "latency_ms": 0,
                        "llm_calls": 0,
                        "estimated_cost_usd": 0.0,
                        "evidence_or_notes": f"Stopped: Gemini free-tier daily quota exhausted at {quota_hit_at}.",
                    }
                )

    out_path = Path(__file__).resolve().parent / "evaluation_results.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    n_pass = sum(1 for r in rows if r["status_pass_fail_not_run"] == "pass")
    print(f"\n{n_pass}/{len(rows)} passed. Wrote {out_path}")


if __name__ == "__main__":
    main()
