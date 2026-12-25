"""Primary demo interface.

Usage:
    python -m app.cli --user token_a
    python -m app.cli --user token_b --session s2

Slash commands:
    /simulate-fail <tool_name>   arm a one-shot simulated failure (Feature 7)
    /whoami                      show the authenticated user id
    /reset-session                clear this session's conversation + pending action
    /quit
"""
from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.orchestrator import handle_turn
from app.auth import AuthError, SessionContext, resolve_user
from app.db import get_session, init_db
from app.models import ConversationMessage, PendingAction, User
from app.tools._failure import arm_failure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="auth token, e.g. token_a or token_b")
    parser.add_argument("--session", default=None, help="session id (default: random)")
    args = parser.parse_args()

    try:
        user_id = resolve_user(args.user)
    except AuthError as e:
        print(f"Authentication failed: {e}")
        sys.exit(1)

    init_db()
    session_id = args.session or str(uuid.uuid4())[:8]
    ctx = SessionContext(user_id=user_id, session_id=session_id)

    with get_session() as db:
        user_row = db.get(User, user_id)
        user_name = user_row.name if user_row else user_id

    print(f"Authenticated as {user_name} ({user_id}). Session: {session_id}")
    print("Type a message, or /quit to exit. /simulate-fail <tool> to arm a failure.\n")

    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in ("/quit", "/exit"):
            break
        if text == "/whoami":
            print(f"user_id={user_id} session_id={session_id}")
            continue
        if text == "/reset-session":
            with get_session() as db:
                db.query(ConversationMessage).filter_by(session_id=session_id).delete()
                db.query(PendingAction).filter_by(session_id=session_id).delete()
            print("Session cleared.")
            continue
        if text.startswith("/simulate-fail"):
            parts = text.split()
            if len(parts) != 2:
                print("Usage: /simulate-fail <tool_name>")
                continue
            with get_session() as db:
                arm_failure(db, parts[1], times=1)
            print(f"Armed a one-shot simulated failure for tool '{parts[1]}'.")
            continue

        with get_session() as db:
            result = handle_turn(db, ctx, user_name, text)

        print(result.reply)
        m = result.metrics
        print(
            f"  [llm_calls={m.llm_calls} tools={m.tool_calls} "
            f"tokens_in={m.prompt_tokens} tokens_out={m.completion_tokens} "
            f"latency_ms={m.latency_ms:.0f} est_cost_usd={m.estimated_cost_usd:.6f}]"
        )


if __name__ == "__main__":
    main()
