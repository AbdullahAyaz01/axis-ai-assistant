"""Seed/reset the database from fixtures/seed_data.json and fixtures/policies/.

PLAIN-ENGLISH SUMMARY: this is the script that fills an empty database with
starting data -- two fake users, their contacts/calendar/preferences, and the
company policy documents. Run this once before using the app, and any time
you want a clean slate (`--reset` wipes everything first).

Usage:
    python -m scripts.seed            # seed (idempotent-ish: clears and reloads)
    python -m scripts.seed --reset    # drop all tables first, then seed

Respects the sample data's documented isolation rule: policies are imported
under the owner declared in each file's header, never exposed to both users.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.rag import ingest_policy_file
from app.db import get_session, init_db, reset_db
from app.models import Contact, Meeting, Preference, Reminder, User
from app.timeutil import parse_iso_to_utc_naive

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def seed() -> None:
    init_db()
    seed_data = json.loads((FIXTURES_DIR / "seed_data.json").read_text(encoding="utf-8"))

    with get_session() as session:
        for user in seed_data["users"]:
            session.merge(User(id=user["id"], name=user["name"]))
        session.flush()

        for user in seed_data["users"]:
            uid = user["id"]
            for c in user.get("contacts", []):
                session.add(
                    Contact(
                        user_id=uid,
                        name=c["name"],
                        email=c.get("email"),
                        phone=c.get("phone"),
                        type=c.get("type", "external"),
                        source="seed",
                    )
                )
            for m in user.get("calendar", []):
                session.add(
                    Meeting(
                        user_id=uid,
                        title=m["title"],
                        start=parse_iso_to_utc_naive(m["start"]),
                        end=parse_iso_to_utc_naive(m["end"]),
                        status="confirmed",
                    )
                )
            for p in user.get("preferences", []):
                session.add(Preference(user_id=uid, key=p["key"], value=p["value"]))
            for r in user.get("reminders", []):
                session.add(
                    Reminder(
                        user_id=uid,
                        text=r["text"],
                        remind_at=parse_iso_to_utc_naive(r["remind_at"]),
                    )
                )

        policies_dir = FIXTURES_DIR / "policies"
        total_chunks = 0
        for policy_file in sorted(policies_dir.glob("*.txt")):
            # default_owner is a fallback only; parse_policy_file reads the
            # real "Owner:" header line from each file.
            total_chunks += ingest_policy_file(session, policy_file, default_owner="user_a")

    print(f"Seeded {len(seed_data['users'])} users and {total_chunks} policy chunks "
          f"from {FIXTURES_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="drop all tables before seeding")
    args = parser.parse_args()

    if args.reset:
        reset_db()
        print("Dropped and recreated all tables.")

    seed()


if __name__ == "__main__":
    main()
