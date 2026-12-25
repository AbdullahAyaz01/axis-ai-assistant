"""Simulated authentication (Feature 8).

The brief requires at least two independent authenticated-or-securely-simulated
identities, and explicitly forbids trusting a user id supplied only by the
model or chat text. We simulate real auth with static bearer tokens: a client
(CLI or API caller) presents a token, the server resolves it to a user_id
*once* at session start, and that resolved value -- never anything parsed out
of a message or out of the LLM's tool-call arguments -- is threaded through
every DB query and tool call for the rest of the session.
"""
from __future__ import annotations

from dataclasses import dataclass

# Static token -> user_id map. In a production system these would be hashed,
# rotated, and backed by a real identity provider; here they only need to
# demonstrate server-side-enforced isolation between two distinct identities.
TOKENS = {
    "token_a": "user_a",
    "token_b": "user_b",
}


class AuthError(Exception):
    pass


@dataclass(frozen=True)
class SessionContext:
    user_id: str
    session_id: str


def resolve_user(token: str) -> str:
    user_id = TOKENS.get(token)
    if user_id is None:
        raise AuthError(f"Invalid or unknown token: {token!r}")
    return user_id
