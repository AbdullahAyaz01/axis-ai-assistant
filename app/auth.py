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

from dataclasses import dataclass  # standard library: quick way to build a simple "value" class

# Static token -> user_id map. In a production system these would be hashed,
# rotated, and backed by a real identity provider; here they only need to
# demonstrate server-side-enforced isolation between two distinct identities.
TOKENS = {
    "token_a": "user_a",
    "token_b": "user_b",
}


class AuthError(Exception):
    """Custom exception (inherits from Exception -- OOP: inheritance).
    Raised when someone passes a token that isn't in TOKENS above."""

    pass


# `frozen=True` makes every SessionContext IMMUTABLE once created -- you
# cannot do `ctx.user_id = "someone_else"` after the fact. That's
# intentional: once we know who is logged in, nothing in the rest of the
# code (including the AI model) should ever be able to change it.
@dataclass(frozen=True)
class SessionContext:
    """Bundles 'who is logged in' (user_id) and 'which conversation'
    (session_id) into one small, read-only object that gets passed around
    instead of two separate loose strings."""

    user_id: str
    session_id: str


def resolve_user(token: str) -> str:
    """The ONE function that turns a login token into a real user_id. Every
    other part of the app trusts whatever this function returned -- never a
    user_id typed in chat or suggested by the AI model.
    """
    user_id = TOKENS.get(token)
    if user_id is None:
        raise AuthError(f"Invalid or unknown token: {token!r}")
    return user_id
