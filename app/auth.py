"""Simulated authentication (Feature 8).

The brief requires at least two independent authenticated-or-securely-simulated
identities, and explicitly forbids trusting a user id supplied only by the
model or chat text. We simulate real auth with static bearer tokens: a client
(CLI or API caller) presents a token, the server resolves it to a user_id
*once* at session start, and that resolved value -- never anything parsed out
of a message or out of the LLM's tool-call arguments -- is threaded through
every DB query and tool call for the rest of the session.

The GUI (app/gui.py) puts a username+password FORM in front of this same
token system (see DEMO_CREDENTIALS / resolve_credentials below) so the login
screen looks like an ordinary app login instead of a bare token box. It is
still simulated auth underneath -- the brief explicitly allows "authenticated
OR securely simulated" identities and says real credentials aren't required,
so these are openly-documented demo credentials, not a real secret.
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

# Username+password -> token, used only by the GUI's login FORM (app/gui.py)
# so it looks like an ordinary login page instead of a bare "paste a secret"
# box. This is still simulated auth, same as TOKENS above -- these are
# openly-documented demo credentials, not a real secret, matching the
# brief's explicit "authenticated OR securely simulated" wording and "no
# real credentials are required" rule. There is deliberately no password
# hashing/salting here: adding one would LOOK more like real security
# without actually being any more secure for two hardcoded demo accounts,
# which is the kind of complexity-for-its-own-sake the brief asks us to
# avoid ("prioritize reliability over feature count").
DEMO_CREDENTIALS = {
    "amina": {"password": "demo1234", "token": "token_a"},
    "bilal": {"password": "demo1234", "token": "token_b"},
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


def resolve_credentials(username: str, password: str) -> str:
    """Username+password version of resolve_user() above, for the GUI's
    login form. Looks up DEMO_CREDENTIALS and returns the matching TOKEN
    (not a user_id directly) so the caller still goes through the exact
    same resolve_user() path everything else in the app uses -- there is
    only one real route from "something typed at login" to a trusted
    user_id, this function just adds a second front door onto it.
    """
    entry = DEMO_CREDENTIALS.get(username.strip().lower())
    if entry is None or entry["password"] != password:
        raise AuthError("Invalid username or password.")
    return entry["token"]
