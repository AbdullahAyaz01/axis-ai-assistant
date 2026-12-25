"""Points the app at an isolated throwaway SQLite file before any app module
is imported, so tests never touch the real dev database in data/app.db.
"""
from __future__ import annotations

import os
import tempfile

_tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp_db.close()
os.environ["APP_DB_PATH"] = _tmp_db.name
os.environ.setdefault("REFERENCE_NOW", "2030-04-15T09:00:00+05:00")

import pytest  # noqa: E402

from app.db import SessionLocal, reset_db  # noqa: E402
from app.models import User  # noqa: E402


@pytest.fixture()
def db_session():
    reset_db()
    with SessionLocal() as session:
        session.add(User(id="user_a", name="Amina Test"))
        session.add(User(id="user_b", name="Bilal Test"))
        session.commit()
        yield session
