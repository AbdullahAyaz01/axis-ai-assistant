"""SQLite engine/session setup. Single file DB so state persists across
process restarts (Feature 3 requirement)."""
from __future__ import annotations

from contextlib import contextmanager  # standard library: lets a plain function work with Python's "with" syntax
from typing import Iterator  # standard library: type hint for "a thing you can loop over one at a time"

from sqlalchemy import create_engine  # SQLAlchemy: opens the actual connection to the SQLite file
from sqlalchemy.orm import Session, sessionmaker  # SQLAlchemy: Session = one DB transaction; sessionmaker = factory that creates Sessions

from app.config import DB_PATH
from app.models import Base

# `engine` is the one object that actually knows how to talk to the SQLite
# file on disk. `SessionLocal` is a factory: call SessionLocal() any time you
# want a new, independent database transaction.
engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db() -> None:
    """Creates any missing tables. Safe to call every time the app starts --
    if the tables already exist, this does nothing."""
    Base.metadata.create_all(engine)


# This is used EVERYWHERE in the app as `with get_session() as db: ...`.
# It opens a database connection, hands it to you, and when your "with"
# block finishes: if nothing went wrong, it SAVES your changes (commit); if
# something raised an error, it UNDOES your changes (rollback) so we never
# leave the database half-written. Either way, the connection is closed
# afterward.
@contextmanager
def get_session() -> Iterator[Session]:
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reset_db() -> None:
    """Drop and recreate all tables -- used by scripts/seed.py --reset and tests."""
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
