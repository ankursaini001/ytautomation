from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from ytagent.db.models import Base
from ytagent.db.usage import rollback_preserving_usage

_engines: dict[str, Engine] = {}


def get_engine(url: str | None = None) -> Engine:
    if url is None:
        from ytagent.config import get_settings

        settings = get_settings()
        settings.ensure_dirs()
        url = settings.database_url
    if url not in _engines:
        kwargs: dict = {"future": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        engine = create_engine(url, **kwargs)
        if url.startswith("sqlite"):

            @event.listens_for(engine, "connect")
            def _fk_on(dbapi_conn, _):  # enforce FK constraints in SQLite
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA foreign_keys=ON")
                cur.close()

        _engines[url] = engine
    return _engines[url]


def init_db(engine: Engine | None = None) -> Engine:
    engine = engine or get_engine()
    Base.metadata.create_all(engine)
    return engine


def make_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    return sessionmaker(bind=engine or get_engine(), expire_on_commit=False, future=True)


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    session = make_session_factory(engine)()
    try:
        yield session
        session.commit()
    except Exception:
        # API quota and LLM cost already spent stay recorded even though the work is rolled back.
        rollback_preserving_usage(session)
        raise
    finally:
        session.close()
