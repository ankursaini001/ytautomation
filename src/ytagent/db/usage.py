"""Usage rows that must outlive the business transaction they were recorded in.

YouTube Data API quota (``QuotaUsage``) and LLM spend (``CostEntry``) are real consumption: once the request has
been made, the units and dollars are gone even if the surrounding work (a research run, an analytics sync) fails
and its transaction is rolled back. Writing them through a second connection does not work on SQLite (the outer
transaction already holds the write lock), so they are written into the caller's session and tracked here:

* :func:`add_usage_row` adds the row and remembers it as "not committed yet";
* a commit forgets the list (the rows are durable);
* :func:`rollback_preserving_usage` rolls back the business work, then re-inserts and commits only the tracked
  usage rows. ``ytagent.db.session.session_scope`` and the orchestrator use it instead of a bare ``rollback()``.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import event, inspect
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)

__all__ = ["add_usage_row", "pending_usage_rows", "rollback_preserving_usage"]

_KEY = "ytagent.uncommitted_usage"


def add_usage_row(session: Session, row: Any) -> Any:
    """Add a usage row (``QuotaUsage`` / ``CostEntry``) to ``session`` so it survives a rollback of the work."""
    session.add(row)
    session.info.setdefault(_KEY, []).append(row)
    return row


def pending_usage_rows(session: Session) -> list[Any]:
    """Usage rows added since the last commit (for tests and diagnostics)."""
    return list(session.info.get(_KEY, []))


@event.listens_for(Session, "after_commit")
def _forget_on_commit(session: Session) -> None:
    session.info.pop(_KEY, None)


@event.listens_for(Session, "after_rollback")
def _forget_on_rollback(session: Session) -> None:
    # A bare rollback loses the rows (callers that care use rollback_preserving_usage, which snapshots first).
    session.info.pop(_KEY, None)


def _snapshot(row: Any) -> tuple[type, dict[str, Any]]:
    state = inspect(row)
    values = {
        c.key: state.dict[c.key]
        for c in row.__table__.columns
        if c.key != "id" and c.key in state.dict and state.dict[c.key] is not None
    }
    return type(row), values


def rollback_preserving_usage(session: Session) -> int:
    """Roll back ``session``, then re-insert and commit the usage rows recorded in the rolled-back transaction.

    Never raises for the re-insert: a failure there is logged (the caller is already handling an error).
    Returns the number of usage rows preserved.
    """
    rows = session.info.pop(_KEY, [])
    snapshots = [_snapshot(r) for r in rows]
    session.rollback()
    if not snapshots:
        return 0
    try:
        for cls, values in snapshots:
            session.add(cls(**values))
        session.commit()
    except Exception:  # noqa: BLE001 - must not mask the caller's original error
        log.exception("could not preserve %d usage row(s) after a rollback", len(snapshots))
        session.rollback()
        return 0
    log.info("preserved %d usage row(s) (API quota / LLM cost) across a rollback", len(snapshots))
    return len(snapshots)
