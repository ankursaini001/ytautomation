"""Actor identities and the append-only audit log.

Actors are plain strings so they survive serialisation:
  ``human:<name>``  – a person (approvals, sign-offs, cap changes)
  ``agent:<module>`` – an automated module (research, publisher, analytics ...)
  ``system``         – scheduler / migrations
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from ytagent.db.models import AuditLog


def human(name: str) -> str:
    name = name.strip()
    if not name:
        raise ValueError("human actor needs a name")
    return f"human:{name}"


def agent(module: str) -> str:
    return f"agent:{module}"


SYSTEM = "system"


def is_human(actor: str | None) -> bool:
    return bool(actor) and actor.startswith("human:") and len(actor) > len("human:")


def record(
    session: Session,
    actor: str,
    action: str,
    entity: str,
    entity_id: Any = None,
    **details: Any,
) -> AuditLog:
    entry = AuditLog(
        actor=actor,
        action=action,
        entity=entity,
        entity_id=None if entity_id is None else str(entity_id),
        details={k: _jsonable(v) for k, v in details.items()},
    )
    session.add(entry)
    return entry


def _jsonable(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_jsonable(x) for x in v]
    if hasattr(v, "value"):  # enums
        return v.value
    return str(v)
