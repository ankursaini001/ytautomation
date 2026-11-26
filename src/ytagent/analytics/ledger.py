"""Cost ledger and channel-safety event log.

* Costs (tool, API, GPU, voice ...) are :class:`CostEntry` rows; net revenue = platform payouts - costs.
* Copyright claims, strikes, policy warnings and monetisation changes are stored as append-only
  :class:`AuditLog` entries with action ``policy.<kind>`` on entity ``channel``. The weekly KPI report judges
  them against a target of zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.db.models import AuditLog, Channel, CostCategory, CostEntry, Platform, Video, utcnow

__all__ = [
    "POLICY_EVENT_KINDS",
    "PolicyEvent",
    "list_policy_events",
    "record_cost",
    "record_policy_event",
]

#: Allowed policy event kinds. ``claim`` = Content ID / manual copyright claim, ``strike`` = copyright or
#: Community Guidelines strike, ``policy_warning`` = a warning without a strike, ``monetisation_change`` =
#: limited ads, demonetisation or a YPP / Facebook monetisation status change.
POLICY_EVENT_KINDS: frozenset[str] = frozenset({"claim", "strike", "policy_warning", "monetisation_change"})


@dataclass
class PolicyEvent:
    """A policy event read back from the audit log."""

    id: int
    channel_id: int
    kind: str
    occurred_at: datetime  # naive UTC
    recorded_at: datetime  # naive UTC
    actor: str
    video_id: int | None = None
    platform: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


def record_cost(
    session: Session,
    day: date,
    category: CostCategory | str,
    amount_usd: float,
    description: str,
    channel: Channel | None = None,
    ref: str | None = None,
    *,
    actor: str = audit.SYSTEM,
) -> CostEntry:
    """Record one cost line. ``channel=None`` means a shared cost (server, subscriptions ...).

    When ``ref`` is given (e.g. a Claude request id or invoice number) the call is idempotent: an existing entry
    with the same ``ref``, ``category`` and ``day`` is returned unchanged instead of being counted twice.

    Raises:
        ValueError: unknown category, or an amount that is negative, NaN or infinite.
    """
    try:
        cat = category if isinstance(category, CostCategory) else CostCategory(str(category).strip().lower())
    except ValueError:
        allowed = ", ".join(c.value for c in CostCategory)
        raise ValueError(f"unknown cost category {category!r}; expected one of {allowed}") from None
    amount = float(amount_usd)
    if math.isnan(amount) or math.isinf(amount) or amount < 0:
        raise ValueError(f"cost amount must be a finite, non-negative USD value (got {amount_usd!r})")
    if channel is not None and channel.id is None:
        session.flush()

    if ref:
        existing = session.scalars(
            select(CostEntry).where(CostEntry.ref == ref, CostEntry.category == cat, CostEntry.day == day)
        ).first()
        if existing is not None:
            return existing

    entry = CostEntry(
        day=day,
        channel_id=channel.id if channel is not None else None,
        category=cat,
        amount_usd=round(amount, 6),
        description=(description or "")[:500],
        ref=ref,
    )
    session.add(entry)
    session.flush()
    audit.record(
        session, actor, "cost.recorded", "cost_entry", entry.id,
        day=day.isoformat(), category=cat.value, amount_usd=entry.amount_usd,
        channel_id=entry.channel_id, ref=ref,
    )
    return entry


def _naive_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is None else dt.astimezone(UTC).replace(tzinfo=None)


def record_policy_event(
    session: Session,
    channel: Channel,
    kind: str,
    details: dict[str, Any] | None,
    actor: str,
    *,
    occurred_at: datetime | date | None = None,
    video: Video | None = None,
    platform: Platform | str | None = None,
) -> AuditLog:
    """Log a copyright claim, strike, policy warning or monetisation change for ``channel``.

    Stored as an append-only audit entry: action ``policy.<kind>``, entity ``channel``. ``details`` is free-form
    (claimant, policy name, the platform's message, the action taken ...) and is kept verbatim under ``info``.

    Args:
        occurred_at: when the platform issued it (defaults to now). A ``date`` is taken as midnight UTC.
        video: the affected video, if any.
        platform: "youtube" or "facebook".

    Raises:
        ValueError: unknown ``kind`` or platform, or a video from another channel.
    """
    kind = (kind or "").strip().lower()
    if kind not in POLICY_EVENT_KINDS:
        raise ValueError(f"unknown policy event kind {kind!r}; expected one of {sorted(POLICY_EVENT_KINDS)}")
    if channel.id is None:
        session.flush()
    plat: str | None = None
    if platform is not None:
        try:
            plat = Platform(platform.value if isinstance(platform, Platform) else str(platform).lower()).value
        except ValueError:
            raise ValueError(f"unknown platform {platform!r}") from None
    if video is not None:
        if video.id is None:
            session.flush()
        if video.channel_id != channel.id:
            raise ValueError(f"video #{video.id} belongs to channel #{video.channel_id}, not #{channel.id}")

    if occurred_at is None:
        when = utcnow()
    elif isinstance(occurred_at, datetime):
        when = _naive_utc(occurred_at)
    else:
        when = datetime(occurred_at.year, occurred_at.month, occurred_at.day)

    entry = audit.record(
        session, actor, f"policy.{kind}", "channel", channel.id,
        kind=kind, occurred_at=when.isoformat(), video_id=video.id if video is not None else None,
        platform=plat, info=dict(details or {}),
    )
    session.flush()
    return entry


def list_policy_events(
    session: Session,
    channel: Channel,
    start: date | datetime | None = None,
    end: date | datetime | None = None,
    kinds: set[str] | frozenset[str] | None = None,
) -> list[PolicyEvent]:
    """Policy events for ``channel`` whose occurrence time falls in ``[start, end]``, oldest first.

    A ``date`` bound is inclusive of the whole day. ``None`` bounds are open. ``kinds`` filters by kind.
    """
    wanted = POLICY_EVENT_KINDS if kinds is None else frozenset(k.lower() for k in kinds)
    unknown = wanted - POLICY_EVENT_KINDS
    if unknown:
        raise ValueError(f"unknown policy event kinds {sorted(unknown)}")

    lo = start if isinstance(start, datetime) else (datetime(start.year, start.month, start.day) if start else None)
    if isinstance(end, datetime):
        hi_exclusive = None
        hi_inclusive: datetime | None = _naive_utc(end)
    elif end is not None:
        hi_exclusive = datetime(end.year, end.month, end.day) + timedelta(days=1)
        hi_inclusive = None
    else:
        hi_exclusive = hi_inclusive = None
    if lo is not None:
        lo = _naive_utc(lo)

    stmt = (
        select(AuditLog)
        .where(
            AuditLog.entity == "channel",
            AuditLog.entity_id == str(channel.id),
            AuditLog.action.in_([f"policy.{k}" for k in wanted]),
        )
        .order_by(AuditLog.at, AuditLog.id)
    )
    events: list[PolicyEvent] = []
    for row in session.scalars(stmt):
        d = row.details or {}
        try:
            occurred = datetime.fromisoformat(str(d.get("occurred_at"))) if d.get("occurred_at") else row.at
        except ValueError:
            occurred = row.at
        occurred = _naive_utc(occurred)
        if lo is not None and occurred < lo:
            continue
        if hi_exclusive is not None and occurred >= hi_exclusive:
            continue
        if hi_inclusive is not None and occurred > hi_inclusive:
            continue
        vid = d.get("video_id")
        events.append(PolicyEvent(
            id=row.id,
            channel_id=channel.id,
            kind=row.action.split(".", 1)[1],
            occurred_at=occurred,
            recorded_at=row.at,
            actor=row.actor,
            video_id=int(vid) if vid is not None else None,
            platform=d.get("platform"),
            details=dict(d.get("info") or {}),
        ))
    events.sort(key=lambda e: (e.occurred_at, e.id))
    return events

