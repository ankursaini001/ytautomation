"""YouTube Data API v3 quota accounting.

Google gives each Cloud project a daily unit budget (default 10,000) that resets at midnight Pacific time, so
usage is keyed by the America/Los_Angeles calendar date, not UTC and not the channel's timezone. Every call
the agent makes goes through :meth:`QuotaTracker.ensure` *before* the request (so an upload is never started
that the budget cannot finish) and :meth:`QuotaTracker.spend` to record it as a ``QuotaUsage`` row.

The YouTube Analytics API has its own, separate quota and is not tracked here.

Since June 1, 2026 quota is *granular*: ``videos.insert`` and ``search.list`` each have their own bucket (100
calls a day by default, 1 unit per call), and every other method shares the default 10,000-unit bucket
(``thumbnails.set`` 50, ``videos.update`` 50, ``captions.insert`` 400, ``videos.list`` 1 ...). Values follow
https://developers.google.com/youtube/v3/determine_quota_cost (checked November 2026) and can be overridden
per tracker.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ytagent.db.models import QuotaUsage
from ytagent.db.usage import add_usage_row

log = logging.getLogger(__name__)

PACIFIC = ZoneInfo("America/Los_Angeles")
API_NAME = "youtube_data_v3"

DEFAULT_BUCKET = "default"
#: Methods with their own daily bucket (granular quota, June 2026): calls per Pacific day.
SEPARATE_BUCKETS: dict[str, int] = {"videos.insert": 100, "search.list": 100}

#: Units charged per call (in the method's own bucket for SEPARATE_BUCKETS, else in the shared bucket).
DEFAULT_UNIT_COSTS: dict[str, int] = {
    "videos.list": 1,
    "channels.list": 1,
    "playlistItems.list": 1,
    "commentThreads.list": 1,
    "search.list": 1,
    "videos.insert": 1,
    "videos.update": 50,
    "thumbnails.set": 50,
    "captions.insert": 400,
    "playlistItems.insert": 50,
}


class QuotaExceeded(RuntimeError):
    """Raised before a call that would push today's (Pacific) usage past the daily limit, or when Google
    itself reports the quota exhausted."""


def pacific_date(at: datetime | None = None) -> date:
    """The Pacific-time calendar date of ``at`` (naive values are treated as UTC); defaults to now."""
    if at is None:
        at = datetime.now(UTC)
    elif at.tzinfo is None:
        at = at.replace(tzinfo=UTC)
    return at.astimezone(PACIFIC).date()


class QuotaTracker:
    """Records and enforces Data API unit spend for one Google Cloud project.

    Rows are added to ``session`` and flushed; committing is the caller's job (usually ``session_scope``). The
    units are spent at Google even if the caller's work fails, so rows are tracked with
    :func:`ytagent.db.usage.add_usage_row` and survive :func:`~ytagent.db.usage.rollback_preserving_usage`.

    Args:
        session: SQLAlchemy session holding ``QuotaUsage`` rows.
        daily_limit: units per Pacific day in the shared bucket; defaults to ``settings.youtube_daily_quota``.
        costs: overrides/additions merged over :data:`DEFAULT_UNIT_COSTS`.
        buckets: methods with their own daily limit, merged over :data:`SEPARATE_BUCKETS`.
        api: value stored in ``QuotaUsage.api``.
        clock: returns the current time (aware or naive-UTC); injectable for tests.
    """

    def __init__(
        self,
        session: Session,
        daily_limit: int | None = None,
        *,
        costs: Mapping[str, int] | None = None,
        buckets: Mapping[str, int] | None = None,
        api: str = API_NAME,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if daily_limit is None:
            from ytagent.config import get_settings

            daily_limit = get_settings().youtube_daily_quota
        if daily_limit < 0:
            raise ValueError("daily_limit must be >= 0")
        self.session = session
        self.daily_limit = int(daily_limit)
        self.costs: dict[str, int] = {**DEFAULT_UNIT_COSTS, **(costs or {})}
        self.buckets: dict[str, int] = {**SEPARATE_BUCKETS, **(buckets or {})}
        self.api = api
        self._clock = clock or (lambda: datetime.now(UTC))

    # ------------------------------------------------------------ queries
    def today(self) -> date:
        """Current quota day (Pacific calendar date)."""
        return pacific_date(self._clock())

    def cost(self, op: str, n: int = 1) -> int:
        """Units for ``n`` calls of ``op``. Unknown operations raise so nothing is silently under-counted."""
        if n < 0:
            raise ValueError("n must be >= 0")
        try:
            return self.costs[op] * n
        except KeyError:
            raise KeyError(
                f"no quota cost known for {op!r}; add it to DEFAULT_UNIT_COSTS or pass costs={{...}}"
            ) from None

    def bucket_of(self, op: str) -> str:
        """The bucket ``op`` draws from: its own name for separately metered methods, else ``"default"``."""
        return op if op in self.buckets else DEFAULT_BUCKET

    def limit_for(self, bucket: str = DEFAULT_BUCKET) -> int:
        return self.daily_limit if bucket == DEFAULT_BUCKET else int(self.buckets[bucket])

    def used_today(self, bucket: str = DEFAULT_BUCKET) -> int:
        """Units recorded for the current Pacific day in ``bucket`` (default: the shared bucket)."""
        query = select(func.coalesce(func.sum(QuotaUsage.units), 0)).where(
            QuotaUsage.day_pt == self.today(), QuotaUsage.api == self.api
        )
        if bucket == DEFAULT_BUCKET:
            query = query.where(QuotaUsage.operation.not_in(list(self.buckets)))
        else:
            query = query.where(QuotaUsage.operation == bucket)
        return int(self.session.scalar(query) or 0)

    def remaining(self, bucket: str = DEFAULT_BUCKET) -> int:
        """Units left today in ``bucket`` (never negative)."""
        return max(0, self.limit_for(bucket) - self.used_today(bucket))

    # ------------------------------------------------------------ enforcement
    def ensure(self, op: str, n: int = 1) -> None:
        """Raise :class:`QuotaExceeded` if ``n`` calls of ``op`` do not fit in today's remaining budget."""
        self.ensure_many([(op, n)])

    def ensure_many(self, ops: Iterable[tuple[str, int]]) -> None:
        """Like :meth:`ensure` for a planned sequence of calls (e.g. upload + thumbnail + captions); every
        bucket the plan touches must have room."""
        ops = list(ops)
        needed: dict[str, int] = {}
        for op, n in ops:
            bucket = self.bucket_of(op)
            needed[bucket] = needed.get(bucket, 0) + self.cost(op, n)
        for bucket, units in needed.items():
            remaining = self.remaining(bucket)
            if units > remaining:
                plan = ", ".join(f"{op}x{n}" for op, n in ops)
                where = "the shared bucket" if bucket == DEFAULT_BUCKET else f"the {bucket} bucket"
                raise QuotaExceeded(
                    f"YouTube Data API quota: {plan} needs {units} units from {where} but only "
                    f"{remaining} of {self.limit_for(bucket)} remain for {self.today().isoformat()} "
                    "(Pacific). "
                    "Quota resets at midnight Pacific time; request a quota increase in Google Cloud Console "
                    "before scaling uploads."
                )

    def spend(self, op: str, n: int = 1) -> QuotaUsage:
        """Record ``n`` calls of ``op`` against today's Pacific date."""
        units = self.cost(op, n)
        row = QuotaUsage(day_pt=self.today(), api=self.api, operation=op, units=units)
        add_usage_row(self.session, row)
        self.session.flush()
        log.debug("quota: %s x%d = %d units (%d left)", op, n, units, self.remaining())
        return row

    def charge(self, op: str, n: int = 1) -> QuotaUsage:
        """:meth:`ensure` then :meth:`spend` - the usual pattern right before issuing a request."""
        self.ensure(op, n)
        return self.spend(op, n)
