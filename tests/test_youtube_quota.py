from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from ytagent.db.models import QuotaUsage
from ytagent.platforms.youtube.quota import (
    DEFAULT_UNIT_COSTS,
    SEPARATE_BUCKETS,
    QuotaExceeded,
    QuotaTracker,
    pacific_date,
)


class Clock:
    def __init__(self, dt: datetime):
        self.dt = dt

    def __call__(self) -> datetime:
        return self.dt


def test_pacific_date_handles_standard_and_daylight_time():
    # PST (UTC-8): 07:59 UTC is still the previous day in California
    assert pacific_date(datetime(2026, 11, 25, 7, 59, tzinfo=UTC)) == date(2026, 11, 24)
    assert pacific_date(datetime(2026, 11, 25, 8, 0, tzinfo=UTC)) == date(2026, 11, 25)
    # PDT (UTC-7)
    assert pacific_date(datetime(2026, 7, 1, 6, 59)) == date(2026, 6, 30)  # naive = UTC
    assert pacific_date(datetime(2026, 7, 1, 7, 0)) == date(2026, 7, 1)


def test_spend_records_rows_on_pacific_date(session):
    clock = Clock(datetime(2026, 11, 25, 6, 30, tzinfo=UTC))  # 22:30 on the 24th in Pacific
    q = QuotaTracker(session, daily_limit=10_000, clock=clock)
    q.spend("videos.insert")
    q.spend("videos.list", 3)
    rows = session.query(QuotaUsage).order_by(QuotaUsage.id).all()
    assert [(r.day_pt, r.operation, r.units, r.api) for r in rows] == [
        (date(2026, 11, 24), "videos.insert", 1, "youtube_data_v3"),
        (date(2026, 11, 24), "videos.list", 3, "youtube_data_v3"),
    ]
    assert q.used_today() == 3  # uploads have their own bucket (granular quota, June 2026)
    assert q.remaining() == 10_000 - 3
    assert q.used_today("videos.insert") == 1 and q.remaining("videos.insert") == 99


def test_quota_resets_at_pacific_midnight_not_utc_midnight(session):
    clock = Clock(datetime(2026, 11, 25, 1, 0, tzinfo=UTC))  # UTC already the 25th; Pacific the 24th
    q = QuotaTracker(session, daily_limit=2000, clock=clock)
    q.spend("videos.update")
    q.spend("videos.insert")
    clock.dt = datetime(2026, 11, 25, 7, 59, tzinfo=UTC)  # still the 24th in Pacific
    assert q.used_today() == 50 and q.used_today("videos.insert") == 1
    clock.dt = datetime(2026, 11, 25, 8, 0, tzinfo=UTC)  # midnight PST
    assert q.used_today() == 0 and q.used_today("videos.insert") == 0
    assert q.remaining() == 2000


def test_ensure_raises_before_exceeding(session):
    q = QuotaTracker(session, daily_limit=400, buckets={"videos.insert": 2},
                     clock=Clock(datetime(2026, 11, 24, 18, 0, tzinfo=UTC)))
    q.ensure("videos.insert", 2)  # fits its own bucket
    q.spend("videos.insert")
    with pytest.raises(QuotaExceeded, match="videos.insert bucket"):
        q.ensure("videos.insert", 2)
    q.ensure("videos.update", 8)  # 400 units fit the shared bucket exactly
    with pytest.raises(QuotaExceeded, match="shared bucket"):
        q.ensure_many([("videos.update", 8), ("videos.list", 1)])
    with pytest.raises(QuotaExceeded):  # every bucket of a plan must have room
        q.ensure_many([("videos.insert", 2), ("videos.list", 1)])
    assert session.query(QuotaUsage).count() == 1  # ensure never records anything


def test_six_uploads_a_day_fit_the_default_quota(session):
    """5 Shorts + 1 long video with thumbnails, playlists and captions (the kids channel's daily plan)."""
    q = QuotaTracker(session, daily_limit=10_000)
    q.ensure_many([("videos.insert", 6), ("thumbnails.set", 6), ("playlistItems.insert", 6),
                   ("captions.insert", 6), ("videos.list", 60)])
    assert SEPARATE_BUCKETS == {"videos.insert": 100, "search.list": 100}


def test_charge_and_cost_overrides(session):
    q = QuotaTracker(session, daily_limit=500, costs={"search.list": 20, "custom.op": 7})
    assert q.cost("search.list", 2) == 40
    assert q.cost("custom.op") == 7
    assert DEFAULT_UNIT_COSTS["search.list"] == 1  # module constant untouched
    q.charge("custom.op")
    q.charge("search.list")
    assert q.used_today() == 7 and q.used_today("search.list") == 20


def test_unknown_operation_is_rejected(session):
    q = QuotaTracker(session, daily_limit=100)
    with pytest.raises(KeyError, match="no quota cost"):
        q.ensure("videos.rate")


def test_default_limit_comes_from_settings(session):
    from ytagent.config import get_settings

    assert QuotaTracker(session).daily_limit == get_settings().youtube_daily_quota
