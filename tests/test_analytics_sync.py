"""Analytics sync: video upserts, daily (YouTube) and cumulative (Facebook) metrics, retries, audit."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import httpx
import pytest
from sqlalchemy import func, select

from ytagent.analytics.sync import (
    OPENING_BALANCE_ACTION,
    RetryPolicy,
    SyncError,
    default_window,
    is_transient_error,
    sync_channel,
)
from ytagent.db.models import (
    AuditLog,
    Channel,
    ChannelDailyMetric,
    DailyMetric,
    Platform,
    Video,
    VideoFormat,
    VideoStatus,
)
from ytagent.platforms.base import ChannelMetricRow, MetricsSource, PlatformVideo, VideoMetricRow

D0 = date(2026, 10, 1)


class FakeSource:
    """In-memory MetricsSource. ``rows`` are returned filtered by window and ids, like a real client would."""

    def __init__(self, platform: str, videos=None, rows=None, channel_rows=None, fail=None):
        self.platform = platform
        self.videos: list[PlatformVideo] = list(videos or [])
        self.rows: list[VideoMetricRow] = list(rows or [])
        self.channel_rows: list[ChannelMetricRow] = list(channel_rows or [])
        self.fail = dict(fail or {})  # method name -> list of exceptions to raise first
        self.calls: list[tuple] = []

    def _maybe_fail(self, name: str) -> None:
        pending = self.fail.get(name)
        if pending:
            raise pending.pop(0)

    def list_own_videos(self):
        self.calls.append(("list_own_videos",))
        self._maybe_fail("list_own_videos")
        return iter(self.videos)

    def fetch_video_metrics(self, start, end, video_ids):
        self.calls.append(("fetch_video_metrics", start, end, tuple(video_ids)))
        self._maybe_fail("fetch_video_metrics")
        return (r for r in self.rows if start <= r.day <= end and r.platform_video_id in video_ids)

    def fetch_channel_metrics(self, start, end):
        self.calls.append(("fetch_channel_metrics", start, end))
        self._maybe_fail("fetch_channel_metrics")
        return [r for r in self.channel_rows if start <= r.day <= end]


def _no_sleep() -> RetryPolicy:
    sleeps: list[float] = []
    policy = RetryPolicy(attempts=3, base_delay_s=0.5, sleep=sleeps.append)
    policy.sleeps = sleeps  # type: ignore[attr-defined]
    return policy


def _metric(session, video_id: int, platform: Platform, day: date) -> DailyMetric | None:
    return session.scalars(select(DailyMetric).where(
        DailyMetric.video_id == video_id, DailyMetric.platform == platform, DailyMetric.day == day)).first()


def _count(session, model) -> int:
    return session.scalar(select(func.count()).select_from(model))


# ---------------------------------------------------------------- YouTube-like daily source
def _youtube_source() -> FakeSource:
    videos = [
        PlatformVideo("yt_long", "Old explainer", datetime(2026, 9, 1, 15, 0, tzinfo=UTC), 610.0, False,
                      "public"),
        PlatformVideo("yt_short", "Quick fact", datetime(2026, 9, 20, 18, 0, tzinfo=UTC), 45.0, True,
                      "public"),
    ]
    rows = [
        VideoMetricRow("yt_long", D0, views=100, impressions=2000, ctr=0.05, watch_time_minutes=300.0,
                       avg_view_duration_s=180.0, retention_30s=0.7, estimated_revenue=1.2, rpm=12.0),
        VideoMetricRow("yt_long", D0 + timedelta(days=1), views=80, ctr=0.04, estimated_revenue=0.9),
        VideoMetricRow("yt_short", D0, views=5000, shorts_viewed=4000, shorts_swiped_away=1000,
                       estimated_revenue=0.3),
    ]
    channel_rows = [ChannelMetricRow(D0, views=5100, subscribers_gained=12, subscribers_lost=2,
                                     estimated_revenue=1.6, rpm=0.31)]
    return FakeSource("youtube", videos, rows, channel_rows)


def test_fake_source_satisfies_protocol():
    assert isinstance(_youtube_source(), MetricsSource)


def test_youtube_sync_imports_videos_and_metrics(session, channel):
    src = _youtube_source()
    res = sync_channel(session, channel, src, D0, D0 + timedelta(days=6), retry=_no_sleep())

    assert (res.videos_created, res.videos_updated) == (2, 0)
    assert res.metric_rows_upserted == 3
    assert res.channel_rows_upserted == 1
    assert res.platform is Platform.YOUTUBE

    long_v = session.scalars(select(Video).where(Video.youtube_video_id == "yt_long")).one()
    short_v = session.scalars(select(Video).where(Video.youtube_video_id == "yt_short")).one()
    assert long_v.status is VideoStatus.IMPORTED and long_v.format is VideoFormat.LONG
    assert short_v.format is VideoFormat.SHORT
    assert long_v.published_at == datetime(2026, 9, 1, 15, 0)  # naive UTC
    assert long_v.made_for_kids is None and long_v.contains_synthetic_media is None
    assert long_v.duration_s == 610.0 and long_v.channel_id == channel.id

    m = _metric(session, long_v.id, Platform.YOUTUBE, D0)
    assert (m.views, m.impressions, m.ctr, m.retention_30s, m.estimated_revenue) == (100, 2000, 0.05, 0.7, 1.2)
    ch = session.scalars(select(ChannelDailyMetric)).one()
    assert (ch.views, ch.subscribers_gained, ch.estimated_revenue) == (5100, 12, 1.6)

    entry = session.scalars(select(AuditLog).where(AuditLog.action == "analytics.sync")).one()
    assert entry.actor == "agent:analytics" and entry.entity == "channel" and entry.entity_id == str(channel.id)
    assert entry.details["videos_created"] == 2 and entry.details["platform"] == "youtube"
    # the fetch asked for every known platform id
    fetch = next(c for c in src.calls if c[0] == "fetch_video_metrics")
    assert set(fetch[3]) == {"yt_long", "yt_short"}


def test_youtube_sync_is_idempotent_and_keeps_fields_missing_from_a_revision(session, channel):
    src = _youtube_source()
    sync_channel(session, channel, src, D0, D0 + timedelta(days=6), retry=_no_sleep())
    counts = (_count(session, Video), _count(session, DailyMetric), _count(session, ChannelDailyMetric))

    # revision: views revised upwards, other fields absent (None) this time
    src.rows[0] = VideoMetricRow("yt_long", D0, views=110)
    res = sync_channel(session, channel, src, D0, D0 + timedelta(days=6), retry=_no_sleep())
    assert (res.videos_created, res.videos_updated) == (0, 0)
    assert (_count(session, Video), _count(session, DailyMetric), _count(session, ChannelDailyMetric)) == counts

    long_v = session.scalars(select(Video).where(Video.youtube_video_id == "yt_long")).one()
    m = _metric(session, long_v.id, Platform.YOUTUBE, D0)
    assert m.views == 110 and m.ctr == 0.05 and m.estimated_revenue == 1.2


def test_imported_video_metadata_refreshes(session, channel):
    src = _youtube_source()
    sync_channel(session, channel, src, D0, D0, retry=_no_sleep())
    src.videos[0] = PlatformVideo("yt_long", "Renamed explainer", src.videos[0].published_at, 612.0, False)
    res = sync_channel(session, channel, src, D0, D0, retry=_no_sleep())
    assert res.videos_updated == 1
    v = session.scalars(select(Video).where(Video.youtube_video_id == "yt_long")).one()
    assert v.title == "Renamed explainer" and v.duration_s == 612.0 and v.status is VideoStatus.IMPORTED


def test_agent_made_video_status_and_flags_never_change(session, channel, make_video):
    v = make_video(status=VideoStatus.PUBLISHED, youtube_video_id="yt_agent", format=VideoFormat.LONG,
                   title="Agent title", made_for_kids=False, contains_synthetic_media=True,
                   published_at=datetime(2026, 9, 30, 15, 0), duration_s=None)
    src = FakeSource("youtube", [PlatformVideo("yt_agent", "Platform title",
                                               datetime(2026, 9, 29, tzinfo=UTC), 500.0, True)],
                     [VideoMetricRow("yt_agent", D0, views=42)])
    res = sync_channel(session, channel, src, D0, D0, retry=_no_sleep())
    session.refresh(v)
    assert res.videos_created == 0
    assert v.status is VideoStatus.PUBLISHED and v.format is VideoFormat.LONG and v.title == "Agent title"
    assert v.made_for_kids is False and v.contains_synthetic_media is True
    assert v.published_at == datetime(2026, 9, 30, 15, 0)
    assert v.duration_s == 500.0  # only descriptive gaps are filled
    assert _metric(session, v.id, Platform.YOUTUBE, D0).views == 42


def test_video_owned_by_another_channel_is_not_hijacked(session, channel, make_video):
    other = Channel(key="space", name="Space", niche="space")
    session.add(other)
    session.flush()
    v = make_video(channel=other, status=VideoStatus.IMPORTED, youtube_video_id="yt_x")
    src = FakeSource("youtube", [PlatformVideo("yt_x", "x")], [VideoMetricRow("yt_x", D0, views=1),
                                                                  VideoMetricRow("ghost", D0, views=1)])
    res = sync_channel(session, channel, src, D0, D0, retry=_no_sleep())
    assert res.videos_created == 0 and res.metric_rows_upserted == 0
    assert any("belongs to channel" in w for w in res.warnings)
    assert v.channel_id == other.id and _count(session, DailyMetric) == 0


def test_manual_export_title_match_warns(session, channel, make_video):
    make_video(status=VideoStatus.MANUAL_EXPORTED, title="How AI agents actually work")
    src = FakeSource("youtube", [PlatformVideo("yt_new", "How AI agents actually work")])
    res = sync_channel(session, channel, src, D0, D0, retry=_no_sleep())
    assert res.videos_created == 1
    assert any("manually exported" in w for w in res.warnings)


# ---------------------------------------------------------------- Facebook-like cumulative source
def _fb_channel(session, channel) -> Channel:
    channel.facebook_page_id = "page_1"
    session.flush()
    return channel


def test_facebook_cumulative_rows_become_daily(session, channel):
    _fb_channel(session, channel)
    pub = datetime(2026, 10, 1, 12, 0)
    lifetimes = [10, 25, 25, 40]
    revenue = [0.10, 0.25, 0.25, 0.55]
    rows = [VideoMetricRow("fb_1", D0 + timedelta(days=i), views=v, estimated_revenue=r, likes=i,
                           avg_view_duration_s=30.0 + i, rpm=9.5)
            for i, (v, r) in enumerate(zip(lifetimes, revenue, strict=True))]
    src = FakeSource("facebook", [PlatformVideo("fb_1", "Reel", pub, 50.0, True)], rows)
    res = sync_channel(session, channel, src, D0, D0 + timedelta(days=3), retry=_no_sleep())
    assert res.metric_rows_upserted == 4 and not res.warnings

    v = session.scalars(select(Video).where(Video.facebook_video_id == "fb_1")).one()
    daily = [_metric(session, v.id, Platform.FACEBOOK, D0 + timedelta(days=i)) for i in range(4)]
    assert [m.views for m in daily] == [10, 15, 0, 15]
    assert [m.estimated_revenue for m in daily] == pytest.approx([0.10, 0.15, 0.0, 0.30])
    assert [m.likes for m in daily] == [0, 1, 1, 1]
    # non-additive values are stored as-is
    assert [m.avg_view_duration_s for m in daily] == [30.0, 31.0, 32.0, 33.0]
    assert all(m.rpm == 9.5 for m in daily)

    # re-running the same window is idempotent
    sync_channel(session, channel, src, D0, D0 + timedelta(days=3), retry=_no_sleep())
    assert [m.views for m in daily] == [10, 15, 0, 15]
    assert _count(session, DailyMetric) == 4

    # sliding window: only days 2..4 fetched, day 4 lifetime 52 -> daily 12 using stored earlier days
    src.rows.append(VideoMetricRow("fb_1", D0 + timedelta(days=4), views=52))
    sync_channel(session, channel, src, D0 + timedelta(days=2), D0 + timedelta(days=4), retry=_no_sleep())
    assert _metric(session, v.id, Platform.FACEBOOK, D0 + timedelta(days=4)).views == 12
    assert [m.views for m in daily] == [10, 15, 0, 15]


def test_facebook_negative_daily_is_clamped_and_logged(session, channel):
    _fb_channel(session, channel)
    rows = [VideoMetricRow("fb_1", D0, views=100), VideoMetricRow("fb_1", D0 + timedelta(days=1), views=90)]
    src = FakeSource("facebook", [PlatformVideo("fb_1", "Reel", datetime(2026, 10, 1), 50.0, True)], rows)
    res = sync_channel(session, channel, src, D0, D0 + timedelta(days=1), retry=_no_sleep())
    v = session.scalars(select(Video).where(Video.facebook_video_id == "fb_1")).one()
    assert _metric(session, v.id, Platform.FACEBOOK, D0 + timedelta(days=1)).views == 0
    assert any("clamped to 0" in w for w in res.warnings)


def test_facebook_old_video_uses_opening_balance_not_one_huge_day(session, channel):
    _fb_channel(session, channel)
    rows = [VideoMetricRow("fb_old", D0 + timedelta(days=i), views=v, estimated_revenue=r, ctr=0.02)
            for i, (v, r) in enumerate([(1000, 5.0), (1010, 5.1), (1030, 5.3)])]
    src = FakeSource("facebook", [PlatformVideo("fb_old", "Old", datetime(2025, 1, 1), 300.0, False)], rows[:2])
    sync_channel(session, channel, src, D0, D0 + timedelta(days=1), retry=_no_sleep())
    v = session.scalars(select(Video).where(Video.facebook_video_id == "fb_old")).one()
    first = _metric(session, v.id, Platform.FACEBOOK, D0)
    assert first.views is None and first.estimated_revenue is None and first.ctr == 0.02
    assert _metric(session, v.id, Platform.FACEBOOK, D0 + timedelta(days=1)).views == 10
    balances = session.scalars(select(AuditLog).where(AuditLog.action == OPENING_BALANCE_ACTION)).all()
    assert len(balances) == 1 and balances[0].details["lifetime"]["views"] == 1000

    # same window again: no duplicate opening balance, same values
    sync_channel(session, channel, src, D0, D0 + timedelta(days=1), retry=_no_sleep())
    assert len(session.scalars(select(AuditLog).where(AuditLog.action == OPENING_BALANCE_ACTION)).all()) == 1

    # window slides past the opening day: day 3 still computed relative to the balance
    src.rows = rows
    sync_channel(session, channel, src, D0 + timedelta(days=1), D0 + timedelta(days=2), retry=_no_sleep())
    third = _metric(session, v.id, Platform.FACEBOOK, D0 + timedelta(days=2))
    assert third.views == 20 and third.estimated_revenue == pytest.approx(0.2)
    assert _metric(session, v.id, Platform.FACEBOOK, D0 + timedelta(days=1)).views == 10


def test_cumulative_flag_can_be_overridden_by_source(session, channel):
    src = FakeSource("facebook", [PlatformVideo("fb_1", "Reel", datetime(2026, 10, 1), 50.0, True)],
                     [VideoMetricRow("fb_1", D0, views=5), VideoMetricRow("fb_1", D0 + timedelta(days=1), views=7)])
    src.metrics_are_cumulative = False  # e.g. a Professional Dashboard daily export importer
    sync_channel(session, channel, src, D0, D0 + timedelta(days=1), retry=_no_sleep())
    v = session.scalars(select(Video).where(Video.facebook_video_id == "fb_1")).one()
    assert _metric(session, v.id, Platform.FACEBOOK, D0 + timedelta(days=1)).views == 7


# ---------------------------------------------------------------- retries / errors / helpers
class _GoogleLikeError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.resp = type("Resp", (), {"status": status})()


def test_transient_errors_are_retried_with_backoff(session, channel):
    src = _youtube_source()
    src.fail = {"list_own_videos": [httpx.ConnectError("boom")],
                "fetch_video_metrics": [_GoogleLikeError(503)]}
    policy = _no_sleep()
    res = sync_channel(session, channel, src, D0, D0, retry=policy)
    assert res.videos_created == 2
    assert policy.sleeps == [0.5, 0.5]


def test_permanent_error_raises_sync_error(session, channel):
    src = _youtube_source()
    src.fail = {"fetch_channel_metrics": [_GoogleLikeError(403)]}
    with pytest.raises(SyncError) as err:
        sync_channel(session, channel, src, D0, D0, retry=_no_sleep())
    assert err.value.phase == "fetch_channel_metrics"


def test_retries_give_up_after_attempts(session, channel):
    src = _youtube_source()
    src.fail = {"list_own_videos": [TimeoutError("t")] * 5}
    policy = _no_sleep()
    with pytest.raises(SyncError):
        sync_channel(session, channel, src, D0, D0, retry=policy)
    assert len(policy.sleeps) == 2  # 3 attempts


def test_is_transient_error_classification():
    assert is_transient_error(_GoogleLikeError(429))
    assert is_transient_error(_GoogleLikeError("500"))
    assert not is_transient_error(_GoogleLikeError(404))
    req = httpx.Request("GET", "https://example.invalid")
    assert is_transient_error(httpx.HTTPStatusError("x", request=req, response=httpx.Response(502, request=req)))
    assert not is_transient_error(ValueError("bad"))


def test_default_window():
    start, end = default_window(date(2026, 11, 24))
    assert end == date(2026, 11, 22)
    assert start == date(2026, 10, 26)
    assert (end - start).days + 1 == 28


def test_bad_inputs(session, channel):
    with pytest.raises(ValueError):
        sync_channel(session, channel, _youtube_source(), D0, D0 - timedelta(days=1))
    with pytest.raises(ValueError):
        sync_channel(session, channel, FakeSource("tiktok"), D0, D0)


def test_missing_platform_id_warns(session, channel):
    src = FakeSource("facebook")
    res = sync_channel(session, channel, src, D0, D0, retry=_no_sleep())
    assert any("facebook_page_id" in w for w in res.warnings)
    assert not any(c[0] == "fetch_video_metrics" for c in src.calls)  # nothing to ask for
