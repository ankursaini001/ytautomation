from __future__ import annotations

import logging
from datetime import date

import pytest
from googleapiclient.errors import HttpError
from test_youtube_fakes import FakeResource, http_error

from ytagent.platforms.base import MetricsSource
from ytagent.platforms.youtube.analytics_api import (
    YouTubeMetricsSource,
    compute_rpm,
    interpolate_retention,
    rows_by_header,
)
from ytagent.platforms.youtube.quota import QuotaTracker

START, END = date(2026, 11, 1), date(2026, 11, 2)

VALUES = {
    "views": 2000, "estimatedMinutesWatched": 3000.5, "averageViewDuration": 90, "averageViewPercentage": 45.5,
    "subscribersGained": 12, "subscribersLost": 2, "likes": 80, "comments": 9, "shares": 4,
    "estimatedRevenue": 6.0, "videoThumbnailImpressions": 40000, "videoThumbnailImpressionsClickRate": 5.0,
}


def report(metrics: list[str], days=("2026-11-02", "2026-11-01"), dim: str = "day", reverse_cols: bool = True):
    """A reports.query response whose column order is deliberately scrambled."""
    cols = [dim] + metrics
    if reverse_cols:
        cols = list(reversed(cols))
    headers = [{"name": c, "columnType": "DIMENSION" if c == dim else "METRIC"} for c in cols]
    rows = []
    for d in days:
        rows.append([d if c == dim else VALUES[c] for c in cols])
    return {"columnHeaders": headers, "rows": rows}


def analytics_handler(refuse=frozenset(), retention=None, base_fails=False):
    """Fake reports.query: 403 when any metric in ``refuse`` is requested."""
    def handler(kw):
        metrics = kw["metrics"].split(",")
        assert kw["ids"] == "channel==MINE"
        if kw["dimensions"] == "elapsedVideoTimeRatio":
            if retention is None:
                raise http_error(400, "badRequest", "retention unavailable")
            return {"columnHeaders": [{"name": "audienceWatchRatio"}, {"name": "elapsedVideoTimeRatio"}],
                    "rows": [[y, x] for x, y in retention]}
        if base_fails:
            raise http_error(403, "forbidden", "insufficient scope")
        if set(metrics) & set(refuse):
            raise http_error(403, "forbidden", "metric not available")
        return report(metrics)
    return handler


def test_source_satisfies_protocol():
    assert isinstance(YouTubeMetricsSource(FakeResource()), MetricsSource)


def test_rows_by_header_is_order_independent():
    resp = {"columnHeaders": [{"name": "views"}, {"name": "day"}], "rows": [[5, "2026-11-01"]]}
    assert rows_by_header(resp) == [{"views": 5, "day": "2026-11-01"}]
    assert rows_by_header({}) == []


def test_video_metrics_map_by_column_name():
    an = FakeResource({"reports.query": analytics_handler()})
    src = YouTubeMetricsSource(an, retention=False)
    rows = src.fetch_video_metrics(START, END, ["v1"])

    kw = an.calls_to("reports.query")[0]
    assert kw["dimensions"] == "day" and kw["filters"] == "video==v1"
    assert kw["startDate"] == "2026-11-01" and kw["endDate"] == "2026-11-02"
    assert "estimatedRevenue" in kw["metrics"] and "videoThumbnailImpressions" in kw["metrics"]
    assert [r.day for r in rows] == [date(2026, 11, 1), date(2026, 11, 2)]  # sorted
    r = rows[0]
    assert r.platform_video_id == "v1"
    assert (r.views, r.watch_time_minutes, r.avg_view_duration_s, r.avg_view_pct) == (2000, 3000.5, 90.0, 45.5)
    assert (r.subscribers_gained, r.subscribers_lost, r.likes, r.comments, r.shares) == (12, 2, 80, 9, 4)
    assert r.impressions == 40000 and r.ctr == pytest.approx(0.05)
    assert r.estimated_revenue == 6.0 and r.rpm == pytest.approx(3.0)
    assert r.shorts_viewed is None and r.shorts_swiped_away is None


def test_group_fallback_drops_only_the_failing_group_and_remembers(caplog):
    an = FakeResource({"reports.query": analytics_handler(refuse={"estimatedRevenue"})})
    src = YouTubeMetricsSource(an, retention=False)
    with caplog.at_level(logging.WARNING):
        rows = src.fetch_video_metrics(START, END, ["v1", "v2"])

    assert src.disabled_groups == {"revenue"}
    assert "revenue" in caplog.text
    assert all(r.estimated_revenue is None and r.rpm is None for r in rows)
    assert all(r.impressions == 40000 for r in rows)  # impressions survived
    assert len(rows) == 4
    # second video: first attempt already excludes revenue (remembered for the session)
    v2_calls = [kw for kw in an.calls_to("reports.query") if kw["filters"] == "video==v2"]
    assert len(v2_calls) == 1 and "estimatedRevenue" not in v2_calls[0]["metrics"]


def test_group_fallback_when_every_group_fails():
    an = FakeResource({"reports.query": analytics_handler(
        refuse={"estimatedRevenue", "videoThumbnailImpressions"})})
    src = YouTubeMetricsSource(an, retention=False)
    rows = src.fetch_video_metrics(START, END, ["v1"])
    assert src.disabled_groups == {"revenue", "impressions"}
    assert rows[0].views == 2000 and rows[0].impressions is None


def test_base_query_failure_is_not_masked():
    an = FakeResource({"reports.query": analytics_handler(base_fails=True)})
    src = YouTubeMetricsSource(an, retention=False)
    with pytest.raises(HttpError):
        src.fetch_video_metrics(START, END, ["v1"])
    assert src.disabled_groups == set()


def test_channel_metrics_with_revenue_fallback():
    an = FakeResource({"reports.query": analytics_handler(refuse={"estimatedRevenue"})})
    src = YouTubeMetricsSource(an)
    rows = src.fetch_channel_metrics(START, END)
    first = an.calls_to("reports.query")[0]
    assert "filters" not in first and first["dimensions"] == "day"
    assert first["metrics"] == "views,estimatedMinutesWatched,subscribersGained,subscribersLost,estimatedRevenue"
    assert [r.day for r in rows] == [START, END]
    assert rows[0].views == 2000 and rows[0].estimated_revenue is None and rows[0].rpm is None
    assert src.disabled_groups == {"revenue"}


def test_channel_metrics_rpm():
    an = FakeResource({"reports.query": analytics_handler()})
    rows = YouTubeMetricsSource(an).fetch_channel_metrics(START, END)
    assert rows[0].estimated_revenue == 6.0 and rows[0].rpm == pytest.approx(3.0)


def test_compute_rpm():
    assert compute_rpm(5.0, 1000) == 5.0
    assert compute_rpm(5.0, 0) is None
    assert compute_rpm(None, 100) is None


def test_interpolate_retention():
    pts = [(0.0, 1.0), (0.1, 0.8), (0.2, 0.6), (1.0, 0.2)]
    assert interpolate_retention(pts, 0.05) == pytest.approx(0.9)
    assert interpolate_retention(pts, 0.1) == pytest.approx(0.8)
    assert interpolate_retention(pts, 0.6) == pytest.approx(0.4)
    assert interpolate_retention(pts, 1.5) == pytest.approx(0.2)
    assert interpolate_retention([(0.01, 1.2), (0.02, 1.1)], 0.0) == pytest.approx(1.2)
    assert interpolate_retention([], 0.5) is None


def test_retention_30s_set_on_latest_row_using_duration_lookup(session):
    curve = [(0.0, 1.0), (0.05, 0.7), (0.1, 0.5), (1.0, 0.1)]
    an = FakeResource({"reports.query": analytics_handler(retention=curve)})
    yt = FakeResource({"videos.list": {"items": [{"id": "v1", "contentDetails": {"duration": "PT8M"}}]}})
    q = QuotaTracker(session, daily_limit=10_000)
    src = YouTubeMetricsSource(an, youtube=yt, quota=q)
    rows = src.fetch_video_metrics(START, END, ["v1"])

    # 30s / 480s = 0.0625 -> between 0.05 (0.7) and 0.1 (0.5): 0.7 - 0.2 * 0.25 = 0.65
    assert rows[-1].day == END and rows[-1].retention_30s == pytest.approx(0.65)
    assert rows[0].retention_30s is None
    ret_call = [kw for kw in an.calls_to("reports.query") if kw["dimensions"] == "elapsedVideoTimeRatio"][0]
    assert ret_call["metrics"] == "audienceWatchRatio" and ret_call["filters"] == "video==v1"
    assert q.used_today() == 1


def test_retention_none_for_short_videos_and_unavailable_report():
    an = FakeResource({"reports.query": analytics_handler(retention=None)})
    yt = FakeResource({"videos.list": {"items": [{"id": "s", "contentDetails": {"duration": "PT25S"}},
                                                 {"id": "l", "contentDetails": {"duration": "PT10M"}}]}})
    rows = YouTubeMetricsSource(an, youtube=yt).fetch_video_metrics(START, END, ["s", "l"])
    assert all(r.retention_30s is None for r in rows)
    ret_calls = [kw for kw in an.calls_to("reports.query") if kw["dimensions"] == "elapsedVideoTimeRatio"]
    assert len(ret_calls) == 1 and ret_calls[0]["filters"] == "video==l"  # the 25s video is skipped


def test_ctr_ratio_mode():
    an = FakeResource({"reports.query": analytics_handler()})
    rows = YouTubeMetricsSource(an, ctr_is_percent=False, retention=False).fetch_video_metrics(START, END, ["v"])
    assert rows[0].ctr == 5.0


def test_list_own_videos_delegates_and_caches_durations(session):
    yt = FakeResource({
        "channels.list": {"items": [{"id": "UC1", "contentDetails": {"relatedPlaylists": {"uploads": "UU1"}}}]},
        "playlistItems.list": {"items": [{"contentDetails": {"videoId": "v1"}}]},
        "videos.list": {"items": [{"id": "v1", "snippet": {"title": "t"}, "contentDetails": {"duration": "PT2M"},
                                   "status": {"privacyStatus": "public"}}]},
    })
    src = YouTubeMetricsSource(FakeResource(), youtube=yt, quota=QuotaTracker(session, daily_limit=100))
    vids = src.list_own_videos()
    assert vids[0].is_short and src._durations == {"v1": 120.0}
    with pytest.raises(RuntimeError):
        YouTubeMetricsSource(FakeResource()).list_own_videos()


def test_unknown_group_rejected():
    with pytest.raises(ValueError):
        YouTubeMetricsSource(FakeResource(), groups=["revenue", "bogus"])
