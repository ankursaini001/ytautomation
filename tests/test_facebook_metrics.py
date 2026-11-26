"""FacebookMetricsSource: video listing, lifetime video insights (with a deprecated metric), Page insights."""

from __future__ import annotations

from datetime import date, datetime

import httpx
import pytest
import respx

from ytagent.platforms.base import MetricsSource
from ytagent.platforms.facebook.graph import FacebookAPIError, GraphClient
from ytagent.platforms.facebook.metrics import FacebookMetricsSource, MetricSpec, parse_graph_time

GRAPH = "https://graph.facebook.com/v21.0"
INVALID_METRIC = {"error": {"message": "(#100) The value must be a valid insights metric", "type": "OAuthException",
                            "code": 100, "fbtrace_id": "T"}}


@pytest.fixture
def client():
    with httpx.Client() as http:
        yield GraphClient("PAGE1", "TOKEN", version="v21.0", http=http, app_secret="", sleep=lambda s: None)


@pytest.fixture
def source(client) -> FacebookMetricsSource:
    return FacebookMetricsSource(client)


def _insights(**values) -> dict:
    return {"data": [{"name": k, "period": "lifetime", "values": [{"value": v}]} for k, v in values.items()]}


def test_satisfies_protocol(source):
    assert isinstance(source, MetricsSource) and source.platform == "facebook"


def test_parse_graph_time():
    assert parse_graph_time("2026-11-01T12:30:00+0000") == datetime(2026, 11, 1, 12, 30)
    assert parse_graph_time("2026-11-01T12:30:00+0200") == datetime(2026, 11, 1, 10, 30)
    assert parse_graph_time(None) is None and parse_graph_time("garbage") is None


@respx.mock
def test_list_own_videos_paginates_and_includes_reels(source):
    nxt = f"{GRAPH}/PAGE1/videos?after=C2"
    respx.get(f"{GRAPH}/PAGE1/videos", params={"after": "C2"}).mock(return_value=httpx.Response(200, json={
        "data": [{"id": "V3", "title": "", "description": "First line\nmore", "created_time": "2026-10-03T00:00:00+0000",
                  "length": 45.0}]}))
    first = respx.get(f"{GRAPH}/PAGE1/videos").mock(return_value=httpx.Response(200, json={
        "data": [{"id": "V1", "title": "Long one", "created_time": "2026-10-01T15:00:00+0000", "length": 612.4},
                 {"id": "V2", "title": "Another", "created_time": "2026-10-02T15:00:00+0000", "length": 480}],
        "paging": {"next": nxt}}))
    respx.get(f"{GRAPH}/PAGE1/video_reels").mock(return_value=httpx.Response(200, json={
        "data": [{"id": "V3", "description": "dup"}, {"id": "R1", "description": "A reel", "length": 30}]}))

    vids = {v.platform_video_id: v for v in source.list_own_videos()}
    assert list(vids) == ["V1", "V2", "V3", "R1"]
    assert vids["V1"].title == "Long one" and vids["V1"].duration_s == 612.4 and not vids["V1"].is_short
    assert vids["V1"].published_at == datetime(2026, 10, 1, 15, 0)
    assert vids["V3"].title == "First line" and vids["V3"].is_short
    assert vids["R1"].is_short and vids["R1"].title == "A reel"
    assert first.calls[0].request.url.params["fields"] == "id,title,description,created_time,length"


@respx.mock
def test_list_own_videos_tolerates_reels_permission_error(source):
    respx.get(f"{GRAPH}/PAGE1/videos").mock(return_value=httpx.Response(200, json={"data": [{"id": "V1"}]}))
    respx.get(f"{GRAPH}/PAGE1/video_reels").mock(return_value=httpx.Response(400, json={
        "error": {"message": "Unsupported get request", "code": 100, "type": "GraphMethodException"}}))
    assert [v.platform_video_id for v in source.list_own_videos()] == ["V1"]
    assert source.warnings


@respx.mock
def test_video_metrics_lifetime_with_deprecated_metric(source):
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        vid = request.url.path.split("/")[2]
        metric = request.url.params["metric"]
        assert request.url.params["period"] == "lifetime"
        seen.append((vid, metric))
        if "total_video_impressions" in metric:
            return httpx.Response(400, json=INVALID_METRIC)
        data = {"V1": dict(total_video_views=1500, total_video_avg_time_watched=42500,
                           total_video_view_total_time=3_600_000),
                "V2": dict(total_video_views=10, total_video_avg_time_watched=1000, total_video_view_total_time=60_000)}
        return httpx.Response(200, json=_insights(**{m: data[vid][m] for m in metric.split(",")}))

    respx.get(url__regex=rf"{GRAPH}/V\d/video_insights").mock(side_effect=handler)
    rows = list(source.fetch_video_metrics(date(2026, 11, 1), date(2026, 11, 23), ["V1", "V2"]))

    assert "total_video_impressions" in source.dropped_metrics
    v1, v2 = rows
    assert (v1.platform_video_id, v1.day) == ("V1", date(2026, 11, 23))  # lifetime totals as of end date
    assert v1.views == 1500 and v1.impressions is None
    assert v1.avg_view_duration_s == pytest.approx(42.5)
    assert v1.watch_time_minutes == pytest.approx(60.0)
    assert v2.views == 10 and v2.watch_time_minutes == pytest.approx(1.0)
    # V1: combined call fails, then 4 individual calls. V2: single combined call without the dropped metric.
    v2_calls = [m for vid, m in seen if vid == "V2"]
    assert v2_calls == ["total_video_views,total_video_avg_time_watched,total_video_view_total_time"]
    assert len([1 for vid, _ in seen if vid == "V1"]) == 5


@respx.mock
def test_video_metrics_skips_missing_video(source):
    respx.get(f"{GRAPH}/GONE/video_insights").mock(return_value=httpx.Response(400, json={"error": {
        "message": "Object with ID 'GONE' does not exist", "code": 100, "error_subcode": 33,
        "type": "GraphMethodException"}}))
    respx.get(f"{GRAPH}/V1/video_insights").mock(return_value=httpx.Response(200, json=_insights(total_video_views=5)))
    rows = list(source.fetch_video_metrics(date(2026, 11, 1), date(2026, 11, 2), ["GONE", "V1"]))
    assert [r.platform_video_id for r in rows] == ["V1"]
    assert not source.dropped_metrics
    assert any("GONE" in w for w in source.warnings)


@respx.mock
def test_video_metrics_auth_error_propagates(source):
    respx.get(f"{GRAPH}/V1/video_insights").mock(return_value=httpx.Response(400, json={"error": {
        "message": "expired", "code": 190, "type": "OAuthException"}}))
    with pytest.raises(FacebookAPIError):
        list(source.fetch_video_metrics(date(2026, 11, 1), date(2026, 11, 2), ["V1"]))


@respx.mock
def test_custom_metric_names(client):
    src = FacebookMetricsSource(client, video_metrics=(MetricSpec("post_video_views", "views", integer=True),))
    route = respx.get(f"{GRAPH}/V1/video_insights").mock(
        return_value=httpx.Response(200, json=_insights(post_video_views="77")))
    (row,) = src.fetch_video_metrics(date(2026, 11, 1), date(2026, 11, 2), ["V1"])
    assert row.views == 77 and route.calls.last.request.url.params["metric"] == "post_video_views"


@respx.mock
def test_channel_metrics_per_day(source):
    route = respx.get(f"{GRAPH}/PAGE1/insights").mock(return_value=httpx.Response(200, json={"data": [{
        "name": "page_video_views", "period": "day", "values": [
            {"value": 100, "end_time": "2026-11-02T08:00:00+0000"},
            {"value": 250, "end_time": "2026-11-03T08:00:00+0000"},
            {"value": 999, "end_time": "2026-11-10T08:00:00+0000"},  # outside range -> dropped
        ]}]}))
    rows = list(source.fetch_channel_metrics(date(2026, 11, 1), date(2026, 11, 2)))
    assert [(r.day, r.views) for r in rows] == [(date(2026, 11, 1), 100), (date(2026, 11, 2), 250)]
    p = route.calls.last.request.url.params
    assert (p["metric"], p["period"], p["since"], p["until"]) == ("page_video_views", "day", "2026-11-01", "2026-11-03")


@respx.mock
def test_channel_metrics_long_range_is_windowed(source):
    route = respx.get(f"{GRAPH}/PAGE1/insights").mock(return_value=httpx.Response(200, json={"data": []}))
    assert list(source.fetch_channel_metrics(date(2026, 1, 1), date(2026, 6, 30))) == []
    assert route.call_count == 3  # 181 days in 90-day windows


@respx.mock
def test_channel_metrics_deprecated_metric_tolerated(client):
    src = FacebookMetricsSource(client, channel_metrics=(
        MetricSpec("page_video_views", "views", integer=True),
        MetricSpec("page_video_view_time", "watch_time_minutes", scale=1 / 60_000),
    ))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params["metric"] == "page_video_views":
            return httpx.Response(400, json=INVALID_METRIC)
        return httpx.Response(200, json={"data": [{"name": "page_video_view_time", "period": "day", "values": [
            {"value": 120_000, "end_time": "2026-11-02T08:00:00+0000"}]}]})

    respx.get(f"{GRAPH}/PAGE1/insights").mock(side_effect=handler)
    rows = list(src.fetch_channel_metrics(date(2026, 11, 1), date(2026, 11, 1)))
    assert len(rows) == 1 and rows[0].views is None and rows[0].watch_time_minutes == pytest.approx(2.0)
    assert src.dropped_metrics == {"page_video_views"}


def test_rejects_inverted_range(source):
    with pytest.raises(ValueError):
        list(source.fetch_channel_metrics(date(2026, 11, 2), date(2026, 11, 1)))
