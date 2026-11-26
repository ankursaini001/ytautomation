from __future__ import annotations

from datetime import UTC, datetime

import pytest
from googleapiclient.errors import HttpError
from test_youtube_fakes import FakeResource, fixed_clock, http_error

from ytagent.platforms.base import PublicVideoSource
from ytagent.platforms.youtube._common import parse_duration
from ytagent.platforms.youtube.public import YouTubePublicSource
from ytagent.platforms.youtube.quota import QuotaTracker


@pytest.mark.parametrize("value,expected", [
    ("PT1H2M3S", 3723.0),
    ("PT45S", 45.0),
    ("PT3M", 180.0),
    ("PT10M0S", 600.0),
    ("P1DT2H", 93600.0),
    ("P0D", 0.0),
    ("PT1.5S", 1.5),
    ("", None),
    (None, None),
    ("garbage", None),
    ("PT", None),
])
def test_parse_duration(value, expected):
    assert parse_duration(value) == expected


def video_item(vid: str, channel: str = "UCa", views: str = "1000") -> dict:
    return {
        "id": vid,
        "snippet": {"title": f"Video {vid}", "channelId": channel, "channelTitle": "Chan", "categoryId": "28",
                    "publishedAt": "2026-11-20T08:00:00Z", "tags": ["x"], "description": "d",
                    "thumbnails": {"default": {"url": "d.jpg"}, "high": {"url": "h.jpg"}},
                    "defaultAudioLanguage": "en"},
        "statistics": {"viewCount": views, "likeCount": "10"},  # commentCount hidden
        "contentDetails": {"duration": "PT8M20S"},
    }


def channels_handler(kw):
    items = []
    for cid in kw["id"].split(","):
        if cid == "UChidden":
            items.append({"id": cid, "statistics": {"hiddenSubscriberCount": True}})
        elif cid != "UCgone":
            items.append({"id": cid, "statistics": {"subscriberCount": "5000", "hiddenSubscriberCount": False}})
    return {"items": items}


def test_source_satisfies_protocol():
    assert isinstance(YouTubePublicSource(FakeResource()), PublicVideoSource)


def test_most_popular_maps_videos_and_subscribers(session):
    yt = FakeResource({
        "videos.list": {"items": [video_item("v1", "UCa"), video_item("v2", "UChidden")]},
        "channels.list": channels_handler,
    })
    q = QuotaTracker(session, daily_limit=10_000)
    vids = YouTubePublicSource(yt, quota=q).most_popular("US", category_id="28", max_results=10)

    kw = yt.calls_to("videos.list")[0]
    assert kw["chart"] == "mostPopular" and kw["regionCode"] == "US" and kw["videoCategoryId"] == "28"
    assert kw["maxResults"] == 10
    v1 = vids[0]
    assert (v1.video_id, v1.view_count, v1.like_count, v1.comment_count) == ("v1", 1000, 10, None)
    assert v1.duration_s == 500.0 and v1.thumbnail_url == "h.jpg" and v1.default_language == "en"
    assert v1.published_at == datetime(2026, 11, 20, 8, 0)
    assert v1.channel_subscriber_count == 5000
    assert vids[1].channel_subscriber_count is None  # hidden
    assert q.used_today() == 2


def test_most_popular_missing_chart_returns_empty():
    yt = FakeResource({"videos.list": [http_error(404, "videoChartNotFound")]})
    assert YouTubePublicSource(yt).most_popular("US", category_id="44") == []


def test_most_popular_paginates_up_to_max():
    yt = FakeResource({
        "videos.list": [
            {"items": [video_item(f"a{i}") for i in range(50)], "nextPageToken": "n"},
            {"items": [video_item(f"b{i}") for i in range(20)], "nextPageToken": "m"},
        ],
    })
    vids = YouTubePublicSource(yt, with_subscribers=False).most_popular("GB", max_results=70)
    assert len(vids) == 70
    calls = yt.calls_to("videos.list")
    assert calls[0]["maxResults"] == 50 and calls[1]["maxResults"] == 20 and calls[1]["pageToken"] == "n"
    assert "videoCategoryId" not in calls[0]


def test_search_recent_uses_rfc3339_and_keeps_ranking(session):
    yt = FakeResource({
        "search.list": {"items": [{"id": {"kind": "youtube#video", "videoId": "z"}},
                                  {"id": {"kind": "youtube#video", "videoId": "y"}}]},
        "videos.list": {"items": [video_item("y"), video_item("z")]},  # API order differs
        "channels.list": channels_handler,
    })
    q = QuotaTracker(session, daily_limit=10_000)
    after = datetime(2026, 11, 17, 9, 30, tzinfo=UTC)
    vids = YouTubePublicSource(yt, quota=q).search_recent("ai agents", after, max_results=5)
    kw = yt.calls_to("search.list")[0]
    assert kw == {"part": "id", "q": "ai agents", "type": "video", "order": "viewCount",
                  "publishedAfter": "2026-11-17T09:30:00Z", "maxResults": 5}
    assert [v.video_id for v in vids] == ["z", "y"]
    assert q.used_today() == 1 + 1 and q.used_today("search.list") == 1


def test_video_details_batches_by_50():
    ids = [f"id{i}" for i in range(120)]
    yt = FakeResource({"videos.list": lambda kw: {"items": [video_item(i) for i in kw["id"].split(",")]}})
    vids = YouTubePublicSource(yt, with_subscribers=False).video_details(ids + ["id0"])  # duplicate dropped
    sizes = [len(kw["id"].split(",")) for kw in yt.calls_to("videos.list")]
    assert sizes == [50, 50, 20]
    assert len(vids) == 120


def test_channel_subscribers_unknown_channel_is_none():
    yt = FakeResource({"channels.list": channels_handler})
    assert YouTubePublicSource(yt).channel_subscribers(["UCa", "UCgone", "UChidden"]) == {
        "UCa": 5000, "UCgone": None, "UChidden": None,
    }


def test_top_comments_relevance_pagination_and_disabled():
    def thread(text):
        return {"snippet": {"topLevelComment": {"snippet": {"textDisplay": text}}}}

    yt = FakeResource({"commentThreads.list": [
        {"items": [thread("first"), thread("second")], "nextPageToken": "t"},
        {"items": [thread("third")]},
        http_error(403, "commentsDisabled"),
    ]})
    src = YouTubePublicSource(yt)
    assert src.top_comments("v1", max_results=10) == ["first", "second", "third"]
    kw = yt.calls_to("commentThreads.list")[0]
    assert kw["order"] == "relevance" and kw["videoId"] == "v1" and kw["textFormat"] == "plainText"
    assert src.top_comments("v2") == []


def test_top_comments_other_403_propagates():
    yt = FakeResource({"commentThreads.list": [http_error(403, "forbidden")]})
    with pytest.raises(HttpError):
        YouTubePublicSource(yt).top_comments("v1")


def test_public_source_never_touches_media_endpoints():
    src = YouTubePublicSource(FakeResource())
    for name in dir(src):
        assert "download" not in name.lower()


def test_quota_stops_search_before_call(session):
    q = QuotaTracker(session, daily_limit=50, buckets={"search.list": 0},
                     clock=fixed_clock(datetime(2026, 11, 24, 12, tzinfo=UTC)))
    yt = FakeResource({"search.list": {"items": []}})
    from ytagent.platforms.youtube.quota import QuotaExceeded

    with pytest.raises(QuotaExceeded):
        YouTubePublicSource(yt, quota=q).search_recent("x", datetime(2026, 11, 1, tzinfo=UTC))
    assert yt.executions == []  # refused before the request was sent
