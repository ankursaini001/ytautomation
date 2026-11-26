from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from googleapiclient.errors import HttpError
from test_youtube_fakes import FakeResource, fake_media, fixed_clock, http_error

from ytagent.db.models import AuditLog, QuotaUsage
from ytagent.platforms.base import UploadRequest, VideoPublisher
from ytagent.platforms.youtube.data_api import (
    ApiNotAuditedError,
    ScheduleError,
    UploadError,
    VideoNotFoundError,
    YouTubePublisher,
    list_own_videos,
)
from ytagent.platforms.youtube.quota import QuotaExceeded, QuotaTracker

NOW = datetime(2026, 11, 24, 18, 0, tzinfo=UTC)
LATER = datetime(2026, 11, 26, 15, 0, tzinfo=UTC)


@pytest.fixture
def quota(session):
    return QuotaTracker(session, daily_limit=10_000, clock=fixed_clock(NOW))


def make_publisher(yt, quota, *, audited=True, sleeps=None):
    return YouTubePublisher(
        yt, quota, api_audited=audited, media_factory=fake_media, clock=fixed_clock(NOW),
        sleep=(sleeps.append if sleeps is not None else (lambda s: None)),
    )


def make_req(video_file: Path, tmp_path: Path, **kw) -> UploadRequest:
    defaults = dict(file_path=str(video_file), title="How AI agents work", description="Explainer",
                    tags=["ai", "agents"], category_id="28", language="en", made_for_kids=False,
                    contains_synthetic_media=True)
    defaults.update(kw)
    return UploadRequest(**defaults)


def test_publisher_satisfies_protocol(quota):
    assert isinstance(make_publisher(FakeResource(), quota), VideoPublisher)


def test_upload_body_flags_and_publish_at_formatting(video_file, tmp_path):
    ny = ZoneInfo("America/New_York")
    req = make_req(video_file, tmp_path, made_for_kids=True, contains_synthetic_media=False,
                   publish_at=datetime(2026, 12, 1, 10, 0, tzinfo=ny))
    body = YouTubePublisher.build_upload_body(req)
    assert body["status"] == {
        "privacyStatus": "private",
        "selfDeclaredMadeForKids": True,
        "containsSyntheticMedia": False,
        "publishAt": "2026-12-01T15:00:00Z",
    }
    assert body["snippet"] == {
        "title": "How AI agents work", "description": "Explainer", "tags": ["ai", "agents"], "categoryId": "28",
        "defaultLanguage": "en", "defaultAudioLanguage": "en",
    }
    # naive datetimes are UTC by project convention; no publishAt when none given
    req2 = make_req(video_file, tmp_path, publish_at=datetime(2026, 12, 1, 15, 30))
    assert YouTubePublisher.build_upload_body(req2)["status"]["publishAt"] == "2026-12-01T15:30:00Z"
    assert "publishAt" not in YouTubePublisher.build_upload_body(make_req(video_file, tmp_path))["status"]


def test_full_upload_sets_extras_and_charges_quota(session, quota, video_file, tmp_path):
    thumb = tmp_path / "thumb.png"
    thumb.write_bytes(b"png")
    srt = tmp_path / "subs.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
    yt = FakeResource({
        "videos.insert": [(None, None), (None, {"id": "vid123", "status": {"privacyStatus": "private"}})],
        "thumbnails.set": {"items": [{}]},
        "captions.insert": {"id": "cap1"},
        "playlistItems.insert": {"id": "pli1"},
    })
    pub = make_publisher(yt, quota)
    res = pub.upload(make_req(video_file, tmp_path, thumbnail_path=str(thumb), caption_path=str(srt),
                              caption_language="en", playlist_id="PL1", publish_at=LATER))

    assert res.platform_video_id == "vid123"
    assert res.status == "scheduled"
    assert res.raw["warnings"] == []
    insert = yt.calls_to("videos.insert")[0]
    assert insert["part"] == "snippet,status,paidProductPlacementDetails"
    assert insert["body"]["paidProductPlacementDetails"] == {"hasPaidProductPlacement": False}
    assert insert["body"]["status"]["privacyStatus"] == "private"
    assert insert["body"]["status"]["publishAt"] == "2026-11-26T15:00:00Z"
    assert insert["media_body"]["resumable"] is True and insert["media_body"]["chunksize"] > 0
    assert yt.calls_to("thumbnails.set")[0]["videoId"] == "vid123"
    assert yt.calls_to("thumbnails.set")[0]["media_body"]["mimetype"] == "image/png"
    cap = yt.calls_to("captions.insert")[0]
    assert cap["body"]["snippet"]["videoId"] == "vid123" and cap["body"]["snippet"]["language"] == "en"
    assert cap["body"]["snippet"]["name"]
    pl = yt.calls_to("playlistItems.insert")[0]["body"]["snippet"]
    assert pl == {"playlistId": "PL1", "resourceId": {"kind": "youtube#video", "videoId": "vid123"}}

    assert quota.used_today() == 50 + 400 + 50  # shared bucket
    assert quota.used_today("videos.insert") == 1  # uploads have their own bucket (June 2026)
    actions = [a.action for a in session.query(AuditLog).order_by(AuditLog.id)]
    assert actions == ["youtube.uploaded", "youtube.thumbnail_set", "youtube.caption_inserted",
                       "youtube.playlist_added"]
    assert session.query(AuditLog).first().actor == "agent:youtube.publisher"


def test_unaudited_upload_drops_publish_at_and_stays_private(quota, video_file, tmp_path):
    yt = FakeResource({"videos.insert": [(None, {"id": "v1", "status": {"privacyStatus": "private"}})]})
    res = make_publisher(yt, quota, audited=False).upload(make_req(video_file, tmp_path, publish_at=LATER))
    assert "publishAt" not in yt.calls_to("videos.insert")[0]["body"]["status"]
    assert res.status == "private"
    assert any("manual-export" in w for w in res.raw["warnings"])


def test_upload_retries_transient_chunk_errors(quota, video_file, tmp_path):
    sleeps: list[float] = []
    yt = FakeResource({"videos.insert": [http_error(503, "backendError"), ConnectionResetError("reset"),
                                         (None, {"id": "v2"})]})
    res = make_publisher(yt, quota, sleeps=sleeps).upload(make_req(video_file, tmp_path))
    assert res.platform_video_id == "v2"
    assert len(sleeps) == 2 and sleeps[0] > 0
    assert quota.used_today("videos.insert") == 1  # one logical insert


def test_upload_gives_up_after_max_retries(quota, video_file, tmp_path):
    yt = FakeResource({"videos.insert": lambda kw: (_ for _ in ()).throw(http_error(500))})
    pub = make_publisher(yt, quota)
    pub.max_retries = 2
    with pytest.raises(UploadError, match="after 2 retries"):
        pub.upload(make_req(video_file, tmp_path))


def test_upload_does_not_retry_client_errors(quota, video_file, tmp_path):
    sleeps: list[float] = []
    yt = FakeResource({"videos.insert": [http_error(400, "invalidTitle")]})
    with pytest.raises(HttpError):
        make_publisher(yt, quota, sleeps=sleeps).upload(make_req(video_file, tmp_path))
    assert sleeps == []


def test_thumbnail_and_playlist_failures_keep_the_video_id(quota, video_file, tmp_path):
    thumb = tmp_path / "t.jpg"
    thumb.write_bytes(b"jpg")
    yt = FakeResource({
        "videos.insert": [(None, {"id": "v3"})],
        "thumbnails.set": [http_error(403, "forbidden", "channel not verified")],
        "playlistItems.insert": [http_error(404, "playlistNotFound", "no playlist")],
    })
    res = make_publisher(yt, quota).upload(make_req(video_file, tmp_path, thumbnail_path=str(thumb),
                                                    playlist_id="PLX"))
    assert res.platform_video_id == "v3"
    assert len(res.raw["warnings"]) == 2
    assert "thumbnail failed: HTTP 403" in res.raw["warnings"][0]
    assert "playlist failed" in res.raw["warnings"][1]
    assert res.raw["thumbnail"] is None


def test_upload_checks_quota_for_whole_plan_before_starting(session, video_file, tmp_path):
    q = QuotaTracker(session, daily_limit=399, clock=fixed_clock(NOW))
    srt = tmp_path / "s.srt"
    srt.write_text("x", encoding="utf-8")
    yt = FakeResource({"videos.insert": [(None, {"id": "nope"})]})
    with pytest.raises(QuotaExceeded):
        make_publisher(yt, q).upload(make_req(video_file, tmp_path, caption_path=str(srt)))  # captions 400
    assert yt.calls == [] and session.query(QuotaUsage).count() == 0


def test_upload_rejects_past_publish_time_and_missing_file(quota, video_file, tmp_path):
    pub = make_publisher(FakeResource(), quota)
    with pytest.raises(ValueError, match="future"):
        pub.upload(make_req(video_file, tmp_path, publish_at=datetime(2026, 11, 1, tzinfo=UTC)))
    with pytest.raises(FileNotFoundError):
        pub.upload(make_req(tmp_path / "missing.mp4", tmp_path))


def test_google_quota_error_becomes_quota_exceeded(quota, video_file, tmp_path):
    yt = FakeResource({"videos.insert": [http_error(403, "quotaExceeded")]})
    with pytest.raises(QuotaExceeded):
        make_publisher(yt, quota).upload(make_req(video_file, tmp_path))


# ---------------------------------------------------------------- schedule
def test_schedule_refuses_when_api_not_audited(quota):
    yt = FakeResource()
    with pytest.raises(ApiNotAuditedError, match="manual-export"):
        make_publisher(yt, quota, audited=False).schedule("v1", LATER)
    assert yt.calls == []


def test_schedule_resends_full_status(session, quota):
    current = {"privacyStatus": "private", "uploadStatus": "processed", "license": "creativeCommon",
               "embeddable": False, "publicStatsViewable": True, "madeForKids": False,
               "selfDeclaredMadeForKids": False, "containsSyntheticMedia": True}
    yt = FakeResource({"videos.list": {"items": [{"id": "v1", "status": current}]}, "videos.update": {"id": "v1"}})
    make_publisher(yt, quota).schedule("v1", datetime(2026, 11, 26, 10, 0, tzinfo=ZoneInfo("America/New_York")))

    assert yt.calls_to("videos.list")[0] == {"part": "status", "id": "v1"}
    upd = yt.calls_to("videos.update")[0]
    assert upd["part"] == "status"
    assert upd["body"] == {"id": "v1", "status": {
        "privacyStatus": "private", "publishAt": "2026-11-26T15:00:00Z", "license": "creativeCommon",
        "embeddable": False, "publicStatsViewable": True, "selfDeclaredMadeForKids": False,
        "containsSyntheticMedia": True,
    }}
    assert quota.used_today() == 1 + 50
    entry = session.query(AuditLog).filter_by(action="youtube.scheduled").one()
    assert entry.entity_id == "v1" and entry.details["publish_at"] == "2026-11-26T15:00:00Z"


def test_schedule_requires_known_disclosures(quota):
    status = {"privacyStatus": "private", "selfDeclaredMadeForKids": False}  # no containsSyntheticMedia returned
    yt = FakeResource({"videos.list": {"items": [{"id": "v1", "status": status}]}, "videos.update": {"id": "v1"}})
    pub = make_publisher(yt, quota)
    with pytest.raises(ScheduleError, match="contains_synthetic_media"):
        pub.schedule("v1", LATER)
    assert yt.calls_to("videos.update") == []
    pub.schedule("v1", LATER, contains_synthetic_media=False)
    assert yt.calls_to("videos.update")[0]["body"]["status"]["containsSyntheticMedia"] is False


def test_schedule_explicit_values_override_current(quota):
    status = {"privacyStatus": "private", "selfDeclaredMadeForKids": False, "containsSyntheticMedia": False}
    yt = FakeResource({"videos.list": {"items": [{"id": "v1", "status": status}]}, "videos.update": {"id": "v1"}})
    make_publisher(yt, quota).schedule("v1", LATER, contains_synthetic_media=True)
    assert yt.calls_to("videos.update")[0]["body"]["status"]["containsSyntheticMedia"] is True


def test_schedule_rejects_public_and_missing_videos(quota):
    yt = FakeResource({"videos.list": [{"items": [{"id": "v1", "status": {"privacyStatus": "public"}}]},
                                       {"items": []}]})
    pub = make_publisher(yt, quota)
    with pytest.raises(ScheduleError, match="already public"):
        pub.schedule("v1", LATER)
    with pytest.raises(VideoNotFoundError):
        pub.schedule("gone", LATER)


# ---------------------------------------------------------------- status & listing
def test_get_status_maps_fields(quota):
    yt = FakeResource({"videos.list": {"items": [{
        "id": "v1",
        "status": {"privacyStatus": "private", "uploadStatus": "rejected", "rejectionReason": "copyright",
                   "publishAt": "2026-11-26T15:00:00Z", "containsSyntheticMedia": True},
        "processingDetails": {"processingStatus": "succeeded"},
    }]}})
    st = make_publisher(yt, quota).get_status("v1")
    assert yt.calls_to("videos.list")[0]["part"] == "status,processingDetails"
    assert st["uploadStatus"] == "rejected" and st["rejectionReason"] == "copyright"
    assert st["publishAt"] == "2026-11-26T15:00:00Z"
    assert st["processingStatus"] == "succeeded"
    assert st["failureReason"] is None


def test_list_own_videos_pages_and_classifies_shorts(quota):
    def videos_list(kw):
        ids = kw["id"].split(",")
        durations = {"a": "PT59S", "b": "PT3M", "c": "PT12M30S"}
        return {"items": [{
            "id": i,
            "snippet": {"title": f"T{i}", "publishedAt": "2026-11-01T12:00:00Z"},
            "contentDetails": {"duration": durations[i]},
            "status": {"privacyStatus": "public" if i != "c" else "private",
                       **({"publishAt": "2026-12-01T15:00:00Z"} if i == "c" else {})},
        } for i in ids]}

    yt = FakeResource({
        "channels.list": {"items": [{"id": "UC1", "contentDetails": {"relatedPlaylists": {"uploads": "UU1"}}}]},
        "playlistItems.list": [
            {"items": [{"contentDetails": {"videoId": "a"}}, {"contentDetails": {"videoId": "b"}}],
             "nextPageToken": "p2"},
            {"items": [{"contentDetails": {"videoId": "c"}}]},
        ],
        "videos.list": videos_list,
    })
    vids = {v.platform_video_id: v for v in list_own_videos(yt, quota)}
    assert yt.calls_to("playlistItems.list")[1]["pageToken"] == "p2"
    assert vids["a"].is_short and vids["b"].is_short and not vids["c"].is_short
    assert vids["c"].duration_s == 750
    assert vids["c"].published_at == datetime(2026, 12, 1, 15, 0)  # scheduled go-live time
    assert vids["a"].published_at == datetime(2026, 11, 1, 12, 0)
    assert quota.used_today() == 1 + 2 + 1
