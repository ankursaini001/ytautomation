"""FacebookPublisher: resumable Page video upload, Reels 3-step upload, scheduling window, captions, disclosure."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs

import httpx
import pytest
import respx

from ytagent.db.models import ApprovalDecision, AuditLog, DecisionType, VideoFormat
from ytagent.guardrails import GuardrailViolation
from ytagent.platforms.base import UploadRequest, VideoPublisher
from ytagent.platforms.facebook.graph import FacebookAPIError, GraphClient
from ytagent.platforms.facebook.publisher import (
    SYNTHETIC_DISCLOSURE,
    FacebookPublisher,
    FacebookScheduleError,
    caption_locale,
    publish_approved_video,
    with_disclosure,
)

GRAPH = "https://graph.facebook.com/v21.0"
VIDEO_HOST = "https://graph-video.facebook.com/v21.0"
NOW = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)


def form(request: httpx.Request) -> dict[str, str]:
    """Decode urlencoded or multipart form fields (file parts are reported as their filename)."""
    ctype = request.headers.get("content-type", "")
    body = request.content
    if ctype.startswith("application/x-www-form-urlencoded"):
        return {k: v[0] for k, v in parse_qs(body.decode()).items()}
    out: dict[str, str] = {}
    for m in re.finditer(rb'name="([^"]+)"(?:; filename="([^"]*)")?\r\n(?:Content-Type: [^\r]*\r\n)?\r\n(.*?)\r\n--',
                         body, re.S):
        name, filename, value = m.group(1).decode(), m.group(2), m.group(3)
        out[name] = f"file:{filename.decode()}:{len(value)}" if filename is not None else value.decode()
    return out


@pytest.fixture
def client():
    with httpx.Client() as http:
        yield GraphClient("PAGE1", "TOKEN", version="v21.0", http=http, app_secret="", sleep=lambda s: None)


@pytest.fixture
def publisher(client) -> FacebookPublisher:
    return FacebookPublisher(client, clock=lambda: NOW)


@pytest.fixture
def ten_byte_file(tmp_path):
    p = tmp_path / "long.mp4"
    p.write_bytes(b"0123456789")
    return p


def test_satisfies_protocol(publisher):
    assert isinstance(publisher, VideoPublisher)
    assert publisher.platform == "facebook"


# ---------------------------------------------------------------- resumable Page video
def _resumable_handler(calls: list[dict]):
    def handler(request: httpx.Request) -> httpx.Response:
        f = form(request)
        calls.append(f)
        phase = f["upload_phase"]
        if phase == "start":
            return httpx.Response(200, json={"video_id": "VID1", "upload_session_id": "SESS",
                                             "start_offset": "0", "end_offset": "4"})
        if phase == "transfer":
            nxt = {"0": ("4", "10"), "4": ("10", "10")}[f["start_offset"]]
            return httpx.Response(200, json={"start_offset": nxt[0], "end_offset": nxt[1]})
        if phase == "finish":
            return httpx.Response(200, json={"success": True})
        raise AssertionError(phase)

    return handler


@respx.mock
def test_long_video_resumable_upload_scheduled(publisher, ten_byte_file):
    calls: list[dict] = []
    route = respx.post(f"{VIDEO_HOST}/PAGE1/videos").mock(side_effect=_resumable_handler(calls))
    publish_at = NOW + timedelta(days=2)
    res = publisher.upload(UploadRequest(file_path=str(ten_byte_file), title="How AI agents work",
                                         description="Plain-English explainer.", publish_at=publish_at))

    assert route.call_count == 4
    assert [c["upload_phase"] for c in calls] == ["start", "transfer", "transfer", "finish"]
    assert calls[0]["file_size"] == "10"
    assert calls[1]["start_offset"] == "0" and calls[1]["video_file_chunk"].endswith(":4")
    assert calls[2]["start_offset"] == "4" and calls[2]["video_file_chunk"].endswith(":6")
    assert all(c["upload_session_id"] == "SESS" for c in calls[1:])
    fin = calls[3]
    assert fin["title"] == "How AI agents work"
    assert fin["description"] == "Plain-English explainer."
    assert fin["published"] == "false"
    assert fin["scheduled_publish_time"] == str(int(publish_at.timestamp()))
    assert res.platform_video_id == "VID1" and res.status == "scheduled"
    assert res.raw["format"] == "page_video" and res.raw["warnings"] == []


@respx.mock
def test_long_video_without_publish_at_is_unpublished_draft(publisher, ten_byte_file):
    calls: list[dict] = []
    respx.post(f"{VIDEO_HOST}/PAGE1/videos").mock(side_effect=_resumable_handler(calls))
    res = publisher.upload(UploadRequest(file_path=str(ten_byte_file), title="T", description="D"))
    assert calls[-1]["published"] == "false"
    assert "scheduled_publish_time" not in calls[-1]
    assert res.status == "draft"


@respx.mock
def test_transient_error_mid_transfer_is_retried(publisher, ten_byte_file):
    calls: list[dict] = []
    ok = _resumable_handler(calls)
    state = {"failed": False}

    def flaky(request: httpx.Request) -> httpx.Response:
        f = form(request)
        if f["upload_phase"] == "transfer" and f["start_offset"] == "4" and not state["failed"]:
            state["failed"] = True
            return httpx.Response(500, json={"error": {"message": "temp", "code": 2, "type": "OAuthException"}})
        return ok(request)

    respx.post(f"{VIDEO_HOST}/PAGE1/videos").mock(side_effect=flaky)
    res = publisher.upload(UploadRequest(file_path=str(ten_byte_file), title="T", description="D"))
    assert res.platform_video_id == "VID1" and state["failed"]


# ---------------------------------------------------------------- Reels
@respx.mock
def test_short_goes_out_as_reel_three_steps(publisher, video_file):
    finish_calls: list[dict] = []

    def reels(request: httpx.Request) -> httpx.Response:
        f = form(request)
        if f["upload_phase"] == "start":
            return httpx.Response(200, json={"video_id": "REEL1",
                                             "upload_url": "https://rupload.facebook.com/video-upload/v21.0/REEL1"})
        finish_calls.append(f)
        return httpx.Response(200, json={"success": True})

    reels_route = respx.post(f"{GRAPH}/PAGE1/video_reels").mock(side_effect=reels)
    rup = respx.post("https://rupload.facebook.com/video-upload/v21.0/REEL1").mock(
        return_value=httpx.Response(200, json={"success": True})
    )
    publish_at = NOW + timedelta(hours=3)
    res = publisher.upload(UploadRequest(file_path=str(video_file), title="Short", description="60s on agents",
                                         is_short=True, contains_synthetic_media=True, publish_at=publish_at))

    assert reels_route.call_count == 2 and rup.call_count == 1
    up = rup.calls.last.request
    assert up.headers["Authorization"] == "OAuth TOKEN"
    assert up.headers["offset"] == "0"
    assert up.headers["file_size"] == str(video_file.stat().st_size)
    assert up.content == video_file.read_bytes()
    fin = finish_calls[0]
    assert fin["video_id"] == "REEL1"
    assert fin["video_state"] == "SCHEDULED"
    assert fin["scheduled_publish_time"] == str(int(publish_at.timestamp()))
    assert fin["description"] == f"60s on agents\n\n{SYNTHETIC_DISCLOSURE}"
    assert res.platform_video_id == "REEL1" and res.status == "scheduled" and res.raw["format"] == "reel"


@respx.mock
def test_reel_without_schedule_is_draft_and_builds_upload_url(publisher, video_file):
    finish_calls: list[dict] = []

    def reels(request: httpx.Request) -> httpx.Response:
        f = form(request)
        if f["upload_phase"] == "start":
            return httpx.Response(200, json={"video_id": "REEL2"})
        finish_calls.append(f)
        return httpx.Response(200, json={"success": True})

    respx.post(f"{GRAPH}/PAGE1/video_reels").mock(side_effect=reels)
    rup = respx.post("https://rupload.facebook.com/video-upload/v21.0/REEL2").mock(
        return_value=httpx.Response(200, json={"success": True})
    )
    res = publisher.upload(UploadRequest(file_path=str(video_file), title="S", description="d", is_short=True))
    assert rup.called
    assert finish_calls[0]["video_state"] == "DRAFT" and "scheduled_publish_time" not in finish_calls[0]
    assert res.status == "draft"


# ---------------------------------------------------------------- schedule window
@pytest.mark.parametrize("delta", [timedelta(minutes=5), timedelta(minutes=-30), timedelta(days=30)])
@respx.mock
def test_schedule_window_rejected_before_any_http(publisher, video_file, delta):
    route = respx.route().mock(return_value=httpx.Response(500))
    with pytest.raises(FacebookScheduleError):
        publisher.upload(UploadRequest(file_path=str(video_file), title="T", description="D",
                                       publish_at=NOW + delta))
    with pytest.raises(FacebookScheduleError):
        publisher.schedule("VID1", NOW + delta)
    assert not route.called


def test_schedule_window_edges(publisher):
    assert publisher.validate_publish_at(NOW + timedelta(minutes=10)) == int((NOW + timedelta(minutes=10)).timestamp())
    publisher.validate_publish_at(NOW + timedelta(days=29))
    # naive datetimes are UTC
    naive = (NOW + timedelta(hours=1)).replace(tzinfo=None)
    assert publisher.validate_publish_at(naive) == int((NOW + timedelta(hours=1)).timestamp())


@respx.mock
def test_schedule_posts_time_and_unpublished(publisher):
    route = respx.post(f"{GRAPH}/VID1").mock(return_value=httpx.Response(200, json={"success": True}))
    when = NOW + timedelta(days=1)
    publisher.schedule("VID1", when)
    f = form(route.calls.last.request)
    assert f == {"scheduled_publish_time": str(int(when.timestamp())), "published": "false"}


@respx.mock
def test_get_status(publisher):
    route = respx.get(f"{GRAPH}/VID1").mock(return_value=httpx.Response(200, json={
        "id": "VID1", "published": False, "scheduled_publish_time": 1764100000,
        "status": {"video_status": "ready"}, "permalink_url": "/PAGE1/videos/VID1"}))
    st = publisher.get_status("VID1")
    assert st["status"]["video_status"] == "ready"
    assert route.calls.last.request.url.params["fields"] == "status,published,scheduled_publish_time,permalink_url"


# ---------------------------------------------------------------- captions / thumbnail / disclosure
@respx.mock
def test_captions_uploaded_with_locale_filename(publisher, ten_byte_file, tmp_path):
    srt = tmp_path / "subs.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
    respx.post(f"{VIDEO_HOST}/PAGE1/videos").mock(side_effect=_resumable_handler([]))
    cap = respx.post(f"{GRAPH}/VID1/captions").mock(return_value=httpx.Response(200, json={"success": True}))
    res = publisher.upload(UploadRequest(file_path=str(ten_byte_file), title="T", description="D",
                                         caption_path=str(srt), caption_language="en"))
    f = form(cap.calls.last.request)
    assert f["captions_file"].startswith("file:captions.en_US.srt:")
    assert f["default_locale"] == "en_US"
    assert res.raw["warnings"] == []


@respx.mock
def test_caption_failure_is_a_warning(publisher, ten_byte_file, tmp_path):
    srt = tmp_path / "subs.srt"
    srt.write_text("1\n", encoding="utf-8")
    respx.post(f"{VIDEO_HOST}/PAGE1/videos").mock(side_effect=_resumable_handler([]))
    respx.post(f"{GRAPH}/VID1/captions").mock(return_value=httpx.Response(
        400, json={"error": {"message": "Invalid caption file", "code": 100, "type": "OAuthException"}}))
    res = publisher.upload(UploadRequest(file_path=str(ten_byte_file), title="T", description="D",
                                         caption_path=str(srt)))
    assert res.platform_video_id == "VID1"
    assert len(res.raw["warnings"]) == 1 and "captions" in res.raw["warnings"][0]


@respx.mock
def test_thumbnail_uploaded_for_page_video(publisher, ten_byte_file, tmp_path):
    thumb = tmp_path / "thumb.jpg"
    thumb.write_bytes(b"\xff\xd8\xff")
    respx.post(f"{VIDEO_HOST}/PAGE1/videos").mock(side_effect=_resumable_handler([]))
    th = respx.post(f"{GRAPH}/VID1/thumbnails").mock(return_value=httpx.Response(200, json={"success": True}))
    publisher.upload(UploadRequest(file_path=str(ten_byte_file), title="T", description="D",
                                   thumbnail_path=str(thumb)))
    f = form(th.calls.last.request)
    assert f["is_preferred"] == "true" and f["source"].startswith("file:thumb.jpg")


@respx.mock
def test_disclosure_line_and_mfk_warning_on_long_video(publisher, ten_byte_file):
    calls: list[dict] = []
    respx.post(f"{VIDEO_HOST}/PAGE1/videos").mock(side_effect=_resumable_handler(calls))
    res = publisher.upload(UploadRequest(file_path=str(ten_byte_file), title="T", description="Body text.",
                                         contains_synthetic_media=True, made_for_kids=True))
    assert calls[-1]["description"] == f"Body text.\n\n{SYNTHETIC_DISCLOSURE}"
    assert any("Made for Kids" in w for w in res.raw["warnings"])


def test_with_disclosure_idempotent_and_off():
    assert with_disclosure("x", False) == "x"
    once = with_disclosure("x", True)
    assert with_disclosure(once, True) == once
    assert with_disclosure("", True) == SYNTHETIC_DISCLOSURE


@pytest.mark.parametrize("lang,expected", [("en", "en_US"), ("en-GB", "en_GB"), ("pt_br", "pt_BR"),
                                           (None, "en_US"), ("hi", "hi_IN")])
def test_caption_locale(lang, expected):
    assert caption_locale(lang) == expected


def test_missing_file_raises(publisher, tmp_path):
    with pytest.raises(FileNotFoundError):
        publisher.upload(UploadRequest(file_path=str(tmp_path / "nope.mp4"), title="T", description="D"))


@respx.mock
def test_auth_error_during_upload_propagates(publisher, ten_byte_file):
    respx.post(f"{VIDEO_HOST}/PAGE1/videos").mock(return_value=httpx.Response(
        400, json={"error": {"message": "Session has expired", "code": 190, "type": "OAuthException"}}))
    with pytest.raises(FacebookAPIError) as ei:
        publisher.upload(UploadRequest(file_path=str(ten_byte_file), title="T", description="D"))
    assert ei.value.code == 190


# ---------------------------------------------------------------- guarded entry point
@respx.mock
def test_publish_approved_video_blocks_without_human_approval(session, make_video, publisher):
    route = respx.route().mock(return_value=httpx.Response(500))
    v = make_video(copyright_check_passed=True)
    with pytest.raises(GuardrailViolation, match="approval_missing"):
        publish_approved_video(session, v, publisher, "agent:publisher", NOW + timedelta(days=1))
    session.add(ApprovalDecision(video=v, decision=DecisionType.APPROVED, decided_by="agent:bot"))
    session.flush()
    with pytest.raises(GuardrailViolation, match="approval_not_human"):
        publish_approved_video(session, v, publisher, "agent:publisher", NOW + timedelta(days=1))
    assert not route.called
    assert v.facebook_video_id is None


@respx.mock
def test_publish_approved_video_uploads_and_audits(session, make_video, publisher):
    finish: list[dict] = []

    def reels(request: httpx.Request) -> httpx.Response:
        f = form(request)
        if f["upload_phase"] == "start":
            return httpx.Response(200, json={"video_id": "REEL9"})
        finish.append(f)
        return httpx.Response(200, json={"success": True})

    respx.post(f"{GRAPH}/PAGE1/video_reels").mock(side_effect=reels)
    respx.post("https://rupload.facebook.com/video-upload/v21.0/REEL9").mock(
        return_value=httpx.Response(200, json={"success": True}))
    v = make_video(format=VideoFormat.SHORT, copyright_check_passed=True, contains_synthetic_media=True)
    session.add(ApprovalDecision(video=v, decision=DecisionType.APPROVED, decided_by="human:owner"))
    session.flush()
    res = publish_approved_video(session, v, publisher, "agent:publisher", NOW + timedelta(days=1))
    assert res.platform_video_id == "REEL9" and v.facebook_video_id == "REEL9"
    assert finish[0]["description"].endswith(SYNTHETIC_DISCLOSURE)
    log = session.query(AuditLog).filter_by(action="facebook.uploaded").one()
    assert log.entity_id == str(v.id) and log.details["facebook_video_id"] == "REEL9"
    json.dumps(log.details)  # JSON-serialisable
