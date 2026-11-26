from datetime import datetime, timedelta

import pytest
from sqlalchemy import select

from ytagent import audit
from ytagent.config import Settings
from ytagent.db.models import (
    ApprovalDecision,
    AuditLog,
    DecisionType,
    Platform,
    PublishJob,
    PublishStatus,
    VideoFormat,
    VideoStatus,
    utcnow,
)
from ytagent.guardrails import GuardrailViolation
from ytagent.pipeline.states import InvalidTransition, confirm_copyright_check, record_decision
from ytagent.platforms.base import UploadRequest, UploadResult, VideoPublisher
from ytagent.publishing.publisher import (
    ApiNotAudited,
    Publisher,
    PublishError,
    ScheduleFailed,
    is_transient_error,
)

ME = audit.human("owner")


class FakePublisher:
    def __init__(self, platform: str, prefix: str = "vid"):
        self.platform = platform
        self.prefix = prefix
        self.uploads: list[UploadRequest] = []
        self.schedules: list[tuple[str, datetime]] = []
        self.status: dict[str, dict] = {}
        self.fail_upload: list[Exception] = []
        self.fail_schedule: list[Exception] = []
        self.n = 0

    def upload(self, req: UploadRequest) -> UploadResult:
        if self.fail_upload:
            raise self.fail_upload.pop(0)
        self.uploads.append(req)
        self.n += 1
        pid = f"{self.prefix[:3]}{self.n:08d}"
        return UploadResult(platform_video_id=pid, status="private" if req.publish_at is None else "scheduled")

    def schedule(self, platform_video_id: str, publish_at: datetime) -> None:
        if self.fail_schedule:
            raise self.fail_schedule.pop(0)
        self.schedules.append((platform_video_id, publish_at))

    def get_status(self, platform_video_id: str) -> dict:
        return self.status.get(platform_video_id, {"privacyStatus": "private"})


@pytest.fixture
def yt():
    return FakePublisher("youtube", prefix="ytvid")


@pytest.fixture
def fb():
    return FakePublisher("facebook", prefix="fb")


@pytest.fixture
def settings(tmp_path):
    return Settings(youtube_api_audited=True, data_dir=tmp_path, channels_file=tmp_path / "none.yaml",
                    _env_file=None)


@pytest.fixture
def publisher(session, yt, fb, settings):
    return Publisher(session, {Platform.YOUTUBE: yt, Platform.FACEBOOK: fb}, settings, sleep=lambda s: None)


@pytest.fixture
def approved(session, make_video, tmp_path):
    def _make(**kw):
        thumbs = []
        for i in range(2):
            p = tmp_path / f"thumb{i}_{len(list(tmp_path.iterdir()))}.jpg"
            p.write_bytes(b"\xff\xd8fakejpeg")
            thumbs.append(str(p))
        v = make_video(status=VideoStatus.READY_FOR_REVIEW, thumbnail_paths=thumbs, **kw)
        record_decision(session, v, DecisionType.APPROVED, ME, chosen_thumbnail=thumbs[1])
        return v
    return _make


def _actions(session, video_id):
    return [a.action for a in session.execute(
        select(AuditLog).where(AuditLog.entity_id == str(video_id)).order_by(AuditLog.id)).scalars()]


def test_fake_satisfies_protocol(yt):
    assert isinstance(yt, VideoPublisher)


# ---------------------------------------------------------------- upload_private
def test_unaudited_api_refuses_and_points_to_export(session, yt, approved, tmp_path):
    v = approved()
    s = Settings(youtube_api_audited=False, data_dir=tmp_path, _env_file=None)
    pub = Publisher(session, {Platform.YOUTUBE: yt}, s)
    with pytest.raises(ApiNotAudited, match="publish export"):
        pub.upload_private(v)
    assert yt.uploads == [] and v.status == VideoStatus.APPROVED


def test_guardrail_failure_blocks_upload(session, publisher, yt, approved):
    v = approved()
    v.made_for_kids = None  # undecided -> must block
    with pytest.raises(GuardrailViolation) as ei:
        publisher.upload_private(v)
    assert "mfk_undecided" in {x.code for x in ei.value.violations}
    assert yt.uploads == [] and v.status == VideoStatus.APPROVED and not v.publish_jobs


def test_non_human_approval_blocks_upload(session, publisher, yt, make_video):
    v = make_video(status=VideoStatus.APPROVED)
    session.add(ApprovalDecision(video=v, decision=DecisionType.APPROVED, decided_by=audit.agent("sneaky")))
    session.flush()
    with pytest.raises(GuardrailViolation, match="not a human"):
        publisher.upload_private(v)
    assert yt.uploads == []


def test_unapproved_status_refused(publisher, yt, make_video):
    v = make_video(status=VideoStatus.READY_FOR_REVIEW)
    with pytest.raises(InvalidTransition):
        publisher.upload_private(v)
    assert yt.uploads == []


def test_upload_private_success(session, publisher, yt, approved, tmp_path):
    cap = tmp_path / "c.srt"
    cap.write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
    v = approved(format=VideoFormat.SHORT, caption_path=str(cap), tags=["ai"], playlist_id="PL1",
                 contains_synthetic_media=True, duration_s=50)
    res = publisher.upload_private(v)
    req = yt.uploads[0]
    assert req.publish_at is None and req.is_short and req.contains_synthetic_media and not req.made_for_kids
    assert req.thumbnail_path == v.thumbnail_paths[1]  # chosen thumbnail wins over the first
    assert req.caption_path == str(cap) and req.caption_language == "en" and req.playlist_id == "PL1"
    assert v.youtube_video_id == res.platform_video_id
    assert v.status == VideoStatus.UPLOADED_PRIVATE
    job = v.publish_jobs[0]
    assert (job.platform, job.status, job.attempts, job.platform_video_id) == (
        Platform.YOUTUBE, PublishStatus.UPLOADED, 1, res.platform_video_id)
    acts = _actions(session, v.id)
    assert "publish.upload_private" in acts and acts.count("video.transition") >= 3


def test_first_thumbnail_when_none_chosen(session, publisher, yt, make_video, tmp_path):
    t = tmp_path / "t.jpg"
    t.write_bytes(b"x")
    v = make_video(status=VideoStatus.READY_FOR_REVIEW, thumbnail_paths=[str(t)])
    record_decision(session, v, DecisionType.APPROVED, ME)
    publisher.upload_private(v)
    assert yt.uploads[0].thumbnail_path == str(t)


def test_upload_failure_marks_failed_and_reraises(session, publisher, yt, approved):
    v = approved()
    yt.fail_upload = [RuntimeError("quota exceeded")]
    with pytest.raises(RuntimeError, match="quota"):
        publisher.upload_private(v)
    session.expire_all()
    job = session.execute(select(PublishJob).where(PublishJob.video_id == v.id)).scalar_one()
    assert job.status == PublishStatus.FAILED and "quota exceeded" in job.error and job.attempts == 1
    assert v.status == VideoStatus.FAILED and v.youtube_video_id is None
    assert "publish.upload_failed" in _actions(session, v.id)
    # retry from FAILED works and bumps attempts
    publisher.upload_private(v)
    assert v.status == VideoStatus.UPLOADED_PRIVATE and job.attempts == 2 and job.error is None


def test_already_uploaded_is_not_reuploaded(publisher, yt, approved):
    v = approved()
    publisher.upload_private(v)
    with pytest.raises(PublishError, match="already on YouTube"):
        publisher.upload_private(v)
    assert len(yt.uploads) == 1


# ---------------------------------------------------------------- schedule
def _uploaded(session, publisher, approved, passed=True, **kw):
    v = approved(**kw)
    publisher.upload_private(v)
    if passed is not None:
        confirm_copyright_check(session, v, ME, passed=passed)
    return v


def test_schedule_requires_copyright_check(session, publisher, yt, approved):
    v = _uploaded(session, publisher, approved, passed=None)
    with pytest.raises(GuardrailViolation, match="copyright"):
        publisher.schedule(v, publish_at=utcnow() + timedelta(days=2))
    confirm_copyright_check(session, v, ME, passed=False)
    with pytest.raises(GuardrailViolation):
        publisher.schedule(v, publish_at=utcnow() + timedelta(days=2))
    assert yt.schedules == []


def test_schedule_youtube_and_facebook(session, publisher, yt, fb, approved, channel):
    channel.facebook_page_id = "PAGE1"
    v = _uploaded(session, publisher, approved, format=VideoFormat.SHORT, duration_s=40)
    when = (utcnow() + timedelta(days=3)).replace(microsecond=0)
    res = publisher.schedule(v, publish_at=when)
    assert res.ok and set(res.succeeded) == {Platform.YOUTUBE, Platform.FACEBOOK}
    assert yt.schedules == [(v.youtube_video_id, when)]
    assert fb.uploads[0].publish_at == when and fb.uploads[0].is_short  # Reel
    assert v.facebook_video_id and v.facebook_video_id.startswith("fb")
    assert v.status == VideoStatus.SCHEDULED and v.scheduled_publish_at == when
    jobs = {j.platform: j for j in v.publish_jobs}
    assert all(j.status == PublishStatus.SCHEDULED and j.scheduled_for == when for j in jobs.values())
    assert _actions(session, v.id).count("publish.scheduled") == 2


def test_schedule_auto_slot_respects_cap(session, publisher, yt, approved, make_video):
    v = _uploaded(session, publisher, approved)
    first = publisher.schedule(v).publish_at
    v2 = _uploaded(session, publisher, approved)
    second = publisher.schedule(v2).publish_at
    assert second > first and (second - first) >= timedelta(hours=23)  # cap 1 long/day -> next local day


def test_explicit_time_on_full_day_is_blocked(session, publisher, yt, approved):
    v = _uploaded(session, publisher, approved)
    when = (utcnow() + timedelta(days=2)).replace(microsecond=0)
    publisher.schedule(v, publish_at=when)
    v2 = _uploaded(session, publisher, approved)
    with pytest.raises(GuardrailViolation, match="daily_cap_reached|uploads already"):
        publisher.schedule(v2, publish_at=when + timedelta(minutes=5))
    assert len(yt.schedules) == 1 and v2.status == VideoStatus.UPLOADED_PRIVATE


def test_partial_failure_keeps_success_and_can_resume(session, publisher, yt, fb, approved, channel):
    channel.facebook_page_id = "PAGE1"
    v = _uploaded(session, publisher, approved)
    fb.fail_upload = [RuntimeError("Graph API 400: bad token")]
    when = (utcnow() + timedelta(days=2)).replace(microsecond=0)
    res = publisher.schedule(v, publish_at=when)
    assert res.succeeded == [Platform.YOUTUBE] and Platform.FACEBOOK in res.failed and not res.ok
    jobs = {j.platform: j for j in v.publish_jobs}
    assert jobs[Platform.YOUTUBE].status == PublishStatus.SCHEDULED
    assert jobs[Platform.FACEBOOK].status == PublishStatus.FAILED and "bad token" in jobs[Platform.FACEBOOK].error
    assert v.status == VideoStatus.SCHEDULED
    # retry: YouTube skipped, Facebook goes out at the same time
    res2 = publisher.schedule(v)
    assert res2.publish_at == when and res2.ok
    assert [o.platform for o in res2.outcomes if o.skipped] == [Platform.YOUTUBE]
    assert len(yt.schedules) == 1 and fb.uploads[0].publish_at == when
    assert jobs[Platform.FACEBOOK].status == PublishStatus.SCHEDULED and jobs[Platform.FACEBOOK].attempts == 2


def test_all_platforms_fail(session, publisher, yt, approved):
    v = _uploaded(session, publisher, approved)
    yt.fail_schedule = [RuntimeError("forbidden")]
    with pytest.raises(ScheduleFailed) as ei:
        publisher.schedule(v, publish_at=utcnow() + timedelta(days=2))
    assert Platform.YOUTUBE in ei.value.result.failed
    assert v.status == VideoStatus.UPLOADED_PRIVATE and v.scheduled_publish_at is None


def test_missing_platform_client_is_a_partial_failure(session, yt, settings, approved, channel):
    channel.facebook_page_id = "PAGE1"
    pub = Publisher(session, {Platform.YOUTUBE: yt}, settings)
    v = approved()
    pub.upload_private(v)
    confirm_copyright_check(session, v, ME, passed=True)
    res = pub.schedule(v, publish_at=utcnow() + timedelta(days=2))
    assert "no facebook publisher" in res.failed[Platform.FACEBOOK]


def test_transient_errors_are_retried(session, yt, settings, approved):
    import httpx

    sleeps = []
    pub = Publisher(session, {Platform.YOUTUBE: yt}, settings, sleep=sleeps.append, retry_base_delay=1.0)
    v = approved()
    pub.upload_private(v)
    confirm_copyright_check(session, v, ME, passed=True)
    yt.fail_schedule = [ConnectionError("reset"), httpx.ConnectTimeout("slow")]
    res = pub.schedule(v, publish_at=utcnow() + timedelta(days=2))
    assert res.ok and sleeps == [1.0, 2.0]


def test_is_transient_error():
    import httpx

    req = httpx.Request("GET", "https://x")
    assert is_transient_error(httpx.HTTPStatusError("x", request=req, response=httpx.Response(503, request=req)))
    assert not is_transient_error(httpx.HTTPStatusError("x", request=req, response=httpx.Response(403, request=req)))
    assert not is_transient_error(ValueError("bad"))


def test_schedule_too_soon(session, publisher, approved):
    v = _uploaded(session, publisher, approved)
    with pytest.raises(PublishError, match="too soon"):
        publisher.schedule(v, publish_at=utcnow() + timedelta(minutes=2))


# ---------------------------------------------------------------- refresh
def test_refresh_marks_published(session, publisher, yt, approved):
    v = _uploaded(session, publisher, approved)
    when = (utcnow() + timedelta(days=1)).replace(microsecond=0)
    publisher.schedule(v, publish_at=when)
    r = publisher.refresh_status(v)
    assert not r.published and v.status == VideoStatus.SCHEDULED
    yt.status[v.youtube_video_id] = {"status": {"privacyStatus": "public", "uploadStatus": "processed"},
                                     "snippet": {"publishedAt": "2026-11-26T20:00:00Z"}}
    results = publisher.refresh_all()
    assert results[0].published and v.status == VideoStatus.PUBLISHED
    assert v.published_at == datetime(2026, 11, 26, 20, 0)
    assert v.publish_jobs[0].status == PublishStatus.PUBLISHED
    assert "publish.published" in _actions(session, v.id)


def test_refresh_private_with_future_publish_at_stays(session, publisher, yt, approved):
    v = _uploaded(session, publisher, approved)
    publisher.schedule(v, publish_at=utcnow() + timedelta(days=1))
    future = (utcnow() + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    yt.status[v.youtube_video_id] = {"privacyStatus": "private", "publishAt": future}
    publisher.refresh_status(v)
    assert v.status == VideoStatus.SCHEDULED


def test_refresh_rejected_upload_marks_failed(session, publisher, yt, approved):
    v = _uploaded(session, publisher, approved)
    publisher.schedule(v, publish_at=utcnow() + timedelta(days=1))
    yt.status[v.youtube_video_id] = {"privacyStatus": "private", "uploadStatus": "rejected",
                                     "rejectionReason": "copyright"}
    publisher.refresh_status(v)
    assert v.status == VideoStatus.FAILED and v.publish_jobs[0].status == PublishStatus.FAILED


def test_refresh_facebook(session, publisher, yt, fb, approved, channel):
    channel.facebook_page_id = "PAGE1"
    v = _uploaded(session, publisher, approved)
    publisher.schedule(v, publish_at=utcnow() + timedelta(days=1))
    fb.status[v.facebook_video_id] = {"published": True}
    r = publisher.refresh_status(v)
    jobs = {j.platform: j for j in v.publish_jobs}
    assert jobs[Platform.FACEBOOK].status == PublishStatus.PUBLISHED
    assert jobs[Platform.YOUTUBE].status == PublishStatus.SCHEDULED and not r.published
