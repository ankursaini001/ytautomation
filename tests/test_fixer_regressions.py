"""Regression tests for reviewer findings fixed after the first build (one section per finding)."""

from __future__ import annotations

import time
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest
import respx
from pydantic import BaseModel
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from ytagent import audit
from ytagent.analytics.sync import sync_channel
from ytagent.config import Settings
from ytagent.db.models import (
    AuditLog,
    Base,
    CostEntry,
    DailyMetric,
    DecisionType,
    Platform,
    PublishStatus,
    QuotaUsage,
    Video,
    VideoFormat,
    VideoStatus,
    utcnow,
)
from ytagent.db.session import session_scope
from ytagent.db.usage import rollback_preserving_usage
from ytagent.guardrails import GuardrailViolation, check_daily_cap, check_publishable
from ytagent.llm import Usage, bind_usage_session, db_usage_sink, strict_schema
from ytagent.pipeline import states
from ytagent.pipeline.states import (
    InvalidTransition,
    confirm_copyright_check,
    record_decision,
    reviewer_signoff,
)
from ytagent.platforms.base import PlatformVideo, UploadRequest, UploadResult, VideoMetricRow
from ytagent.platforms.facebook.graph import GraphClient
from ytagent.platforms.facebook.metrics import FacebookMetricsSource
from ytagent.platforms.facebook.publisher import FacebookCancelError, FacebookPublisher
from ytagent.platforms.youtube.quota import QuotaTracker
from ytagent.publishing.manual_export import (
    export_manual_package,
    record_manual_schedule,
    record_manual_upload,
)
from ytagent.publishing.publisher import ApiNotAudited, Publisher, PublishError
from ytagent.publishing.scheduling import local_to_utc

ME = audit.human("owner")
GRAPH = "https://graph.facebook.com/v21.0"
VIDEO_HOST = "https://graph-video.facebook.com/v21.0"


# ---------------------------------------------------------------- fakes / fixtures
class FakeClient:
    def __init__(self, platform: str, prefix: str):
        self.platform = platform
        self.prefix = prefix
        self.uploads: list[UploadRequest] = []
        self.schedules: list[tuple[str, datetime]] = []
        self.status: dict[str, dict] = {}
        self.n = 0

    def upload(self, req: UploadRequest) -> UploadResult:
        self.uploads.append(req)
        self.n += 1
        return UploadResult(platform_video_id=f"{self.prefix}{self.n:08d}", status="private")

    def schedule(self, platform_video_id: str, publish_at: datetime) -> None:
        self.schedules.append((platform_video_id, publish_at))

    def get_status(self, platform_video_id: str) -> dict:
        return self.status.get(platform_video_id, {"privacyStatus": "private"})


class CancellableFacebook(FakeClient):
    max_schedule_ahead = timedelta(days=29)

    def __init__(self):
        super().__init__("facebook", "fb")
        self.cancelled: list[str] = []

    def cancel_schedule(self, platform_video_id: str) -> None:
        self.cancelled.append(platform_video_id)

    def validate_publish_at(self, publish_at: datetime) -> int:
        if publish_at > utcnow() + self.max_schedule_ahead:
            raise ValueError("more than 29 days ahead")
        return int(publish_at.replace(tzinfo=UTC).timestamp())


@pytest.fixture
def audited(tmp_path):
    return Settings(youtube_api_audited=True, data_dir=tmp_path, channels_file=tmp_path / "none.yaml",
                    _env_file=None)


@pytest.fixture
def unaudited(tmp_path):
    return Settings(youtube_api_audited=False, data_dir=tmp_path, channels_file=tmp_path / "none.yaml",
                    _env_file=None)


@pytest.fixture
def approved(session, make_video):
    def _make(**kw):
        v = make_video(status=VideoStatus.READY_FOR_REVIEW, **kw)
        record_decision(session, v, DecisionType.APPROVED, ME)
        return v
    return _make


def _future_local(channel, days: int = 3, hour: int = 15) -> datetime:
    local = (datetime.now() + timedelta(days=days)).replace(hour=hour, minute=0, second=0, microsecond=0)
    return local_to_utc(local, channel.timezone)


def _actions(session, video_id) -> list[str]:
    return [a.action for a in session.scalars(
        select(AuditLog).where(AuditLog.entity == "video", AuditLog.entity_id == str(video_id)).order_by(AuditLog.id))]


# ---------------------------------------------------------------- copyright check tied to the upload
def test_new_manual_upload_after_rework_needs_a_new_copyright_check(session, approved, tmp_path):
    v = approved()
    export_manual_package(session, v, tmp_path / "out", ME, slots=["15:00"])
    record_manual_upload(session, v, "AAAAAAAAAAA", ME)
    confirm_copyright_check(session, v, ME, passed=True)

    record_decision(session, v, DecisionType.CHANGES_REQUESTED, ME, comment="swap the music track")
    assert v.copyright_check_passed is None and v.copyright_checked_by is None
    states.transition(session, v, VideoStatus.READY_FOR_REVIEW, ME, reason="recut")
    record_decision(session, v, DecisionType.APPROVED, ME)
    export_manual_package(session, v, tmp_path / "out", ME, slots=["15:00"])
    record_manual_upload(session, v, "BBBBBBBBBBB", ME)

    assert v.youtube_video_id == "BBBBBBBBBBB" and v.copyright_check_passed is None
    with pytest.raises(GuardrailViolation, match="copyright"):
        record_manual_schedule(session, v, _future_local(v.channel), ME)
    assert v.status == VideoStatus.UPLOADED_PRIVATE
    assert "video.copyright_check_cleared" in _actions(session, v.id)


def test_guardrail_flags_a_copyright_result_recorded_for_another_upload(session, approved, tmp_path):
    v = approved()
    export_manual_package(session, v, tmp_path / "out", ME, slots=["15:00"])
    record_manual_upload(session, v, "AAAAAAAAAAA", ME)
    confirm_copyright_check(session, v, ME, passed=True)
    assert "copyright_check_stale" not in {x.code for x in check_publishable(session, v, Platform.YOUTUBE)}
    v.youtube_video_id = "ZZZZZZZZZZZ"  # attached without going through a path that resets the flag
    codes = {x.code for x in check_publishable(session, v, Platform.YOUTUBE)}
    assert "copyright_check_stale" in codes


def test_api_upload_clears_a_previous_copyright_result(session, approved, audited):
    v = approved()
    v.copyright_check_passed, v.copyright_checked_by = True, ME  # left over from an earlier cycle
    yt = FakeClient("youtube", "yt")
    Publisher(session, {Platform.YOUTUBE: yt}, audited, sleep=lambda s: None).upload_private(v)
    assert v.status == VideoStatus.UPLOADED_PRIVATE and v.copyright_check_passed is None


# ---------------------------------------------------------------- health reviewer sign-off tied to the version
def test_reviewer_signoff_is_cleared_by_requested_changes(session, make_video):
    v = make_video(status=VideoStatus.READY_FOR_REVIEW)
    reviewer_signoff(session, v, audit.human("dr_reviewer"))
    record_decision(session, v, DecisionType.CHANGES_REQUESTED, ME, comment="new claims need review")
    assert v.reviewer_signoff_by is None and v.reviewer_signoff_at is None
    assert "video.reviewer_signoff_cleared" in _actions(session, v.id)


def test_reviewer_cannot_sign_off_after_approval(session, approved):
    v = approved()
    with pytest.raises(InvalidTransition, match="before approval"):
        reviewer_signoff(session, v, audit.human("dr_reviewer"))


# ---------------------------------------------------------------- YouTube rejection cancels Facebook
def _scheduled_on_both(session, approved, audited, fb):
    v = approved()
    v.channel.facebook_page_id = "PAGE1"
    yt = FakeClient("youtube", "yt")
    pub = Publisher(session, {Platform.YOUTUBE: yt, Platform.FACEBOOK: fb}, audited, sleep=lambda s: None)
    pub.upload_private(v)
    confirm_copyright_check(session, v, ME, passed=True)
    pub.schedule(v, publish_at=_future_local(v.channel))
    assert v.status == VideoStatus.SCHEDULED
    yt.status[v.youtube_video_id] = {"status": {"uploadStatus": "rejected", "rejectionReason": "copyright",
                                                "privacyStatus": "private"}}
    return v, pub


def test_youtube_rejection_cancels_the_facebook_schedule(session, approved, audited):
    fb = CancellableFacebook()
    v, pub = _scheduled_on_both(session, approved, audited, fb)
    pub.refresh_all()
    jobs = {j.platform: j for j in v.publish_jobs}
    assert v.status == VideoStatus.FAILED and v.copyright_check_passed is None
    assert fb.cancelled == [v.facebook_video_id]
    assert jobs[Platform.FACEBOOK].status == PublishStatus.FAILED
    assert "publish.cancelled" in _actions(session, v.id)


def test_uncancellable_facebook_post_is_flagged_and_still_tracked(session, approved, audited):
    fb = FakeClient("facebook", "fb")  # no cancel_schedule
    v, pub = _scheduled_on_both(session, approved, audited, fb)
    res = pub.refresh_all()
    assert v.status == VideoStatus.FAILED and "facebook" in res[0].errors
    entry = session.scalars(select(AuditLog).where(AuditLog.action == "publish.cancel_failed")).one()
    assert entry.details["needs_human"] is True
    fb_job = next(j for j in v.publish_jobs if j.platform == Platform.FACEBOOK)
    assert fb_job.status == PublishStatus.SCHEDULED
    # The video is FAILED, but its live Facebook job is still polled and recorded when it goes public.
    fb.status[fb_job.platform_video_id] = {"published": True}
    pub.refresh_all()
    assert fb_job.status == PublishStatus.PUBLISHED


def test_facebook_refused_while_youtube_job_failed(session, approved, audited):
    fb = CancellableFacebook()
    v, pub = _scheduled_on_both(session, approved, audited, fb)
    pub.refresh_all()
    with pytest.raises((PublishError, InvalidTransition, GuardrailViolation)):
        pub.schedule(v, platforms=[Platform.FACEBOOK])
    assert len(fb.uploads) == 1  # only the original, now-cancelled upload


def test_api_path_facebook_alone_refused_while_youtube_unscheduled(session, approved, audited):
    v = approved()
    v.channel.facebook_page_id = "PAGE1"
    yt, fb = FakeClient("youtube", "yt"), CancellableFacebook()
    pub = Publisher(session, {Platform.YOUTUBE: yt, Platform.FACEBOOK: fb}, audited, sleep=lambda s: None)
    pub.upload_private(v)
    confirm_copyright_check(session, v, ME, passed=True)
    with pytest.raises(PublishError, match="together with YouTube"):
        pub.schedule(v, platforms=[Platform.FACEBOOK], publish_at=_future_local(v.channel))
    assert fb.uploads == [] and v.status == VideoStatus.UPLOADED_PRIVATE


# ---------------------------------------------------------------- manual flow: Facebook never goes first
def _manual_uploaded(session, approved, tmp_path):
    v = approved()
    v.channel.facebook_page_id = "PAGE1"
    export_manual_package(session, v, tmp_path / "out", ME, slots=["15:00"])
    record_manual_upload(session, v, "AAAAAAAAAAA", ME)
    confirm_copyright_check(session, v, ME, passed=True)
    return v


def test_facebook_only_schedule_refused_until_studio_time_recorded(session, approved, unaudited, tmp_path):
    v = _manual_uploaded(session, approved, tmp_path)
    fb = CancellableFacebook()
    pub = Publisher(session, {Platform.FACEBOOK: fb}, unaudited, sleep=lambda s: None)
    with pytest.raises(PublishError, match="manual-schedule"):
        pub.schedule(v, platforms=[Platform.FACEBOOK], publish_at=_future_local(v.channel))
    with pytest.raises(ApiNotAudited, match="manual-schedule"):
        pub.schedule(v, platforms=[Platform.YOUTUBE], publish_at=_future_local(v.channel))
    assert fb.uploads == [] and v.status == VideoStatus.UPLOADED_PRIVATE

    when = _future_local(v.channel)
    record_manual_schedule(session, v, when, ME)
    res = pub.schedule(v, platforms=[Platform.FACEBOOK])
    assert res.ok and res.publish_at == when and len(fb.uploads) == 1


def test_manual_schedule_repairs_facebook_scheduled_first(session, approved, unaudited, tmp_path):
    v = _manual_uploaded(session, approved, tmp_path)
    when = _future_local(v.channel)
    # State left by older versions: Facebook scheduled, video SCHEDULED, YouTube job still UPLOADED.
    fb_job = next(j for j in v.publish_jobs if j.platform == Platform.YOUTUBE)
    assert fb_job.status == PublishStatus.UPLOADED
    from ytagent.publishing.publisher import get_or_create_job

    job = get_or_create_job(session, v, Platform.FACEBOOK)
    job.status, job.scheduled_for, job.platform_video_id = PublishStatus.SCHEDULED, when, "FB1"
    v.scheduled_publish_at = when
    states.transition(session, v, VideoStatus.SCHEDULED, ME)
    with pytest.raises(ValueError, match="same time"):
        record_manual_schedule(session, v, when + timedelta(hours=2), ME)
    yt_job = record_manual_schedule(session, v, when, ME)
    assert yt_job.status == PublishStatus.MANUAL and yt_job.scheduled_for == when


# ---------------------------------------------------------------- sync-imported duplicate of a manual upload
def test_record_manual_upload_merges_the_sync_imported_copy(session, approved, channel, tmp_path):
    v = approved()
    export_manual_package(session, v, tmp_path / "out", ME, slots=["15:00"])
    imported = Video(channel_id=channel.id, status=VideoStatus.IMPORTED, title=v.title, youtube_video_id="CCCCCCCCCCC",
                     duration_s=612.0)
    session.add(imported)
    session.flush()
    session.add(DailyMetric(video_id=imported.id, platform=Platform.YOUTUBE, day=date(2026, 11, 20), views=42))
    session.flush()
    imported_id = imported.id

    record_manual_upload(session, v, "https://youtu.be/CCCCCCCCCCC", ME)

    assert v.youtube_video_id == "CCCCCCCCCCC" and v.status == VideoStatus.UPLOADED_PRIVATE
    assert session.get(Video, imported_id) is None and v.duration_s == 612.0
    m = session.scalars(select(DailyMetric).where(DailyMetric.video_id == v.id)).one()
    assert m.views == 42
    assert "video.imported_duplicate_merged" in _actions(session, v.id)


def test_record_manual_upload_still_refuses_an_agent_videos_id(session, approved, make_video, tmp_path):
    v = approved()
    export_manual_package(session, v, tmp_path / "out", ME, slots=["15:00"])
    make_video(status=VideoStatus.UPLOADED_PRIVATE, youtube_video_id="DDDDDDDDDDD")
    with pytest.raises(ValueError, match="already recorded"):
        record_manual_upload(session, v, "DDDDDDDDDDD", ME)


# ---------------------------------------------------------------- Made for Kids stays off Facebook
def test_made_for_kids_never_scheduled_to_facebook(session, channel, approved, audited):
    channel.made_for_kids = True
    channel.facebook_page_id = "PAGE1"
    v = approved(made_for_kids=True)
    pub = Publisher(session, {}, audited)
    assert pub.default_platforms(v) == (Platform.YOUTUBE,)
    assert "facebook_made_for_kids" in {x.code for x in check_publishable(session, v, Platform.FACEBOOK)}
    assert "facebook_made_for_kids" not in {x.code for x in check_publishable(session, v, Platform.YOUTUBE)}


# ---------------------------------------------------------------- Facebook scheduling window pre-flight
def test_facebook_window_checked_before_youtube_is_touched(session, approved, audited):
    v = approved()
    v.channel.facebook_page_id = "PAGE1"
    yt, fb = FakeClient("youtube", "yt"), CancellableFacebook()
    pub = Publisher(session, {Platform.YOUTUBE: yt, Platform.FACEBOOK: fb}, audited, sleep=lambda s: None)
    pub.upload_private(v)
    confirm_copyright_check(session, v, ME, passed=True)
    with pytest.raises(GuardrailViolation) as ei:
        pub.schedule(v, publish_at=_future_local(v.channel, days=35))
    assert "publish_time_out_of_window" in {x.code for x in ei.value.violations}
    assert yt.schedules == [] and fb.uploads == [] and v.status == VideoStatus.UPLOADED_PRIVATE
    assert pub._horizon_days(v, [Platform.YOUTUBE, Platform.FACEBOOK]) == 28


# ---------------------------------------------------------------- daily cap counts imported uploads
def test_daily_cap_counts_videos_scheduled_outside_the_agent(session, channel, make_video):
    target = _future_local(channel, days=4, hour=18)
    v = make_video(status=VideoStatus.UPLOADED_PRIVATE, youtube_video_id="EEEEEEEEEEE")
    assert check_daily_cap(session, v, Platform.YOUTUBE, target) == []
    make_video(status=VideoStatus.IMPORTED, youtube_video_id="FFFFFFFFFFF",
               published_at=_future_local(channel, days=4, hour=9))
    assert [x.code for x in check_daily_cap(session, v, Platform.YOUTUBE, target)] == ["daily_cap_reached"]
    # Other platform / other format are separate caps.
    assert check_daily_cap(session, v, Platform.FACEBOOK, target) == []
    s = make_video(format=VideoFormat.SHORT, status=VideoStatus.UPLOADED_PRIVATE, youtube_video_id="GGGGGGGGGGG")
    assert check_daily_cap(session, s, Platform.YOUTUBE, target) == []


# ---------------------------------------------------------------- strict_schema keeps fields named like keywords
class _Topic(BaseModel):
    title: str
    angle: str
    pattern: str = "x"


class _Draft(BaseModel):
    title: str
    topics: list[_Topic]


def test_strict_schema_keeps_title_and_default_named_fields():
    schema = strict_schema(_Draft)
    assert set(schema["properties"]) == {"title", "topics"} and schema["required"] == ["title", "topics"]
    topic = schema["$defs"]["_Topic"]
    assert set(topic["properties"]) == {"title", "angle", "pattern"}
    assert topic["required"] == ["title", "angle", "pattern"] and topic["additionalProperties"] is False
    assert "title" not in topic["properties"]["title"]  # the keyword is still stripped inside each node
    assert "default" not in topic["properties"]["pattern"]


# ---------------------------------------------------------------- usage rows survive rollbacks / no SQLite lock
@pytest.fixture
def file_engine(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'usage.sqlite'}", future=True)
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


def _usage() -> Usage:
    return Usage(model="claude-opus-5-5", input_tokens=1000, output_tokens=200, cache_read_tokens=0,
                 cache_write_tokens=0, cost_usd=0.008, request_id="req_1", purpose="research.backlog")


def _count(engine, model) -> int:
    with sessionmaker(bind=engine)() as s:
        return s.scalar(select(func.count()).select_from(model))


def test_quota_and_llm_cost_survive_a_failed_transaction_without_locking(file_engine):
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="LLM output invalid"):
        with session_scope(file_engine) as s:
            QuotaTracker(s, 10_000).spend("search.list", 3)  # flushed: this transaction holds the write lock
            with bind_usage_session(s):
                db_usage_sink(channel_id=None)(_usage())
            raise RuntimeError("LLM output invalid")
    assert time.monotonic() - t0 < 3  # no 5 s busy wait on a second connection
    assert _count(file_engine, QuotaUsage) == 1 and _count(file_engine, CostEntry) == 1
    with sessionmaker(bind=file_engine)() as s:
        assert s.scalars(select(QuotaUsage)).one().units == 3


def test_usage_rows_are_not_duplicated_after_commit(file_engine):
    s = sessionmaker(bind=file_engine)()
    QuotaTracker(s, 10_000).spend("videos.list")
    s.commit()
    QuotaTracker(s, 10_000).spend("videos.list")
    assert rollback_preserving_usage(s) == 1
    s.close()
    assert _count(file_engine, QuotaUsage) == 2


def test_failed_analytics_sync_keeps_quota_spent(session, engine, channel):
    from ytagent.factories import MetricsSourceSpec
    from ytagent.orchestrator import sync_analytics

    class Spender:
        platform = "youtube"

        def __init__(self, session):
            self.quota = QuotaTracker(session, 10_000)

        def list_own_videos(self):
            self.quota.spend("channels.list")
            self.quota.spend("playlistItems.list")
            raise ValueError("permanent failure")

        def fetch_video_metrics(self, start, end, ids):
            return []

        def fetch_channel_metrics(self, start, end):
            return []

    session.commit()  # the fixture's channel must be committed before the orchestrator's sessions run
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    out = sync_analytics(factory, Settings(_env_file=None),
                         sources_fn=lambda s, ch, st: [MetricsSourceSpec(Platform.YOUTUBE, Spender(s))])
    assert out[0].error and "permanent failure" in out[0].error
    with factory() as s:
        assert s.scalar(select(func.count()).select_from(QuotaUsage)) == 2


# ---------------------------------------------------------------- Facebook launch-day metrics are kept
class _CumulativeSource:
    platform = "facebook"
    metrics_are_cumulative = True

    def __init__(self, videos, rows):
        self.videos, self.rows = videos, rows

    def list_own_videos(self):
        return list(self.videos)

    def fetch_video_metrics(self, start, end, ids):
        return [r for r in self.rows if start <= r.day <= end and r.platform_video_id in ids]

    def fetch_channel_metrics(self, start, end):
        return []


def _views(session, video_id) -> dict[date, int | None]:
    return {m.day: m.views for m in session.scalars(select(DailyMetric).where(DailyMetric.video_id == video_id))}


def test_new_facebook_video_keeps_its_first_day(session, channel):
    channel.facebook_page_id = "PAGE1"
    new = PlatformVideo("F_NEW", "Launch", published_at=datetime(2026, 11, 23, 15, 0))
    old = PlatformVideo("F_OLD", "Back catalogue", published_at=datetime(2026, 6, 1, 12, 0))
    d1, d2 = date(2026, 11, 24), date(2026, 11, 25)
    sync_channel(session, channel, _CumulativeSource([new, old], [
        VideoMetricRow("F_NEW", d1, views=5000), VideoMetricRow("F_OLD", d1, views=90_000)]), d1, d1)
    sync_channel(session, channel, _CumulativeSource([new, old], [
        VideoMetricRow("F_NEW", d2, views=6000), VideoMetricRow("F_OLD", d2, views=90_500)]), d2, d2)
    vids = {v.facebook_video_id: v for v in session.scalars(select(Video))}
    assert _views(session, vids["F_NEW"].id) == {d1: 5000, d2: 1000}  # lifetime 6000, nothing discarded
    assert _views(session, vids["F_OLD"].id) == {d1: None, d2: 500}  # pre-tracking history = opening balance


def test_video_published_after_tracking_began_is_fully_attributed(session, channel):
    channel.facebook_page_id = "PAGE1"
    d0 = date(2026, 11, 1)
    sync_channel(session, channel, _CumulativeSource([], []), d0, d0)  # tracking starts (audit entry "now")
    published = utcnow() + timedelta(minutes=1)
    late = PlatformVideo("F_LATE", "Seen late", published_at=published)
    day = published.date() + timedelta(days=4)  # first seen four days after publish (e.g. syncs failed)
    sync_channel(session, channel, _CumulativeSource([late], [VideoMetricRow("F_LATE", day, views=800)]), day, day)
    v = session.scalars(select(Video).where(Video.facebook_video_id == "F_LATE")).one()
    assert _views(session, v.id) == {day: 800}


# ---------------------------------------------------------------- Facebook publisher: Reels length, cancel
@pytest.fixture
def graph():
    with httpx.Client() as http:
        yield GraphClient("PAGE1", "TOKEN", version="v21.0", http=http, app_secret="", sleep=lambda s: None)


@respx.mock
def test_long_short_goes_out_as_page_video_not_reel(graph, tmp_path):
    f = tmp_path / "short.mp4"
    f.write_bytes(b"0123456789")
    now = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode(errors="replace")
        if "upload_phase=start" in body or 'name="upload_phase"\r\n\r\nstart' in body:
            return httpx.Response(200, json={"video_id": "VIDX", "upload_session_id": "S",
                                             "start_offset": "0", "end_offset": "10"})
        if "transfer" in body:
            return httpx.Response(200, json={"start_offset": "10", "end_offset": "10"})
        return httpx.Response(200, json={"success": True})

    page = respx.post(f"{VIDEO_HOST}/PAGE1/videos").mock(side_effect=handler)
    reels = respx.post(f"{GRAPH}/PAGE1/video_reels").mock(return_value=httpx.Response(500))
    pub = FacebookPublisher(graph, clock=lambda: now, upload_thumbnails=False)
    res = pub.upload(UploadRequest(file_path=str(f), title="Two-minute Short", description="d", is_short=True,
                                   duration_s=120, publish_at=now + timedelta(days=1)))
    assert res.raw["format"] == "page_video" and page.called and not reels.called
    assert any("Reels range" in w for w in res.raw["warnings"])


@respx.mock
def test_cancel_schedule_deletes_unpublished_video_only(graph):
    respx.get(f"{GRAPH}/VID1").mock(return_value=httpx.Response(200, json={"published": False}))
    gone = respx.delete(f"{GRAPH}/VID1").mock(return_value=httpx.Response(200, json={"success": True}))
    FacebookPublisher(graph).cancel_schedule("VID1")
    assert gone.called

    respx.get(f"{GRAPH}/VID2").mock(return_value=httpx.Response(200, json={"published": True}))
    keep = respx.delete(f"{GRAPH}/VID2").mock(return_value=httpx.Response(200, json={"success": True}))
    with pytest.raises(FacebookCancelError, match="already published"):
        FacebookPublisher(graph).cancel_schedule("VID2")
    assert not keep.called


# ---------------------------------------------------------------- Facebook metrics: drops are per kind
@respx.mock
def test_metric_rejected_by_a_reel_is_kept_for_page_videos(graph):
    invalid = {"error": {"message": "(#100) invalid metric", "type": "OAuthException", "code": 100}}
    respx.get(f"{GRAPH}/PAGE1/videos").mock(return_value=httpx.Response(200, json={"data": [{"id": "V1"}]}))
    respx.get(f"{GRAPH}/PAGE1/video_reels").mock(return_value=httpx.Response(200, json={"data": [{"id": "R1"}]}))
    asked: dict[str, list[str]] = {"R1": [], "V1": []}

    def handler(request: httpx.Request) -> httpx.Response:
        vid = request.url.path.split("/")[2]
        metric = request.url.params["metric"]
        asked[vid].append(metric)
        if vid == "R1" and ("total_video_views" in metric.split(",") or "total_video_impressions" in metric):
            return httpx.Response(400, json=invalid)
        values = {"total_video_views": 1500, "blue_reels_play_count": 700, "total_video_avg_time_watched": 1000,
                  "total_video_view_total_time": 60_000, "total_video_impressions": 10,
                  "post_video_avg_time_watched": 2000, "post_video_view_time": 120_000}
        return httpx.Response(200, json={"data": [
            {"name": m, "period": "lifetime", "values": [{"value": values.get(m, 0)}]} for m in metric.split(",")]})

    respx.get(url__regex=rf"{GRAPH}/(R1|V1)/video_insights").mock(side_effect=handler)
    src = FacebookMetricsSource(graph)
    list(src.list_own_videos())
    rows = {r.platform_video_id: r for r in src.fetch_video_metrics(date(2026, 11, 1), date(2026, 11, 24),
                                                                     ["R1", "V1"])}
    assert rows["R1"].views == 700 and rows["V1"].views == 1500
    assert "total_video_views" in asked["V1"][0].split(",")
