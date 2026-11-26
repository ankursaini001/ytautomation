"""Publishing agent (Module 6).

Flow for the API path (once Google's API compliance audit has passed)::

    APPROVED --upload_private--> UPLOADING --> UPLOADED_PRIVATE      (YouTube runs its copyright Checks)
    UPLOADED_PRIVATE --(human confirms copyright check)--> schedule() --> SCHEDULED --refresh_status--> PUBLISHED

Before the audit passes, uploads through the API are locked to private by Google, so ``upload_private`` refuses
and points the user at the manual-upload fallback (``ytagent publish export``; see ``manual_export``).

Every path that touches a platform calls :func:`ytagent.guardrails.assert_publishable` immediately before the
API call, and every state change is written to the audit log.
"""

from __future__ import annotations

import inspect
import logging
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, TypeVar

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.config import Settings
from ytagent.db.models import (
    Platform,
    PublishJob,
    PublishStatus,
    Video,
    VideoFormat,
    VideoStatus,
    utcnow,
)
from ytagent.guardrails import GuardrailViolation, Violation, assert_publishable
from ytagent.pipeline import states
from ytagent.platforms.base import UploadRequest, UploadResult, VideoPublisher
from ytagent.publishing.scheduling import next_publish_slot, to_naive_utc, video_publish_slots

log = logging.getLogger(__name__)

__all__ = [
    "ApiNotAudited",
    "MIN_SCHEDULE_LEAD",
    "PlatformOutcome",
    "PublishError",
    "Publisher",
    "RefreshResult",
    "ScheduleFailed",
    "ScheduleResult",
    "build_upload_request",
    "get_or_create_job",
    "is_transient_error",
    "refresh_all",
]

T = TypeVar("T")

#: ``(video, platform) -> client`` for per-channel clients (each channel has its own OAuth token / Page).
ClientResolver = Callable[[Video, Platform], "VideoPublisher | None"]

# Both platforms reject a publish time that is (nearly) now; Facebook needs >= 10 minutes.
MIN_SCHEDULE_LEAD = timedelta(minutes=15)
TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


# ---------------------------------------------------------------- errors
class PublishError(RuntimeError):
    """A publishing step could not be carried out (configuration, state or platform error)."""


class ApiNotAudited(PublishError):
    """The YouTube API project hasn't passed Google's compliance audit, so API uploads would be locked private."""


class ScheduleFailed(PublishError):
    """No platform could be scheduled. ``result`` holds the per-platform errors."""

    def __init__(self, message: str, result: ScheduleResult):
        super().__init__(message)
        self.result = result


# ---------------------------------------------------------------- results
@dataclass
class PlatformOutcome:
    platform: Platform
    ok: bool
    platform_video_id: str | None = None
    error: str | None = None
    skipped: bool = False  # already scheduled/published before this call


@dataclass
class ScheduleResult:
    video_id: int
    publish_at: datetime  # naive UTC
    outcomes: list[PlatformOutcome] = field(default_factory=list)

    @property
    def succeeded(self) -> list[Platform]:
        return [o.platform for o in self.outcomes if o.ok]

    @property
    def failed(self) -> dict[Platform, str]:
        return {o.platform: o.error or "unknown error" for o in self.outcomes if not o.ok}

    @property
    def ok(self) -> bool:
        return all(o.ok for o in self.outcomes)

    def summary(self) -> str:
        parts = []
        for o in self.outcomes:
            if o.skipped:
                parts.append(f"{o.platform.value}: already scheduled")
            elif o.ok:
                parts.append(f"{o.platform.value}: scheduled")
            else:
                parts.append(f"{o.platform.value}: FAILED ({o.error})")
        return f"video {self.video_id} @ {self.publish_at:%Y-%m-%d %H:%M} UTC - " + "; ".join(parts)


@dataclass
class RefreshResult:
    video_id: int
    published: bool = False
    platform_status: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------- helpers
def is_transient_error(exc: BaseException) -> bool:
    """True for errors worth retrying: network failures, timeouts, HTTP 408/429/5xx.

    Recognises ``httpx`` errors, ``googleapiclient.errors.HttpError`` and any exception carrying
    ``transient = True`` (concrete publishers may set this on their own error types).
    """
    if getattr(exc, "transient", False) is True:
        return True
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    try:
        import httpx

        if isinstance(exc, httpx.TransportError):
            return True
        if isinstance(exc, httpx.HTTPStatusError):
            return exc.response.status_code in TRANSIENT_HTTP_STATUSES
    except ImportError:  # pragma: no cover - httpx is a hard dependency
        pass
    try:
        from googleapiclient.errors import HttpError

        if isinstance(exc, HttpError):
            status = getattr(getattr(exc, "resp", None), "status", None)
            return int(status or 0) in TRANSIENT_HTTP_STATUSES
    except ImportError:  # pragma: no cover
        pass
    return False


def get_or_create_job(session: Session, video: Video, platform: Platform, *, manual: bool = False) -> PublishJob:
    """Return the (unique) PublishJob for ``video`` on ``platform``, creating a PENDING one if needed."""
    for job in video.publish_jobs:
        if job.platform == platform:
            return job
    job = session.execute(
        select(PublishJob).where(PublishJob.video_id == video.id, PublishJob.platform == platform)
    ).scalar_one_or_none()
    if job is None:
        job = PublishJob(video=video, platform=platform, status=PublishStatus.PENDING, manual=manual, attempts=0)
        session.add(job)
    return job


def _chosen_thumbnail(video: Video) -> str | None:
    if video.chosen_thumbnail:
        return video.chosen_thumbnail
    return video.thumbnail_paths[0] if video.thumbnail_paths else None


def build_upload_request(video: Video, publish_at: datetime | None = None) -> UploadRequest:
    """Build a platform-neutral UploadRequest from a Video. Compliance flags must already be decided."""
    if video.made_for_kids is None or video.contains_synthetic_media is None:
        raise GuardrailViolation([Violation("flags_undecided", "Made for Kids / synthetic disclosure undecided")])
    if not video.file_path:
        raise GuardrailViolation([Violation("file_missing", "video has no media file")])
    return UploadRequest(
        file_path=video.file_path,
        title=video.title,
        description=video.description or "",
        tags=list(video.tags or []),
        category_id=video.category_id or "28",
        language=video.language or "en",
        made_for_kids=bool(video.made_for_kids),
        contains_synthetic_media=bool(video.contains_synthetic_media),
        is_short=video.format == VideoFormat.SHORT,
        playlist_id=video.playlist_id,
        thumbnail_path=_chosen_thumbnail(video),
        caption_path=video.caption_path,
        caption_language=(video.language or "en") if video.caption_path else None,
        publish_at=publish_at,
        duration_s=video.duration_s,
    )


def _disclosure_kwargs(client: Any, video: Video) -> dict[str, Any]:
    """Made for Kids / synthetic-media flags for clients whose ``schedule`` accepts them (YouTubePublisher).

    YouTube's ``videos.update(part=status)`` replaces the whole status part, so the disclosures from the approved
    Video row are resent explicitly rather than trusting whatever the platform currently reports.
    """
    try:
        params = inspect.signature(client.schedule).parameters
    except (TypeError, ValueError):
        return {}
    accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    out: dict[str, Any] = {}
    if accepts_any or "made_for_kids" in params:
        out["made_for_kids"] = bool(video.made_for_kids)
    if accepts_any or "contains_synthetic_media" in params:
        out["contains_synthetic_media"] = bool(video.contains_synthetic_media)
    return out


def _parse_platform_time(value: Any) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return to_naive_utc(dt)


def _youtube_status_fields(raw: dict) -> tuple[str | None, datetime | None, str | None, datetime | None]:
    """(privacyStatus, publishAt, uploadStatus, publishedAt) from a tolerant read of ``get_status`` output.

    Accepts the bare ``status`` resource part, a full video resource (``{"status": {...}, "snippet": {...}}``),
    or a flattened dict.
    """
    st = raw.get("status") if isinstance(raw.get("status"), dict) else raw
    snippet = raw.get("snippet") if isinstance(raw.get("snippet"), dict) else {}
    privacy = st.get("privacyStatus") or st.get("privacy_status") or raw.get("privacyStatus")
    publish_at = _parse_platform_time(st.get("publishAt") or st.get("publish_at"))
    upload_status = st.get("uploadStatus") or st.get("upload_status")
    published_at = _parse_platform_time(snippet.get("publishedAt") or raw.get("publishedAt"))
    return (str(privacy).lower() if privacy else None, publish_at, upload_status, published_at)


def _facebook_is_published(raw: dict) -> bool:
    """Tolerant read of a Graph API video status: ``published: true`` or a public/published status string."""
    if raw.get("published") is True or raw.get("is_published") is True:
        return True
    st = raw.get("status")
    if isinstance(st, str) and st.lower() in ("published", "public", "live"):
        return True
    privacy = raw.get("privacyStatus") or raw.get("privacy_status")
    return isinstance(privacy, str) and privacy.lower() == "public"


# ---------------------------------------------------------------- the agent
class Publisher:
    """Uploads approved videos privately, schedules them once the copyright check passed, and tracks publication.

    Args:
        session: DB session. The caller commits; on failure the failure state is committed (see
            ``commit_on_failure``) so a caller's rollback does not erase the error record.
        publishers: concrete platform clients keyed by :class:`Platform` (used for every channel).
        resolver: optional ``(video, platform) -> client`` used when ``publishers`` has no client for the
            platform. Credentials are per channel, so production wiring (``ytagent.factories``) passes a resolver
            that builds the right channel's YouTube / Facebook client lazily.
        settings: runtime settings (``youtube_api_audited``, ``channels_file``).
        actor: audit actor for agent actions.
        retry_attempts: attempts for idempotent platform calls (schedule, status reads) on transient errors.
        upload_attempts: attempts for uploads. Defaults to 1 because a blind re-upload can duplicate a video;
            concrete publishers are expected to resume their own chunked uploads.
        retry_base_delay: first backoff delay in seconds (doubles each retry).
        sleep: injectable sleep for tests.
        commit_on_failure: commit FAILED job/video state before re-raising.
    """

    def __init__(
        self,
        session: Session,
        publishers: dict[Platform, VideoPublisher],
        settings: Settings,
        actor: str = audit.agent("publisher"),
        *,
        retry_attempts: int = 3,
        upload_attempts: int = 1,
        retry_base_delay: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        commit_on_failure: bool = True,
        resolver: ClientResolver | None = None,
    ) -> None:
        self.session = session
        self.publishers = {Platform(k): v for k, v in publishers.items()}
        self.resolver = resolver
        self.settings = settings
        self.actor = actor
        self.retry_attempts = max(1, retry_attempts)
        self.upload_attempts = max(1, upload_attempts)
        self.retry_base_delay = retry_base_delay
        self.sleep = sleep
        self.commit_on_failure = commit_on_failure

    # ------------------------------------------------------------ internals
    def _lookup(self, video: Video, platform: Platform) -> VideoPublisher | None:
        client = self.publishers.get(platform)
        if client is None and self.resolver is not None:
            client = self.resolver(video, platform)
        return client

    def _client(self, platform: Platform, video: Video) -> VideoPublisher:
        client = self._lookup(video, platform)
        if client is None:
            raise PublishError(
                f"no {platform.value} publisher configured for channel {video.channel.key!r} "
                "(connect the account first)"
            )
        return client

    def _call(self, what: str, fn: Callable[[], T], attempts: int) -> T:
        delay = self.retry_base_delay
        for attempt in range(1, attempts + 1):
            try:
                return fn()
            except Exception as exc:
                if attempt >= attempts or not is_transient_error(exc):
                    raise
                log.warning("%s failed (attempt %d/%d, transient: %s); retrying in %.1fs",
                            what, attempt, attempts, exc, delay)
                self.sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")  # pragma: no cover

    def _persist_failure(self) -> None:
        self.session.flush()
        if self.commit_on_failure:
            self.session.commit()

    # ------------------------------------------------------------ upload
    def upload_private(self, video: Video) -> UploadResult:
        """Upload an APPROVED video to YouTube as **private** so YouTube's copyright Checks can run.

        Raises:
            ApiNotAudited: the API project is unaudited (use ``ytagent publish export`` instead).
            GuardrailViolation: approval / content guardrails fail. Nothing is uploaded.
            PublishError / InvalidTransition: wrong state, already uploaded, or no YouTube client.
            Exception: the platform error, after the job and video are marked FAILED.
        """
        if not self.settings.youtube_api_audited:
            raise ApiNotAudited(
                "The YouTube API project has not passed Google's compliance audit, so API uploads are locked to "
                f"private. Use the manual fallback instead: `ytagent publish export {video.id}` and follow "
                "CHECKLIST.md. Set YTAGENT_YOUTUBE_API_AUDITED=true once the audit passes."
            )
        if video.youtube_video_id:
            raise PublishError(f"video {video.id} is already on YouTube as {video.youtube_video_id}; not re-uploading")
        if video.status not in (VideoStatus.APPROVED, VideoStatus.FAILED):
            raise states.InvalidTransition(f"video {video.id} is {video.status.value}; only APPROVED videos upload")
        client = self._client(Platform.YOUTUBE, video)
        # Every publish path passes the gate. Copyright is checked by YouTube *after* this private upload.
        assert_publishable(self.session, video, Platform.YOUTUBE, require_copyright_check=False)
        req = build_upload_request(video, publish_at=None)

        job = get_or_create_job(self.session, video, Platform.YOUTUBE)
        states.transition(self.session, video, VideoStatus.UPLOADING, self.actor, reason="private upload")
        job.attempts = (job.attempts or 0) + 1
        self.session.flush()
        try:
            result = self._call("youtube upload", lambda: client.upload(req), self.upload_attempts)
        except Exception as exc:
            job.status = PublishStatus.FAILED
            job.error = f"{type(exc).__name__}: {exc}"
            states.transition(self.session, video, VideoStatus.FAILED, self.actor, reason=job.error)
            audit.record(self.session, self.actor, "publish.upload_failed", "video", video.id,
                         platform="youtube", error=job.error, attempts=job.attempts)
            self._persist_failure()
            raise
        # A new upload: any earlier copyright confirmation belonged to a different YouTube video.
        states.clear_copyright_check(self.session, video, self.actor,
                                     reason=f"new YouTube upload {result.platform_video_id}")
        video.youtube_video_id = result.platform_video_id
        job.status = PublishStatus.UPLOADED
        job.platform_video_id = result.platform_video_id
        job.error = None
        job.manual = False
        states.transition(self.session, video, VideoStatus.UPLOADED_PRIVATE, self.actor,
                          reason="awaiting copyright check confirmation")
        audit.record(self.session, self.actor, "publish.upload_private", "video", video.id,
                     platform="youtube", platform_video_id=result.platform_video_id, platform_status=result.status)
        self.session.flush()
        return result

    # ------------------------------------------------------------ schedule
    def default_platforms(self, video: Video) -> tuple[Platform, ...]:
        """YouTube always; Facebook too when the channel has a Facebook Page.

        Made for Kids videos stay on YouTube: Facebook has no Made for Kids label (the guardrail blocks it too).
        """
        if video.channel.facebook_page_id and not (video.made_for_kids or video.channel.made_for_kids):
            return (Platform.YOUTUBE, Platform.FACEBOOK)
        return (Platform.YOUTUBE,)

    def _check_youtube_first(self, video: Video, pending: Sequence[Platform]) -> None:
        """Other platforms follow YouTube: never schedule them alone while YouTube has no public time.

        Otherwise a Facebook post could go public on its own while the YouTube upload is unscheduled, failed,
        or (manual fallback) still waiting for the human to set and record its Studio time.
        """
        yt_job = get_or_create_job(self.session, video, Platform.YOUTUBE)
        if Platform.YOUTUBE in pending:
            if yt_job.manual and not self.settings.youtube_api_audited:
                raise ApiNotAudited(
                    "The YouTube API project is not audited, so the API cannot set a public time on this manually "
                    f"uploaded video. Set it by hand: `ytagent publish manual-schedule {video.id} --at <time>`, "
                    "then schedule the other platforms."
                )
            return
        others = [p for p in pending if p != Platform.YOUTUBE]
        if not others:
            return
        if yt_job.status not in (PublishStatus.SCHEDULED, PublishStatus.MANUAL, PublishStatus.PUBLISHED):
            hint = (f"record the Studio time first: `ytagent publish manual-schedule {video.id} --at <time>`"
                    if yt_job.manual else "schedule YouTube in the same call")
            raise PublishError(
                f"video {video.id}: YouTube is {yt_job.status.value}, not scheduled; "
                f"{', '.join(p.value for p in others)} only goes public together with YouTube ({hint})"
            )

    def _window_problems(self, video: Video, platforms: Sequence[Platform], publish_at: datetime) -> list[Violation]:
        """Ask each platform client whether it accepts ``publish_at`` (e.g. Facebook's 29-day limit)."""
        problems: list[Violation] = []
        for p in platforms:
            try:
                client = self._lookup(video, p)
            except Exception:  # noqa: BLE001 - missing credentials are reported by the schedule step itself
                continue
            validate = getattr(client, "validate_publish_at", None)
            if not callable(validate):
                continue
            try:
                validate(publish_at)
            except ValueError as exc:
                problems.append(Violation("publish_time_out_of_window", f"{p.value}: {exc}"))
        return problems

    def _horizon_days(self, video: Video, platforms: Sequence[Platform]) -> int:
        """Slot-search horizon: the smallest scheduling window among the platforms' clients (default 30 days)."""
        horizon = 30
        for p in platforms:
            try:
                client = self._lookup(video, p)
            except Exception:  # noqa: BLE001
                continue
            ahead = getattr(client, "max_schedule_ahead", None)
            if isinstance(ahead, timedelta):
                horizon = min(horizon, max(0, ahead.days - 1))
        return horizon

    def schedule(
        self,
        video: Video,
        platforms: Sequence[Platform] | None = None,
        publish_at: datetime | None = None,
        slots: Sequence[str] | None = None,
    ) -> ScheduleResult:
        """Schedule a privately-uploaded video to go public on each platform at the same time.

        Requires a human-confirmed passing copyright check. If ``publish_at`` is None, the next channel slot
        that passes the daily cap on every platform is used (or the video's existing future schedule when a
        previous call partially failed). Platforms already SCHEDULED/PUBLISHED (or scheduled by hand in
        Studio, MANUAL) are skipped.

        Returns:
            A :class:`ScheduleResult`; check ``result.failed`` for partial failures.

        Raises:
            GuardrailViolation: any guardrail fails on any platform (nothing is scheduled).
            ScheduleFailed: every attempted platform failed.
            NoSlotAvailable: no slot within the horizon passes the cap.
        """
        if video.copyright_check_passed is not True:
            raise GuardrailViolation([Violation(
                "copyright_check_pending",
                "YouTube's copyright check must be confirmed as passed (dashboard) before scheduling",
            )])
        if video.status not in (VideoStatus.UPLOADED_PRIVATE, VideoStatus.SCHEDULED):
            raise states.InvalidTransition(
                f"video {video.id} is {video.status.value}; it must be uploaded privately first"
            )
        targets = list(dict.fromkeys(Platform(p) for p in (platforms or self.default_platforms(video))))
        pending: list[Platform] = []
        skipped: list[PlatformOutcome] = []
        for p in targets:
            job = get_or_create_job(self.session, video, p)
            # MANUAL = a human set the time in YouTube Studio (manual fallback); never re-set it via the API.
            if job.status in (PublishStatus.SCHEDULED, PublishStatus.PUBLISHED, PublishStatus.MANUAL):
                skipped.append(PlatformOutcome(p, ok=True, platform_video_id=job.platform_video_id, skipped=True))
            else:
                pending.append(p)

        if pending:
            self._check_youtube_first(video, pending)

        now = utcnow()
        if publish_at is None:
            if video.scheduled_publish_at and video.scheduled_publish_at > now + MIN_SCHEDULE_LEAD:
                publish_at = video.scheduled_publish_at  # keep platforms aligned after a partial failure
            elif pending:
                slot_list = list(slots) if slots else video_publish_slots(video, self.settings.channels_file)
                publish_at = next_publish_slot(self.session, video, pending, slot_list, after_utc=now,
                                               horizon_days=self._horizon_days(video, pending))
            else:
                publish_at = video.scheduled_publish_at or now
        publish_at = to_naive_utc(publish_at)
        result = ScheduleResult(video_id=video.id, publish_at=publish_at, outcomes=list(skipped))
        if not pending:
            return result
        if publish_at < now + MIN_SCHEDULE_LEAD:
            raise PublishError(
                f"publish time {publish_at:%Y-%m-%d %H:%M} UTC is too soon; it must be at least "
                f"{int(MIN_SCHEDULE_LEAD.total_seconds() // 60)} minutes in the future"
            )
        if Platform.YOUTUBE in pending and not video.youtube_video_id:
            raise PublishError(f"video {video.id} has no YouTube video id; upload it privately first")

        # Pre-flight every platform so a cap, compliance or scheduling-window failure on one doesn't leave a
        # half-scheduled video.
        problems: list[Violation] = []
        for p in pending:
            try:
                assert_publishable(self.session, video, p, publish_at)
            except GuardrailViolation as gv:
                problems.extend(Violation(v.code, f"{p.value}: {v.message}") for v in gv.violations)
        problems.extend(self._window_problems(video, pending, publish_at))
        if problems:
            raise GuardrailViolation(problems)

        for p in pending:
            result.outcomes.append(self._schedule_one(video, p, publish_at))

        if result.succeeded:
            video.scheduled_publish_at = publish_at
            if video.status == VideoStatus.UPLOADED_PRIVATE:
                states.transition(self.session, video, VideoStatus.SCHEDULED, self.actor,
                                  reason=f"publish at {publish_at.isoformat()}Z")
        audit.record(self.session, self.actor, "publish.schedule", "video", video.id,
                     publish_at=publish_at.isoformat(), succeeded=[p.value for p in result.succeeded],
                     failed={p.value: e for p, e in result.failed.items()})
        self.session.flush()
        if not [o for o in result.outcomes if o.ok]:
            self._persist_failure()
            raise ScheduleFailed(f"scheduling failed on every platform: {result.summary()}", result)
        if result.failed:
            log.warning("partial scheduling failure: %s", result.summary())
            if self.commit_on_failure:
                self.session.commit()
        return result

    def _schedule_one(self, video: Video, platform: Platform, publish_at: datetime) -> PlatformOutcome:
        job = get_or_create_job(self.session, video, platform)
        job.attempts = (job.attempts or 0) + 1
        try:
            client = self._client(platform, video)
            # Re-check immediately before the API call: this is the publish path.
            assert_publishable(self.session, video, platform, publish_at)
            if platform == Platform.YOUTUBE:
                yt_id = video.youtube_video_id
                assert yt_id is not None
                kwargs = _disclosure_kwargs(client, video)
                self._call("youtube schedule", lambda: client.schedule(yt_id, publish_at, **kwargs),
                           self.retry_attempts)
                platform_id: str | None = yt_id
            elif job.platform_video_id:
                # Already uploaded unpublished on an earlier attempt: just set the time.
                existing = job.platform_video_id
                self._call(f"{platform.value} schedule", lambda: client.schedule(existing, publish_at),
                           self.retry_attempts)
                platform_id = existing
            else:
                req = build_upload_request(video, publish_at=publish_at)  # Reel when is_short
                res = self._call(f"{platform.value} upload", lambda: client.upload(req), self.upload_attempts)
                platform_id = res.platform_video_id
                if platform == Platform.FACEBOOK:
                    video.facebook_video_id = platform_id
        except Exception as exc:
            job.status = PublishStatus.FAILED
            job.error = f"{type(exc).__name__}: {exc}"
            audit.record(self.session, self.actor, "publish.schedule_failed", "video", video.id,
                         platform=platform.value, error=job.error, attempts=job.attempts)
            log.warning("scheduling video %s on %s failed: %s", video.id, platform.value, job.error)
            return PlatformOutcome(platform, ok=False, error=job.error)
        job.status = PublishStatus.SCHEDULED
        job.scheduled_for = publish_at
        job.platform_video_id = platform_id
        job.error = None
        audit.record(self.session, self.actor, "publish.scheduled", "video", video.id,
                     platform=platform.value, platform_video_id=platform_id, publish_at=publish_at.isoformat())
        return PlatformOutcome(platform, ok=True, platform_video_id=platform_id)

    # ------------------------------------------------------------ status
    def refresh_status(self, video: Video) -> RefreshResult:
        """Poll the platforms for a SCHEDULED video and mark jobs / the video PUBLISHED once they're public.

        The video moves to PUBLISHED when YouTube reports ``privacyStatus == "public"``. A rejected/failed/deleted
        YouTube upload marks the job and video FAILED. Facebook jobs are tracked independently.
        """
        out = RefreshResult(video_id=video.id)
        now = utcnow()
        for job in list(video.publish_jobs):
            if job.status not in (PublishStatus.SCHEDULED, PublishStatus.MANUAL):
                continue
            pid = job.platform_video_id or (
                video.youtube_video_id if job.platform == Platform.YOUTUBE else video.facebook_video_id
            )
            if not pid:
                continue
            try:
                client = self._lookup(video, job.platform)
            except Exception as exc:  # noqa: BLE001 - e.g. expired token; report and keep going
                out.errors[job.platform.value] = f"{type(exc).__name__}: {exc}"
                continue
            if client is None:
                continue
            try:
                raw = self._call(f"{job.platform.value} status", lambda c=client, i=pid: c.get_status(i),
                                 self.retry_attempts) or {}
            except Exception as exc:
                out.errors[job.platform.value] = f"{type(exc).__name__}: {exc}"
                log.warning("status check for video %s on %s failed: %s", video.id, job.platform.value, exc)
                continue

            if job.platform == Platform.YOUTUBE:
                privacy, publish_at, upload_status, published_at = _youtube_status_fields(raw)
                out.platform_status["youtube"] = privacy or "unknown"
                if upload_status in ("rejected", "failed", "deleted"):
                    status_part = raw.get("status") if isinstance(raw.get("status"), dict) else {}
                    reason = raw.get("rejectionReason") or status_part.get("rejectionReason") \
                        or status_part.get("failureReason")
                    job.status = PublishStatus.FAILED
                    job.error = f"YouTube uploadStatus={upload_status}: {reason or raw}"
                    audit.record(self.session, self.actor, "publish.platform_failed", "video", video.id,
                                 platform="youtube", upload_status=upload_status, rejection_reason=reason)
                    if states.can_transition(video.status, VideoStatus.FAILED):
                        states.transition(self.session, video, VideoStatus.FAILED, self.actor, reason=job.error)
                    continue
                if privacy == "public" and (publish_at is None or publish_at <= now):
                    when = published_at or (job.scheduled_for if job.scheduled_for and job.scheduled_for <= now
                                            else now)
                    self._mark_job_published(job, when)
                    if video.status == VideoStatus.SCHEDULED:
                        states.mark_published(self.session, video, self.actor, when=when)
                        out.published = True
            else:
                published = _facebook_is_published(raw)
                out.platform_status[job.platform.value] = "published" if published else "pending"
                if published:
                    when = job.scheduled_for if job.scheduled_for and job.scheduled_for <= now else now
                    self._mark_job_published(job, when)
        yt_job = next((j for j in video.publish_jobs if j.platform == Platform.YOUTUBE), None)
        if yt_job is not None and yt_job.status == PublishStatus.FAILED:
            self._cancel_followers(video, yt_job, out)
        self.session.flush()
        return out

    def _cancel_followers(self, video: Video, yt_job: PublishJob, out: RefreshResult) -> None:
        """YouTube rejected/failed the upload: stop the other platforms' scheduled posts from going public.

        Uses the client's ``cancel_schedule(platform_video_id)`` when it has one. A post that cannot be cancelled
        is audited as ``publish.cancel_failed`` (``needs_human``) and reported in ``out.errors`` so a human removes
        it by hand; the job stays SCHEDULED so later refreshes retry the cancel and keep tracking it.
        """
        for job in video.publish_jobs:
            if job.platform == Platform.YOUTUBE or job.status != PublishStatus.SCHEDULED:
                continue
            pid = job.platform_video_id or (video.facebook_video_id if job.platform == Platform.FACEBOOK else None)
            why = f"YouTube upload failed ({yt_job.error or 'rejected'}); the post must not go public alone"
            try:
                client = self._lookup(video, job.platform)
                cancel = getattr(client, "cancel_schedule", None)
                if not pid or not callable(cancel):
                    raise PublishError(f"{job.platform.value} client cannot cancel a scheduled post")
                self._call(f"{job.platform.value} cancel", lambda c=cancel, i=pid: c(i), self.retry_attempts)
            except Exception as exc:  # noqa: BLE001 - reported for a human
                err = f"{type(exc).__name__}: {exc}"
                out.errors[job.platform.value] = (f"could not cancel the scheduled post {pid} after YouTube "
                                                  f"failed; remove it by hand: {err}")
                job.error = f"cancel after YouTube failure failed: {err}"
                audit.record(self.session, self.actor, "publish.cancel_failed", "video", video.id,
                             platform=job.platform.value, platform_video_id=pid, error=err, reason=why,
                             needs_human=True)
                log.error("video %s: %s post %s is still scheduled after YouTube failed: %s",
                          video.id, job.platform.value, pid, err)
                continue
            job.status = PublishStatus.FAILED
            job.error = f"cancelled: {why}"
            out.platform_status[job.platform.value] = "cancelled"
            audit.record(self.session, self.actor, "publish.cancelled", "video", video.id,
                         platform=job.platform.value, platform_video_id=pid, reason=why)

    def _mark_job_published(self, job: PublishJob, when: datetime) -> None:
        job.status = PublishStatus.PUBLISHED
        job.error = None
        audit.record(self.session, self.actor, "publish.published", "video", job.video_id,
                     platform=job.platform.value, platform_video_id=job.platform_video_id, at=when.isoformat())

    def refresh_all(self, videos: Iterable[Video] | None = None) -> list[RefreshResult]:
        """Refresh every SCHEDULED video and every video with a platform job still scheduled (e.g. a Facebook post
        left behind after YouTube failed), or the given ones. Errors on one video don't stop the rest."""
        if videos is None:
            live_jobs = select(PublishJob.video_id).where(
                PublishJob.status.in_((PublishStatus.SCHEDULED, PublishStatus.MANUAL))
            )
            videos = self.session.execute(
                select(Video)
                .where(or_(Video.status == VideoStatus.SCHEDULED, Video.id.in_(live_jobs)))
                .order_by(Video.scheduled_publish_at, Video.id)
            ).scalars().all()
        results = []
        for v in videos:
            try:
                results.append(self.refresh_status(v))
            except Exception as exc:  # noqa: BLE001 - keep going, report per video
                log.exception("refresh failed for video %s", v.id)
                results.append(RefreshResult(video_id=v.id, errors={"refresh": f"{type(exc).__name__}: {exc}"}))
        return results


def refresh_all(session: Session, publisher: Publisher) -> list[RefreshResult]:
    """Module-level convenience for schedulers: refresh every SCHEDULED video with ``publisher``."""
    if publisher.session is not session:
        raise ValueError("publisher must be bound to the same session")
    return publisher.refresh_all()

