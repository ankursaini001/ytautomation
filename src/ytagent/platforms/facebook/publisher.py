"""Facebook Page publishing: long videos as Page videos, Shorts as Reels (Module 6).

Reels must be 3-90 seconds long (Meta's Reels Publishing API limit; verify against current docs). A Short outside
that range (YouTube Shorts may run up to 180 s) is posted as a regular Page video instead, with a warning.

Every upload lands **unpublished**: either as a draft (no ``publish_at``) or scheduled for a future time that a
human-approved video was given. Nothing here makes a video public immediately.

Guardrails. :class:`FacebookPublisher` is the platform adapter and only sees an ``UploadRequest``; it cannot
check approvals itself. Callers must run ``guardrails.assert_publishable`` before calling ``upload`` /
``schedule``. :func:`publish_approved_video` does exactly that (plus audit logging) and is the recommended
entry point for code that holds a ``Video`` row.

Platform gaps (Facebook has no API field for these):
  * Made for Kids - there is no COPPA flag on Facebook Page videos/Reels; kids content stays on the kids
    channel by guardrail, and a warning is attached to the result.
  * Synthetic media - Meta applies "AI info" labels itself; there is no upload flag. When
    ``contains_synthetic_media`` is True a plain disclosure line is appended to the description.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.db.models import Platform, Video, VideoFormat
from ytagent.guardrails import assert_publishable
from ytagent.platforms.base import UploadRequest, UploadResult
from ytagent.platforms.facebook.graph import FacebookAPIError, GraphClient

log = logging.getLogger(__name__)

#: Meta's documented window for ``scheduled_publish_time`` on Page videos/Reels. Verify against current docs.
MIN_SCHEDULE_LEAD = timedelta(minutes=10)
MAX_SCHEDULE_AHEAD = timedelta(days=29)
#: Meta's documented Reels Publishing API duration range. Verify against current docs.
REELS_MIN_SECONDS = 3.0
REELS_MAX_SECONDS = 90.0

SYNTHETIC_DISCLOSURE = "This video contains AI-generated visuals/voice."

STATUS_FIELDS = "status,published,scheduled_publish_time,permalink_url"

# Short language codes -> Facebook caption locales (``captions.<locale>.srt``).
_DEFAULT_LOCALES = {
    "en": "en_US", "es": "es_ES", "fr": "fr_FR", "de": "de_DE", "it": "it_IT", "pt": "pt_BR", "hi": "hi_IN",
    "ar": "ar_AR", "ja": "ja_JP", "ko": "ko_KR", "zh": "zh_CN", "ru": "ru_RU", "nl": "nl_NL", "tr": "tr_TR",
    "id": "id_ID", "pl": "pl_PL", "sv": "sv_SE", "vi": "vi_VN", "th": "th_TH", "bn": "bn_IN", "ur": "ur_PK",
}


class FacebookScheduleError(ValueError):
    """``publish_at`` is outside the window Facebook accepts for scheduled posts."""


class FacebookUploadError(RuntimeError):
    """The upload protocol returned an unexpected response."""


class FacebookCancelError(RuntimeError):
    """A scheduled post could not be cancelled (e.g. it is already public); a human must act."""


def caption_locale(language: str | None) -> str:
    """Map ``"en"`` / ``"en-GB"`` / ``"pt_BR"`` to a Facebook locale like ``en_US`` / ``en_GB`` / ``pt_BR``."""
    lang = (language or "en").strip().replace("-", "_")
    if "_" in lang:
        base, region = lang.split("_", 1)
        return f"{base.lower()}_{region.upper()}"
    return _DEFAULT_LOCALES.get(lang.lower(), f"{lang.lower()}_{lang.upper()}")


def with_disclosure(description: str, contains_synthetic_media: bool) -> str:
    """Append the AI disclosure line once when the video contains realistic synthetic media."""
    description = description or ""
    if not contains_synthetic_media or SYNTHETIC_DISCLOSURE in description:
        return description
    return f"{description.rstrip()}\n\n{SYNTHETIC_DISCLOSURE}" if description.strip() else SYNTHETIC_DISCLOSURE


def _to_utc(dt: datetime) -> datetime:
    """Naive datetimes are UTC (project convention)."""
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


class FacebookPublisher:
    """``VideoPublisher`` for a Facebook Page (``platform = "facebook"``).

    Args:
        client: a :class:`GraphClient` bound to the Page.
        clock: returns "now" (aware UTC); injectable for tests.
        upload_thumbnails: also set the custom thumbnail on long Page videos (failures are warnings).
        reels_min_seconds / reels_max_seconds: duration range posted as a Reel; Shorts outside it (or of unknown
            length, when ``reels_require_duration``) go out as Page videos.
    """

    platform = "facebook"
    #: Read by the publisher's pre-flight so the slot search never picks a time Facebook would refuse.
    max_schedule_ahead = MAX_SCHEDULE_AHEAD

    def __init__(
        self,
        client: GraphClient,
        *,
        clock: Callable[[], datetime] | None = None,
        upload_thumbnails: bool = True,
        reels_min_seconds: float = REELS_MIN_SECONDS,
        reels_max_seconds: float = REELS_MAX_SECONDS,
        reels_require_duration: bool = False,
    ):
        self.client = client
        self._clock = clock or (lambda: datetime.now(UTC))
        self.upload_thumbnails = upload_thumbnails
        self.reels_min_seconds = reels_min_seconds
        self.reels_max_seconds = reels_max_seconds
        self.reels_require_duration = reels_require_duration

    def _as_reel(self, req: UploadRequest, warnings: list[str]) -> bool:
        """Whether a request goes out as a Reel (Shorts within Meta's Reels duration range)."""
        if not req.is_short:
            return False
        d = req.duration_s
        if d is None:
            if self.reels_require_duration:
                warnings.append("Short has no known duration; posted as a Page video instead of a Reel")
                return False
            return True
        if not self.reels_min_seconds <= d <= self.reels_max_seconds:
            warnings.append(
                f"Short is {d:.0f}s, outside Facebook's Reels range ({self.reels_min_seconds:.0f}-"
                f"{self.reels_max_seconds:.0f}s); posted as a Page video instead of a Reel"
            )
            return False
        return True

    # ---------------------------------------------------------------- schedule validation
    def validate_publish_at(self, publish_at: datetime) -> int:
        """Return ``publish_at`` as unix seconds, or raise :class:`FacebookScheduleError` if out of window."""
        when = _to_utc(publish_at)
        now = _to_utc(self._clock())
        if when < now + MIN_SCHEDULE_LEAD:
            raise FacebookScheduleError(
                f"scheduled time {when:%Y-%m-%d %H:%M} UTC must be at least "
                f"{int(MIN_SCHEDULE_LEAD.total_seconds() // 60)} minutes in the future"
            )
        if when > now + MAX_SCHEDULE_AHEAD:
            raise FacebookScheduleError(
                f"scheduled time {when:%Y-%m-%d %H:%M} UTC is more than {MAX_SCHEDULE_AHEAD.days} days ahead"
            )
        return int(when.timestamp())

    # ---------------------------------------------------------------- VideoPublisher
    def upload(self, req: UploadRequest) -> UploadResult:
        """Upload a video as an unpublished draft, or scheduled when ``req.publish_at`` is set.

        Shorts (``req.is_short``) go out as Reels; everything else as a Page video via resumable upload.
        Captions (and the thumbnail for Page videos) are best-effort: failures become ``raw["warnings"]``.
        """
        path = Path(req.file_path)
        if not path.is_file():
            raise FileNotFoundError(f"video file not found: {req.file_path}")
        scheduled_ts = self.validate_publish_at(req.publish_at) if req.publish_at is not None else None
        description = with_disclosure(req.description, req.contains_synthetic_media)
        warnings: list[str] = []
        if req.made_for_kids:
            warnings.append(
                "Facebook has no Made for Kids flag; the video was uploaded without a COPPA designation. "
                "Check audience settings in Meta Business Suite."
            )

        as_reel = self._as_reel(req, warnings)
        if as_reel:
            video_id, raw = self._upload_reel(path, description, scheduled_ts)
        else:
            video_id, raw = self._upload_page_video(path, req.title, description, scheduled_ts)
            if self.upload_thumbnails and req.thumbnail_path:
                self._try(warnings, "thumbnail", self._upload_thumbnail, video_id, req.thumbnail_path)

        if req.caption_path:
            self._try(warnings, "captions", self._upload_captions, video_id, req.caption_path,
                      req.caption_language or req.language)

        for w in warnings:
            log.warning("facebook video %s: %s", video_id, w)
        raw["warnings"] = warnings
        raw["format"] = "reel" if as_reel else "page_video"
        if scheduled_ts is not None:
            raw["scheduled_publish_time"] = scheduled_ts
        return UploadResult(platform_video_id=video_id, status="scheduled" if scheduled_ts else "draft", raw=raw)

    def schedule(self, platform_video_id: str, publish_at: datetime) -> None:
        """Set a future publish time on an existing unpublished video."""
        ts = self.validate_publish_at(publish_at)
        self.client.post(f"/{platform_video_id}", {"scheduled_publish_time": ts, "published": False})

    def get_status(self, platform_video_id: str) -> dict:
        """Return the video's ``status``, ``published``, ``scheduled_publish_time`` and ``permalink_url``."""
        return self.client.get(f"/{platform_video_id}", fields=STATUS_FIELDS)

    def cancel_schedule(self, platform_video_id: str) -> None:
        """Make sure a scheduled (still unpublished) video never goes public, by deleting it from the Page.

        Graph has no documented "unschedule" for Page videos/Reels, so the unpublished copy is deleted (the local
        media is untouched and can be re-uploaded after the problem is fixed). Refuses if the video is already
        published: removing a public post is a human decision.

        Raises:
            FacebookCancelError: the video is already public, or Graph did not confirm the deletion.
            FacebookAPIError: the Graph request failed.
        """
        status = self.get_status(platform_video_id)
        if status.get("published") is True:
            raise FacebookCancelError(f"facebook video {platform_video_id} is already published; not deleting it")
        resp = self.client.request("DELETE", f"/{platform_video_id}")
        if resp.get("success") is False:
            raise FacebookCancelError(f"Graph did not confirm deleting facebook video {platform_video_id}: {resp}")

    # ---------------------------------------------------------------- Page video (resumable)
    def _upload_page_video(
        self, path: Path, title: str, description: str, scheduled_ts: int | None
    ) -> tuple[str, dict[str, Any]]:
        c = self.client
        endpoint = f"/{c.page_id}/videos"
        size = os.path.getsize(path)
        start = c.post(endpoint, {"upload_phase": "start", "file_size": size}, host=c.video_host)
        session_id = start.get("upload_session_id")
        video_id = start.get("video_id")
        if not session_id or not video_id:
            raise FacebookUploadError(f"resumable upload start returned no session/video id: {start}")
        start_off, end_off = int(start.get("start_offset", 0)), int(start.get("end_offset", 0))

        chunks = 0
        with path.open("rb") as fh:
            while start_off < end_off:
                fh.seek(start_off)
                chunk = fh.read(end_off - start_off)
                if not chunk:
                    raise FacebookUploadError(f"server asked for bytes {start_off}-{end_off} beyond end of file")
                resp = c.post(
                    endpoint,
                    {"upload_phase": "transfer", "upload_session_id": session_id, "start_offset": start_off},
                    files={"video_file_chunk": (path.name, chunk, "application/octet-stream")},
                    host=c.video_host,
                )
                new_start, new_end = int(resp.get("start_offset", end_off)), int(resp.get("end_offset", end_off))
                if new_start != new_end and new_start <= start_off:
                    raise FacebookUploadError(f"upload made no progress at offset {start_off}: {resp}")
                start_off, end_off = new_start, new_end
                chunks += 1
                if chunks > 100_000:
                    raise FacebookUploadError("too many chunks; aborting upload")

        finish_data: dict[str, Any] = {
            "upload_phase": "finish",
            "upload_session_id": session_id,
            "title": title,
            "description": description,
            "published": False,
        }
        if scheduled_ts is not None:
            finish_data["scheduled_publish_time"] = scheduled_ts
        finish = c.post(endpoint, finish_data, host=c.video_host)
        if finish.get("success") is False:
            raise FacebookUploadError(f"resumable upload finish failed: {finish}")
        return str(video_id), {"start": start, "finish": finish, "chunks": chunks}

    # ---------------------------------------------------------------- Reels (3 steps)
    def _upload_reel(self, path: Path, description: str, scheduled_ts: int | None) -> tuple[str, dict[str, Any]]:
        c = self.client
        endpoint = f"/{c.page_id}/video_reels"
        start = c.post(endpoint, {"upload_phase": "start"})
        video_id = start.get("video_id")
        if not video_id:
            raise FacebookUploadError(f"Reels upload start returned no video_id: {start}")
        video_id = str(video_id)
        upload_url = start.get("upload_url") or c.rupload_url(video_id)

        data = path.read_bytes()
        transfer = c.request(
            "POST",
            upload_url,
            content=data,
            headers={
                **c.auth_headers(),
                "offset": "0",
                "file_size": str(len(data)),
                "Content-Type": "application/octet-stream",
            },
            graph_auth=False,
        )
        if transfer.get("success") is False:
            raise FacebookUploadError(f"Reels byte upload failed: {transfer}")

        finish_data: dict[str, Any] = {
            "upload_phase": "finish",
            "video_id": video_id,
            "description": description,
            "video_state": "SCHEDULED" if scheduled_ts is not None else "DRAFT",
        }
        if scheduled_ts is not None:
            finish_data["scheduled_publish_time"] = scheduled_ts
        finish = c.post(endpoint, finish_data)
        if finish.get("success") is False:
            raise FacebookUploadError(f"Reels finish failed: {finish}")
        return video_id, {"start": start, "transfer": transfer, "finish": finish}

    # ---------------------------------------------------------------- extras
    def _upload_captions(self, video_id: str, caption_path: str, language: str | None) -> None:
        locale = caption_locale(language)
        content = Path(caption_path).read_bytes()
        self.client.post(
            f"/{video_id}/captions",
            {"default_locale": locale},
            files={"captions_file": (f"captions.{locale}.srt", content, "application/octet-stream")},
        )

    def _upload_thumbnail(self, video_id: str, thumbnail_path: str) -> None:
        p = Path(thumbnail_path)
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        self.client.post(
            f"/{video_id}/thumbnails",
            {"is_preferred": True},
            files={"source": (p.name, p.read_bytes(), mime)},
        )

    @staticmethod
    def _try(warnings: list[str], what: str, fn: Callable[..., Any], *args: Any) -> None:
        try:
            fn(*args)
        except (FacebookAPIError, OSError) as exc:
            if isinstance(exc, FacebookAPIError) and exc.is_auth_error:
                raise
            warnings.append(f"{what} upload failed: {exc}")


# ---------------------------------------------------------------- guarded entry point
def build_upload_request(video: Video, publish_at: datetime | None = None) -> UploadRequest:
    """Translate a ``Video`` row into an ``UploadRequest`` for Facebook."""
    return UploadRequest(
        file_path=video.file_path or "",
        title=video.title,
        description=video.description or "",
        tags=list(video.tags or []),
        category_id=video.category_id,
        language=video.language,
        made_for_kids=bool(video.made_for_kids),
        contains_synthetic_media=bool(video.contains_synthetic_media),
        is_short=video.format == VideoFormat.SHORT,
        thumbnail_path=video.chosen_thumbnail,
        caption_path=video.caption_path,
        caption_language=video.language,
        publish_at=publish_at,
        duration_s=video.duration_s,
    )


def publish_approved_video(
    session: Session,
    video: Video,
    publisher: FacebookPublisher,
    actor: str,
    publish_at: datetime | None = None,
    *,
    require_copyright_check: bool = True,
) -> UploadResult:
    """Run the guardrail gate, upload to Facebook, store the Facebook video id and audit the action.

    Raises ``guardrails.GuardrailViolation`` (nothing is uploaded) if the video lacks human approval, fails a
    content check, would exceed the daily cap on ``publish_at``'s local day, or YouTube's copyright check has
    not passed (``require_copyright_check``). Does not change ``Video.status`` or ``PublishJob`` rows; the
    publishing orchestrator owns those.
    """
    publish_at_naive = _to_utc(publish_at).replace(tzinfo=None) if publish_at is not None else None
    assert_publishable(
        session, video, Platform.FACEBOOK, publish_at_naive, require_copyright_check=require_copyright_check
    )
    if publish_at is not None:
        publisher.validate_publish_at(publish_at)
    result = publisher.upload(build_upload_request(video, publish_at))
    video.facebook_video_id = result.platform_video_id
    audit.record(
        session, actor, "facebook.uploaded", "video", video.id,
        facebook_video_id=result.platform_video_id, status=result.status,
        format=result.raw.get("format"), scheduled_for=publish_at_naive, warnings=result.raw.get("warnings", []),
    )
    session.flush()
    return result
