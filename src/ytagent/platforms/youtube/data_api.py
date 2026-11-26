"""YouTube Data API v3 publishing: private upload, thumbnail, captions, playlist, scheduling, status.

Compliance notes
----------------
* Every upload is ``privacyStatus="private"``. A video only becomes public through YouTube's own scheduler
  (``publishAt``), which is set either at upload or later via :meth:`YouTubePublisher.schedule`.
* This is a platform adapter: it does not know about approvals. The publishing pipeline MUST call
  ``ytagent.guardrails.assert_publishable`` (human approval, caps, copyright check, disclosures) before calling
  ``upload`` with a ``publish_at`` or calling ``schedule``.
* Until Google's API compliance audit has passed (``settings.youtube_api_audited``), uploads from the project are
  locked to private by YouTube. ``schedule`` then raises :class:`ApiNotAuditedError` and ``upload`` drops
  ``publish_at`` with a warning; the pipeline must use the manual-export path (a human sets the schedule in
  YouTube Studio).
"""

from __future__ import annotations

import logging
import mimetypes
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from googleapiclient.errors import HttpError

from ytagent import audit
from ytagent.guardrails import SHORT_MAX_SECONDS
from ytagent.platforms.base import PlatformVideo, UploadRequest, UploadResult
from ytagent.platforms.youtube._common import (
    DEFAULT_MAX_RETRIES,
    backoff_delay,
    chunked,
    execute,
    format_rfc3339_z,
    http_error_message,
    http_status,
    is_retryable,
    parse_duration,
    parse_rfc3339,
    raise_if_quota_error,
    to_utc,
    utc_now,
)
from ytagent.platforms.youtube.quota import QuotaTracker

log = logging.getLogger(__name__)

#: 8 MiB resumable chunks (must be a multiple of 256 KiB).
DEFAULT_CHUNK_SIZE = 8 * 1024 * 1024
#: Status fields videos.update accepts; all present ones are resent because update replaces the whole part.
MUTABLE_STATUS_FIELDS = (
    "privacyStatus",
    "publishAt",
    "selfDeclaredMadeForKids",
    "containsSyntheticMedia",
    "embeddable",
    "license",
    "publicStatsViewable",
)


class ApiNotAuditedError(RuntimeError):
    """The Google Cloud project has not passed the YouTube API compliance audit."""

    def __init__(self, action: str = "schedule") -> None:
        super().__init__(
            f"Cannot {action} through the API: this Google Cloud project has not passed YouTube's API compliance "
            "audit, and videos uploaded by unaudited projects are locked to private. Use the manual-export path "
            "(set the publish time in YouTube Studio by hand) until the audit passes, then set "
            "YTAGENT_YOUTUBE_API_AUDITED=true."
        )


class UploadError(RuntimeError):
    """The resumable upload did not complete or returned no video id."""


class VideoNotFoundError(LookupError):
    """videos.list returned no item for the id (deleted, or not owned by the authorised channel)."""


class ScheduleError(RuntimeError):
    """The video cannot be scheduled in its current state."""


MediaFactory = Callable[..., Any]


def _default_media_factory(path: str, mimetype: str | None = None, chunksize: int = -1,
                           resumable: bool = False) -> Any:
    from googleapiclient.http import MediaFileUpload

    return MediaFileUpload(path, mimetype=mimetype, chunksize=chunksize, resumable=resumable)


def _guess_mime(path: str, default: str) -> str:
    return mimetypes.guess_type(path)[0] or default


class YouTubePublisher:
    """:class:`ytagent.platforms.base.VideoPublisher` for YouTube.

    Args:
        youtube: an authorised ``youtube`` v3 googleapiclient resource (``auth.build_youtube(creds)``), or a fake.
        quota: tracker every call is charged to (checked *before* the call).
        api_audited: whether the API project passed Google's audit; defaults to ``settings.youtube_api_audited``.
        media_factory: builds media bodies (``MediaFileUpload``-compatible signature); injectable for tests.
        session / actor: audit-log destination; defaults to ``quota.session`` and ``agent:youtube.publisher``.
        chunk_size, max_retries, sleep, clock: upload tuning and test hooks.
    """

    platform = "youtube"

    def __init__(
        self,
        youtube: Any,
        quota: QuotaTracker,
        *,
        api_audited: bool | None = None,
        media_factory: MediaFactory | None = None,
        session: Any | None = None,
        actor: str | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        max_retries: int = DEFAULT_MAX_RETRIES,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        if api_audited is None:
            from ytagent.config import get_settings

            api_audited = get_settings().youtube_api_audited
        self.youtube = youtube
        self.quota = quota
        self.api_audited = bool(api_audited)
        self._media = media_factory or _default_media_factory
        self.session = session if session is not None else quota.session
        self.actor = actor or audit.agent("youtube.publisher")
        self.chunk_size = chunk_size
        self.max_retries = max_retries
        self._sleep = sleep
        self._clock = clock

    # ------------------------------------------------------------ helpers
    def _exec(self, op: str, request: Any, *, what: str | None = None) -> dict:
        self.quota.ensure(op)
        self.quota.spend(op)  # Google charges for the attempt, so record it up front
        return execute(request, what=what or op, max_retries=self.max_retries, sleep=self._sleep)

    def _audit(self, action: str, video_id: str, **details: Any) -> None:
        if self.session is not None:
            audit.record(self.session, self.actor, action, "youtube_video", video_id, **details)

    def _check_future(self, publish_at: datetime) -> datetime:
        when = to_utc(publish_at)
        if when <= to_utc(self._clock()):
            raise ValueError(f"publish_at {format_rfc3339_z(when)} is not in the future")
        return when

    @staticmethod
    def build_upload_body(req: UploadRequest, *, include_publish_at: bool = True) -> dict:
        """The ``videos.insert`` body for ``req``: always private (``publishAt`` only when given), Made for Kids and
        the synthetic-media disclosure from the video, and an explicit "no paid product placement"."""
        status: dict[str, Any] = {
            "privacyStatus": "private",
            "selfDeclaredMadeForKids": bool(req.made_for_kids),
            "containsSyntheticMedia": bool(req.contains_synthetic_media),
        }
        if include_publish_at and req.publish_at is not None:
            status["publishAt"] = format_rfc3339_z(req.publish_at)
        return {
            # Since Nov 16, 2026 an omitted declaration no longer means "no paid placement": always send it.
            "paidProductPlacementDetails": {"hasPaidProductPlacement": False},
            "snippet": {
                "title": req.title,
                "description": req.description,
                "tags": list(req.tags),
                "categoryId": str(req.category_id),
                "defaultLanguage": req.language,
                "defaultAudioLanguage": req.language,
            },
            "status": status,
        }

    def _resumable_upload(self, request: Any) -> dict:
        """Drive ``request.next_chunk()`` to completion, retrying transient failures with backoff."""
        response: dict | None = None
        retries = 0
        while response is None:
            try:
                progress, response = request.next_chunk()
                if progress is not None and hasattr(progress, "progress"):
                    log.info("upload %.0f%%", progress.progress() * 100)
                retries = 0  # a chunk went through; reset the retry budget
            except Exception as exc:  # noqa: BLE001 - classified below
                raise_if_quota_error(exc)
                if not is_retryable(exc):
                    raise
                if retries >= self.max_retries:
                    raise UploadError(f"upload failed after {retries} retries: {exc}") from exc
                delay = backoff_delay(retries)
                log.warning("upload chunk failed (%s); retry %d/%d in %.1fs", exc, retries + 1, self.max_retries, delay)
                self._sleep(delay)
                retries += 1
        if not isinstance(response, dict) or not response.get("id"):
            raise UploadError(f"upload finished without a video id: {response!r}")
        return response

    # ------------------------------------------------------------ VideoPublisher
    def upload(self, req: UploadRequest) -> UploadResult:
        """Upload ``req`` as a private video, then set thumbnail, captions and playlist.

        The video file is sent with a resumable, chunked upload. Thumbnail / caption / playlist failures do not
        lose the uploaded video: they are reported in ``result.raw["warnings"]``. Quota for every planned call is
        checked before the upload starts.
        """
        path = Path(req.file_path)
        if not path.is_file():
            raise FileNotFoundError(f"video file not found: {path}")
        warnings: list[str] = []

        include_publish_at = req.publish_at is not None
        if include_publish_at and not self.api_audited:
            include_publish_at = False
            warnings.append(
                "publish_at ignored: API project not audited, video stays private; use the manual-export path"
            )
        if include_publish_at:
            self._check_future(req.publish_at)  # type: ignore[arg-type]

        plan: list[tuple[str, int]] = [("videos.insert", 1)]
        if req.thumbnail_path:
            plan.append(("thumbnails.set", 1))
        if req.caption_path:
            plan.append(("captions.insert", 1))
        if req.playlist_id:
            plan.append(("playlistItems.insert", 1))
        self.quota.ensure_many(plan)

        body = self.build_upload_body(req, include_publish_at=include_publish_at)
        media = self._media(str(path), mimetype=_guess_mime(str(path), "video/*"), chunksize=self.chunk_size,
                            resumable=True)
        request = self.youtube.videos().insert(part="snippet,status,paidProductPlacementDetails", body=body, media_body=media)
        self.quota.spend("videos.insert")
        video = self._resumable_upload(request)
        video_id = video["id"]
        log.info("uploaded %s as private video %s", path.name, video_id)
        self._audit("youtube.uploaded", video_id, title=req.title, publish_at=body["status"].get("publishAt"),
                    made_for_kids=req.made_for_kids, contains_synthetic_media=req.contains_synthetic_media)

        raw: dict[str, Any] = {"video": video, "warnings": warnings}
        if req.thumbnail_path:
            raw["thumbnail"] = self._safe(warnings, "thumbnail", lambda: self.set_thumbnail(video_id, req.thumbnail_path))
        if req.caption_path:
            raw["caption"] = self._safe(
                warnings, "captions",
                lambda: self.insert_caption(video_id, req.caption_path, req.caption_language or req.language),
            )
        if req.playlist_id:
            raw["playlist_item"] = self._safe(
                warnings, "playlist", lambda: self.add_to_playlist(video_id, req.playlist_id)
            )

        status = "scheduled" if "publishAt" in body["status"] else video.get("status", {}).get("privacyStatus", "private")
        return UploadResult(platform_video_id=video_id, status=status, raw=raw)

    def _safe(self, warnings: list[str], what: str, fn: Callable[[], dict]) -> dict | None:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - the upload must not be lost over an extra
            msg = http_error_message(exc) if isinstance(exc, HttpError) else str(exc)
            status = f"HTTP {http_status(exc)}: " if isinstance(exc, HttpError) else ""
            warnings.append(f"{what} failed: {status}{msg}")
            log.warning("%s failed after upload: %s", what, msg)
            return None

    def set_thumbnail(self, video_id: str, thumbnail_path: str) -> dict:
        """``thumbnails.set`` (custom thumbnails need a phone-verified channel)."""
        if not Path(thumbnail_path).is_file():
            raise FileNotFoundError(f"thumbnail not found: {thumbnail_path}")
        media = self._media(thumbnail_path, mimetype=_guess_mime(thumbnail_path, "image/jpeg"))
        resp = self._exec("thumbnails.set", self.youtube.thumbnails().set(videoId=video_id, media_body=media))
        self._audit("youtube.thumbnail_set", video_id, path=str(thumbnail_path))
        return resp

    def insert_caption(self, video_id: str, caption_path: str, language: str, name: str | None = None) -> dict:
        """``captions.insert`` of an SRT file as a published (non-draft) track."""
        if not Path(caption_path).is_file():
            raise FileNotFoundError(f"caption file not found: {caption_path}")
        body = {"snippet": {"videoId": video_id, "language": language, "name": name or language.upper(),
                            "isDraft": False}}
        media = self._media(caption_path, mimetype="application/octet-stream")
        resp = self._exec("captions.insert", self.youtube.captions().insert(part="snippet", body=body, media_body=media))
        self._audit("youtube.caption_inserted", video_id, language=language)
        return resp

    def add_to_playlist(self, video_id: str, playlist_id: str) -> dict:
        """``playlistItems.insert`` appending the video to ``playlist_id``."""
        body = {"snippet": {"playlistId": playlist_id, "resourceId": {"kind": "youtube#video", "videoId": video_id}}}
        resp = self._exec("playlistItems.insert", self.youtube.playlistItems().insert(part="snippet", body=body))
        self._audit("youtube.playlist_added", video_id, playlist_id=playlist_id)
        return resp

    def _get_video(self, video_id: str, part: str) -> dict:
        resp = self._exec("videos.list", self.youtube.videos().list(part=part, id=video_id))
        items = resp.get("items") or []
        if not items:
            raise VideoNotFoundError(f"YouTube video {video_id} not found (or not owned by the authorised channel)")
        return items[0]

    def schedule(
        self,
        platform_video_id: str,
        publish_at: datetime,
        *,
        made_for_kids: bool | None = None,
        contains_synthetic_media: bool | None = None,
    ) -> None:
        """Set ``publishAt`` on a private video so YouTube makes it public at that time.

        ``videos.update(part="status")`` replaces the whole status part, so the current status is read first and
        every mutable field is resent (privacy stays ``private``). Pass ``made_for_kids`` /
        ``contains_synthetic_media`` to assert the pipeline's decisions; they are required when YouTube does not
        return the current values, so a disclosure is never silently reset.

        Raises:
            ApiNotAuditedError: the API project is not audited (use the manual-export path).
            ScheduleError: the video is already public or its disclosures cannot be determined.
        """
        if not self.api_audited:
            raise ApiNotAuditedError("schedule")
        when = self._check_future(publish_at)
        self.quota.ensure_many([("videos.list", 1), ("videos.update", 1)])

        current = self._get_video(platform_video_id, "status").get("status", {})
        if current.get("privacyStatus") == "public":
            raise ScheduleError(f"video {platform_video_id} is already public; publishAt only applies to private videos")

        status: dict[str, Any] = {k: current[k] for k in MUTABLE_STATUS_FIELDS if k in current}
        status["privacyStatus"] = "private"
        status["publishAt"] = format_rfc3339_z(when)

        mfk = made_for_kids
        if mfk is None:
            mfk = current.get("selfDeclaredMadeForKids", current.get("madeForKids"))
        if mfk is None:
            raise ScheduleError(
                f"cannot determine Made for Kids for {platform_video_id}; pass made_for_kids explicitly"
            )
        status["selfDeclaredMadeForKids"] = bool(mfk)

        synthetic = contains_synthetic_media
        if synthetic is None:
            synthetic = current.get("containsSyntheticMedia")
        if synthetic is None:
            raise ScheduleError(
                f"YouTube did not return containsSyntheticMedia for {platform_video_id}; pass "
                "contains_synthetic_media explicitly so the disclosure is not reset"
            )
        status["containsSyntheticMedia"] = bool(synthetic)

        self._exec(
            "videos.update",
            self.youtube.videos().update(part="status", body={"id": platform_video_id, "status": status}),
        )
        self._audit("youtube.scheduled", platform_video_id, publish_at=status["publishAt"],
                    made_for_kids=status["selfDeclaredMadeForKids"],
                    contains_synthetic_media=status["containsSyntheticMedia"])
        log.info("scheduled %s for %s", platform_video_id, status["publishAt"])

    def get_status(self, platform_video_id: str) -> dict:
        """Upload / processing / privacy state of one of our videos.

        Keys: ``privacyStatus, uploadStatus, publishAt, rejectionReason, failureReason, madeForKids,
        selfDeclaredMadeForKids, containsSyntheticMedia, processingStatus, processingProgress,
        processingFailureReason``. ``uploadStatus == "rejected"`` with a ``rejectionReason`` (e.g. ``copyright``,
        ``duplicate``) means YouTube refused the video. The Studio "Checks" (copyright) result is not exposed by
        the API; that confirmation stays a human step.
        """
        item = self._get_video(platform_video_id, "status,processingDetails")
        st = item.get("status", {})
        pd = item.get("processingDetails", {}) or {}
        return {
            "privacyStatus": st.get("privacyStatus"),
            "uploadStatus": st.get("uploadStatus"),
            "publishAt": st.get("publishAt"),
            "rejectionReason": st.get("rejectionReason"),
            "failureReason": st.get("failureReason"),
            "madeForKids": st.get("madeForKids"),
            "selfDeclaredMadeForKids": st.get("selfDeclaredMadeForKids"),
            "containsSyntheticMedia": st.get("containsSyntheticMedia"),
            "processingStatus": pd.get("processingStatus"),
            "processingProgress": pd.get("processingProgress"),
            "processingFailureReason": pd.get("processingFailureReason"),
        }

    def list_own_videos(self) -> list[PlatformVideo]:
        """All videos on the authorised channel (see :func:`list_own_videos`)."""
        return list_own_videos(self.youtube, self.quota, max_retries=self.max_retries, sleep=self._sleep)


# ---------------------------------------------------------------- own-channel listing
def _charge(quota: QuotaTracker | None, op: str) -> None:
    if quota is not None:
        quota.charge(op)


def _iter_upload_ids(youtube: Any, quota: QuotaTracker | None, *, max_retries: int,
                     sleep: Callable[[float], None]) -> Iterator[str]:
    _charge(quota, "channels.list")
    ch = execute(youtube.channels().list(part="contentDetails", mine=True), what="channels.list(mine)",
                 max_retries=max_retries, sleep=sleep)
    items = ch.get("items") or []
    if not items:
        raise VideoNotFoundError("the authorised account has no YouTube channel")
    uploads = items[0].get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
    if not uploads:
        raise VideoNotFoundError("channel has no uploads playlist")
    token: str | None = None
    while True:
        _charge(quota, "playlistItems.list")
        kwargs: dict[str, Any] = {"part": "contentDetails", "playlistId": uploads, "maxResults": 50}
        if token:
            kwargs["pageToken"] = token
        page = execute(youtube.playlistItems().list(**kwargs), what="playlistItems.list",
                       max_retries=max_retries, sleep=sleep)
        for it in page.get("items") or []:
            vid = it.get("contentDetails", {}).get("videoId")
            if vid:
                yield vid
        token = page.get("nextPageToken")
        if not token:
            break


def video_to_platform_video(item: dict) -> PlatformVideo:
    """Map a videos.list item (snippet, contentDetails, status) to :class:`PlatformVideo`."""
    snippet = item.get("snippet", {})
    status = item.get("status", {})
    duration = parse_duration(item.get("contentDetails", {}).get("duration"))
    published = parse_rfc3339(snippet.get("publishedAt"))
    if status.get("privacyStatus") == "private" and status.get("publishAt"):
        published = parse_rfc3339(status["publishAt"])  # scheduled: report the go-live time
    return PlatformVideo(
        platform_video_id=item["id"],
        title=snippet.get("title", ""),
        published_at=published,
        duration_s=duration,
        is_short=duration is not None and 0 < duration <= SHORT_MAX_SECONDS,
        privacy_status=status.get("privacyStatus"),
    )


def list_own_videos(
    youtube: Any,
    quota: QuotaTracker | None = None,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    sleep: Callable[[float], None] = time.sleep,
) -> list[PlatformVideo]:
    """Every video on the authorised channel, private and scheduled included.

    channels.list(mine) -> uploads playlist -> playlistItems.list (paged) -> videos.list in batches of 50.
    ``is_short`` is a duration heuristic (<= 180 s); YouTube does not expose a Shorts flag.
    """
    ids = list(dict.fromkeys(_iter_upload_ids(youtube, quota, max_retries=max_retries, sleep=sleep)))
    out: list[PlatformVideo] = []
    for batch in chunked(ids, 50):
        _charge(quota, "videos.list")
        resp = execute(
            youtube.videos().list(part="snippet,contentDetails,status", id=",".join(batch), maxResults=50),
            what="videos.list", max_retries=max_retries, sleep=sleep,
        )
        out.extend(video_to_platform_video(it) for it in resp.get("items") or [])
    return out
