"""Manual-upload fallback (Phase 1: "uploaded by hand until the audit passes").

Until Google's API compliance audit passes, videos uploaded through the API are locked to private. So the
approved video is exported as a folder a human uploads through YouTube Studio:

    APPROVED --export_manual_package--> MANUAL_EXPORTED
             --record_manual_upload (human pastes the new video id)--> UPLOADED_PRIVATE
             --(human confirms YouTube's copyright Checks in the dashboard)
             --record_manual_schedule (guardrails + daily cap)--> SCHEDULED   (human sets the same time in Studio)

The package holds everything Studio asks for (title, description, tags, thumbnail, captions, media) plus a
CHECKLIST.md with the exact Made for Kids and "Altered or synthetic content" answers.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.db.models import DailyMetric, Platform, PublishJob, PublishStatus, Video, VideoStatus, utcnow
from ytagent.guardrails import (
    GuardrailViolation,
    Violation,
    assert_publishable,
    check_content,
    check_human_approval,
)
from ytagent.pipeline import states
from ytagent.publishing.checklists import manual_upload_checklist, mfk_label, synthetic_label
from ytagent.publishing.publisher import MIN_SCHEDULE_LEAD, get_or_create_job
from ytagent.publishing.scheduling import (
    NoSlotAvailable,
    next_publish_slot,
    to_naive_utc,
    utc_to_local,
    video_publish_slots,
)

__all__ = [
    "YOUTUBE_ID_RE",
    "export_manual_package",
    "parse_youtube_video_id",
    "record_manual_schedule",
    "record_manual_upload",
]

YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_URL_ID_PATTERNS = (
    re.compile(r"[?&]v=([A-Za-z0-9_-]{11})(?:[&#]|$)"),
    re.compile(r"youtu\.be/([A-Za-z0-9_-]{11})(?:[?&#/]|$)"),
    re.compile(r"youtube\.com/(?:shorts|embed|live)/([A-Za-z0-9_-]{11})(?:[?&#/]|$)"),
    re.compile(r"studio\.youtube\.com/video/([A-Za-z0-9_-]{11})(?:[?&#/]|$)"),
)
_PACKAGE_MARKER = "ytagent_video_id"


def parse_youtube_video_id(value: str) -> str:
    """Return the 11-character YouTube video id from an id or a youtube.com / youtu.be / Studio URL.

    Raises:
        ValueError: the value is not a valid id and no id could be found in it.
    """
    v = (value or "").strip()
    if YOUTUBE_ID_RE.match(v):
        return v
    for pat in _URL_ID_PATTERNS:
        m = pat.search(v)
        if m:
            return m.group(1)
    raise ValueError(
        f"{value!r} is not a YouTube video id (expected 11 characters of A-Z, a-z, 0-9, '-' or '_', "
        "e.g. the part after 'watch?v=' or in the Studio URL)"
    )


def _slug(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return s[:max_len].rstrip("-") or "video"


def _prepare_dir(pkg: Path, video_id: int) -> None:
    """Create the package dir; clear it only if it is a previous export of the same video."""
    if pkg.exists():
        meta = pkg / "metadata.json"
        try:
            same = json.loads(meta.read_text(encoding="utf-8")).get(_PACKAGE_MARKER) == video_id
        except (OSError, ValueError):
            same = False
        if not same:
            raise FileExistsError(f"{pkg} exists and is not an export of video {video_id}; refusing to overwrite")
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)


def export_manual_package(
    session: Session,
    video: Video,
    out_dir: Path | str,
    actor: str,
    copy_media: bool = True,
    *,
    slots: list[str] | None = None,
    channels_file: Path | None = None,
) -> Path:
    """Write the manual-upload package for an APPROVED video and move it to MANUAL_EXPORTED.

    Requires a human approval and passing content checks. The copyright check is not required yet: YouTube
    runs it on the private upload the human is about to make.

    Args:
        session: DB session (caller commits).
        video: an APPROVED (or previously exported) video.
        out_dir: parent directory; the package is created in a sub-folder named after the video.
        actor: audit actor performing the export.
        copy_media: copy the media file into the package (else reference its path in MEDIA_PATH.txt).
        slots: publish slots for the suggested time (defaults to the channel's channels.yaml slots).
        channels_file: alternative channels.yaml path for the slot lookup.

    Returns:
        Path to the package directory.

    Raises:
        GuardrailViolation: missing human approval or failing content checks.
        InvalidTransition: the video is not APPROVED / MANUAL_EXPORTED.
    """
    if video.status not in (VideoStatus.APPROVED, VideoStatus.MANUAL_EXPORTED):
        raise states.InvalidTransition(
            f"video {video.id} is {video.status.value}; only APPROVED videos can be exported for manual upload"
        )
    problems = check_human_approval(video) + check_content(video)
    if problems:
        raise GuardrailViolation(problems)

    tz = ZoneInfo(video.channel.timezone or "UTC")
    try:
        slot_list = slots if slots is not None else video_publish_slots(video, channels_file)
        suggested: datetime | None = next_publish_slot(session, video, Platform.YOUTUBE, slot_list)
    except (NoSlotAvailable, ValueError):
        suggested = None
    suggested_local = utc_to_local(suggested, tz) if suggested else None
    suggested_text = (
        f"{suggested_local:%Y-%m-%d %H:%M} {video.channel.timezone} ({suggested:%Y-%m-%d %H:%M} UTC)"
        if suggested and suggested_local else None
    )

    pkg = Path(out_dir) / f"video_{video.id:05d}_{_slug(video.title)}"
    _prepare_dir(pkg, video.id)
    files: dict[str, str] = {}

    (pkg / "title.txt").write_text(video.title.strip() + "\n", encoding="utf-8")
    (pkg / "description.txt").write_text((video.description or "").rstrip() + "\n", encoding="utf-8")
    (pkg / "tags.txt").write_text(", ".join(t.strip() for t in (video.tags or []) if t.strip()) + "\n",
                                  encoding="utf-8")
    files.update(title="title.txt", description="description.txt", tags="tags.txt")

    media_src = Path(video.file_path or "")
    if copy_media:
        media_name = f"video{media_src.suffix.lower() or '.mp4'}"
        shutil.copy2(media_src, pkg / media_name)
        files["media"] = media_name
    else:
        (pkg / "MEDIA_PATH.txt").write_text(str(media_src.resolve()) + "\n", encoding="utf-8")
        files["media"] = str(media_src.resolve())

    if video.caption_path and Path(video.caption_path).is_file():
        cap_name = f"captions.{video.language or 'en'}.srt"
        shutil.copy2(video.caption_path, pkg / cap_name)
        files["captions"] = cap_name

    thumb_files: list[str] = []
    for i, t in enumerate(video.thumbnail_paths or [], 1):
        src = Path(t)
        if src.is_file():
            name = f"thumbnail_variant_{i}{src.suffix.lower() or '.jpg'}"
            shutil.copy2(src, pkg / name)
            thumb_files.append(name)
    chosen = video.chosen_thumbnail or (video.thumbnail_paths[0] if video.thumbnail_paths else None)
    if chosen and Path(chosen).is_file():
        name = f"thumbnail{Path(chosen).suffix.lower() or '.jpg'}"
        shutil.copy2(chosen, pkg / name)
        files["thumbnail"] = name

    metadata = {
        _PACKAGE_MARKER: video.id,
        "channel": video.channel.key,
        "format": video.format.value,
        "title": video.title,
        "category_id": video.category_id,
        "language": video.language,
        "made_for_kids": mfk_label(video),
        "contains_synthetic_media": synthetic_label(video),
        "playlist_id": video.playlist_id,
        "tags": list(video.tags or []),
        "suggested_publish_slot": {
            "utc": suggested.isoformat() + "Z",
            "local": suggested_local.isoformat() if suggested_local else None,
            "timezone": video.channel.timezone,
        } if suggested else None,
        "media": {"file": files["media"], "copied": copy_media},
        "thumbnail": files.get("thumbnail"),
        "thumbnail_variants": thumb_files,
        "captions": files.get("captions"),
        "sources": [{"url": c.url, "title": c.title, "publisher": c.publisher} for c in video.citations],
        "exported_at": utcnow().isoformat() + "Z",
        "exported_by": actor,
    }
    (pkg / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    parent = session.get(Video, video.parent_video_id) if video.parent_video_id else None
    checklist = manual_upload_checklist(video, files, suggested_slot_text=suggested_text, parent=parent)
    (pkg / "CHECKLIST.md").write_text(checklist, encoding="utf-8")

    job = get_or_create_job(session, video, Platform.YOUTUBE, manual=True)
    job.manual = True
    job.status = PublishStatus.PENDING
    job.error = None
    if video.status == VideoStatus.APPROVED:
        states.transition(session, video, VideoStatus.MANUAL_EXPORTED, actor, reason="manual upload fallback")
    audit.record(session, actor, "publish.manual_export", "video", video.id, package=str(pkg),
                 copy_media=copy_media, suggested_slot=suggested.isoformat() if suggested else None)
    session.flush()
    return pkg


def _adoptable(imported: Video, video: Video) -> bool:
    """True when ``imported`` is a bare analytics-sync mirror of the same channel's video (safe to merge)."""
    return (
        imported.status == VideoStatus.IMPORTED
        and imported.channel_id == video.channel_id
        and not imported.decisions
        and not imported.publish_jobs
        and not imported.citations
        and not imported.permissions
        and imported.facebook_video_id is None
    )


def _adopt_imported(session: Session, imported: Video, video: Video, actor: str) -> int:
    """Merge an IMPORTED duplicate (created by the analytics sync before the id was recorded) into ``video``.

    Moves its daily metrics (and any Shorts pointing at it) to ``video`` and deletes it. Returns the number of
    metric rows moved or merged.
    """
    mine = {(m.platform, m.day): m for m in session.scalars(select(DailyMetric).where(DailyMetric.video_id == video.id))}
    moved = 0
    for m in list(session.scalars(select(DailyMetric).where(DailyMetric.video_id == imported.id))):
        existing = mine.get((m.platform, m.day))
        if existing is None:
            m.video_id = video.id
        else:
            for col in DailyMetric.__table__.columns.keys():
                if col in ("id", "video_id", "platform", "day"):
                    continue
                value = getattr(m, col)
                if value is not None:
                    setattr(existing, col, value)
            session.delete(m)
        moved += 1
    for child in session.scalars(select(Video).where(Video.parent_video_id == imported.id)):
        child.parent_video_id = video.id
    if video.duration_s is None and imported.duration_s is not None:
        video.duration_s = imported.duration_s
    audit.record(session, actor, "video.imported_duplicate_merged", "video", video.id, imported_video_id=imported.id,
                 youtube_video_id=imported.youtube_video_id, metric_rows=moved, imported_title=imported.title)
    session.delete(imported)
    session.flush()  # the unique youtube_video_id is free before it is attached to ``video``
    return moved


def record_manual_upload(session: Session, video: Video, youtube_video_id: str, actor: str) -> PublishJob:
    """Record the id of a video a human uploaded privately through YouTube Studio.

    Moves the video MANUAL_EXPORTED -> UPLOADED_PRIVATE and the YouTube job to UPLOADED. Accepts a bare id or a
    YouTube/Studio URL; the id must be 11 characters.

    Any earlier copyright-check confirmation is cleared: it belonged to a previous upload, and YouTube's Checks
    must run on this one. If the daily analytics sync already imported this upload as a separate IMPORTED video
    (it ran between the Studio upload and this call), that mirror row is merged into ``video`` (audited).

    Raises:
        InvalidTransition: actor is not a human, or the video was not exported.
        ValueError: malformed id, or the id is already attached to another (non-imported) video.
    """
    if not audit.is_human(actor):
        raise states.InvalidTransition("a manual upload must be recorded by the human who made it")
    if video.status != VideoStatus.MANUAL_EXPORTED:
        raise states.InvalidTransition(
            f"video {video.id} is {video.status.value}; export it first (`ytagent publish export {video.id}`)"
        )
    yt_id = parse_youtube_video_id(youtube_video_id)
    clash = session.scalars(select(Video).where(Video.youtube_video_id == yt_id, Video.id != video.id)).first()
    if clash is not None:
        if not _adoptable(clash, video):
            raise ValueError(f"YouTube id {yt_id} is already recorded on video {clash.id}")
        _adopt_imported(session, clash, video, actor)

    states.clear_copyright_check(session, video, actor, reason=f"new YouTube upload {yt_id} recorded")
    video.youtube_video_id = yt_id
    job = get_or_create_job(session, video, Platform.YOUTUBE, manual=True)
    job.manual = True
    job.status = PublishStatus.UPLOADED
    job.platform_video_id = yt_id
    job.attempts = (job.attempts or 0) + 1
    job.error = None
    states.transition(session, video, VideoStatus.UPLOADED_PRIVATE, actor,
                      reason="uploaded by hand; awaiting copyright check confirmation")
    audit.record(session, actor, "publish.manual_upload_recorded", "video", video.id, youtube_video_id=yt_id)
    session.flush()
    return job


def record_manual_schedule(session: Session, video: Video, publish_at_utc: datetime, actor: str) -> PublishJob:
    """Record the publish time a human is about to set in YouTube Studio for a manually uploaded video.

    Runs the full publish gate (approval, content, passing copyright check, daily cap for that local day) so
    the human only sets the time in Studio once the guardrails pass. Re-recording a SCHEDULED video moves it.

    Raises:
        InvalidTransition: not a human, or the video isn't uploaded privately / manually scheduled.
        GuardrailViolation: any guardrail fails (including a pending copyright check or a full day).
        ValueError: the time is not far enough in the future.
    """
    if not audit.is_human(actor):
        raise states.InvalidTransition("a manual schedule must be recorded by a human")
    if video.status not in (VideoStatus.UPLOADED_PRIVATE, VideoStatus.SCHEDULED):
        raise states.InvalidTransition(
            f"video {video.id} is {video.status.value}; record the manual upload first"
        )
    if video.copyright_check_passed is not True:
        raise GuardrailViolation([Violation(
            "copyright_check_pending", "confirm YouTube's copyright check passed (dashboard) before scheduling"
        )])
    job = get_or_create_job(session, video, Platform.YOUTUBE, manual=True)
    # SCHEDULED + a manual job still UPLOADED: another platform was scheduled before the Studio time was recorded
    # (older versions allowed that order). Recording the YouTube time here repairs it.
    if video.status == VideoStatus.SCHEDULED and not (
        job.status == PublishStatus.MANUAL or (job.manual and job.status == PublishStatus.UPLOADED)
    ):
        raise states.InvalidTransition(f"video {video.id} was scheduled through the API, not by hand")
    publish_at = to_naive_utc(publish_at_utc)
    for other in video.publish_jobs:
        if (other.platform != Platform.YOUTUBE and other.status == PublishStatus.SCHEDULED
                and other.scheduled_for is not None and other.scheduled_for != publish_at):
            raise ValueError(
                f"{other.platform.value} is already scheduled for {other.scheduled_for:%Y-%m-%d %H:%M} UTC; "
                "set the same time in Studio so both platforms go public together"
            )
    if publish_at < utcnow() + MIN_SCHEDULE_LEAD:
        raise ValueError(
            f"publish time {publish_at:%Y-%m-%d %H:%M} UTC must be at least "
            f"{int(MIN_SCHEDULE_LEAD.total_seconds() // 60)} minutes in the future"
        )
    assert_publishable(session, video, Platform.YOUTUBE, publish_at)

    job.manual = True
    job.status = PublishStatus.MANUAL
    job.scheduled_for = publish_at
    job.platform_video_id = job.platform_video_id or video.youtube_video_id
    job.error = None
    video.scheduled_publish_at = publish_at
    if video.status == VideoStatus.UPLOADED_PRIVATE:
        states.transition(session, video, VideoStatus.SCHEDULED, actor,
                          reason=f"scheduled by hand in Studio for {publish_at.isoformat()}Z")
    audit.record(session, actor, "publish.manual_schedule_recorded", "video", video.id,
                 publish_at=publish_at.isoformat(), youtube_video_id=video.youtube_video_id)
    session.flush()
    return job
