"""Fixed guardrails. A single terminated channel wipes out every month of growth.

Everything in this module is policy, not tuning. The self-improvement loop (Module 7) may change playbooks,
prompts and topic weights; it may NOT change anything listed in ``PROTECTED_SETTINGS``, and every publish
path must call ``assert_publishable`` first.

Rules encoded here (see the project scope, "Platform rules" and "Risks, guardrails"):
  * human approval before anything goes public
  * hard daily upload cap per channel and format, raised only by a human (channels.yaml), with a code ceiling
  * synthetic-media disclosure and Made for Kids must be explicit decisions, and kids content stays on the kids channel
  * health: authoritative source + reviewer sign-off; war: two independent named news sources, no AI-realistic footage
  * a permission record for any third-party footage or music
  * YouTube's pre-publish copyright check must pass before scheduling, for the upload that is going public
  * Made for Kids videos are never posted to Facebook (it has no Made for Kids label, and Meta's terms exclude
    services directed at children under 13)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent.audit import is_human
from ytagent.db.models import (
    ApprovalDecision,
    AuditLog,
    CitationKind,
    DecisionType,
    Platform,
    PublishJob,
    PublishStatus,
    Video,
    VideoFormat,
    VideoStatus,
)

# Absolute backstop against looking like mass production. channels.yaml caps are clamped to these.
HARD_CEILING_LONG_PER_DAY = 4
HARD_CEILING_SHORTS_PER_DAY = 8

# Settings the agent may never change on its own (Module 7, "What it won't change on its own").
PROTECTED_SETTINGS = frozenset(
    {
        "caps.long_per_day",
        "caps.shorts_per_day",
        "made_for_kids",
        "contains_synthetic_media",
        "approval_required",
        "health_niche",
        "war_niche",
        "copyright_check_passed",
        "reviewer_signoff_by",
        "source_code",
    }
)

YOUTUBE_TITLE_MAX = 100
YOUTUBE_DESCRIPTION_MAX = 5000
YOUTUBE_TAGS_TOTAL_MAX = 500
SHORT_MAX_SECONDS = 180
SLOT_COUNTING_STATUSES = (PublishStatus.SCHEDULED, PublishStatus.PUBLISHED, PublishStatus.MANUAL)


@dataclass(frozen=True)
class Violation:
    code: str
    message: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class GuardrailViolation(Exception):
    def __init__(self, violations: list[Violation]):
        self.violations = violations
        super().__init__("; ".join(str(v) for v in violations))


class ProtectedSettingError(PermissionError):
    pass


# ---------------------------------------------------------------- protected settings
def assert_actor_may_modify(actor: str, setting: str) -> None:
    """Raise unless a human is changing a protected setting. Non-protected settings pass for any actor."""
    if setting in PROTECTED_SETTINGS and not is_human(actor):
        raise ProtectedSettingError(f"{actor!r} may not change protected setting {setting!r}; a human must.")


# ---------------------------------------------------------------- approval
def latest_decision(video: Video) -> ApprovalDecision | None:
    if not video.decisions:
        return None
    return max(video.decisions, key=lambda d: (d.decided_at, d.id or 0))


def check_human_approval(video: Video) -> list[Violation]:
    d = latest_decision(video)
    if d is None:
        return [Violation("approval_missing", "no approval decision recorded")]
    if d.decision != DecisionType.APPROVED:
        return [Violation("approval_not_granted", f"latest decision is {d.decision.value}")]
    if not is_human(d.decided_by):
        return [Violation("approval_not_human", f"approval by {d.decided_by!r} is not a human")]
    return []


# ---------------------------------------------------------------- daily caps
def effective_caps(channel) -> tuple[int, int]:
    """(long_per_day, shorts_per_day) after clamping to the code ceiling."""
    return (
        max(0, min(channel.cap_long_per_day, HARD_CEILING_LONG_PER_DAY)),
        max(0, min(channel.cap_shorts_per_day, HARD_CEILING_SHORTS_PER_DAY)),
    )


def _local_day(dt_utc: datetime, tz: ZoneInfo):
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=UTC)
    return dt_utc.astimezone(tz).date()


def slots_used(
    session: Session, video: Video, platform: Platform, publish_at_utc: datetime, exclude_self: bool = True
) -> int:
    """Count same-channel, same-format, same-platform videos going public on the same local day.

    Counts this pipeline's publish jobs and also videos the analytics sync imported from the channel (uploaded or
    scheduled outside the agent, e.g. directly in Studio), which have no publish job. The cap is per channel,
    whoever scheduled the upload.
    """
    tz = ZoneInfo(video.channel.timezone or "UTC")
    target = _local_day(publish_at_utc, tz)
    rows = session.execute(
        select(PublishJob, Video)
        .join(Video, PublishJob.video_id == Video.id)
        .where(
            Video.channel_id == video.channel_id,
            Video.format == video.format,
            PublishJob.platform == platform,
            PublishJob.status.in_(SLOT_COUNTING_STATUSES),
        )
    ).all()
    n = 0
    for job, v in rows:
        if exclude_self and v.id == video.id:
            continue
        when = job.scheduled_for or v.scheduled_publish_at or v.published_at
        if when is not None and _local_day(when, tz) == target:
            n += 1
    id_col = Video.youtube_video_id if platform == Platform.YOUTUBE else Video.facebook_video_id
    imported = session.scalars(
        select(Video).where(
            Video.channel_id == video.channel_id,
            Video.format == video.format,
            Video.status == VideoStatus.IMPORTED,
            id_col.is_not(None),
        )
    )
    for v in imported:
        if exclude_self and v.id == video.id:
            continue
        when = v.scheduled_publish_at or v.published_at
        if when is not None and _local_day(when, tz) == target:
            n += 1
    return n


def check_daily_cap(session: Session, video: Video, platform: Platform, publish_at_utc: datetime) -> list[Violation]:
    long_cap, shorts_cap = effective_caps(video.channel)
    cap = long_cap if video.format == VideoFormat.LONG else shorts_cap
    used = slots_used(session, video, platform, publish_at_utc)
    if used >= cap:
        return [
            Violation(
                "daily_cap_reached",
                f"{video.channel.key}: {used}/{cap} {video.format.value} uploads already on "
                f"{_local_day(publish_at_utc, ZoneInfo(video.channel.timezone or 'UTC'))} ({platform.value})",
            )
        ]
    return []


# ---------------------------------------------------------------- content compliance
def check_content(video: Video) -> list[Violation]:
    """Checks that don't depend on approval, schedule or platform. Also used before review."""
    out: list[Violation] = []
    ch = video.channel

    # Metadata
    title = (video.title or "").strip()
    if not title:
        out.append(Violation("title_missing", "title is empty"))
    elif len(title) > YOUTUBE_TITLE_MAX:
        out.append(Violation("title_too_long", f"title is {len(title)} chars (max {YOUTUBE_TITLE_MAX})"))
    if "<" in title or ">" in title:
        out.append(Violation("title_invalid_chars", "YouTube rejects '<' and '>' in titles"))
    desc = video.description or ""
    if len(desc) > YOUTUBE_DESCRIPTION_MAX:
        out.append(Violation("description_too_long", f"description is {len(desc)} chars"))
    if "<" in desc or ">" in desc:
        out.append(Violation("description_invalid_chars", "YouTube rejects '<' and '>' in descriptions"))
    if sum(len(t) + 1 for t in (video.tags or [])) > YOUTUBE_TAGS_TOTAL_MAX:
        out.append(Violation("tags_too_long", f"tags exceed {YOUTUBE_TAGS_TOTAL_MAX} characters in total"))

    # Media file
    if not video.file_path or not Path(video.file_path).is_file():
        out.append(Violation("file_missing", f"video file not found: {video.file_path!r}"))
    if video.format == VideoFormat.SHORT and video.duration_s and video.duration_s > SHORT_MAX_SECONDS:
        out.append(Violation("short_too_long", f"Short is {video.duration_s:.0f}s (max {SHORT_MAX_SECONDS}s)"))

    # Disclosure decisions must be explicit
    if video.contains_synthetic_media is None:
        out.append(Violation("disclosure_undecided", "synthetic-media disclosure has not been decided"))
    if video.made_for_kids is None:
        out.append(Violation("mfk_undecided", "Made for Kids has not been decided"))
    if ch.made_for_kids and video.made_for_kids is False:
        out.append(Violation("mfk_mismatch", "videos on a Made for Kids channel must be labelled Made for Kids"))
    if video.made_for_kids and not ch.made_for_kids:
        out.append(Violation("kids_on_general_channel", "child-directed videos run on the kids channel only"))

    # Health: authoritative source + reviewer sign-off + sources in description
    if video.is_health or ch.health_niche:
        auth = [c for c in video.citations if c.kind in (CitationKind.HEALTH_AUTHORITY, CitationKind.PEER_REVIEWED)]
        if not auth:
            out.append(Violation("health_sources_missing", "health video needs a health-authority or peer-reviewed source"))
        if not video.reviewer_signoff_by or not is_human(video.reviewer_signoff_by):
            out.append(Violation("health_review_missing", "health video needs a human reviewer sign-off"))
        out.extend(_sources_in_description(video))

    # War: two independent named news sources, never AI-realistic footage
    if video.is_war or ch.war_niche:
        publishers = {c.publisher.strip().lower() for c in video.citations if c.kind == CitationKind.NEWS and c.publisher}
        if len(publishers) < 2:
            out.append(Violation("war_sources_missing", "war video needs at least two independent, named news sources"))
        if video.contains_synthetic_media:
            out.append(Violation("war_synthetic_media", "AI-realistic footage of real wars is out of scope"))
        out.extend(_sources_in_description(video))

    # Third-party media needs a permission record
    if video.uses_third_party_media and not video.permissions:
        out.append(Violation("permission_missing", "third-party media used but no permission record stored"))
    for p in video.permissions:
        if p.permission_type.value == "cc_by" and not (p.attribution_text or "").strip():
            out.append(Violation("attribution_missing", f"CC BY source {p.source_url} needs attribution text"))
        if p.expires_at and p.expires_at < datetime.now(UTC).replace(tzinfo=None):
            out.append(Violation("permission_expired", f"permission for {p.source_url} expired {p.expires_at:%Y-%m-%d}"))

    # Module 8: a code-rendered video must have passed automatic QA (glitches, flashing, silence, loudness ...)
    prod = getattr(video, "production", None)
    if prod is not None:
        if prod.qa_passed is not True:
            out.append(Violation("production_qa_failed", "the render has not passed automatic QA"))
        if prod.video_path and video.file_path and Path(prod.video_path).resolve() != Path(video.file_path).resolve():
            out.append(Violation("production_file_mismatch", "video file is not the file that passed QA"))
    return out


def _sources_in_description(video: Video) -> list[Violation]:
    desc = video.description or ""
    if video.citations and not any(c.url in desc for c in video.citations):
        return [Violation("sources_not_in_description", "source links must be listed in the description")]
    return []


# ---------------------------------------------------------------- the gate
def copyright_check_matches_upload(session: Session, video: Video) -> bool:
    """False when the latest recorded copyright confirmation names a different YouTube id than the current one.

    ``confirm_copyright_check`` stores the YouTube id it was confirmed for in the audit log. Videos without such
    a record (older data, tests that set the flag directly) are not second-guessed here; the state machine also
    clears the flag whenever the upload changes.
    """
    if video.id is None:
        return True
    entry = session.scalars(
        select(AuditLog)
        .where(AuditLog.action == "video.copyright_check", AuditLog.entity == "video",
               AuditLog.entity_id == str(video.id))
        .order_by(AuditLog.id.desc())
        .limit(1)
    ).first()
    if entry is None or "youtube_video_id" not in (entry.details or {}):
        return True
    return entry.details.get("youtube_video_id") == video.youtube_video_id


def check_publishable(
    session: Session,
    video: Video,
    platform: Platform,
    publish_at_utc: datetime | None = None,
    *,
    require_copyright_check: bool = True,
) -> list[Violation]:
    """Every check that must pass before a video is scheduled or made public on ``platform``.

    ``require_copyright_check`` is False only for the initial *private* YouTube upload, which is what lets
    YouTube's copyright check run in the first place. Scheduling or publishing always requires it.
    """
    out = check_human_approval(video) + check_content(video)
    if require_copyright_check:
        if video.copyright_check_passed is not True:
            out.append(Violation("copyright_check_pending", "YouTube's pre-publish copyright check has not passed"))
        elif not copyright_check_matches_upload(session, video):
            out.append(Violation(
                "copyright_check_stale",
                f"the copyright check was confirmed for a different YouTube upload than {video.youtube_video_id}; "
                "confirm Studio's Checks for the current upload",
            ))
    if platform == Platform.FACEBOOK and (video.made_for_kids or video.channel.made_for_kids):
        out.append(Violation(
            "facebook_made_for_kids",
            "Made for Kids videos are not posted to Facebook: it has no Made for Kids label and Meta does not "
            "allow services directed at children under 13",
        ))
    if publish_at_utc is not None:
        out.extend(check_daily_cap(session, video, platform, publish_at_utc))
    return out


def assert_publishable(
    session: Session,
    video: Video,
    platform: Platform,
    publish_at_utc: datetime | None = None,
    *,
    require_copyright_check: bool = True,
) -> None:
    violations = check_publishable(
        session, video, platform, publish_at_utc, require_copyright_check=require_copyright_check
    )
    if violations:
        raise GuardrailViolation(violations)
