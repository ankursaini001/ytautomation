"""Video lifecycle state machine and the human-only actions that move it.

    DRAFT -> READY_FOR_REVIEW -> APPROVED -> UPLOADING -> UPLOADED_PRIVATE -> SCHEDULED -> PUBLISHED
                       |  \\-> CHANGES_REQUESTED -> DRAFT
                       \\--> REJECTED
    APPROVED -> MANUAL_EXPORTED -> UPLOADED_PRIVATE (once a human records the manually-uploaded video id)

Every transition is audited. Decisions, reviewer sign-off and copyright-check confirmation are human-only.

Approvals are tied to what was reviewed. Sending a video back for rework (CHANGES_REQUESTED / DRAFT), rejecting it
or a platform failure clears YouTube's copyright-check confirmation (it belonged to the old upload), and rework also
clears the health reviewer's sign-off (the reviewer must see the new version). Attaching a new YouTube upload
clears the copyright confirmation as well (see :func:`clear_copyright_check`).
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.db.models import ApprovalDecision, DecisionType, Video, VideoStatus, utcnow
from ytagent.guardrails import GuardrailViolation, Violation, check_content

S = VideoStatus

ALLOWED: dict[VideoStatus, set[VideoStatus]] = {
    S.DRAFT: {S.READY_FOR_REVIEW, S.REJECTED},
    S.READY_FOR_REVIEW: {S.APPROVED, S.REJECTED, S.CHANGES_REQUESTED},
    S.CHANGES_REQUESTED: {S.DRAFT, S.READY_FOR_REVIEW, S.REJECTED},
    S.REJECTED: set(),
    S.APPROVED: {S.UPLOADING, S.MANUAL_EXPORTED, S.CHANGES_REQUESTED, S.REJECTED},
    S.UPLOADING: {S.UPLOADED_PRIVATE, S.FAILED},
    S.MANUAL_EXPORTED: {S.UPLOADED_PRIVATE, S.APPROVED},
    S.UPLOADED_PRIVATE: {S.SCHEDULED, S.PUBLISHED, S.CHANGES_REQUESTED, S.REJECTED},
    S.SCHEDULED: {S.PUBLISHED, S.UPLOADED_PRIVATE, S.FAILED},
    S.PUBLISHED: set(),
    S.FAILED: {S.APPROVED, S.UPLOADING, S.REJECTED},
    S.IMPORTED: set(),
}

HUMAN_ONLY_TARGETS = {S.APPROVED, S.REJECTED, S.CHANGES_REQUESTED}

#: Entering these states invalidates the copyright confirmation recorded for the current upload.
COPYRIGHT_RESET_TARGETS = frozenset({S.CHANGES_REQUESTED, S.REJECTED, S.FAILED, S.DRAFT})
#: Entering these states means the content will change, so the health reviewer must sign off again.
SIGNOFF_RESET_TARGETS = frozenset({S.CHANGES_REQUESTED, S.DRAFT})
#: The health reviewer signs off on the version that goes to review, never after approval.
SIGNOFF_STATES = frozenset({S.DRAFT, S.CHANGES_REQUESTED, S.READY_FOR_REVIEW})


class InvalidTransition(ValueError):
    pass


def can_transition(src: VideoStatus, dst: VideoStatus) -> bool:
    return dst in ALLOWED.get(src, set())


def transition(session: Session, video: Video, dst: VideoStatus, actor: str, reason: str = "") -> Video:
    src = video.status
    if not can_transition(src, dst):
        raise InvalidTransition(f"video {video.id}: {src.value} -> {dst.value} is not allowed")
    if dst in HUMAN_ONLY_TARGETS and not audit.is_human(actor):
        raise InvalidTransition(f"only a human may move a video to {dst.value} (actor={actor!r})")
    if dst == S.READY_FOR_REVIEW:
        # The reviewer must see a complete package. File/metadata/disclosure problems are fixed first.
        problems = check_content(video)
        if problems:
            raise GuardrailViolation(problems)
    if dst == S.SCHEDULED and video.copyright_check_passed is not True:
        raise GuardrailViolation([Violation("copyright_check_pending", "confirm YouTube's copyright check first")])
    video.status = dst
    audit.record(session, actor, "video.transition", "video", video.id, src=src.value, dst=dst.value, reason=reason)
    if dst in COPYRIGHT_RESET_TARGETS:
        clear_copyright_check(session, video, actor, reason=f"video moved to {dst.value}")
    if dst in SIGNOFF_RESET_TARGETS:
        clear_reviewer_signoff(session, video, actor, reason=f"video moved to {dst.value}")
    return video


def clear_copyright_check(session: Session, video: Video, actor: str, reason: str) -> bool:
    """Forget the copyright-check confirmation (it applied to a different upload or version). Audited.

    Returns True when something was cleared.
    """
    if video.copyright_check_passed is None and video.copyright_checked_by is None:
        return False
    previous = video.copyright_check_passed
    video.copyright_check_passed = None
    video.copyright_checked_by = None
    video.copyright_checked_at = None
    audit.record(session, actor, "video.copyright_check_cleared", "video", video.id, previous=previous,
                 youtube_video_id=video.youtube_video_id, reason=reason)
    return True


def clear_reviewer_signoff(session: Session, video: Video, actor: str, reason: str) -> bool:
    """Forget the health reviewer's sign-off (the content is changing). Audited. Returns True if cleared."""
    if video.reviewer_signoff_by is None and video.reviewer_signoff_at is None:
        return False
    previous = video.reviewer_signoff_by
    video.reviewer_signoff_by = None
    video.reviewer_signoff_at = None
    audit.record(session, actor, "video.reviewer_signoff_cleared", "video", video.id, previous=previous,
                 reason=reason)
    return True


# ---------------------------------------------------------------- human actions
def record_decision(
    session: Session,
    video: Video,
    decision: DecisionType,
    actor: str,
    *,
    chosen_title: str | None = None,
    chosen_thumbnail: str | None = None,
    comment: str = "",
) -> ApprovalDecision:
    """Approve / reject / request changes. Applies the chosen title/thumbnail on approval."""
    if not audit.is_human(actor):
        raise InvalidTransition("approval decisions must be made by a human")
    if video.status not in (S.READY_FOR_REVIEW, S.UPLOADED_PRIVATE, S.APPROVED):
        raise InvalidTransition(f"video {video.id} is {video.status.value}; nothing to decide")
    if decision == DecisionType.APPROVED:
        if chosen_title:
            video.title = chosen_title.strip()
        if chosen_thumbnail:
            if video.thumbnail_paths and chosen_thumbnail not in video.thumbnail_paths:
                raise ValueError("chosen thumbnail is not one of the video's variants")
            video.chosen_thumbnail = chosen_thumbnail
    d = ApprovalDecision(
        video=video,
        decision=decision,
        chosen_title=chosen_title,
        chosen_thumbnail=chosen_thumbnail,
        comment=comment,
        decided_by=actor,
        decided_at=utcnow(),
    )
    session.add(d)
    target = {
        DecisionType.APPROVED: S.APPROVED,
        DecisionType.REJECTED: S.REJECTED,
        DecisionType.CHANGES_REQUESTED: S.CHANGES_REQUESTED,
    }[decision]
    if video.status != target:
        transition(session, video, target, actor, reason=comment)
    session.flush()
    return d


def confirm_copyright_check(session: Session, video: Video, actor: str, passed: bool, note: str = "") -> None:
    """A human records the result of YouTube Studio's 'Checks' (copyright) for the private upload."""
    if not audit.is_human(actor):
        raise InvalidTransition("copyright check result must be confirmed by a human")
    if not video.youtube_video_id:
        raise InvalidTransition("upload the video privately to YouTube first so the copyright check can run")
    video.copyright_check_passed = passed
    video.copyright_checked_by = actor
    video.copyright_checked_at = utcnow()
    # The YouTube id is recorded so the guardrail can tell which upload this result belongs to.
    audit.record(session, actor, "video.copyright_check", "video", video.id, passed=passed, note=note,
                 youtube_video_id=video.youtube_video_id)


def reviewer_signoff(session: Session, video: Video, actor: str, note: str = "") -> None:
    """Health-content reviewer sign-off (a qualified human)."""
    if not audit.is_human(actor):
        raise InvalidTransition("reviewer sign-off must be a human")
    if video.status not in SIGNOFF_STATES:
        raise InvalidTransition(
            f"video {video.id} is {video.status.value}; the reviewer signs off before approval "
            "(request changes first to review a new version)"
        )
    video.reviewer_signoff_by = actor
    video.reviewer_signoff_at = utcnow()
    audit.record(session, actor, "video.reviewer_signoff", "video", video.id, note=note)


def mark_published(session: Session, video: Video, actor: str, when: datetime | None = None) -> None:
    video.published_at = when or utcnow()
    transition(session, video, S.PUBLISHED, actor)
