from datetime import datetime, timedelta

import pytest

from ytagent import audit
from ytagent.db.models import (
    CitationKind,
    DecisionType,
    PermissionRecord,
    PermissionType,
    Platform,
    PublishJob,
    PublishStatus,
    SourceCitation,
    VideoFormat,
    VideoStatus,
)
from ytagent.guardrails import (
    GuardrailViolation,
    ProtectedSettingError,
    assert_actor_may_modify,
    assert_publishable,
    check_content,
    check_publishable,
    effective_caps,
)
from ytagent.pipeline.states import (
    InvalidTransition,
    confirm_copyright_check,
    record_decision,
    reviewer_signoff,
    transition,
)

ME = audit.human("owner")
BOT = audit.agent("publisher")


def codes(vs):
    return {v.code for v in vs}


def approve(session, v):
    transition(session, v, VideoStatus.READY_FOR_REVIEW, BOT)
    record_decision(session, v, DecisionType.APPROVED, ME)


def test_clean_video_passes_after_approval_and_copyright(session, make_video):
    v = make_video()
    approve(session, v)
    v.youtube_video_id = "abc123"
    confirm_copyright_check(session, v, ME, passed=True)
    assert check_publishable(session, v, Platform.YOUTUBE, datetime(2026, 12, 1, 20)) == []


def test_unapproved_and_unchecked_blocked(session, make_video):
    v = make_video()
    c = codes(check_publishable(session, v, Platform.YOUTUBE))
    assert {"approval_missing", "copyright_check_pending"} <= c


def test_private_upload_allowed_before_copyright_check(session, make_video):
    v = make_video()
    approve(session, v)
    assert check_publishable(session, v, Platform.YOUTUBE, require_copyright_check=False) == []


def test_agent_cannot_approve(session, make_video):
    v = make_video()
    transition(session, v, VideoStatus.READY_FOR_REVIEW, BOT)
    with pytest.raises(InvalidTransition):
        record_decision(session, v, DecisionType.APPROVED, BOT)
    with pytest.raises(InvalidTransition):
        transition(session, v, VideoStatus.APPROVED, BOT)


def test_undecided_disclosure_and_mfk_block_review(session, make_video):
    v = make_video(contains_synthetic_media=None, made_for_kids=None)
    with pytest.raises(GuardrailViolation) as e:
        transition(session, v, VideoStatus.READY_FOR_REVIEW, BOT)
    assert {"disclosure_undecided", "mfk_undecided"} <= codes(e.value.violations)


def test_kids_rules(session, make_video, channel):
    v = make_video(made_for_kids=True)
    assert "kids_on_general_channel" in codes(check_content(v))
    channel.made_for_kids = True
    v2 = make_video(made_for_kids=False)
    assert "mfk_mismatch" in codes(check_content(v2))


def test_health_needs_authority_source_and_signoff(session, make_video):
    v = make_video(is_health=True)
    assert {"health_sources_missing", "health_review_missing"} <= codes(check_content(v))
    url = "https://www.who.int/news-room/fact-sheets/detail/physical-activity"
    v.citations.append(SourceCitation(url=url, publisher="WHO", kind=CitationKind.HEALTH_AUTHORITY))
    reviewer_signoff(session, v, audit.human("dr_reviewer"))
    assert "sources_not_in_description" in codes(check_content(v))
    v.description += f"\nSources: {url}"
    assert check_content(v) == []


def test_war_rules(session, make_video):
    v = make_video(is_war=True, contains_synthetic_media=True)
    c = codes(check_content(v))
    assert {"war_sources_missing", "war_synthetic_media"} <= c
    v.contains_synthetic_media = False
    for pub in ("Reuters", "AP"):
        v.citations.append(SourceCitation(url=f"https://{pub.lower()}.example/x", publisher=pub, kind=CitationKind.NEWS))
    v.description += "\nhttps://reuters.example/x"
    assert check_content(v) == []


def test_third_party_media_needs_permission(session, make_video):
    v = make_video(uses_third_party_media=True)
    assert "permission_missing" in codes(check_content(v))
    v.permissions.append(PermissionRecord(source_url="https://x/clip", permission_type=PermissionType.CC_BY))
    assert "attribution_missing" in codes(check_content(v))
    v.permissions[0].attribution_text = "Clip by X, CC BY 4.0"
    assert check_content(v) == []


def test_daily_cap_uses_channel_local_day(session, make_video):
    when = datetime(2026, 12, 2, 1, 0)  # 01:00 UTC = 20:00 previous day in New York
    for i in range(1):
        other = make_video(title=f"other {i}", status=VideoStatus.SCHEDULED)
        session.add(PublishJob(video=other, platform=Platform.YOUTUBE, status=PublishStatus.SCHEDULED,
                               scheduled_for=datetime(2026, 12, 1, 18, 0)))
    v = make_video()
    approve(session, v)
    v.youtube_video_id = "vid"
    confirm_copyright_check(session, v, ME, passed=True)
    session.flush()
    assert "daily_cap_reached" in codes(check_publishable(session, v, Platform.YOUTUBE, when))
    assert check_publishable(session, v, Platform.YOUTUBE, when + timedelta(days=1)) == []
    # Shorts have their own cap
    s = make_video(format=VideoFormat.SHORT, title="a short")
    approve(session, s)
    s.youtube_video_id = "short1"
    confirm_copyright_check(session, s, ME, passed=True)
    assert check_publishable(session, s, Platform.YOUTUBE, when) == []


def test_caps_clamped_to_ceiling(channel):
    channel.cap_long_per_day, channel.cap_shorts_per_day = 50, 99
    assert effective_caps(channel) == (4, 8)


def test_protected_settings():
    with pytest.raises(ProtectedSettingError):
        assert_actor_may_modify(audit.agent("growth"), "caps.shorts_per_day")
    assert_actor_may_modify(ME, "caps.shorts_per_day")
    assert_actor_may_modify(audit.agent("growth"), "playbook")


def test_copyright_confirm_requires_private_upload(session, make_video):
    v = make_video()
    with pytest.raises(InvalidTransition):
        confirm_copyright_check(session, v, ME, passed=True)


def test_scheduling_requires_copyright(session, make_video):
    v = make_video()
    approve(session, v)
    transition(session, v, VideoStatus.UPLOADING, BOT)
    transition(session, v, VideoStatus.UPLOADED_PRIVATE, BOT)
    with pytest.raises(GuardrailViolation):
        transition(session, v, VideoStatus.SCHEDULED, BOT)
    with pytest.raises(GuardrailViolation):
        assert_publishable(session, v, Platform.FACEBOOK)
