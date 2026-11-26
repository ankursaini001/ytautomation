"""Paste-a-URL analysis: URL parsing, metrics, LLM brief, clipping eligibility and save_as_topic."""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import select
from test_research_fakes import NOW, FakePublicSource, make_cfg, vid

from ytagent.db.models import (
    AuditLog,
    Channel,
    PermissionRecord,
    PermissionType,
    RiskLevel,
    Topic,
    TopicOrigin,
)
from ytagent.llm import ScriptedLLM
from ytagent.research.url_analyzer import (
    ANALYSE_ONLY_NOTE,
    LLM_PURPOSE,
    InvalidYouTubeURL,
    VideoNotFound,
    analyze_url,
    parse_youtube_url,
    save_as_topic,
)

VID = "dQw4w9WgXcQ"


# ---------------------------------------------------------------- parsing
@pytest.mark.parametrize("url", [
    f"https://www.youtube.com/watch?v={VID}",
    f"https://youtube.com/watch?v={VID}&t=42s&list=PL123",
    f"https://www.youtube.com/watch?feature=share&v={VID}",
    f"http://m.youtube.com/watch?v={VID}",
    f"https://youtu.be/{VID}",
    f"https://youtu.be/{VID}?si=abc&t=10",
    f"https://www.youtube.com/shorts/{VID}",
    f"https://youtube.com/shorts/{VID}?feature=share",
    f"https://www.youtube.com/live/{VID}",
    f"https://www.youtube.com/embed/{VID}",
    f"https://www.youtube-nocookie.com/embed/{VID}",
    f"https://music.youtube.com/watch?v={VID}",
    f"youtube.com/watch?v={VID}",
    f"youtu.be/{VID}",
    f"  https://WWW.YOUTUBE.COM/watch?v={VID}  ",
])
def test_parse_youtube_url_forms(url):
    assert parse_youtube_url(url) == VID


@pytest.mark.parametrize("url", [
    "",
    "https://vimeo.com/123456",
    f"https://notyoutube.com/watch?v={VID}",
    f"https://youtube.com.evil.example/watch?v={VID}",
    f"https://evil.example/?u=https://youtube.com/watch?v={VID}",
    "https://www.youtube.com/watch?v=short",
    "https://www.youtube.com/channel/UC1234567890",
    "https://www.youtube.com/@somecreator",
    "https://youtu.be/",
    f"ftp://youtube.com/watch?v={VID}",
])
def test_parse_rejects_non_youtube(url):
    with pytest.raises(InvalidYouTubeURL):
        parse_youtube_url(url)


# ---------------------------------------------------------------- analysis
INSIGHT = {
    "comment_themes": ["asks for a part 2", "wants code examples"],
    "why_it_performs": {"packaging": "Concrete promise in title", "hook": "Shows result first",
                        "timing": "Posted the day a model launched", "audience": "Developers",
                        "summary": "A clear promise delivered fast."},
    "brief": {"working_title": "What AI agents still can't do (tested)", "angle": "Focus on failure cases",
              "differentiation": "Tests failure modes instead of a hype demo",
              "title_options": ["What AI Agents Still Can't Do", "I Tested 5 AI Agents: Where They Fail",
                                "AI Agents: The Honest Limits"],
              "hook": "Three of five agents failed the same simple task.",
              "outline": ["Setup", "Task 1", "Task 2", "Failures", "What works"],
              "claims_to_verify": ["Benchmark scores quoted in the source video"],
              "suggested_sources": ["Vendor documentation", "Published benchmark paper"]},
    "risk_notes": "",
}


def _fake(channel_id="UC_other", subs=50_000, views=1_000_000, comments=None, **kw):
    v = vid(VID, title="I tested 5 AI agents", channel_id=channel_id, views=views,
            published_at=NOW - timedelta(days=5), channel_title="Creator", duration_s=720)
    return FakePublicSource(details=[v], subscribers={channel_id: subs},
                            comments={VID: comments if comments is not None else ["part 2 please", "code?"]}, **kw)


def test_analyze_url_metrics_and_brief(session):
    llm = ScriptedLLM({LLM_PURPOSE: INSIGHT})
    a = analyze_url(session, f"https://youtu.be/{VID}", _fake(), llm, now=NOW)
    assert a.video_id == VID and a.subscribers == 50_000
    assert a.views_per_day == pytest.approx(200_000)
    assert a.outlier_ratio == pytest.approx(20.0)
    assert a.age_days == pytest.approx(5.0)
    assert a.comments_sampled == 2
    assert a.insight.brief.working_title.startswith("What AI agents")
    assert a.insight.why_it_performs.timing
    assert a.clipping_eligible is False and a.clipping_reason == ANALYSE_ONLY_NOTE
    assert "not" in a.clipping_reason.lower() and "download" in a.clipping_reason.lower()
    assert a.risk_level == RiskLevel.LOW

    call = llm.calls[0]
    assert '"views_per_day": 200000.0' in call["prompt"] and "part 2 please" in call["prompt"]
    assert "never recommend downloading" in call["system"]
    d = a.to_dict()
    assert d["metrics"]["outlier_ratio"] == 20.0 and d["canonical_url"] == f"https://www.youtube.com/watch?v={VID}"
    md = a.brief_markdown()
    assert "## Outline" in md and "1. Setup" in md and "analysed, not downloaded" in md
    assert session.scalars(select(AuditLog).where(AuditLog.action == "url.analyzed")).one().entity_id == VID


def test_analyze_url_with_channel_cfg_uses_persona(session, channel):
    llm = ScriptedLLM({LLM_PURPOSE: INSIGHT})
    analyze_url(session, f"https://www.youtube.com/watch?v={VID}", _fake(), llm, channel_cfg=make_cfg(), now=NOW)
    assert "calm hands-on engineer" in llm.calls[0]["system"]


def test_comments_unavailable_and_hidden_subs_are_warnings(session):
    fake = _fake(subs=None, fail_comments=True)
    a = analyze_url(session, f"https://youtu.be/{VID}", fake, ScriptedLLM({LLM_PURPOSE: INSIGHT}), now=NOW)
    assert a.outlier_ratio is None and a.comments_sampled == 0
    assert any("comments unavailable" in w for w in a.warnings)
    assert any("subscriber" in w for w in a.warnings)


def test_video_not_found(session):
    with pytest.raises(VideoNotFound):
        analyze_url(session, "https://youtu.be/AAAAAAAAAAA", _fake(), ScriptedLLM({LLM_PURPOSE: INSIGHT}), now=NOW)


def test_invalid_url_raises_before_api_calls(session):
    fake = _fake()
    with pytest.raises(InvalidYouTubeURL):
        analyze_url(session, "https://vimeo.com/1", fake, ScriptedLLM(), now=NOW)
    assert fake.calls == []


# ---------------------------------------------------------------- clipping eligibility
def test_own_video_via_channel_table_is_clipping_eligible(session, channel):
    # conftest channel has youtube_channel_id="UC_test"
    a = analyze_url(session, f"https://youtu.be/{VID}", _fake(channel_id="UC_test"),
                    ScriptedLLM({LLM_PURPOSE: INSIGHT}), now=NOW)
    assert a.clipping_eligible and "own video" in a.clipping_reason and a.own_channel_key == "ai_tech"


def test_own_video_via_channel_configs(session):
    cfg = make_cfg(key="space", youtube_channel_id="UC_space")
    a = analyze_url(session, f"https://youtu.be/{VID}", _fake(channel_id="UC_space"),
                    ScriptedLLM({LLM_PURPOSE: INSIGHT}), channel_configs=[cfg], now=NOW)
    assert a.clipping_eligible and a.own_channel_key == "space"


def test_permission_record_makes_eligible(session):
    rec = PermissionRecord(source_url=f"https://www.youtube.com/watch?v={VID}&t=3", source_owner="Creator",
                           permission_type=PermissionType.WRITTEN, evidence="email 2026-11-01")
    session.add(rec)
    session.flush()
    a = analyze_url(session, f"https://youtu.be/{VID}", _fake(), ScriptedLLM({LLM_PURPOSE: INSIGHT}), now=NOW)
    assert a.clipping_eligible and a.permission_record_id == rec.id
    assert "permission on record" in a.clipping_reason and "written" in a.clipping_reason


def test_expired_or_unrelated_permission_not_eligible(session):
    session.add_all([
        PermissionRecord(source_url=f"https://youtu.be/{VID}", permission_type=PermissionType.CLIPPING_PROGRAM,
                         expires_at=NOW - timedelta(days=1)),
        # contains the id as a substring of another URL but doesn't point at this video
        PermissionRecord(source_url=f"https://example.com/notes/{VID}", permission_type=PermissionType.WRITTEN),
    ])
    session.flush()
    a = analyze_url(session, f"https://youtu.be/{VID}", _fake(), ScriptedLLM({LLM_PURPOSE: INSIGHT}), now=NOW)
    assert not a.clipping_eligible and a.clipping_reason == ANALYSE_ONLY_NOTE


# ---------------------------------------------------------------- save_as_topic
def test_save_as_topic_and_idempotent(session, channel):
    cfg = make_cfg()
    a = analyze_url(session, f"https://youtu.be/{VID}", _fake(), ScriptedLLM({LLM_PURPOSE: INSIGHT}),
                    channel_cfg=cfg, now=NOW)
    t = save_as_topic(session, a, channel, cfg)
    assert t.id and t.origin == TopicOrigin.URL and t.origin_ref == f"https://www.youtube.com/watch?v={VID}"
    assert t.title == "What AI agents still can't do (tested)" and len(t.title_options) == 3
    assert t.iso_week == "2026-W48" and t.brief.startswith("# What AI agents")
    assert t.signals["url_analysis"]["clipping_eligible"] is False
    assert 0 < t.score <= 1 and t.demand > 0 and t.ad_value == pytest.approx(0.85)
    again = save_as_topic(session, a, channel, cfg)
    assert again.id == t.id and session.scalars(select(Topic)).all() == [t]
    assert session.scalars(select(AuditLog).where(AuditLog.action == "topic.created")).one().entity_id == str(t.id)


def test_risky_url_topic_is_marked(session):
    ch = Channel(key="news", name="News", niche="news")
    session.add(ch)
    session.flush()
    insight = dict(INSIGHT, risk_notes="war footage; limited ads")
    insight["brief"] = dict(INSIGHT["brief"], working_title="How drone warfare changed the front line",
                            angle="Analysis of military drone tactics")
    a = analyze_url(session, f"https://youtu.be/{VID}", _fake(), ScriptedLLM({LLM_PURPOSE: insight}), now=NOW)
    assert a.risk_level == RiskLevel.MEDIUM and "war/conflict" in a.risk_notes and "analysis note" in a.risk_notes
    t = save_as_topic(session, a, ch)
    assert "war" in t.signals["risk_categories"] and "war/conflict" in t.risk_notes
    assert t.risk_level == RiskLevel.MEDIUM
