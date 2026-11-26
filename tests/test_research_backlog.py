"""Weekly backlog: collector -> ScriptedLLM -> competition -> scoring -> Topic rows (idempotent per ISO week)."""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import select
from test_research_fakes import NOW, FakePublicSource, make_cfg, vid

from ytagent.db.models import AuditLog, PlaybookVersion, RiskLevel, Topic, TopicOrigin, TopicStatus
from ytagent.llm import ScriptedLLM
from ytagent.research.backlog import (
    LLM_PURPOSE,
    build_weekly_backlog,
    iso_week_label,
    normalize_title,
    week_topics,
)
from ytagent.research.scoring import UNKNOWN_COMPETITION, WAR_SCORE_MULTIPLIER
from ytagent.research.signals import SRC_NEWS, SRC_REDDIT, SRC_YT_OUTLIER, Collector, TrendSignal


class StaticSource:
    name = "static"

    def __init__(self, signals, fail=False):
        self.signals, self.fail = signals, fail

    def collect(self, cfg, now, warn):
        if self.fail:
            raise RuntimeError("down")
        return list(self.signals)


SIGNALS = [
    TrendSignal(source=SRC_YT_OUTLIER, title="I let an AI agent run my week", url="https://www.youtube.com/watch?v=aaaaaaaaaaa",
                metric=12.0, metric_name="yt_outlier_ratio", published_at=NOW - timedelta(days=3),
                extra={"views": 1_200_000, "subscribers": 100_000}),
    TrendSignal(source=SRC_NEWS, title="Lab releases open-weights reasoning model", url="https://news.example/1",
                metric=1.0, metric_name="news_article", published_at=NOW - timedelta(days=1)),
    TrendSignal(source=SRC_REDDIT, title="Military drones now use onboard LLMs", url="https://reddit.example/2",
                metric=3000, metric_name="reddit_score", published_at=NOW - timedelta(days=2)),
    TrendSignal(source=SRC_REDDIT, title="Can an AI diet coach replace a doctor?", url="https://reddit.example/3",
                metric=800, metric_name="reddit_score", published_at=NOW - timedelta(days=2)),
]


def _topic(title, idx, **kw):
    d = dict(title=title, category="ai_tools", angle="Hands-on test with real tasks.",
             hook="I gave an AI agent my calendar for a week. Here's what broke.",
             title_options=[f"{title}: tested", f"{title} (honest review)", f"What {title} can't do"],
             evergreen=0.6, fit=0.9, risk_notes="", signal_indexes=idx, search_query=title)
    d.update(kw)
    return d


DRAFT = {"topics": [
    _topic("AI agents for scheduling", [0, 1]),
    _topic("Open-weights reasoning models explained", [1], category="LLM_NEWS", evergreen=0.8),
    _topic("How militaries use AI drones", [2], risk_notes="war topic; limited ads"),
    _topic("Should you trust an AI diet coach", [3, 99]),  # 99 is out of range -> ignored
]}


@pytest.fixture
def cfg():
    return make_cfg()


def _fake_public():
    crowded = [vid(f"c{i:010d}", channel_id=f"UCc{i}", subs=5_000_000) for i in range(25)]
    return FakePublicSource(search={"AI agents for scheduling": [vid("x0000000001", channel_id="UCs", subs=2_000)],
                                    "How militaries use AI drones": crowded})


def test_iso_week_and_normalize():
    assert iso_week_label(NOW) == "2026-W48"
    assert normalize_title("  AI Agents: for Scheduling!! ") == normalize_title("ai agents for scheduling")
    assert normalize_title("Café") == "cafe"


def test_build_backlog_persists_ranked_topics(session, channel, cfg):
    llm = ScriptedLLM({LLM_PURPOSE: DRAFT})
    public = _fake_public()
    res = build_weekly_backlog(session, cfg, channel, Collector([StaticSource(SIGNALS)]), public, llm, now=NOW)

    assert res.iso_week == "2026-W48" and res.signal_count == 4 and len(res.topics) == 4
    scores = [t.score for t in res.topics]
    assert scores == sorted(scores, reverse=True)
    rows = session.scalars(select(Topic)).all()
    assert len(rows) == 4 and all(t.status == TopicStatus.BACKLOG and t.iso_week == "2026-W48" for t in rows)

    by_title = {t.title: t for t in res.topics}
    sched = by_title["AI agents for scheduling"]
    assert sched.origin == TopicOrigin.OUTLIER  # supported by an outlier video
    assert sched.origin_ref == "https://www.youtube.com/watch?v=aaaaaaaaaaa"
    assert sched.signals["competition"]["recent_videos"] == 1
    assert sched.competition < 0.1 and sched.demand > 0
    assert sched.ad_value == pytest.approx(0.85) and len(sched.title_options) == 3
    assert [s["source"] for s in sched.signals["supporting"]] == [SRC_YT_OUTLIER, SRC_NEWS]

    news = by_title["Open-weights reasoning models explained"]
    assert news.origin == TopicOrigin.TREND and news.category == "llm_news"  # normalised to configured label
    assert news.competition == pytest.approx(0.0)  # no results for that query

    war = by_title["How militaries use AI drones"]
    assert war.risk_level in (RiskLevel.MEDIUM, RiskLevel.HIGH)
    assert "war" in war.signals["risk_categories"] and "limited or no ads" in war.risk_notes
    assert "research note: war topic" in war.risk_notes
    assert war.competition > 0.9  # 25 recent videos from 5M-subscriber channels

    diet = by_title["Should you trust an AI diet coach"]
    assert diet.signals["needs_qualified_reviewer"] is True and "qualified reviewer" in diet.risk_notes
    assert len(diet.signals["supporting"]) == 1  # bad index ignored

    # prompts: persona and channel categories reach the LLM
    call = llm.calls[0]
    assert "calm hands-on engineer" in call["system"] and "ai_tools" in call["system"]
    assert "[0] youtube_outlier" in call["prompt"] and "2026-W48" in call["prompt"]

    actions = [a.action for a in session.scalars(select(AuditLog))]
    assert actions.count("topic.created") == 4 and "backlog.built" in actions
    assert all(a.actor == "agent:research" for a in session.scalars(select(AuditLog)))


def test_war_topic_is_down_weighted_vs_identical_peace_topic(session, channel, cfg):
    draft = {"topics": [
        _topic("AI drones in the war", [0], search_query="q1"),
        _topic("AI drones in farming", [0], search_query="q1"),
    ]}
    res = build_weekly_backlog(session, cfg, channel, Collector([StaticSource(SIGNALS)]), FakePublicSource(),
                               ScriptedLLM({LLM_PURPOSE: draft}), now=NOW)
    by = {t.title: t for t in res.topics}
    assert by["AI drones in the war"].score == pytest.approx(by["AI drones in farming"].score * WAR_SCORE_MULTIPLIER,
                                                             abs=1e-3)
    assert res.topics[0].title == "AI drones in farming"  # still listed, just ranked lower


def test_idempotent_within_week(session, channel, cfg):
    collector = Collector([StaticSource(SIGNALS)])
    first = build_weekly_backlog(session, cfg, channel, collector, None, ScriptedLLM({LLM_PURPOSE: DRAFT}), now=NOW)
    assert len(first.topics) == 4
    # same week, slightly different casing/punctuation from the LLM
    again = {"topics": [dict(t, title=t["title"].upper() + "!") for t in DRAFT["topics"]]
             + [_topic("Brand new topic", [1])]}
    llm2 = ScriptedLLM({LLM_PURPOSE: again})
    second = build_weekly_backlog(session, cfg, channel, collector, None, llm2, now=NOW + timedelta(days=2))
    assert [t.title for t in second.topics] == ["Brand new topic"]
    assert len(second.skipped_duplicates) == 4
    assert "AI agents for scheduling" in llm2.calls[0]["prompt"]  # existing titles passed to the LLM
    assert len(week_topics(session, channel, "2026-W48")) == 5

    # a new week starts fresh
    third = build_weekly_backlog(session, cfg, channel, collector, None, ScriptedLLM({LLM_PURPOSE: DRAFT}),
                                 now=NOW + timedelta(days=7))
    assert third.iso_week == "2026-W49" and len(third.topics) == 4


def test_duplicates_inside_one_llm_answer(session, channel, cfg):
    draft = {"topics": [_topic("Same topic", [0]), _topic("same   TOPIC.", [1])]}
    res = build_weekly_backlog(session, cfg, channel, Collector([StaticSource(SIGNALS)]), None,
                               ScriptedLLM({LLM_PURPOSE: draft}), now=NOW)
    assert len(res.topics) == 1 and res.skipped_duplicates == ["same   TOPIC."]


def test_no_public_source_marks_competition_unknown(session, channel, cfg):
    res = build_weekly_backlog(session, cfg, channel, Collector([StaticSource(SIGNALS)]), None,
                               ScriptedLLM({LLM_PURPOSE: DRAFT}), now=NOW)
    assert all(t.competition == UNKNOWN_COMPETITION for t in res.topics)
    assert all("competition not measured" in t.signals["notes"] for t in res.topics)
    assert any("no public data source" in w for w in res.warnings)


def test_competition_failure_is_warning(session, channel, cfg):
    public = FakePublicSource(fail_search={"AI agents for scheduling"})
    res = build_weekly_backlog(session, cfg, channel, Collector([StaticSource(SIGNALS)]), public,
                               ScriptedLLM({LLM_PURPOSE: DRAFT}), now=NOW)
    assert len(res.topics) == 4
    assert any("competition for 'AI agents for scheduling'" in w for w in res.warnings)


def test_max_topics_cap(session, channel, cfg):
    res = build_weekly_backlog(session, cfg, channel, Collector([StaticSource(SIGNALS)]), None,
                               ScriptedLLM({LLM_PURPOSE: DRAFT}), now=NOW, max_topics=2)
    assert len(res.topics) == 2 and any("dropped" in w for w in res.warnings)
    res2 = build_weekly_backlog(session, cfg, channel, Collector([StaticSource(SIGNALS)]), None,
                                ScriptedLLM({LLM_PURPOSE: {"topics": [_topic("Another", [0])]}}), now=NOW, max_topics=2)
    assert res2.topics == []


def test_no_signals_skips_llm(session, channel, cfg):
    llm = ScriptedLLM({})
    res = build_weekly_backlog(session, cfg, channel, Collector([StaticSource([], fail=True)]), None, llm, now=NOW)
    assert res.topics == [] and llm.calls == []
    assert any("no trend signals" in w for w in res.warnings) and any("static: failed" in w for w in res.warnings)


def test_low_ad_value_marked_not_hidden(session, channel):
    cfg = make_cfg(relative_ad_value=0.2)
    res = build_weekly_backlog(session, cfg, channel, Collector([StaticSource(SIGNALS)]), None,
                               ScriptedLLM({LLM_PURPOSE: DRAFT}), now=NOW)
    assert len(res.topics) == 4 and all("low ad value" in t.risk_notes for t in res.topics)


def test_playbook_in_system_prompt(session, channel, cfg):
    session.add_all([
        PlaybookVersion(channel_id=channel.id, version=1, content="old advice"),
        PlaybookVersion(channel_id=channel.id, version=2, content="Hooks that name a concrete number win."),
    ])
    session.flush()
    llm = ScriptedLLM({LLM_PURPOSE: DRAFT})
    build_weekly_backlog(session, cfg, channel, Collector([StaticSource(SIGNALS)]), None, llm, now=NOW)
    system = llm.calls[0]["system"]
    assert "Hooks that name a concrete number win." in system and "version 2" in system
    assert "old advice" not in system
    assert "No clickbait" in system


def test_channel_mismatch_rejected(session, channel):
    with pytest.raises(ValueError):
        build_weekly_backlog(session, make_cfg(key="space"), channel, Collector([]), None, ScriptedLLM(), now=NOW)


def test_llm_titles_with_angle_brackets_are_cleaned(session, channel, cfg):
    t = _topic("Bracket test", [0], title_options=["<b>One</b>", "Two", "Three", "Four", "Five", "Six"])
    res = build_weekly_backlog(session, cfg, channel, Collector([StaticSource(SIGNALS)]), None,
                               ScriptedLLM({LLM_PURPOSE: {"topics": [t]}}), now=NOW)
    opts = res.topics[0].title_options
    assert len(opts) == 5 and all("<" not in o and ">" not in o for o in opts)
