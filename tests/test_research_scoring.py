"""Topic scoring, risk detection (war down-weighting, health reviewer flag) and demand/competition helpers."""

from __future__ import annotations

from datetime import timedelta

import pytest
from test_research_fakes import NOW, make_cfg, vid

from ytagent.db.models import RiskLevel
from ytagent.guardrails import PROTECTED_SETTINGS
from ytagent.research.scoring import (
    WAR_SCORE_MULTIPLIER,
    TopicWeights,
    ad_value_note,
    assess_risk,
    competition_from_search,
    demand_from_signals,
    detect_risk,
    score_topic,
)
from ytagent.research.signals import TrendSignal


# ---------------------------------------------------------------- weights / score
def test_default_weights():
    w = TopicWeights()
    assert (w.demand, w.competition, w.ad_value, w.evergreen, w.fit) == (0.30, 0.20, 0.20, 0.15, 0.15)
    assert w.total() == pytest.approx(1.0)


def test_weights_are_not_protected():
    assert not any("weight" in s for s in PROTECTED_SETTINGS)


def test_weights_validation_and_roundtrip():
    with pytest.raises(ValueError):
        TopicWeights(demand=-0.1)
    with pytest.raises(ValueError):
        TopicWeights(0, 0, 0, 0, 0)
    w = TopicWeights.from_dict({"demand": 0.6, "unknown": 9})
    assert w.demand == 0.6 and w.fit == 0.15
    assert TopicWeights.from_dict(w.to_dict()) == w
    assert w.normalized().total() == pytest.approx(1.0)


def test_score_weighted_sum_with_competition_inverted():
    s = score_topic(demand=1.0, competition=0.0, ad_value=1.0, evergreen=1.0, fit=1.0)
    assert s == pytest.approx(1.0)
    assert score_topic(0, 1, 0, 0, 0) == pytest.approx(0.0)
    s = score_topic(demand=0.5, competition=0.25, ad_value=0.8, evergreen=0.4, fit=0.9)
    expected = 0.30 * 0.5 + 0.20 * 0.75 + 0.20 * 0.8 + 0.15 * 0.4 + 0.15 * 0.9
    assert s == pytest.approx(expected, abs=1e-4)


def test_more_competition_lowers_score():
    low = score_topic(0.5, 0.1, 0.5, 0.5, 0.5)
    high = score_topic(0.5, 0.9, 0.5, 0.5, 0.5)
    assert low > high


def test_score_clamps_inputs():
    assert score_topic(5, -3, 2, 9, 1) == pytest.approx(1.0)


def test_custom_weights_are_normalised():
    w = TopicWeights(demand=2, competition=0, ad_value=0, evergreen=0, fit=0)
    assert score_topic(0.7, 0.5, 0.1, 0.1, 0.1, w) == pytest.approx(0.7)


def test_war_topics_multiplied_by_half():
    base = score_topic(0.8, 0.3, 0.7, 0.6, 0.8)
    risk = assess_risk("How the war in the region changed drone warfare")
    assert risk.is_war
    assert score_topic(0.8, 0.3, 0.7, 0.6, 0.8, risk=risk) == pytest.approx(base * WAR_SCORE_MULTIPLIER, abs=1e-4)
    assert score_topic(0.8, 0.3, 0.7, 0.6, 0.8, is_war=True) == pytest.approx(base * 0.5, abs=1e-4)


# ---------------------------------------------------------------- risk
@pytest.mark.parametrize("text,category,level", [
    ("This supplement lowers blood pressure", "health", RiskLevel.MEDIUM),
    ("Miracle diet cures diabetes in 7 days", "health", RiskLevel.HIGH),
    ("Missile strikes and troops at the frontline explained", "war", RiskLevel.MEDIUM),
    ("Best learning apps for kids", "children", RiskLevel.MEDIUM),
    ("How the election ballots are counted", "elections", RiskLevel.MEDIUM),
    ("The massacre that shocked the city", "graphic_violence", RiskLevel.HIGH),
])
def test_detect_risk_categories(text, category, level):
    a = assess_risk(text)
    assert category in a.categories and a.level == level
    lvl, notes = detect_risk(text)
    assert lvl == level and notes


@pytest.mark.parametrize("text", [
    "The console wars are back: new GPU benchmark",
    "Star Wars VFX made with AI",
    "Best graphics cards for local LLMs",
    "Software warranty explained",
    "How AI agents actually work",
])
def test_no_false_positives(text):
    level, notes = detect_risk(text)
    assert level == RiskLevel.LOW and notes == ""


def test_health_needs_qualified_reviewer():
    a = assess_risk("New vaccine research explained")
    assert a.needs_qualified_reviewer and "qualified reviewer" in a.notes_text()


def test_channel_flags_add_risk():
    health_cfg = make_cfg(key="health", health_niche=True)
    a = assess_risk("Why sleep matters", health_cfg)
    assert a.is_health and a.level == RiskLevel.MEDIUM
    war_cfg = make_cfg(key="hist", war_niche=True)
    assert assess_risk("A quiet history topic", war_cfg).is_war


def test_kids_channel_replaces_kids_warning():
    kids_cfg = make_cfg(key="kids", made_for_kids=True)
    a = assess_risk("Counting songs for kids", kids_cfg)
    assert "children" in a.categories
    assert "kids channel" in a.notes_text() and "kids channel only" not in a.notes_text()


def test_multiple_categories_take_max_level():
    a = assess_risk("Graphic footage of the war shooting")
    assert {"war", "graphic_violence"} <= a.categories and a.level == RiskLevel.HIGH


def test_ad_value_note():
    assert ad_value_note(0.2) and "low ad value" in ad_value_note(0.2)
    assert ad_value_note(0.8) is None


# ---------------------------------------------------------------- demand
def _sig(source, metric, name, age_days=1.0, **extra):
    return TrendSignal(source=source, title="t", url=None, metric=metric, metric_name=name,
                       published_at=NOW - timedelta(days=age_days), extra=extra)


def test_demand_empty_and_bounds():
    assert demand_from_signals([]) == 0.0
    strong = [_sig("youtube_outlier", 100, "yt_outlier_ratio"), _sig("reddit", 50_000, "reddit_score"),
              _sig("wikipedia", 30, "wiki_spike_ratio")]
    d = demand_from_signals(strong, NOW)
    assert 0.9 <= d <= 1.0


def test_demand_rewards_more_sources_and_stronger_metrics():
    one = demand_from_signals([_sig("reddit", 500, "reddit_score")], NOW)
    two = demand_from_signals([_sig("reddit", 500, "reddit_score"), _sig("wikipedia", 4, "wiki_spike_ratio")], NOW)
    assert two > one
    weak = demand_from_signals([_sig("youtube_outlier", 3.2, "yt_outlier_ratio")], NOW)
    strong = demand_from_signals([_sig("youtube_outlier", 25, "yt_outlier_ratio")], NOW)
    assert strong > weak


def test_demand_news_coverage_breadth_and_decay():
    one = demand_from_signals([_sig("google_news", 1, "news_article")], NOW)
    five = demand_from_signals([_sig("google_news", 1, "news_article") for _ in range(5)], NOW)
    assert five > one
    fresh = demand_from_signals([_sig("reddit", 2000, "reddit_score", age_days=0)], NOW)
    stale = demand_from_signals([_sig("reddit", 2000, "reddit_score", age_days=28)], NOW)
    assert stale == pytest.approx(fresh / 4, rel=0.01)


# ---------------------------------------------------------------- competition
def test_competition_empty_is_zero():
    assert competition_from_search([]) == 0.0


def test_competition_volume_and_channel_size():
    small = [vid(f"s{i:010d}", channel_id=f"UC{i}", subs=1_000) for i in range(5)]
    big = [vid(f"b{i:010d}", channel_id=f"UB{i}", subs=10_000_000) for i in range(25)]
    c_small = competition_from_search(small)
    c_big = competition_from_search(big)
    assert c_small == pytest.approx(0.5 * 5 / 25 + 0.0)
    assert c_big == pytest.approx(1.0)
    assert 0 <= c_small < c_big <= 1


def test_competition_uses_subscriber_map_and_volume_only_fallback():
    res = [vid(f"x{i:010d}", channel_id="UC_a") for i in range(10)]
    assert competition_from_search(res) == pytest.approx(10 / 25)  # no subscriber data
    with_map = competition_from_search(res, {"UC_a": 100_000})
    assert with_map == pytest.approx(0.5 * 0.4 + 0.5 * 0.5)  # median 100k -> 0.5 on 1k..10M log scale
