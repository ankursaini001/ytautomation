"""Trends: niche popularity signals from public metadata, mapped to template keys; never raises."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from test_planner import kids_cfg
from test_research_fakes import FakePublicSource, vid

from ytagent.production.trends import TEMPLATE_KEYWORDS, niche_signals

NOW = datetime(2026, 11, 24, 12, 0)


def v(i: int, title: str, views: int, duration: float | None = 40.0, days_ago: int = 3, **kw):
    return vid(
        f"vid{i:08d}",
        title=title,
        views=views,
        duration_s=duration,
        published_at=NOW - timedelta(days=days_ago),
        **kw,
    )


def test_maps_titles_to_templates_weighted_by_views():
    cfg = kids_cfg()
    src = FakePublicSource(
        search={
            "kinetic sand cutting": [
                v(1, "Kinetic Sand Cutting ASMR - pink and blue", 900_000),
                v(2, "Satisfying kinetic sand", 100_000),
                v(3, "Kinetic sand 1 hour relaxing", 5_000_000, duration=3600),  # not a Short
            ],
            "slime asmr": [
                v(4, "Mixing purple slime", 300_000),
                v(5, "Rings escape: which ball wins?", 50_000),
            ],
        },
        popular={
            ("US", "24"): [
                v(6, "Bubble pop challenge #shorts", 200_000),
                v(7, "Late night talk show clip", 9_000_000),  # chart video outside the niche
                v(8, "Old bubble video", 1_000_000, days_ago=30),  # outside the 14-day window
            ]
        },
    )
    s = niche_signals(src, cfg, now=NOW)
    assert s.errors == [] and s.fetched_at == "2026-11-24T12:00:00"
    assert set(s.template_scores) == {"kinetic_sand", "slime", "bubble_pop", "circle_escape"}
    assert s.template_scores["kinetic_sand"] == pytest.approx(
        1_000_002 / sum([1_000_002, 300_001, 200_001, 50_001])
    )
    assert max(s.template_scores, key=s.template_scores.get) == "kinetic_sand"
    assert sum(s.template_scores.values()) == pytest.approx(1.0)
    assert set(s.colors[:2]) == {"pink", "blue"} and s.colors[2] == "purple"  # pink and blue tie
    assert "kinetic" in s.top_words and "the" not in s.top_words and "shorts" not in s.top_words
    assert s.example_titles[0].startswith("Kinetic Sand Cutting")
    assert all("talk show" not in t for t in s.example_titles)
    assert s.median_views == 200_000
    searched = [c for c in src.calls if c[0] == "search_recent"]
    assert {c[1] for c in searched} == {"kinetic sand cutting", "slime asmr"}
    assert all(c[2] == NOW - timedelta(days=14) for c in searched)
    assert ("most_popular", "US", "24") in src.calls
    # metadata only, no downloads
    assert not any(c[0] in ("video_details", "top_comments") for c in src.calls)


def test_errors_are_collected_never_raised():
    cfg = kids_cfg()
    src = FakePublicSource(search={"slime asmr": [v(1, "Slime", 10)]}, fail_search={"kinetic sand cutting"})
    s = niche_signals(src, cfg, now=NOW)
    assert any("kinetic sand cutting" in e for e in s.errors) and s.template_scores == {"slime": 1.0}

    class Broken:
        def search_recent(self, *a, **k):
            return [object()]  # malformed result

        def most_popular(self, *a, **k):
            raise TimeoutError("slow")

    s = niche_signals(Broken(), cfg, now=NOW)
    assert s.errors and s.template_scores == {}
    none = niche_signals(None, cfg, now=NOW)
    assert none.errors == ["no public video source configured"]


def test_keyword_map():
    hits = {k for k, rx in TEMPLATE_KEYWORDS.items() if rx.search("Doubling balls grow and sort marbles")}
    assert hits == {"ball_multiply", "growing_ball", "oddly_satisfying"}
    assert TEMPLATE_KEYWORDS["squishy"].search("Squishies squeeze")
