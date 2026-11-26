"""YouTube chart + outlier detection over a fake PublicVideoSource (no network, nothing downloaded)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from test_research_fakes import NOW, FakePublicSource, make_cfg, vid

from ytagent.research.signals import SRC_YT_CHART, SRC_YT_OUTLIER, Collector
from ytagent.research.sources.youtube_trends import (
    YouTubeTrendsSource,
    outlier_ratio,
    video_age_days,
    views_per_day,
)


def test_outlier_ratio_math():
    assert outlier_ratio(300_000, 50_000) == pytest.approx(6.0)
    assert outlier_ratio(9_000, 200) == pytest.approx(9.0)  # subscribers floored at 1000
    assert outlier_ratio(9_000, 0) == pytest.approx(9.0)
    assert outlier_ratio(None, 100) is None
    assert outlier_ratio(100, None) is None  # hidden subscriber count


def test_views_per_day():
    published = NOW - timedelta(days=4)
    assert views_per_day(40_000, published, NOW) == pytest.approx(10_000)
    # fresh upload: age floored at one day
    assert views_per_day(5_000, NOW - timedelta(hours=2), NOW) == pytest.approx(5_000)
    assert views_per_day(5_000, None, NOW) is None
    # aware datetimes are normalised
    aware = (NOW - timedelta(days=2)).replace(tzinfo=UTC)
    assert views_per_day(10_000, aware, NOW) == pytest.approx(5_000)
    assert video_age_days(aware, NOW) == pytest.approx(2.0)


def test_outliers_threshold_dedupe_and_subscriber_lookup():
    a = vid("aaaaaaaaaaa", title="Outlier", channel_id="UC_small", views=600_000)  # subs 100k -> 6x
    b = vid("bbbbbbbbbbb", title="Normal", channel_id="UC_big", views=200_000)  # subs 1M -> 0.2x
    c = vid("ccccccccccc", title="Tiny channel", channel_id="UC_tiny", views=5_000, subs=50)  # floor -> 5x
    d = vid("ddddddddddd", title="Hidden subs", channel_id="UC_hidden", views=9_000_000)  # hidden -> skipped
    fake = FakePublicSource(
        search={"AI agent": [a, b, d], "Claude": [a, c]},
        subscribers={"UC_small": 100_000, "UC_big": 1_000_000, "UC_hidden": None},
    )
    src = YouTubeTrendsSource(fake, outlier_threshold=3.0)
    outs = src.outliers(["AI agent", "Claude"], NOW)
    assert [o.video.video_id for o in outs] == ["aaaaaaaaaaa", "ccccccccccc"]
    assert outs[0].ratio == pytest.approx(6.0) and outs[0].seed_keyword == "AI agent"
    assert outs[0].views_per_day == pytest.approx(150_000)  # 600k over 4 days
    # search window is now - 14 days
    search_calls = [c for c in fake.calls if c[0] == "search_recent"]
    assert search_calls[0][2] == NOW - timedelta(days=14)
    # only channels without an embedded count are looked up, once
    sub_calls = [c for c in fake.calls if c[0] == "channel_subscribers"]
    assert len(sub_calls) == 1 and "UC_tiny" not in sub_calls[0][1]

    sig = outs[0].to_signal()
    assert sig.source == SRC_YT_OUTLIER and sig.metric_name == "yt_outlier_ratio"
    assert sig.url == "https://www.youtube.com/watch?v=aaaaaaaaaaa"
    assert sig.extra["subscribers"] == 100_000 and sig.extra["views"] == 600_000


def test_outlier_threshold_is_configurable():
    a = vid("aaaaaaaaaaa", channel_id="UC_x", views=40_000, subs=10_000)  # 4x
    fake = FakePublicSource(search={"k": [a]})
    assert YouTubeTrendsSource(fake, outlier_threshold=3.0).outliers(["k"], NOW)
    assert not YouTubeTrendsSource(fake, outlier_threshold=5.0).outliers(["k"], NOW)


def test_chart_and_failure_isolation():
    chart = [vid("eeeeeeeeeee", title="Chart #1", views=2_000_000, published_at=NOW - timedelta(days=2))]
    fake = FakePublicSource(popular={("US", "28"): chart}, search={}, fail_search={"bad kw"})
    src = YouTubeTrendsSource(fake)
    warnings: list[str] = []
    sigs = src.fetch(["US"], ["28"], ["bad kw"], NOW, warnings.append)
    assert len(sigs) == 1 and sigs[0].source == SRC_YT_CHART
    assert sigs[0].metric == pytest.approx(1_000_000) and sigs[0].extra["rank"] == 1
    assert len(warnings) == 1 and "bad kw" in warnings[0]


def test_chart_without_categories_is_region_wide():
    fake = FakePublicSource(popular={("GB", None): [vid("fffffffffff")]})
    sigs = YouTubeTrendsSource(fake).fetch(["GB"], [], [], NOW)
    assert len(sigs) == 1 and ("most_popular", "GB", None) in fake.calls


def test_collector_with_youtube_source_uses_channel_config():
    a = vid("aaaaaaaaaaa", channel_id="UC_small", views=600_000, subs=100_000)
    fake = FakePublicSource(popular={("US", "28"): [vid("eeeeeeeeeee")]}, search={"AI agent": [a]})
    res = Collector([YouTubeTrendsSource(fake)]).collect(make_cfg(), NOW)
    assert {s.source for s in res.signals} == {SRC_YT_CHART, SRC_YT_OUTLIER}
    assert res.counts == {"youtube": 2}


def test_no_download_methods_used():
    """The research layer only calls the read-only PublicVideoSource methods."""
    fake = FakePublicSource(popular={("US", "28"): [vid("eeeeeeeeeee")]},
                            search={"AI agent": [vid("aaaaaaaaaaa", subs=10)]})
    Collector([YouTubeTrendsSource(fake)]).collect(make_cfg(), datetime(2026, 11, 24))
    allowed = {"most_popular", "search_recent", "video_details", "channel_subscribers", "top_comments"}
    assert {c[0] for c in fake.calls} <= allowed
