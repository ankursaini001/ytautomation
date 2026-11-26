"""Bandit: Thompson sampling of template weights from Shorts' day 2-7 views versus the channel median."""

from __future__ import annotations

import random
import statistics
from datetime import date, datetime, timedelta

import pytest

from ytagent.db.models import DailyMetric, Platform, ProductionItem, ProductionStatus, Video, VideoFormat
from ytagent.production import bandit

NOW = datetime(2026, 12, 1, 12, 0)


def short(
    session,
    channel,
    template: str | None,
    published: datetime,
    daily_views: int,
    *,
    fmt: VideoFormat = VideoFormat.SHORT,
    platform: Platform = Platform.YOUTUBE,
) -> Video:
    v = Video(channel=channel, format=fmt, title=f"{template} short", published_at=published)
    session.add(v)
    session.flush()
    if template:
        session.add(
            ProductionItem(
                channel=channel,
                video=v,
                format=fmt,
                template=template,
                plan_date=published.date(),
                status=ProductionStatus.READY,
            )
        )
    for d in range(0, 10):  # day 1 (publish day) .. day 10; only days 2-7 count
        session.add(
            DailyMetric(
                video_id=v.id,
                platform=platform,
                day=published.date() + timedelta(days=d),
                views=daily_views if 1 <= d <= 6 else 1_000_000,
            )
        )
    session.flush()
    return v


def test_uniform_without_data(session, channel):
    w = bandit.template_weights(session, channel.id, ["a", "b", "c"], now=NOW, rng=random.Random(1))
    assert w == pytest.approx({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3})
    assert bandit.template_weights(session, channel.id, [], now=NOW) == {}


def test_window_views_and_outcomes(session, channel):
    old = NOW - timedelta(days=20)
    good = short(session, channel, "good", old, 500)
    short(session, channel, "bad", old, 10)
    short(session, channel, None, old, 100)  # not a production Short: counts for the median only
    fresh = short(session, channel, "good", NOW - timedelta(days=3), 10)  # window not finished yet
    short(session, channel, "long", old, 10_000, fmt=VideoFormat.LONG)  # long-form is ignored
    views = bandit.short_window_views(session, channel.id, now=NOW)
    assert views[good.id] == 500 * 6 and fresh.id not in views and len(views) == 3
    assert bandit.template_outcomes(session, channel.id, ["good", "bad", "long"], now=NOW) == {
        "good": (1, 0),
        "bad": (0, 1),
    }


def test_better_template_gets_more_weight_and_floor_holds(session, channel):
    for i in range(6):
        published = NOW - timedelta(days=10 + i)
        short(session, channel, "winner", published, 800 + i)
        short(session, channel, "loser", published, 5 + i)
    keys = ["winner", "loser", "untried"]
    samples = [
        bandit.template_weights(session, channel.id, keys, now=NOW, rng=random.Random(s), explore=0.3)
        for s in range(200)
    ]
    for w in samples:
        assert sum(w.values()) == pytest.approx(1.0)
        assert min(w.values()) >= 0.3 / 3 - 1e-9
    mean = {k: statistics.mean(w[k] for w in samples) for k in keys}
    assert mean["winner"] > mean["untried"] > mean["loser"]
    a = bandit.template_weights(session, channel.id, keys, now=NOW, rng=random.Random(7))
    b = bandit.template_weights(session, channel.id, keys, now=NOW, rng=random.Random(7))
    assert a == b  # seeded rng -> deterministic


def test_facebook_metrics_and_missing_rows_ignored(session, channel):
    old = NOW - timedelta(days=15)
    short(session, channel, "fb", old, 999, platform=Platform.FACEBOOK)
    v = Video(channel=channel, format=VideoFormat.SHORT, title="no metrics", published_at=old)
    session.add(v)
    session.flush()
    assert bandit.short_window_views(session, channel.id, now=date(2026, 12, 1)) == {}
