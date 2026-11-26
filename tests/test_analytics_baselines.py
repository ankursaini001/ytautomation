"""Per-video scores against the channel's own baseline at 24 h / 7 d / 28 d."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from ytagent.analytics.baselines import channel_scores, score_video, window_value
from ytagent.db.models import DailyMetric, Platform, VideoFormat, VideoStatus


def _add_series(session, video, start: date, views: list[int | None], ctr=None, ret=None, rev=None,
                platform=Platform.YOUTUBE):
    for i, v in enumerate(views):
        session.add(DailyMetric(
            video_id=video.id, platform=platform, day=start + timedelta(days=i), views=v,
            ctr=None if ctr is None else ctr[i], retention_30s=None if ret is None else ret[i],
            estimated_revenue=None if rev is None else rev[i],
        ))
    session.flush()


@pytest.fixture
def three_longs(session, make_video):
    """Three long videos published on Sep 1, Sep 2, Sep 3 with 30 days of data each."""
    vids = []
    for n, per_day in enumerate([100, 200, 400]):
        pub = datetime(2026, 9, 1 + n, 15, 0)
        v = make_video(status=VideoStatus.PUBLISHED, published_at=pub, youtube_video_id=f"yt{n}")
        _add_series(session, v, pub.date(), [per_day] * 30, ctr=[0.02 * (n + 1)] * 30, ret=[0.5 + 0.1 * n] * 30,
                    rev=[per_day / 100] * 30)
        vids.append(v)
    return vids


def test_window_value_definitions(session, three_longs):
    v = three_longs[0]
    rows = list(session.query(DailyMetric).filter_by(video_id=v.id))
    # published 15:00 Sep 1 -> 24 h window covers Sep 1 and Sep 2
    assert window_value(rows, v, "24h", "views") == 200
    assert window_value(rows, v, "7d", "views") == 800  # Sep 1..Sep 8
    assert window_value(rows, v, "7d", "ctr") == pytest.approx(0.02)
    assert window_value(rows, v, "28d", "revenue") == pytest.approx(29.0)
    with pytest.raises(ValueError):
        window_value(rows, v, "3d", "views")
    with pytest.raises(ValueError):
        window_value(rows, v, "24h", "likes")


def test_baseline_is_median_of_other_same_format_videos(session, three_longs):
    a, b, c = three_longs
    s = score_video(session, a, "7d", "views", as_of=date(2026, 10, 15))
    # peers b (1600) and c (3200) -> median 2400
    assert s.value == 800 and s.baseline == 2400 and s.ratio == pytest.approx(1 / 3) and s.peer_count == 2
    s = score_video(session, b, "24h", "ctr", as_of=date(2026, 10, 15))
    assert s.baseline == pytest.approx((0.02 + 0.06) / 2)
    assert s.ratio == pytest.approx(0.04 / 0.04)


def test_other_formats_and_unpublished_are_excluded(session, three_longs, make_video):
    short = make_video(format=VideoFormat.SHORT, status=VideoStatus.PUBLISHED,
                       published_at=datetime(2026, 9, 5), youtube_video_id="ytS")
    _add_series(session, short, date(2026, 9, 5), [99999] * 30)
    make_video(status=VideoStatus.DRAFT)  # no published_at
    s = score_video(session, three_longs[0], "7d", "views", as_of=date(2026, 10, 15))
    assert s.baseline == 2400  # Short not mixed in
    s = score_video(session, short, "7d", "views", as_of=date(2026, 10, 15))
    assert s.value == 8 * 99999 and s.baseline is None and s.ratio is None and s.peer_count == 0


def test_only_videos_that_reached_the_age_count(session, three_longs):
    # as_of Sep 9: a's 7d window ends Sep 8 (reached), b's ends Sep 9 (reached), c's ends Sep 10 (not)
    scores = channel_scores(session, three_longs[0].channel, as_of=date(2026, 9, 9), windows=["7d"],
                            metrics=["views"])
    by_video = {s.video_id: s for s in scores}
    assert set(by_video) == {three_longs[0].id, three_longs[1].id}
    assert by_video[three_longs[0].id].baseline == 1600
    # unreached window -> empty score
    s = score_video(session, three_longs[2], "28d", "views", as_of=date(2026, 9, 9))
    assert s.value is None and s.baseline is None


def test_none_metrics_are_safe(session, make_video):
    a = make_video(status=VideoStatus.PUBLISHED, published_at=datetime(2026, 9, 1), youtube_video_id="a")
    b = make_video(status=VideoStatus.PUBLISHED, published_at=datetime(2026, 9, 1), youtube_video_id="b")
    _add_series(session, a, date(2026, 9, 1), [10, None, 5])
    _add_series(session, b, date(2026, 9, 1), [None, None, None])
    scores = channel_scores(session, a.channel, as_of=date(2026, 9, 3), windows=["24h"])
    got = {(s.video_id, s.metric): s for s in scores}
    assert got[(a.id, "views")].value == 10 and got[(a.id, "views")].baseline is None
    assert got[(b.id, "views")].value is None and got[(b.id, "views")].baseline == 10
    assert got[(a.id, "ctr")].value is None and got[(a.id, "revenue")].ratio is None


def test_default_as_of_and_empty_channel(session, channel, three_longs):
    scores = channel_scores(session, channel)  # as_of = latest stored day (Oct 2)
    assert {s.window for s in scores} == {"24h", "7d", "28d"}
    assert channel_scores(session, channel, platform=Platform.FACEBOOK) == []
