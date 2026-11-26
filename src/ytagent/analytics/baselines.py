"""Per-video performance against the channel's own baseline (Module 7 preparation).

Every published video is scored at 24 hours, 7 days and 28 days after publish on:

* ``views``          cumulative views in the window
* ``ctr``            mean daily CTR in the window
* ``retention_30s``  mean daily share of viewers still watching at 30 s
* ``revenue``        estimated revenue earned in the window (USD)

The baseline is the median of the same metric over the channel's *other* videos of the *same format* that have
reached that age. ``ratio = value / baseline`` (> 1 means better than the channel usually does).

Windows on daily data: a window of N days covers the calendar days that overlap ``[published_at,
published_at + N days]``, i.e. ``publish day .. (published_at + N days).date()``. A video "has reached" the age
when that last day is on or before ``as_of`` (by default the latest day with stored data for the channel), so
partially-collected windows never enter a baseline.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ytagent.db.models import Channel, DailyMetric, Platform, Video, VideoFormat

__all__ = ["METRICS", "WINDOWS", "VideoScore", "channel_scores", "score_video", "window_value"]

#: Window name -> length in days.
WINDOWS: dict[str, int] = {"24h": 1, "7d": 7, "28d": 28}
#: Supported metrics.
METRICS: tuple[str, ...] = ("views", "ctr", "retention_30s", "revenue")


@dataclass(frozen=True)
class VideoScore:
    """One video's metric over one window, compared with the channel baseline."""

    video_id: int
    window: str
    metric: str
    value: float | None
    baseline: float | None
    ratio: float | None
    peer_count: int = 0  # number of other videos the baseline median was taken over


def _window_end(video: Video, window: str) -> date:
    assert video.published_at is not None
    return (video.published_at + timedelta(days=WINDOWS[window])).date()


def window_value(rows: Sequence[DailyMetric], video: Video, window: str, metric: str) -> float | None:
    """Compute ``metric`` for ``video`` over ``window`` from its daily rows (any order). None if no data."""
    if window not in WINDOWS:
        raise ValueError(f"unknown window {window!r}; expected one of {list(WINDOWS)}")
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {list(METRICS)}")
    if video.published_at is None:
        return None
    first, last = video.published_at.date(), _window_end(video, window)
    in_window = [r for r in rows if first <= r.day <= last]
    if metric == "views":
        vals = [r.views for r in in_window if r.views is not None]
        return float(sum(vals)) if vals else None
    if metric == "revenue":
        vals = [r.estimated_revenue for r in in_window if r.estimated_revenue is not None]
        return float(sum(vals)) if vals else None
    attr = "ctr" if metric == "ctr" else "retention_30s"
    vals = [getattr(r, attr) for r in in_window if getattr(r, attr) is not None]
    return float(statistics.fmean(vals)) if vals else None


def _latest_day(session: Session, channel_id: int, platform: Platform) -> date | None:
    stmt = (
        select(func.max(DailyMetric.day))
        .join(Video, Video.id == DailyMetric.video_id)
        .where(Video.channel_id == channel_id, DailyMetric.platform == platform)
    )
    return session.scalar(stmt)


def _load_rows(session: Session, video_ids: Iterable[int], platform: Platform) -> dict[int, list[DailyMetric]]:
    ids = sorted(set(video_ids))
    out: dict[int, list[DailyMetric]] = defaultdict(list)
    if not ids:
        return out
    stmt = select(DailyMetric).where(DailyMetric.platform == platform, DailyMetric.video_id.in_(ids))
    for m in session.scalars(stmt):
        out[m.video_id].append(m)
    return out


def channel_scores(
    session: Session,
    channel: Channel,
    *,
    platform: Platform = Platform.YOUTUBE,
    as_of: date | None = None,
    windows: Sequence[str] | None = None,
    metrics: Sequence[str] | None = None,
    video_ids: Iterable[int] | None = None,
    video_format: VideoFormat | None = None,
) -> list[VideoScore]:
    """Score the channel's published videos (or just ``video_ids``) against their format's baseline.

    Only windows a video has fully reached by ``as_of`` are scored. Videos without a publish time are skipped.

    Args:
        platform: which platform's metrics to use (CTR and retention are YouTube signals).
        as_of: last day with complete data; defaults to the latest stored metric day for the channel/platform.
        windows / metrics: subsets of :data:`WINDOWS` / :data:`METRICS`.
        video_ids: restrict the *scored* videos; the baseline still uses all eligible peers.
        video_format: restrict to one format.
    """
    windows = list(windows or WINDOWS)
    metrics = list(metrics or METRICS)
    for w in windows:
        if w not in WINDOWS:
            raise ValueError(f"unknown window {w!r}; expected one of {list(WINDOWS)}")
    for m in metrics:
        if m not in METRICS:
            raise ValueError(f"unknown metric {m!r}; expected one of {list(METRICS)}")

    if as_of is None:
        as_of = _latest_day(session, channel.id, platform)
        if as_of is None:
            return []

    stmt = select(Video).where(Video.channel_id == channel.id, Video.published_at.is_not(None))
    if video_format is not None:
        stmt = stmt.where(Video.format == video_format)
    videos = list(session.scalars(stmt.order_by(Video.published_at, Video.id)))
    rows = _load_rows(session, (v.id for v in videos), platform)
    targets = set(video_ids) if video_ids is not None else None

    # value[(video_id, window, metric)] for every video that has reached the window
    values: dict[tuple[int, str, str], float | None] = {}
    reached: dict[str, list[Video]] = defaultdict(list)
    for v in videos:
        for w in windows:
            if _window_end(v, w) <= as_of:
                reached[w].append(v)
                for m in metrics:
                    values[(v.id, w, m)] = window_value(rows.get(v.id, []), v, w, m)

    scores: list[VideoScore] = []
    for w in windows:
        for v in reached[w]:
            if targets is not None and v.id not in targets:
                continue
            for m in metrics:
                value = values[(v.id, w, m)]
                peers = [
                    values[(p.id, w, m)] for p in reached[w]
                    if p.id != v.id and p.format == v.format and values[(p.id, w, m)] is not None
                ]
                baseline = float(statistics.median(peers)) if peers else None
                ratio = (value / baseline) if (value is not None and baseline not in (None, 0.0)) else None
                scores.append(VideoScore(v.id, w, m, value, baseline, ratio, len(peers)))
    return scores


def score_video(
    session: Session,
    video: Video,
    window: str,
    metric: str,
    *,
    platform: Platform = Platform.YOUTUBE,
    as_of: date | None = None,
) -> VideoScore:
    """Score one video on one window/metric. Returns a score with ``value=None`` if the window isn't reached."""
    found = channel_scores(
        session, video.channel, platform=platform, as_of=as_of, windows=[window], metrics=[metric],
        video_ids=[video.id], video_format=video.format,
    )
    if found:
        return found[0]
    return VideoScore(video.id, window, metric, None, None, None, 0)
