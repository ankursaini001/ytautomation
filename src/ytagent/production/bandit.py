"""Thompson sampling over templates: make more of the formats whose Shorts beat the channel's median.

A Short counts as a success when its YouTube views over days 2-7 after publishing (the publish day is day 1,
so the window is ``publish_date + 1 .. publish_date + 6``) reach the channel's median for its Shorts over
the same window. Each template gets ``Beta(1 + successes, 1 + failures)``; one sample per template becomes
its weight. Every template keeps at least an ``explore / len(keys)`` share so new or unlucky formats are
still tried.
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from datetime import date, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent.db.models import DailyMetric, Platform, ProductionItem, Video, VideoFormat, utcnow

WINDOW_START_DAY = 1  # offset from the publish date: day 2
WINDOW_END_DAY = 6  # inclusive offset: day 7


def _today(now: datetime | date | None) -> date:
    if now is None:
        return utcnow().date()
    return now.date() if isinstance(now, datetime) else now


def short_window_views(
    session: Session, channel_id: int, *, now: datetime | date | None = None
) -> dict[int, int]:
    """Views over days 2-7 for every published YouTube Short on the channel whose window has finished."""
    today = _today(now)
    shorts = session.execute(
        select(Video.id, Video.published_at).where(
            Video.channel_id == channel_id, Video.format == VideoFormat.SHORT, Video.published_at.is_not(None)
        )
    ).all()
    windows: dict[int, tuple[date, date]] = {}
    for vid, published_at in shorts:
        start = published_at.date() + timedelta(days=WINDOW_START_DAY)
        end = published_at.date() + timedelta(days=WINDOW_END_DAY)
        if end < today:  # only complete windows; a partial one would always look like a failure
            windows[vid] = (start, end)
    if not windows:
        return {}
    views: dict[int, int] = {vid: 0 for vid in windows}
    seen: set[int] = set()
    rows = session.execute(
        select(DailyMetric.video_id, DailyMetric.day, DailyMetric.views).where(
            DailyMetric.video_id.in_(list(windows)), DailyMetric.platform == Platform.YOUTUBE
        )
    ).all()
    for vid, day, v in rows:
        start, end = windows[vid]
        if start <= day <= end and v is not None:
            views[vid] += int(v)
            seen.add(vid)
    return {vid: n for vid, n in views.items() if vid in seen}  # no metric rows yet = no evidence


def template_outcomes(
    session: Session, channel_id: int, template_keys: list[str], *, now: datetime | date | None = None
) -> dict[str, tuple[int, int]]:
    """``{template: (successes, failures)}`` from the channel's production Shorts with complete windows."""
    views = short_window_views(session, channel_id, now=now)
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    if not views:
        return {}
    median = statistics.median(views.values())
    rows = session.execute(
        select(ProductionItem.template, ProductionItem.video_id).where(
            ProductionItem.channel_id == channel_id,
            ProductionItem.format == VideoFormat.SHORT,
            ProductionItem.video_id.in_(list(views)),
            ProductionItem.template.in_(template_keys),
        )
    ).all()
    for template, vid in rows:
        out[template][0 if views[vid] >= median else 1] += 1
    return {k: (s, f) for k, (s, f) in out.items()}


def template_weights(
    session: Session,
    channel_id: int,
    template_keys: list[str],
    *,
    now=None,
    explore: float = 0.2,
    rng: random.Random | None = None,
) -> dict[str, float]:
    """Normalised sampling weights per template (sum 1). Uniform when there is no performance data yet."""
    keys = list(dict.fromkeys(template_keys))
    if not keys:
        return {}
    uniform = {k: 1.0 / len(keys) for k in keys}
    outcomes = template_outcomes(session, channel_id, keys, now=now)
    if not outcomes:
        return uniform
    rng = rng or random.Random()
    samples = {}
    for k in keys:  # fixed key order keeps a seeded rng deterministic
        s, f = outcomes.get(k, (0, 0))
        samples[k] = rng.betavariate(1 + s, 1 + f)
    total = sum(samples.values()) or 1.0
    explore = min(1.0, max(0.0, explore))
    floor = explore / len(keys)
    return {k: floor + (1.0 - explore) * samples[k] / total for k in keys}
