"""What is working in the satisfying / sensory niche right now, from public YouTube metadata only.

Searches the channel's seed keywords (last 14 days) and the most-popular charts for its regions and
categories, keeps Shorts, and maps title keywords to template keys weighted by views. Videos are never
downloaded, and this function never raises: every failure is recorded in ``TrendSignals.errors``.
"""

from __future__ import annotations

import logging
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta

from ytagent.config import ChannelConfig
from ytagent.db.models import utcnow
from ytagent.platforms.base import PublicVideo
from ytagent.production.packaging import clean_text, color_mentions
from ytagent.production.types import TrendSignals

log = logging.getLogger(__name__)

LOOKBACK_DAYS = 14
MAX_SHORT_S = 180.0

TEMPLATE_KEYWORDS: dict[str, re.Pattern[str]] = {
    "kinetic_sand": re.compile(r"kinetic\s*sand|sand\s*cut", re.I),
    "slime": re.compile(r"\bslime", re.I),
    "squishy": re.compile(r"squish", re.I),
    "circle_escape": re.compile(r"escape|\brings?\b", re.I),
    "ball_multiply": re.compile(r"multipl|doubl", re.I),
    "bubble_pop": re.compile(r"bubble", re.I),
    "growing_ball": re.compile(r"\bgrow", re.I),
    "oddly_satisfying": re.compile(r"marble|\bsort", re.I),
}

STOPWORDS = frozenset(
    """
a an the and or of in on to for at by with from is are was be this that it its it's you your my our we i me
so very just how what which who will can do does not no yes all one two new best most more vs video videos
shorts short youtube ytshorts fyp viral trending subscribe like part ep episode day
""".split()
)


def _template_hits(text: str) -> list[str]:
    return [k for k, rx in TEMPLATE_KEYWORDS.items() if rx.search(text)]


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z']{2,}", text.lower()) if w not in STOPWORDS]


def niche_signals(
    public, cfg: ChannelConfig, *, now: datetime | None = None, max_videos: int = 50
) -> TrendSignals:
    """Popularity signals for the channel's niche. ``public`` is a PublicVideoSource or None."""
    now = now or utcnow()
    signals = TrendSignals(fetched_at=now.isoformat(timespec="seconds"))
    if public is None:
        signals.errors.append("no public video source configured")
        return signals
    try:
        return _collect(public, cfg, now, max(1, max_videos), signals)
    except Exception as e:  # never raise: trend data is a nice-to-have for planning
        log.warning("niche_signals failed: %s", e)
        signals.errors.append(f"unexpected: {type(e).__name__}: {e}")
        return signals


def _collect(
    public, cfg: ChannelConfig, now: datetime, max_videos: int, signals: TrendSignals
) -> TrendSignals:
    after = now - timedelta(days=LOOKBACK_DAYS)
    found: dict[str, tuple[PublicVideo, bool]] = {}  # video id -> (video, from a niche search)
    for kw in cfg.research.seed_keywords:
        try:
            for v in public.search_recent(kw, after, max_results=min(25, max_videos)):
                found[v.video_id] = (v, True)
        except Exception as e:
            signals.errors.append(f"search {kw!r}: {type(e).__name__}: {e}")
    for region in cfg.research.youtube_regions or ["US"]:
        for cat in cfg.research.youtube_category_ids:
            try:
                for v in public.most_popular(region, cat, max_results=max_videos):
                    found.setdefault(v.video_id, (v, False))
            except Exception as e:
                signals.errors.append(f"most_popular {region}/{cat}: {type(e).__name__}: {e}")

    kept: list[tuple[PublicVideo, list[str]]] = []
    for v, from_search in found.values():
        if v.duration_s is None or v.duration_s > MAX_SHORT_S:
            continue
        if v.published_at is not None and v.published_at.replace(tzinfo=None) < after.replace(tzinfo=None):
            continue
        hits = _template_hits(f"{v.title} {' '.join(v.tags or [])}")
        if from_search or hits:  # chart videos count only when they are about the niche
            kept.append((v, hits))
    kept.sort(key=lambda x: -(x[0].view_count or 0))
    kept = kept[:max_videos]
    if not kept:
        return signals

    scores: dict[str, float] = defaultdict(float)
    words: Counter[str] = Counter()
    colors: Counter[str] = Counter()
    for v, hits in kept:
        views = float(max(0, v.view_count or 0))
        weight = 1.0 + views
        for k in hits:
            scores[k] += weight
        for w in set(_words(v.title)):
            words[w] += weight
        for c in color_mentions(v.title):
            colors[c] += weight
    total = sum(scores.values())
    signals.template_scores = (
        {k: s / total for k, s in sorted(scores.items(), key=lambda x: -x[1])} if total else {}
    )
    signals.top_words = [w for w, _ in words.most_common(20)]
    signals.colors = [c for c, _ in colors.most_common(10)]
    signals.example_titles = [clean_text(v.title)[:120] for v, _ in kept[:10]]
    views_known = [v.view_count for v, _ in kept if v.view_count is not None]
    signals.median_views = float(statistics.median(views_known)) if views_known else None
    return signals
