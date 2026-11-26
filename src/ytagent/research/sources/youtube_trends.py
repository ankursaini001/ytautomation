"""YouTube signals through the Data API only: the most-popular chart and niche outlier videos.

YouTube replaced the public Trending page with category charts in 2025, so the API's ``chart=mostPopular`` per
region/category is the only chart used. Outliers are recent uploads whose views far exceed the uploading
channel's subscriber count; they show topics and packaging that work right now.

Compliance: these videos are analysed from public metadata only. Nothing here downloads, clips or re-uploads
other creators' videos.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from ytagent.config import ChannelConfig
from ytagent.platforms.base import PublicVideo, PublicVideoSource
from ytagent.research.signals import SRC_YT_CHART, SRC_YT_OUTLIER, TrendSignal, Warn

SUBSCRIBER_FLOOR = 1000  # tiny channels would otherwise produce absurd ratios
DEFAULT_OUTLIER_THRESHOLD = 3.0


def _naive(dt: datetime | None) -> datetime | None:
    if dt is not None and dt.tzinfo is not None:
        return dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def video_age_days(published_at: datetime | None, now: datetime) -> float | None:
    """Age in days (fractional) between ``published_at`` and ``now``; ``None`` if unknown."""
    pa, nw = _naive(published_at), _naive(now)
    if pa is None or nw is None:
        return None
    return max(0.0, (nw - pa).total_seconds() / 86400.0)


def views_per_day(views: int | None, published_at: datetime | None, now: datetime,
                  min_age_days: float = 1.0) -> float | None:
    """Views per day since publish. Age is floored at ``min_age_days`` so fresh uploads aren't over-extrapolated."""
    if views is None:
        return None
    age = video_age_days(published_at, now)
    if age is None:
        return None
    return views / max(age, min_age_days)


def outlier_ratio(views: int | None, subscribers: int | None, floor: int = SUBSCRIBER_FLOOR) -> float | None:
    """views / max(subscribers, floor). ``None`` when views or the (possibly hidden) subscriber count is unknown."""
    if views is None or subscribers is None:
        return None
    return views / max(int(subscribers), floor)


def video_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


@dataclass
class OutlierVideo:
    video: PublicVideo
    subscribers: int
    ratio: float
    views_per_day: float | None
    seed_keyword: str

    def to_signal(self) -> TrendSignal:
        v = self.video
        return TrendSignal(
            source=SRC_YT_OUTLIER,
            title=v.title,
            url=video_url(v.video_id),
            metric=round(self.ratio, 3),
            metric_name="yt_outlier_ratio",
            published_at=_naive(v.published_at),
            extra={
                "video_id": v.video_id,
                "channel_id": v.channel_id,
                "channel_title": v.channel_title,
                "views": v.view_count,
                "subscribers": self.subscribers,
                "views_per_day": round(self.views_per_day, 1) if self.views_per_day is not None else None,
                "seed_keyword": self.seed_keyword,
                "duration_s": v.duration_s,
            },
        )


class YouTubeTrendsSource:
    """Most-popular chart per region/category plus outlier detection for seed keywords."""

    name = "youtube"

    def __init__(self, public_source: PublicVideoSource, *, outlier_threshold: float = DEFAULT_OUTLIER_THRESHOLD,
                 window_days: int = 14, subscriber_floor: int = SUBSCRIBER_FLOOR, chart_max_results: int = 25,
                 search_max_results: int = 25, min_age_days: float = 1.0) -> None:
        self.public = public_source
        self.outlier_threshold = outlier_threshold
        self.window_days = window_days
        self.subscriber_floor = subscriber_floor
        self.chart_max_results = chart_max_results
        self.search_max_results = search_max_results
        self.min_age_days = min_age_days

    # -------------------------------------------------------------- chart
    def chart(self, region: str, category_id: str | None, now: datetime) -> list[TrendSignal]:
        """The API most-popular chart for one region (and optional category) as signals (metric = views/day)."""
        vids = self.public.most_popular(region, category_id, max_results=self.chart_max_results)
        out: list[TrendSignal] = []
        for rank, v in enumerate(vids, start=1):
            vpd = views_per_day(v.view_count, v.published_at, now, self.min_age_days)
            out.append(TrendSignal(
                source=SRC_YT_CHART,
                title=v.title,
                url=video_url(v.video_id),
                metric=round(vpd, 1) if vpd is not None else None,
                metric_name="yt_views_per_day",
                published_at=_naive(v.published_at),
                extra={"video_id": v.video_id, "channel_id": v.channel_id, "channel_title": v.channel_title,
                       "views": v.view_count, "region": region, "category_id": category_id, "rank": rank},
            ))
        return out

    # -------------------------------------------------------------- outliers
    def outliers(self, keywords: list[str], now: datetime, warn: Warn | None = None) -> list[OutlierVideo]:
        """Recent uploads (last ``window_days``) per keyword with views >= threshold x subscribers.

        Subscriber counts come from the search result when present, otherwise one ``channel_subscribers`` call.
        Channels with hidden subscriber counts are skipped (the ratio would be meaningless). Sorted by ratio.
        """
        published_after = _naive(now) - timedelta(days=self.window_days)
        found: dict[str, tuple[PublicVideo, str]] = {}
        for kw in keywords:
            if not kw.strip():
                continue
            try:
                results = self.public.search_recent(kw, published_after=published_after,
                                                    max_results=self.search_max_results)
            except Exception as e:  # one keyword failing must not drop the others
                if warn:
                    warn(f"search {kw!r}: {type(e).__name__}: {e}")
                continue
            for v in results:
                found.setdefault(v.video_id, (v, kw))
        if not found:
            return []

        subs: dict[str, int | None] = {v.channel_id: v.channel_subscriber_count
                                       for v, _ in found.values() if v.channel_subscriber_count is not None}
        missing = sorted({v.channel_id for v, _ in found.values() if v.channel_id not in subs})
        if missing:
            try:
                subs.update(self.public.channel_subscribers(missing))
            except Exception as e:
                if warn:
                    warn(f"channel_subscribers: {type(e).__name__}: {e}")

        out: list[OutlierVideo] = []
        for v, kw in found.values():
            sc = subs.get(v.channel_id)
            ratio = outlier_ratio(v.view_count, sc, self.subscriber_floor)
            if ratio is None or ratio < self.outlier_threshold:
                continue
            out.append(OutlierVideo(video=v, subscribers=int(sc or 0), ratio=ratio,
                                    views_per_day=views_per_day(v.view_count, v.published_at, now, self.min_age_days),
                                    seed_keyword=kw))
        out.sort(key=lambda o: o.ratio, reverse=True)
        return out

    # -------------------------------------------------------------- signals
    def fetch(self, regions: list[str], category_ids: list[str], seed_keywords: list[str], now: datetime,
              warn: Warn | None = None) -> list[TrendSignal]:
        """Chart signals for every region x category (or region-wide if no categories) plus outlier signals."""
        out: list[TrendSignal] = []
        cats: list[str | None] = list(category_ids) or [None]
        for region in regions:
            for cat in cats:
                try:
                    out.extend(self.chart(region, cat, now))
                except Exception as e:
                    if warn:
                        warn(f"chart {region}/{cat or 'all'}: {type(e).__name__}: {e}")
        out.extend(o.to_signal() for o in self.outliers(seed_keywords, now, warn))
        return out

    def collect(self, cfg: ChannelConfig, now: datetime, warn: Warn) -> list[TrendSignal]:
        """Signals for the channel's configured regions, categories and seed keywords."""
        r = cfg.research
        return self.fetch(r.youtube_regions, r.youtube_category_ids, r.seed_keywords, now, warn)
