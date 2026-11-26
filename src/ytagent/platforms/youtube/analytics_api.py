"""YouTube Analytics API v2 -> :class:`ytagent.platforms.base.MetricsSource`.

Report columns are always mapped by ``columnHeaders[].name``, never by position, so adding or dropping a metric
group cannot shift values into the wrong field.

Optional metric groups
----------------------
``revenue`` (``estimatedRevenue``) needs the ``yt-analytics-monetary.readonly`` scope and a monetised channel;
``impressions`` (``videoThumbnailImpressions``, ``videoThumbnailImpressionsClickRate``) may not be offered for every
channel/report. When a query that includes a group fails with HTTP 400/403, the source works out which group
is responsible, drops it for the rest of this object's life, logs it, and retries without it.

Not available: Shorts "viewed vs swiped away" has no public Analytics API metric, so ``shorts_viewed`` and
``shorts_swiped_away`` are always None (import from a Studio export if needed).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from datetime import date
from typing import Any

from googleapiclient.errors import HttpError

from ytagent.platforms.base import ChannelMetricRow, PlatformVideo, VideoMetricRow
from ytagent.platforms.youtube._common import (
    DEFAULT_MAX_RETRIES,
    chunked,
    execute,
    http_error_message,
    http_status,
    parse_date,
    parse_duration,
    to_float,
    to_int,
)
from ytagent.platforms.youtube.quota import QuotaTracker

log = logging.getLogger(__name__)

VIDEO_BASE_METRICS: tuple[str, ...] = (
    "views",
    "estimatedMinutesWatched",
    "averageViewDuration",
    "averageViewPercentage",
    "subscribersGained",
    "subscribersLost",
    "likes",
    "comments",
    "shares",
)
CHANNEL_BASE_METRICS: tuple[str, ...] = ("views", "estimatedMinutesWatched", "subscribersGained", "subscribersLost")

#: Optional metric groups, tried and dropped on 400/403.
OPTIONAL_GROUPS: dict[str, tuple[str, ...]] = {
    "revenue": ("estimatedRevenue",),
    "impressions": ("videoThumbnailImpressions", "videoThumbnailImpressionsClickRate"),
}
VIDEO_GROUPS: tuple[str, ...] = ("revenue", "impressions")
CHANNEL_GROUPS: tuple[str, ...] = ("revenue",)
FALLBACK_STATUSES = (400, 403)
RETENTION_POINT_S = 30.0


def compute_rpm(revenue: float | None, views: int | None) -> float | None:
    """Revenue per 1,000 views; None when either is missing or views is 0."""
    if revenue is None or not views:
        return None
    return revenue / views * 1000.0


def rows_by_header(resp: dict) -> list[dict[str, Any]]:
    """Turn a reports.query response into dicts keyed by column name (order-independent)."""
    names = [h.get("name") for h in resp.get("columnHeaders") or []]
    return [dict(zip(names, row, strict=False)) for row in resp.get("rows") or []]


def interpolate_retention(points: Iterable[tuple[float, float]], at_ratio: float) -> float | None:
    """Linear interpolation of an audience-retention curve at ``at_ratio`` (elapsed / duration).

    ``points`` are ``(elapsedVideoTimeRatio, audienceWatchRatio)`` pairs. Before the first point the first value
    is used; past the last point the last value. Values above 1.0 (rewatches) are returned unchanged.
    """
    pts = sorted((float(x), float(y)) for x, y in points if x is not None and y is not None)
    if not pts:
        return None
    if at_ratio <= pts[0][0]:
        return pts[0][1]
    if at_ratio >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:], strict=False):
        if x0 <= at_ratio <= x1:
            if x1 == x0:
                return y1
            return y0 + (y1 - y0) * (at_ratio - x0) / (x1 - x0)
    return pts[-1][1]  # pragma: no cover - unreachable with sorted points


class YouTubeMetricsSource:
    """:class:`ytagent.platforms.base.MetricsSource` for one channel.

    Args:
        analytics: ``youtubeAnalytics`` v2 resource (``auth.build_youtube_analytics(creds)``) or a fake.
        youtube: optional Data API resource, used by ``list_own_videos`` and to look up durations for
            ``retention_30s`` (without it, retention is only computed for videos listed earlier).
        quota: Data API quota tracker for those ``youtube`` calls (Analytics has its own quota).
        channel_id: ``"MINE"`` (the authorised channel) or an explicit channel id.
        ctr_is_percent: ``videoThumbnailImpressionsClickRate`` is reported as a percentage (5.2 = 5.2%) and is
            divided by 100 to fit ``VideoMetricRow.ctr`` (0..1). Set False if it turns out to be a ratio.
        currency: currency for ``estimatedRevenue`` (rows are stored as USD).
        groups: optional groups to try (default: revenue and impressions).
    """

    platform = "youtube"

    def __init__(
        self,
        analytics: Any,
        *,
        youtube: Any | None = None,
        quota: QuotaTracker | None = None,
        channel_id: str = "MINE",
        ctr_is_percent: bool = True,
        currency: str = "USD",
        groups: Iterable[str] | None = None,
        retention: bool = True,
        max_retries: int = DEFAULT_MAX_RETRIES,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.analytics = analytics
        self.youtube = youtube
        self.quota = quota
        self.ids = f"channel=={channel_id}"
        self.ctr_is_percent = ctr_is_percent
        self.currency = currency
        self.enabled_groups = set(groups) if groups is not None else set(OPTIONAL_GROUPS)
        unknown = self.enabled_groups - set(OPTIONAL_GROUPS)
        if unknown:
            raise ValueError(f"unknown metric groups: {sorted(unknown)}")
        self.disabled_groups: set[str] = set()
        self.retention = retention
        self.max_retries = max_retries
        self._sleep = sleep
        self._durations: dict[str, float] = {}

    # ------------------------------------------------------------ querying
    def _query(self, start: date, end: date, *, dimensions: str, metrics: Iterable[str],
               filters: str | None = None, sort: str | None = None) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {
            "ids": self.ids, "startDate": start.isoformat(), "endDate": end.isoformat(),
            "dimensions": dimensions, "metrics": ",".join(metrics), "currency": self.currency,
        }
        if filters:
            kwargs["filters"] = filters
        if sort:
            kwargs["sort"] = sort
        resp = execute(self.analytics.reports().query(**kwargs), what="youtubeAnalytics.reports.query",
                       max_retries=self.max_retries, sleep=self._sleep)
        return rows_by_header(resp)

    def _active(self, groups: Iterable[str]) -> list[str]:
        return [g for g in groups if g in self.enabled_groups and g not in self.disabled_groups]

    @staticmethod
    def _metrics(base: Iterable[str], groups: Iterable[str]) -> list[str]:
        out = list(base)
        for g in groups:
            out.extend(OPTIONAL_GROUPS[g])
        return out

    def _disable(self, group: str, exc: HttpError) -> None:
        self.disabled_groups.add(group)
        log.warning("YouTube Analytics: dropping metric group %r for this session (HTTP %s: %s)",
                    group, http_status(exc), http_error_message(exc))

    def _query_with_groups(self, start: date, end: date, *, dimensions: str, base: Iterable[str],
                           groups: Iterable[str], filters: str | None = None,
                           sort: str | None = None) -> list[dict[str, Any]]:
        base = list(base)
        groups = list(groups)
        while True:
            active = self._active(groups)
            try:
                return self._query(start, end, dimensions=dimensions, metrics=self._metrics(base, active),
                                   filters=filters, sort=sort)
            except HttpError as exc:
                if http_status(exc) not in FALLBACK_STATUSES or not active:
                    raise
                # Is the base query itself refused? Then no group is to blame: surface that error.
                base_rows = self._query(start, end, dimensions=dimensions, metrics=base, filters=filters, sort=sort)
                if len(active) == 1:
                    self._disable(active[0], exc)
                    return base_rows
                for g in active:
                    try:
                        self._query(start, end, dimensions=dimensions, metrics=self._metrics(base, [g]),
                                    filters=filters, sort=sort)
                    except HttpError as probe_exc:
                        if http_status(probe_exc) not in FALLBACK_STATUSES:
                            raise
                        self._disable(g, probe_exc)
                if not (set(active) & self.disabled_groups):
                    # Each group works alone but not together; keep the first, drop the rest.
                    for g in active[1:]:
                        self._disable(g, exc)

    # ------------------------------------------------------------ mapping
    def _ctr(self, value: Any) -> float | None:
        v = to_float(value)
        if v is None:
            return None
        return v / 100.0 if self.ctr_is_percent else v

    def _video_row(self, video_id: str, r: dict[str, Any]) -> VideoMetricRow:
        views = to_int(r.get("views"))
        revenue = to_float(r.get("estimatedRevenue"))
        return VideoMetricRow(
            platform_video_id=video_id,
            day=parse_date(r["day"]),
            views=views,
            impressions=to_int(r.get("videoThumbnailImpressions")),
            ctr=self._ctr(r.get("videoThumbnailImpressionsClickRate")),
            watch_time_minutes=to_float(r.get("estimatedMinutesWatched")),
            avg_view_duration_s=to_float(r.get("averageViewDuration")),
            avg_view_pct=to_float(r.get("averageViewPercentage")),
            subscribers_gained=to_int(r.get("subscribersGained")),
            subscribers_lost=to_int(r.get("subscribersLost")),
            likes=to_int(r.get("likes")),
            comments=to_int(r.get("comments")),
            shares=to_int(r.get("shares")),
            estimated_revenue=revenue,
            rpm=compute_rpm(revenue, views),
            shorts_viewed=None,  # no public Analytics API metric
            shorts_swiped_away=None,
        )

    # ------------------------------------------------------------ retention
    def _ensure_durations(self, video_ids: list[str]) -> None:
        missing = [v for v in video_ids if v not in self._durations]
        if not missing or self.youtube is None:
            return
        for batch in chunked(missing, 50):
            if self.quota is not None:
                self.quota.charge("videos.list")
            resp = execute(self.youtube.videos().list(part="contentDetails", id=",".join(batch), maxResults=50),
                           what="videos.list(contentDetails)", max_retries=self.max_retries, sleep=self._sleep)
            for it in resp.get("items") or []:
                d = parse_duration(it.get("contentDetails", {}).get("duration"))
                if d:
                    self._durations[it["id"]] = d

    def retention_at(self, video_id: str, start: date, end: date, seconds: float = RETENTION_POINT_S) -> float | None:
        """Audience-watch ratio at ``seconds`` into the video over ``start..end`` (None if unknown).

        Uses the audience-retention report (dimension ``elapsedVideoTimeRatio``, metric ``audienceWatchRatio``)
        and interpolates at ``seconds / duration``. Returns None for videos not longer than ``seconds``.
        """
        self._ensure_durations([video_id])
        duration = self._durations.get(video_id)
        if not duration or duration <= seconds:
            return None
        try:
            rows = self._query(start, end, dimensions="elapsedVideoTimeRatio", metrics=["audienceWatchRatio"],
                               filters=f"video=={video_id}")
        except HttpError as exc:
            if http_status(exc) in FALLBACK_STATUSES:
                log.warning("retention report unavailable for %s: %s", video_id, http_error_message(exc))
                return None
            raise
        pts = [(to_float(r.get("elapsedVideoTimeRatio")), to_float(r.get("audienceWatchRatio"))) for r in rows]
        return interpolate_retention([(x, y) for x, y in pts if x is not None and y is not None], seconds / duration)

    # ------------------------------------------------------------ MetricsSource
    def list_own_videos(self) -> list[PlatformVideo]:
        """Videos on the channel via the Data API (requires ``youtube``); also caches durations for retention."""
        if self.youtube is None:
            raise RuntimeError("YouTubeMetricsSource.list_own_videos needs a Data API resource (youtube=...)")
        from ytagent.platforms.youtube.data_api import list_own_videos

        videos = list_own_videos(self.youtube, self.quota, max_retries=self.max_retries, sleep=self._sleep)
        for v in videos:
            if v.duration_s:
                self._durations[v.platform_video_id] = v.duration_s
        return videos

    def fetch_video_metrics(self, start: date, end: date, video_ids: list[str]) -> list[VideoMetricRow]:
        """One row per video per day in ``start..end``; ``retention_30s`` is set on each video's latest row."""
        out: list[VideoMetricRow] = []
        ids = list(dict.fromkeys(video_ids))
        if self.retention:
            self._ensure_durations(ids)
        for vid in ids:
            raw = self._query_with_groups(start, end, dimensions="day", base=VIDEO_BASE_METRICS,
                                          groups=VIDEO_GROUPS, filters=f"video=={vid}", sort="day")
            rows = sorted((self._video_row(vid, r) for r in raw if r.get("day")), key=lambda m: m.day)
            if rows and self.retention:
                rows[-1].retention_30s = self.retention_at(vid, start, end)
            out.extend(rows)
        return out

    def fetch_channel_metrics(self, start: date, end: date) -> list[ChannelMetricRow]:
        """Channel totals per day in ``start..end``."""
        raw = self._query_with_groups(start, end, dimensions="day", base=CHANNEL_BASE_METRICS,
                                      groups=CHANNEL_GROUPS, sort="day")
        out = []
        for r in raw:
            if not r.get("day"):
                continue
            views = to_int(r.get("views"))
            revenue = to_float(r.get("estimatedRevenue"))
            out.append(ChannelMetricRow(
                day=parse_date(r["day"]),
                views=views,
                watch_time_minutes=to_float(r.get("estimatedMinutesWatched")),
                subscribers_gained=to_int(r.get("subscribersGained")),
                subscribers_lost=to_int(r.get("subscribersLost")),
                estimated_revenue=revenue,
                rpm=compute_rpm(revenue, views),
            ))
        return sorted(out, key=lambda m: m.day)
