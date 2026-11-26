"""Facebook Page video analytics via the Graph API (Module 1).

CONTRACT - Facebook video metrics are LIFETIME CUMULATIVE totals
================================================================
``/{video_id}/video_insights`` only exposes lifetime values. Every ``VideoMetricRow`` returned by
:meth:`FacebookMetricsSource.fetch_video_metrics` therefore carries the video's **lifetime cumulative totals as of
``row.day``**, where ``row.day`` is the ``end`` date passed in (call it with ``end`` = today / the sync date, since
Graph returns values as of "now"). The analytics sync converts consecutive snapshots into daily deltas before
writing ``DailyMetric``; nothing here is a per-day value. ``avg_view_duration_s`` is a lifetime average and
should be stored as-is, not differenced.

Channel-level ``/{page_id}/insights`` metrics requested with ``period=day`` ARE per-day values.

Meta deprecates insights metrics regularly. Metric names are configurable, and a metric Graph rejects with error
100 is dropped (logged once, remembered in ``dropped_metrics``) instead of failing the whole sync. Drops are kept
per kind of object (Reels, Page videos, the Page itself): Reels support a different insights metric set, so a
metric a Reel rejects is not dropped for the Page videos that follow it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

from ytagent.platforms.base import ChannelMetricRow, PlatformVideo, VideoMetricRow
from ytagent.platforms.facebook.graph import FacebookAPIError, GraphClient

log = logging.getLogger(__name__)

INVALID_PARAM_CODE = 100
OBJECT_MISSING_SUBCODE = 33  # "Object does not exist / cannot be loaded due to missing permissions"
INSIGHTS_MAX_RANGE_DAYS = 90  # Graph limits since/until windows to ~93 days

VIDEO_LIST_FIELDS = "id,title,description,created_time,length"


@dataclass(frozen=True)
class MetricSpec:
    """Maps one Graph insights metric onto a ``VideoMetricRow`` / ``ChannelMetricRow`` field.

    ``scale`` multiplies the raw value (e.g. ms -> s is 0.001). ``integer`` rounds to int.
    """

    graph_name: str
    field: str
    scale: float = 1.0
    integer: bool = False

    def convert(self, value: Any) -> int | float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            return None
        try:
            v = float(value) * self.scale
        except ValueError:
            return None
        return int(round(v)) if self.integer else v


#: Lifetime video metrics. ``total_video_avg_time_watched`` and ``total_video_view_total_time`` are in ms.
DEFAULT_VIDEO_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("total_video_views", "views", integer=True),
    MetricSpec("total_video_impressions", "impressions", integer=True),
    MetricSpec("total_video_avg_time_watched", "avg_view_duration_s", scale=1 / 1000),
    MetricSpec("total_video_view_total_time", "watch_time_minutes", scale=1 / 60_000),
)

#: Lifetime Reel metrics. Reels expose their own set (names and units to verify against Meta's current docs); a
#: name Graph rejects is dropped for Reels only. ``blue_reels_play_count`` overrides ``total_video_views`` when both
#: are returned because it comes later.
DEFAULT_REEL_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("total_video_views", "views", integer=True),
    MetricSpec("blue_reels_play_count", "views", integer=True),
    MetricSpec("post_video_avg_time_watched", "avg_view_duration_s", scale=1 / 1000),
    MetricSpec("post_video_view_time", "watch_time_minutes", scale=1 / 60_000),
)

KIND_VIDEO = "video"
KIND_REEL = "reel"
KIND_PAGE = "page"

#: Per-day Page metrics.
DEFAULT_CHANNEL_METRICS: tuple[MetricSpec, ...] = (MetricSpec("page_video_views", "views", integer=True),)


def parse_graph_time(value: str | None) -> datetime | None:
    """Parse Graph timestamps (``2026-11-01T12:00:00+0000``) to naive UTC."""
    if not value:
        return None
    try:
        dt = datetime.strptime(value, "%Y-%m-%dT%H:%M:%S%z")
    except ValueError:
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(UTC).replace(tzinfo=None)


def _insight_value(entry: dict[str, Any]) -> Any:
    values = entry.get("values") or []
    if not values:
        return None
    return values[-1].get("value") if isinstance(values[-1], dict) else None


@dataclass
class FacebookMetricsSource:
    """``MetricsSource`` for a Facebook Page.

    IMPORTANT: :meth:`fetch_video_metrics` returns LIFETIME CUMULATIVE totals as of ``row.day`` (= ``end``),
    not per-day values. The analytics sync must difference successive snapshots. See the module docstring.

    Args:
        client: :class:`GraphClient` for the Page.
        video_metrics / reel_metrics / channel_metrics: metric specs; override when Meta renames or deprecates
            metrics. Reels (ids listed from ``/video_reels`` by :meth:`list_own_videos`) use ``reel_metrics``.
        include_reels: also list ``/{page_id}/video_reels`` (marked ``is_short``) in :meth:`list_own_videos`.
        short_max_seconds: Page videos at or under this length are treated as Shorts/Reels.
    """

    client: GraphClient
    video_metrics: Sequence[MetricSpec] = DEFAULT_VIDEO_METRICS
    channel_metrics: Sequence[MetricSpec] = DEFAULT_CHANNEL_METRICS
    reel_metrics: Sequence[MetricSpec] = DEFAULT_REEL_METRICS
    include_reels: bool = True
    short_max_seconds: float = 90.0
    page_size: int = 100
    platform: str = field(default="facebook", init=False)
    dropped_metrics: set[str] = field(default_factory=set, init=False)  # every dropped name (reporting)
    warnings: list[str] = field(default_factory=list, init=False)
    _dropped_by_kind: dict[str, set[str]] = field(default_factory=dict, init=False, repr=False)
    _reel_ids: set[str] = field(default_factory=set, init=False, repr=False)

    # ---------------------------------------------------------------- helpers
    def _warn(self, msg: str) -> None:
        log.warning(msg)
        self.warnings.append(msg)

    def _drop(self, metric: str, exc: FacebookAPIError, kind: str = KIND_PAGE) -> None:
        dropped = self._dropped_by_kind.setdefault(kind, set())
        if metric not in dropped:
            dropped.add(metric)
            self.dropped_metrics.add(metric)
            self._warn(f"Graph rejected insights metric {metric!r} for {kind} objects; dropping it ({exc.message})")

    def _is_dropped(self, metric: str, kind: str) -> bool:
        return metric in self._dropped_by_kind.get(kind, set())

    # ---------------------------------------------------------------- videos
    def list_own_videos(self) -> Iterable[PlatformVideo]:
        """All videos on the Page (and Reels when ``include_reels``), de-duplicated by id."""
        seen: set[str] = set()
        out: list[PlatformVideo] = []
        pid = self.client.page_id
        for item in self.client.paginate(f"/{pid}/videos", fields=VIDEO_LIST_FIELDS, limit=self.page_size):
            v = self._to_platform_video(item, reel=False)
            if v and v.platform_video_id not in seen:
                seen.add(v.platform_video_id)
                out.append(v)
        if self.include_reels:
            try:
                for item in self.client.paginate(f"/{pid}/video_reels", fields=VIDEO_LIST_FIELDS,
                                                 limit=self.page_size):
                    v = self._to_platform_video(item, reel=True)
                    if v:
                        self._reel_ids.add(v.platform_video_id)
                    if v and v.platform_video_id not in seen:
                        seen.add(v.platform_video_id)
                        out.append(v)
            except FacebookAPIError as exc:
                if exc.is_auth_error and exc.code == 190:
                    raise
                self._warn(f"could not list Reels for Page {pid}: {exc}")
        return out

    def _to_platform_video(self, item: dict[str, Any], *, reel: bool) -> PlatformVideo | None:
        vid = item.get("id")
        if not vid:
            return None
        length = item.get("length")
        try:
            duration = float(length) if length is not None else None
        except (TypeError, ValueError):
            duration = None
        title = (item.get("title") or "").strip()
        if not title:  # Reels and some Page videos have no title; fall back to the description's first line
            lines = (item.get("description") or "").strip().splitlines()
            title = lines[0][:100] if lines else ""
        return PlatformVideo(
            platform_video_id=str(vid),
            title=title,
            published_at=parse_graph_time(item.get("created_time")),
            duration_s=duration,
            is_short=reel or (duration is not None and duration <= self.short_max_seconds),
        )

    def fetch_video_metrics(self, start: date, end: date, video_ids: list[str]) -> Iterable[VideoMetricRow]:
        """Lifetime cumulative insights per video, one row per video dated ``end``.

        ``start`` is accepted for protocol compatibility; Graph's video insights have no date range.
        Videos that no longer exist are skipped with a warning; auth errors propagate.
        """
        if end < start:
            raise ValueError("end must be on or after start")
        rows: list[VideoMetricRow] = []
        for vid in video_ids:
            kind = KIND_REEL if str(vid) in self._reel_ids else KIND_VIDEO
            specs = self.reel_metrics if kind == KIND_REEL else self.video_metrics
            values = self._video_insights(vid, specs, kind)
            if values is None:
                continue
            row = VideoMetricRow(platform_video_id=str(vid), day=end)
            for spec in specs:
                if spec.graph_name in values:
                    converted = spec.convert(values[spec.graph_name])
                    if converted is not None:
                        setattr(row, spec.field, converted)
            rows.append(row)
        return rows

    def _active(self, specs: Sequence[MetricSpec], kind: str) -> list[str]:
        return list(dict.fromkeys(s.graph_name for s in specs if not self._is_dropped(s.graph_name, kind)))

    def _video_insights(self, video_id: str, specs: Sequence[MetricSpec] | None = None,
                        kind: str = KIND_VIDEO) -> dict[str, Any] | None:
        metrics = self._active(self.video_metrics if specs is None else specs, kind)
        if not metrics:
            return {}
        path = f"/{video_id}/video_insights"
        try:
            return self._parse_insights(self.client.get(path, metric=",".join(metrics), period="lifetime"))
        except FacebookAPIError as exc:
            if not self._skippable(exc, video_id):
                raise
            if exc.subcode == OBJECT_MISSING_SUBCODE:
                return None
        # One of the metrics is invalid: query individually and drop the offenders.
        values: dict[str, Any] = {}
        for m in metrics:
            try:
                values.update(self._parse_insights(self.client.get(path, metric=m, period="lifetime")))
            except FacebookAPIError as exc:
                if not self._skippable(exc, video_id):
                    raise
                if exc.subcode == OBJECT_MISSING_SUBCODE:
                    return None
                self._drop(m, exc, kind)
        return values

    def _skippable(self, exc: FacebookAPIError, video_id: str) -> bool:
        """True for error 100 (bad metric or missing object); logs missing objects."""
        if exc.code != INVALID_PARAM_CODE:
            return False
        if exc.subcode == OBJECT_MISSING_SUBCODE:
            self._warn(f"facebook video {video_id} not found or not accessible; skipping ({exc.message})")
        return True

    @staticmethod
    def _parse_insights(body: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for entry in body.get("data") or []:
            name = entry.get("name")
            if name:
                out[name] = _insight_value(entry)
        return out

    # ---------------------------------------------------------------- channel
    def fetch_channel_metrics(self, start: date, end: date) -> Iterable[ChannelMetricRow]:
        """Per-day Page metrics from ``/{page_id}/insights`` (``period=day``), one row per day with data.

        Each metric is requested separately so one deprecated metric does not hide the others.
        """
        if end < start:
            raise ValueError("end must be on or after start")
        by_day: dict[date, ChannelMetricRow] = {}
        for spec in self.channel_metrics:
            if self._is_dropped(spec.graph_name, KIND_PAGE):
                continue
            for day, value in self._page_metric_series(spec.graph_name, start, end):
                converted = spec.convert(value)
                if converted is None:
                    continue
                row = by_day.setdefault(day, ChannelMetricRow(day=day))
                setattr(row, spec.field, converted)
        return [by_day[d] for d in sorted(by_day)]

    def _page_metric_series(self, metric: str, start: date, end: date) -> Iterator[tuple[date, Any]]:
        pid = self.client.page_id
        win_start = start
        while win_start <= end:
            win_end = min(end, win_start + timedelta(days=INSIGHTS_MAX_RANGE_DAYS - 1))
            try:
                body = self.client.get(
                    f"/{pid}/insights", metric=metric, period="day",
                    since=win_start.isoformat(), until=(win_end + timedelta(days=1)).isoformat(),
                )
            except FacebookAPIError as exc:
                if exc.code != INVALID_PARAM_CODE:
                    raise
                self._drop(metric, exc, KIND_PAGE)
                return
            for entry in body.get("data") or []:
                if entry.get("name") not in (None, metric) or entry.get("period", "day") != "day":
                    continue
                for point in entry.get("values") or []:
                    day = self._point_day(point)
                    if day is not None and start <= day <= end:
                        yield day, point.get("value")
            win_start = win_end + timedelta(days=1)

    @staticmethod
    def _point_day(point: dict[str, Any]) -> date | None:
        """A daily value's ``end_time`` is the *end* of the day (midnight Pacific, as UTC), so day = end - 1."""
        end_time = point.get("end_time")
        if not end_time:
            return None
        try:
            d = date.fromisoformat(str(end_time)[:10])
        except ValueError:
            return None
        return d - timedelta(days=1)

