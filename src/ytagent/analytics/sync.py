"""Analytics sync: copy our own channels' videos and metrics into the data store (Module 1).

The sync depends only on the :class:`ytagent.platforms.base.MetricsSource` protocol, so the YouTube Analytics and
Facebook Page-insights clients can evolve independently and tests can use fakes.

Data contracts
--------------
* **YouTube-like sources** return one row per video per day holding that day's values.
* **Facebook sources** return *lifetime cumulative* totals as of ``row.day``. Additive counters are converted to
  daily values: ``daily = lifetime - sum(stored daily values for that video/platform on earlier days)``, clamped
  at 0 (a negative result is logged as a warning). Non-additive fields (averages, ratios, RPM) are stored as-is.
  A source can override the detection by exposing ``metrics_are_cumulative: bool``.

Opening balances (Facebook)
---------------------------
The first time a long-lived video is synced, its first fetched row's lifetime total contains every view since
publish. Writing that total onto a single day would make that day (and its month's revenue) look enormous and
would poison per-video baselines. So when there is no stored history before a row and no earlier opening balance
exists, the row becomes an *opening balance* only if the video predates our tracking of the Page: it was published
before the channel's first Facebook sync, and more than a day before the row's date. Its lifetime totals are then
remembered (as an ``analytics.facebook_opening_balance`` audit entry) and its additive daily fields stay ``None``;
later days are computed relative to it.

A video published after tracking began (or within a day of the row, e.g. yesterday's upload seen by this morning's
sync) has its whole lifetime attributed to the first synced day instead, so a new video's launch-day views are
never discarded.

Nothing here downloads media, touches video status or compliance flags, or publishes anything.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any, TypeVar

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.db.models import (
    AuditLog,
    Channel,
    ChannelDailyMetric,
    DailyMetric,
    Platform,
    Video,
    VideoFormat,
    VideoStatus,
    utcnow,
)
from ytagent.platforms.base import ChannelMetricRow, MetricsSource, PlatformVideo, VideoMetricRow

__all__ = [
    "ADDITIVE_FIELDS",
    "NON_ADDITIVE_FIELDS",
    "CHANNEL_FIELDS",
    "OPENING_BALANCE_ACTION",
    "RetryPolicy",
    "SyncError",
    "SyncResult",
    "default_window",
    "is_transient_error",
    "sync_channel",
]

log = logging.getLogger(__name__)

T = TypeVar("T")

#: Counters that add up over days. For cumulative (Facebook) sources these are converted lifetime -> daily.
#: ``estimated_revenue`` is included: a lifetime row carries lifetime earnings (see open_issues).
ADDITIVE_FIELDS: tuple[str, ...] = (
    "views",
    "impressions",
    "watch_time_minutes",
    "likes",
    "comments",
    "shares",
    "subscribers_gained",
    "subscribers_lost",
    "shorts_viewed",
    "shorts_swiped_away",
    "estimated_revenue",
)
#: Averages and ratios: stored exactly as reported.
NON_ADDITIVE_FIELDS: tuple[str, ...] = ("ctr", "avg_view_duration_s", "avg_view_pct", "retention_30s", "rpm")
#: Fields copied from :class:`ChannelMetricRow` to :class:`ChannelDailyMetric`.
CHANNEL_FIELDS: tuple[str, ...] = (
    "views",
    "watch_time_minutes",
    "subscribers_gained",
    "subscribers_lost",
    "estimated_revenue",
    "rpm",
)
_INT_FIELDS = frozenset(
    {"views", "impressions", "likes", "comments", "shares", "subscribers_gained", "subscribers_lost",
     "shorts_viewed", "shorts_swiped_away"}
)

OPENING_BALANCE_ACTION = "analytics.facebook_opening_balance"
_TRANSIENT_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_MAX_AUDITED_WARNINGS = 20


# ---------------------------------------------------------------- results / errors
@dataclass
class SyncResult:
    """Summary of one :func:`sync_channel` run."""

    channel_id: int
    platform: Platform
    start: date
    end: date
    videos_created: int = 0
    videos_updated: int = 0
    metric_rows_upserted: int = 0
    channel_rows_upserted: int = 0
    warnings: list[str] = field(default_factory=list)

    def warn(self, message: str) -> None:
        log.warning(message)
        self.warnings.append(message)


class SyncError(RuntimeError):
    """A metrics source call failed (after retries for transient errors)."""

    def __init__(self, phase: str, cause: BaseException):
        super().__init__(f"analytics sync failed during {phase}: {type(cause).__name__}: {cause}")
        self.phase = phase
        self.cause = cause


# ---------------------------------------------------------------- retries
@dataclass
class RetryPolicy:
    """Exponential backoff for transient API errors (429, 5xx, timeouts, dropped connections)."""

    attempts: int = 4
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0
    sleep: Callable[[float], None] = time.sleep

    def delay(self, attempt: int) -> float:
        """Delay before retry number ``attempt`` (1-based)."""
        return min(self.max_delay_s, self.base_delay_s * (2 ** (attempt - 1)))


def is_transient_error(exc: BaseException) -> bool:
    """Best-effort classification of an exception raised by a platform client as retryable.

    Recognises httpx transport errors / status errors, googleapiclient ``HttpError`` (``resp.status``),
    built-in connection and timeout errors, and any exception carrying ``transient = True``.
    """
    if getattr(exc, "transient", False):
        return True
    if isinstance(exc, (httpx.TransportError, ConnectionError, TimeoutError)):
        return True
    status: Any = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "resp", None), "status", None)
    try:
        return int(status) in _TRANSIENT_STATUS
    except (TypeError, ValueError):
        return False


def _call(phase: str, fn: Callable[[], Iterable[T]], policy: RetryPolicy) -> list[T]:
    """Run ``fn`` and fully materialise its result, retrying transient failures with backoff."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return list(fn())
        except Exception as exc:  # noqa: BLE001 - classified below, re-raised as SyncError
            if attempt < policy.attempts and is_transient_error(exc):
                wait = policy.delay(attempt)
                log.warning("%s: transient error (%s), retry %d/%d in %.1fs",
                            phase, exc, attempt, policy.attempts - 1, wait)
                policy.sleep(wait)
                continue
            raise SyncError(phase, exc) from exc


# ---------------------------------------------------------------- helpers
def default_window(today: date | None = None) -> tuple[date, date]:
    """The standard sync window: 28 days ending 2 days ago.

    YouTube Analytics lags about two days, and re-fetching the overlap on every run picks up revised figures.
    """
    today = today or utcnow().date()
    end = today - timedelta(days=2)
    return end - timedelta(days=27), end


def _platform_of(source: MetricsSource) -> Platform:
    raw = getattr(source, "platform", None)
    try:
        return Platform(str(raw).strip().lower())
    except ValueError:
        raise ValueError(f"metrics source has unsupported platform {raw!r}; expected 'youtube' or 'facebook'") from None


def _naive_utc(dt: datetime | None) -> datetime | None:
    if dt is None or dt.tzinfo is None:
        return dt
    return dt.astimezone(UTC).replace(tzinfo=None)


def _id_attr(platform: Platform) -> str:
    return "youtube_video_id" if platform is Platform.YOUTUBE else "facebook_video_id"


def _cast(field_name: str, value: float) -> float | int:
    return int(round(value)) if field_name in _INT_FIELDS else round(float(value), 6)


# ---------------------------------------------------------------- videos
def _upsert_videos(
    session: Session, channel: Channel, platform: Platform, items: list[PlatformVideo], result: SyncResult
) -> dict[str, Video]:
    """Create/refresh Video rows for the source's own videos. Returns platform id -> Video for this channel."""
    id_attr = _id_attr(platform)
    id_col = getattr(Video, id_attr)

    known: dict[str, Video] = {
        getattr(v, id_attr): v
        for v in session.scalars(select(Video).where(Video.channel_id == channel.id, id_col.is_not(None)))
    }
    wanted = [pv.platform_video_id for pv in items if pv.platform_video_id and pv.platform_video_id not in known]
    elsewhere: dict[str, Video] = {}
    if wanted:
        elsewhere = {getattr(v, id_attr): v for v in session.scalars(select(Video).where(id_col.in_(wanted)))}

    manual_candidates: list[Video] | None = None
    seen: set[str] = set()
    for pv in items:
        pid = (pv.platform_video_id or "").strip()
        if not pid:
            result.warn(f"skipped a {platform.value} video with no id (title {pv.title!r})")
            continue
        if pid in seen:
            continue
        seen.add(pid)

        fmt = VideoFormat.SHORT if pv.is_short else VideoFormat.LONG
        published = _naive_utc(pv.published_at)
        title = (pv.title or "")[:200]
        video = known.get(pid)

        if video is None and pid in elsewhere:
            other = elsewhere[pid]
            result.warn(f"{platform.value} video {pid} belongs to channel #{other.channel_id}, "
                        f"not #{channel.id}; left untouched")
            continue

        if video is None:
            if manual_candidates is None:
                manual_candidates = list(session.scalars(select(Video).where(
                    Video.channel_id == channel.id,
                    Video.status == VideoStatus.MANUAL_EXPORTED,
                    id_col.is_(None),
                )))
            for cand in manual_candidates if platform is Platform.YOUTUBE else []:
                if cand.title.strip().casefold() == title.strip().casefold() and title.strip():
                    result.warn(f"{platform.value} video {pid} has the same title as manually exported video "
                                f"#{cand.id}; if it is that upload, run `ytagent publish record-manual {cand.id} "
                                f"{pid}` (the imported copy is then merged into #{cand.id})")
            video = Video(
                channel_id=channel.id,
                format=fmt,
                status=VideoStatus.IMPORTED,
                title=title,
                published_at=published,
                duration_s=pv.duration_s,
                made_for_kids=None,
                contains_synthetic_media=None,
            )
            setattr(video, id_attr, pid)
            session.add(video)
            known[pid] = video
            result.videos_created += 1
            continue

        changed = False
        if video.status is VideoStatus.IMPORTED:
            # Imported videos mirror the platform; compliance flags are never set by the sync.
            for attr, value in (("title", title), ("format", fmt)):
                if value and getattr(video, attr) != value:
                    setattr(video, attr, value)
                    changed = True
            for attr, value in (("published_at", published), ("duration_s", pv.duration_s)):
                if value is not None and getattr(video, attr) != value:
                    setattr(video, attr, value)
                    changed = True
        else:
            # Agent-made video: status, flags, title and publish time belong to the pipeline. Only fill gaps
            # in purely descriptive data.
            if video.duration_s is None and pv.duration_s is not None:
                video.duration_s = pv.duration_s
                changed = True
        if changed:
            result.videos_updated += 1

    session.flush()
    return known


# ---------------------------------------------------------------- daily metrics
def _load_metrics(session: Session, platform: Platform, video_ids: Iterable[int]) -> dict[int, dict[date, DailyMetric]]:
    ids = sorted(set(video_ids))
    out: dict[int, dict[date, DailyMetric]] = defaultdict(dict)
    if not ids:
        return out
    stmt = select(DailyMetric).where(DailyMetric.platform == platform, DailyMetric.video_id.in_(ids))
    for m in session.scalars(stmt):
        out[m.video_id][m.day] = m
    return out


def _get_or_create_metric(
    session: Session, store: dict[int, dict[date, DailyMetric]], video_id: int, platform: Platform, day: date
) -> DailyMetric:
    metric = store[video_id].get(day)
    if metric is None:
        metric = DailyMetric(video_id=video_id, platform=platform, day=day)
        session.add(metric)
        store[video_id][day] = metric
    return metric


def _apply_daily_rows(
    session: Session, platform: Platform, rows: list[VideoMetricRow], by_pid: dict[str, Video], result: SyncResult
) -> None:
    """Upsert daily-valued rows: fields that are not None overwrite, others keep their stored value."""
    store = _load_metrics(session, platform, (v.id for v in by_pid.values()))
    touched: set[tuple[int, date]] = set()
    now = utcnow()
    for row in rows:
        video = by_pid.get(row.platform_video_id)
        if video is None:
            result.warn(f"metrics for unknown {platform.value} video {row.platform_video_id} on {row.day} skipped")
            continue
        metric = _get_or_create_metric(session, store, video.id, platform, row.day)
        for f in ADDITIVE_FIELDS + NON_ADDITIVE_FIELDS:
            value = getattr(row, f)
            if value is not None:
                setattr(metric, f, value)
        metric.fetched_at = now
        touched.add((video.id, row.day))
    result.metric_rows_upserted += len(touched)


def _load_opening_balances(session: Session, video_ids: Iterable[int]) -> dict[int, dict[date, dict[str, float]]]:
    ids = [str(i) for i in sorted(set(video_ids))]
    out: dict[int, dict[date, dict[str, float]]] = defaultdict(dict)
    if not ids:
        return out
    stmt = (
        select(AuditLog)
        .where(AuditLog.action == OPENING_BALANCE_ACTION, AuditLog.entity == "video", AuditLog.entity_id.in_(ids))
        .order_by(AuditLog.id)
    )
    for entry in session.scalars(stmt):
        details = entry.details or {}
        try:
            day = date.fromisoformat(str(details["day"]))
            lifetime = {k: float(v) for k, v in (details.get("lifetime") or {}).items() if v is not None}
        except (KeyError, ValueError, TypeError):
            log.warning("ignoring malformed opening balance audit entry #%s", entry.id)
            continue
        out[int(entry.entity_id)][day] = lifetime  # later entries (revisions) win
    return out


def _tracked_since(session: Session, channel_id: int, platform: Platform) -> datetime | None:
    """When the first completed sync of this channel/platform ran (None if this is the first one)."""
    stmt = (
        select(AuditLog)
        .where(AuditLog.action == "analytics.sync", AuditLog.entity == "channel",
               AuditLog.entity_id == str(channel_id))
        .order_by(AuditLog.id)
    )
    for entry in session.scalars(stmt):
        if (entry.details or {}).get("platform") == platform.value:
            return entry.at
    return None


def _apply_cumulative_rows(
    session: Session,
    platform: Platform,
    rows: list[VideoMetricRow],
    by_pid: dict[str, Video],
    actor: str,
    result: SyncResult,
    channel_id: int | None = None,
) -> None:
    """Convert lifetime-cumulative rows (Facebook) to daily values and upsert them. See module docstring."""
    store = _load_metrics(session, platform, (v.id for v in by_pid.values()))
    balances = _load_opening_balances(session, (v.id for v in by_pid.values()))
    tracked_since = _tracked_since(session, channel_id, platform) if channel_id is not None else None
    now = utcnow()

    grouped: dict[int, dict[date, VideoMetricRow]] = defaultdict(dict)
    videos: dict[int, Video] = {}
    for row in rows:
        video = by_pid.get(row.platform_video_id)
        if video is None:
            result.warn(f"metrics for unknown {platform.value} video {row.platform_video_id} on {row.day} skipped")
            continue
        grouped[video.id][row.day] = row  # duplicate (video, day) in one fetch: the last one wins
        videos[video.id] = video

    for video_id, day_rows in grouped.items():
        video = videos[video_id]
        history = store[video_id]
        vbal = balances[video_id]
        published_day = video.published_at.date() if video.published_at else None
        published_at = _naive_utc(video.published_at)
        for day in sorted(day_rows):
            row = day_rows[day]
            metric = _get_or_create_metric(session, store, video_id, platform, day)
            for f in NON_ADDITIVE_FIELDS:
                value = getattr(row, f)
                if value is not None:
                    setattr(metric, f, value)
            metric.fetched_at = now

            earlier_balances = [d for d in vbal if d < day]
            anchor_day = max(earlier_balances) if earlier_balances else None
            has_history_before = any(d < day for d in history)
            # New since tracking began (or published within a day of this row): its whole lifetime is new data.
            new_video = published_day is not None and (
                published_day >= day - timedelta(days=1)
                or (tracked_since is not None and published_at is not None and published_at >= tracked_since)
            )
            is_opening = anchor_day is None and not has_history_before and (
                day in vbal or published_day is None or (published_day < day and not new_video)
            )

            lifetime_vals = {f: getattr(row, f) for f in ADDITIVE_FIELDS if getattr(row, f) is not None}
            if is_opening:
                if vbal.get(day) != {k: float(v) for k, v in lifetime_vals.items()}:
                    vbal[day] = {k: float(v) for k, v in lifetime_vals.items()}
                    audit.record(
                        session, actor, OPENING_BALANCE_ACTION, "video", video_id,
                        platform=platform.value, day=day.isoformat(), lifetime=lifetime_vals,
                        reason="no stored history before this day; lifetime totals kept as an opening balance "
                               "instead of being attributed to a single day",
                    )
                    if published_day is None:
                        result.warn(f"{platform.value} video #{video_id} has no publish date; treated {day} as "
                                    f"an opening balance")
                for f in ADDITIVE_FIELDS:
                    setattr(metric, f, None)
                continue

            for f, lifetime in lifetime_vals.items():
                if anchor_day is not None:
                    base = vbal[anchor_day].get(f, 0.0)
                    prior = sum(getattr(m, f) or 0 for d, m in history.items() if anchor_day < d < day)
                else:
                    base = 0.0
                    prior = sum(getattr(m, f) or 0 for d, m in history.items() if d < day)
                daily = float(lifetime) - base - prior
                if daily < 0:
                    result.warn(f"{platform.value} video #{video_id} {f} on {day}: lifetime {lifetime} is below "
                                f"the stored running total ({base + prior:g}); daily value clamped to 0")
                    daily = 0.0
                setattr(metric, f, _cast(f, daily))
        result.metric_rows_upserted += len(day_rows)


# ---------------------------------------------------------------- channel metrics
def _apply_channel_rows(
    session: Session, channel: Channel, platform: Platform, rows: list[ChannelMetricRow], result: SyncResult
) -> None:
    days = {r.day for r in rows}
    if not days:
        return
    existing = {
        m.day: m
        for m in session.scalars(select(ChannelDailyMetric).where(
            ChannelDailyMetric.channel_id == channel.id,
            ChannelDailyMetric.platform == platform,
            ChannelDailyMetric.day.in_(days),
        ))
    }
    now = utcnow()
    for row in rows:
        metric = existing.get(row.day)
        if metric is None:
            metric = ChannelDailyMetric(channel_id=channel.id, platform=platform, day=row.day)
            session.add(metric)
            existing[row.day] = metric
        for f in CHANNEL_FIELDS:
            value = getattr(row, f)
            if value is not None:
                setattr(metric, f, value)
        metric.fetched_at = now
    result.channel_rows_upserted += len(days)


# ---------------------------------------------------------------- entry point
def sync_channel(
    session: Session,
    channel: Channel,
    source: MetricsSource,
    start: date,
    end: date,
    actor: str = audit.agent("analytics"),
    *,
    retry: RetryPolicy | None = None,
) -> SyncResult:
    """Sync one channel's videos, per-video daily metrics and channel daily metrics from ``source``.

    Upserts are idempotent: re-running the same window rewrites the same rows. The caller owns the transaction
    (the session is flushed, not committed). Transient source errors are retried with exponential backoff; a
    permanent failure raises :class:`SyncError`.

    Args:
        session: open SQLAlchemy session.
        channel: the channel being synced.
        source: a ``MetricsSource`` for one platform (``source.platform`` is "youtube" or "facebook").
        start: first day (inclusive) to fetch metrics for.
        end: last day (inclusive); see :func:`default_window`.
        actor: audit actor, normally ``agent:analytics`` or ``system``.
        retry: backoff policy for transient errors.
    """
    if start > end:
        raise ValueError(f"sync window start {start} is after end {end}")
    if channel.id is None:
        session.flush()
    platform = _platform_of(source)
    policy = retry or RetryPolicy()
    result = SyncResult(channel_id=channel.id, platform=platform, start=start, end=end)

    if platform is Platform.YOUTUBE and not channel.youtube_channel_id:
        result.warn(f"channel {channel.key!r} has no youtube_channel_id configured")
    if platform is Platform.FACEBOOK and not channel.facebook_page_id:
        result.warn(f"channel {channel.key!r} has no facebook_page_id configured")

    items = _call("list_own_videos", source.list_own_videos, policy)
    by_pid = _upsert_videos(session, channel, platform, items, result)

    video_ids = sorted(by_pid)
    if video_ids:
        rows = _call("fetch_video_metrics", lambda: source.fetch_video_metrics(start, end, video_ids), policy)
        cumulative = getattr(source, "metrics_are_cumulative", platform is Platform.FACEBOOK)
        if cumulative:
            _apply_cumulative_rows(session, platform, rows, by_pid, actor, result, channel.id)
        else:
            _apply_daily_rows(session, platform, rows, by_pid, result)

    channel_rows = _call("fetch_channel_metrics", lambda: source.fetch_channel_metrics(start, end), policy)
    _apply_channel_rows(session, channel, platform, channel_rows, result)
    session.flush()

    audit.record(
        session, actor, "analytics.sync", "channel", channel.id,
        platform=platform.value, start=start.isoformat(), end=end.isoformat(),
        videos_created=result.videos_created, videos_updated=result.videos_updated,
        metric_rows_upserted=result.metric_rows_upserted, channel_rows_upserted=result.channel_rows_upserted,
        warning_count=len(result.warnings), warnings=result.warnings[:_MAX_AUDITED_WARNINGS],
    )
    session.flush()
    log.info("analytics sync %s/%s %s..%s: %d new videos, %d updated, %d metric rows, %d channel rows, %d warnings",
             channel.key, platform.value, start, end, result.videos_created, result.videos_updated,
             result.metric_rows_upserted, result.channel_rows_upserted, len(result.warnings))
    return result
