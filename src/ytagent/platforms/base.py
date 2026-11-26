"""Platform-neutral data types and interfaces.

Modules depend on these Protocols, never on a concrete client, so analytics, research and publishing can be
tested with fakes and the YouTube / Facebook clients can evolve independently.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Protocol, runtime_checkable


# ---------------------------------------------------------------- publishing
@dataclass
class UploadRequest:
    file_path: str
    title: str
    description: str
    tags: list[str] = field(default_factory=list)
    category_id: str = "28"
    language: str = "en"
    made_for_kids: bool = False
    contains_synthetic_media: bool = False
    is_short: bool = False
    playlist_id: str | None = None
    thumbnail_path: str | None = None
    caption_path: str | None = None  # SRT uploaded as closed captions
    caption_language: str | None = None
    publish_at: datetime | None = None  # UTC; None = stay private (YouTube) / unpublished (Facebook)
    duration_s: float | None = None  # lets a platform pick a format by length (e.g. Facebook Reels are 3-90 s)


@dataclass
class UploadResult:
    platform_video_id: str
    status: str  # platform's own status string, e.g. "private", "scheduled", "processing"
    raw: dict = field(default_factory=dict)


@runtime_checkable
class VideoPublisher(Protocol):
    platform: str

    def upload(self, req: UploadRequest) -> UploadResult: ...

    def schedule(self, platform_video_id: str, publish_at: datetime) -> None:
        """Set a future public time on an already-uploaded private/unpublished video."""

    def get_status(self, platform_video_id: str) -> dict: ...

    # Optional (not part of the runtime check): ``cancel_schedule(platform_video_id)`` stops a scheduled post from
    # going public. The publisher calls it on the other platforms when YouTube rejects the upload.
    # Optional: ``validate_publish_at(dt)`` raising ValueError and ``max_schedule_ahead: timedelta`` let the
    # publisher pre-flight a platform's scheduling window before any platform is touched.


# ---------------------------------------------------------------- analytics
@dataclass
class VideoMetricRow:
    platform_video_id: str
    day: date
    views: int | None = None
    impressions: int | None = None
    ctr: float | None = None  # 0..1
    watch_time_minutes: float | None = None
    avg_view_duration_s: float | None = None
    avg_view_pct: float | None = None  # 0..100
    retention_30s: float | None = None  # 0..1
    shorts_viewed: int | None = None
    shorts_swiped_away: int | None = None
    subscribers_gained: int | None = None
    subscribers_lost: int | None = None
    likes: int | None = None
    comments: int | None = None
    shares: int | None = None
    estimated_revenue: float | None = None  # USD
    rpm: float | None = None


@dataclass
class ChannelMetricRow:
    day: date
    views: int | None = None
    watch_time_minutes: float | None = None
    subscribers_gained: int | None = None
    subscribers_lost: int | None = None
    estimated_revenue: float | None = None
    rpm: float | None = None


@dataclass
class PlatformVideo:
    """A video that exists on one of our own channels / pages."""

    platform_video_id: str
    title: str
    published_at: datetime | None = None
    duration_s: float | None = None
    is_short: bool = False
    privacy_status: str | None = None


@runtime_checkable
class MetricsSource(Protocol):
    platform: str

    def list_own_videos(self) -> Iterable[PlatformVideo]: ...

    def fetch_video_metrics(self, start: date, end: date, video_ids: list[str]) -> Iterable[VideoMetricRow]: ...

    def fetch_channel_metrics(self, start: date, end: date) -> Iterable[ChannelMetricRow]: ...


# ---------------------------------------------------------------- research (public data, read-only)
@dataclass
class PublicVideo:
    video_id: str
    title: str
    channel_id: str
    channel_title: str = ""
    published_at: datetime | None = None
    view_count: int | None = None
    like_count: int | None = None
    comment_count: int | None = None
    duration_s: float | None = None
    category_id: str | None = None
    tags: list[str] = field(default_factory=list)
    description: str = ""
    thumbnail_url: str | None = None
    default_language: str | None = None
    channel_subscriber_count: int | None = None


@runtime_checkable
class PublicVideoSource(Protocol):
    """Read-only public YouTube data. Trending videos are analysed, never downloaded."""

    def most_popular(self, region: str, category_id: str | None = None, max_results: int = 50) -> list[PublicVideo]: ...

    def search_recent(self, query: str, published_after: datetime, max_results: int = 25) -> list[PublicVideo]: ...

    def video_details(self, video_ids: list[str]) -> list[PublicVideo]: ...

    def channel_subscribers(self, channel_ids: list[str]) -> dict[str, int | None]: ...

    def top_comments(self, video_id: str, max_results: int = 50) -> list[str]: ...
