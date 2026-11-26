"""Read-only public YouTube data for trend research (Module 2).

Other creators' videos are *analysed* through metadata, statistics and comments. Nothing here downloads media,
and the class exposes no method that could: it only calls ``videos.list``, ``search.list``, ``channels.list``
and ``commentThreads.list``.

Quota: ``search.list`` costs 100 units per page, so prefer ``most_popular`` and keep ``search_recent`` pages few.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from googleapiclient.errors import HttpError

from ytagent.platforms.base import PublicVideo
from ytagent.platforms.youtube._common import (
    DEFAULT_MAX_RETRIES,
    chunked,
    execute,
    format_rfc3339_z,
    http_error_reasons,
    http_status,
    parse_duration,
    parse_rfc3339,
    to_int,
)
from ytagent.platforms.youtube.quota import QuotaTracker

log = logging.getLogger(__name__)

VIDEO_PARTS = "snippet,statistics,contentDetails"
_THUMB_ORDER = ("maxres", "standard", "high", "medium", "default")


def video_item_to_public(item: dict) -> PublicVideo:
    """Map a ``videos.list`` item (snippet, statistics, contentDetails) to :class:`PublicVideo`."""
    sn = item.get("snippet", {})
    stats = item.get("statistics", {})
    thumbs = sn.get("thumbnails", {}) or {}
    thumb = next((thumbs[k]["url"] for k in _THUMB_ORDER if k in thumbs and thumbs[k].get("url")), None)
    vid = item.get("id")
    if isinstance(vid, dict):  # search results use {"kind":..., "videoId":...}
        vid = vid.get("videoId")
    return PublicVideo(
        video_id=str(vid),
        title=sn.get("title", ""),
        channel_id=sn.get("channelId", ""),
        channel_title=sn.get("channelTitle", ""),
        published_at=parse_rfc3339(sn.get("publishedAt")),
        view_count=to_int(stats.get("viewCount")),
        like_count=to_int(stats.get("likeCount")),  # absent when the owner hides likes
        comment_count=to_int(stats.get("commentCount")),  # absent when comments are disabled
        duration_s=parse_duration(item.get("contentDetails", {}).get("duration")),
        category_id=sn.get("categoryId"),
        tags=list(sn.get("tags", []) or []),
        description=sn.get("description", ""),
        thumbnail_url=thumb,
        default_language=sn.get("defaultLanguage") or sn.get("defaultAudioLanguage"),
    )


class YouTubePublicSource:
    """:class:`ytagent.platforms.base.PublicVideoSource` backed by the YouTube Data API.

    Args:
        youtube: a ``youtube`` v3 resource (fake in tests). If omitted, one is built from ``api_key`` or
            ``credentials``.
        api_key: Google API key for public reads (``developerKey``).
        credentials: OAuth credentials, used when no API key is available.
        quota: optional tracker; when given every call is checked and charged against it.
        with_subscribers: fill ``channel_subscriber_count`` (1 extra unit per 50 channels) so research can
            compute views-per-subscriber outliers.
    """

    def __init__(
        self,
        youtube: Any | None = None,
        *,
        api_key: str | None = None,
        credentials: Any | None = None,
        quota: QuotaTracker | None = None,
        with_subscribers: bool = True,
        max_retries: int = DEFAULT_MAX_RETRIES,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if youtube is None:
            from ytagent.platforms.youtube.auth import build_youtube

            youtube = build_youtube(credentials, developer_key=api_key)
        self.youtube = youtube
        self.quota = quota
        self.with_subscribers = with_subscribers
        self.max_retries = max_retries
        self._sleep = sleep

    @classmethod
    def from_settings(cls, quota: QuotaTracker | None = None, credentials: Any | None = None) -> YouTubePublicSource:
        """Build from ``settings.youtube_api_key`` (falling back to OAuth ``credentials``)."""
        from ytagent.config import get_settings

        key = get_settings().youtube_api_key
        if not key and credentials is None:
            raise ValueError("set YTAGENT_YOUTUBE_API_KEY or pass OAuth credentials for public YouTube reads")
        return cls(api_key=key, credentials=None if key else credentials, quota=quota)

    # ------------------------------------------------------------ plumbing
    def _call(self, op: str, request: Any) -> dict:
        if self.quota is not None:
            self.quota.charge(op)
        return execute(request, what=op, max_retries=self.max_retries, sleep=self._sleep)

    def _enrich(self, videos: list[PublicVideo]) -> list[PublicVideo]:
        if self.with_subscribers and videos:
            subs = self.channel_subscribers([v.channel_id for v in videos if v.channel_id])
            for v in videos:
                v.channel_subscriber_count = subs.get(v.channel_id)
        return videos

    # ------------------------------------------------------------ PublicVideoSource
    def most_popular(self, region: str, category_id: str | None = None, max_results: int = 50) -> list[PublicVideo]:
        """The ``mostPopular`` chart for ``region`` (optionally one category). Empty if the chart doesn't exist."""
        out: list[PublicVideo] = []
        token: str | None = None
        while len(out) < max_results:
            kwargs: dict[str, Any] = {
                "part": VIDEO_PARTS, "chart": "mostPopular", "regionCode": region,
                "maxResults": min(50, max_results - len(out)),
            }
            if category_id:
                kwargs["videoCategoryId"] = category_id
            if token:
                kwargs["pageToken"] = token
            try:
                resp = self._call("videos.list", self.youtube.videos().list(**kwargs))
            except HttpError as exc:
                if http_status(exc) in (400, 404) and "videoChartNotFound" in http_error_reasons(exc):
                    log.info("no mostPopular chart for region=%s category=%s", region, category_id)
                    return []
                raise
            out.extend(video_item_to_public(it) for it in resp.get("items") or [])
            token = resp.get("nextPageToken")
            if not token:
                break
        return self._enrich(out[:max_results])

    def search_recent(self, query: str, published_after: datetime, max_results: int = 25) -> list[PublicVideo]:
        """Most-viewed videos matching ``query`` published after ``published_after`` (100 units per page)."""
        ids: list[str] = []
        token: str | None = None
        while len(ids) < max_results:
            kwargs: dict[str, Any] = {
                "part": "id", "q": query, "type": "video", "order": "viewCount",
                "publishedAfter": format_rfc3339_z(published_after),
                "maxResults": min(50, max_results - len(ids)),
            }
            if token:
                kwargs["pageToken"] = token
            resp = self._call("search.list", self.youtube.search().list(**kwargs))
            for it in resp.get("items") or []:
                vid = (it.get("id") or {}).get("videoId")
                if vid and vid not in ids:
                    ids.append(vid)
            token = resp.get("nextPageToken")
            if not token or not resp.get("items"):
                break
        details = {v.video_id: v for v in self.video_details(ids[:max_results])}
        return [details[i] for i in ids[:max_results] if i in details]  # keep search ranking

    def video_details(self, video_ids: list[str]) -> list[PublicVideo]:
        """Snippet, statistics and duration for ``video_ids`` (batched by 50; unknown ids are skipped)."""
        ids = list(dict.fromkeys(i for i in video_ids if i))
        out: list[PublicVideo] = []
        for batch in chunked(ids, 50):
            resp = self._call(
                "videos.list", self.youtube.videos().list(part=VIDEO_PARTS, id=",".join(batch), maxResults=50)
            )
            out.extend(video_item_to_public(it) for it in resp.get("items") or [])
        return self._enrich(out)

    def channel_subscribers(self, channel_ids: list[str]) -> dict[str, int | None]:
        """Subscriber counts by channel id; None when hidden by the owner or the channel is unknown."""
        ids = list(dict.fromkeys(i for i in channel_ids if i))
        out: dict[str, int | None] = {i: None for i in ids}
        for batch in chunked(ids, 50):
            resp = self._call(
                "channels.list", self.youtube.channels().list(part="statistics", id=",".join(batch), maxResults=50)
            )
            for it in resp.get("items") or []:
                stats = it.get("statistics", {})
                out[it["id"]] = None if stats.get("hiddenSubscriberCount") else to_int(stats.get("subscriberCount"))
        return out

    def top_comments(self, video_id: str, max_results: int = 50) -> list[str]:
        """Top-level comments by relevance as plain text; ``[]`` if comments are disabled."""
        out: list[str] = []
        token: str | None = None
        while len(out) < max_results:
            kwargs: dict[str, Any] = {
                "part": "snippet", "videoId": video_id, "order": "relevance", "textFormat": "plainText",
                "maxResults": min(100, max_results - len(out)),
            }
            if token:
                kwargs["pageToken"] = token
            try:
                resp = self._call("commentThreads.list", self.youtube.commentThreads().list(**kwargs))
            except HttpError as exc:
                if http_status(exc) == 403 and "commentsDisabled" in http_error_reasons(exc):
                    return out
                raise
            for it in resp.get("items") or []:
                sn = it.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
                text = sn.get("textDisplay") or sn.get("textOriginal")
                if text:
                    out.append(text)
            token = resp.get("nextPageToken")
            if not token:
                break
        return out[:max_results]
