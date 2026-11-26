"""Generic RSS/Atom feeds (e.g. NASA and ESA news for the space niche)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import feedparser

from ytagent.config import ChannelConfig
from ytagent.research.signals import SRC_RSS, TrendSignal, Warn
from ytagent.research.sources import HttpSource, SourceError
from ytagent.research.sources.news import feed_entry_time


class RssSource(HttpSource):
    """Reads any RSS/Atom feed. Items become ``TrendSignal`` (metric_name ``rss_item``)."""

    name = "rss"

    def __init__(self, client=None, *, max_items: int = 20, max_age_days: int = 14, **kw: Any) -> None:
        super().__init__(client, **kw)
        self.max_items = max_items
        self.max_age_days = max_age_days

    def fetch(self, feed_url: str, now: datetime | None = None) -> list[TrendSignal]:
        """Fetch one feed; items older than ``max_age_days`` (relative to ``now``) are skipped."""
        resp = self._get(feed_url, headers={"Accept": "application/rss+xml, application/atom+xml, application/xml;q=0.9, */*;q=0.5"})
        feed = feedparser.parse(resp.content)
        if feed.get("bozo") and not feed.get("entries"):
            raise SourceError(f"feed {feed_url} could not be parsed: {feed.get('bozo_exception')}")
        feed_title = (feed.get("feed") or {}).get("title", "")
        cutoff = (now - timedelta(days=self.max_age_days)) if now else None
        out: list[TrendSignal] = []
        for entry in feed.entries:
            published = feed_entry_time(entry)
            if cutoff and published and published < cutoff:
                continue
            title = (entry.get("title") or "").strip()
            if not title:
                continue
            summary = (entry.get("summary") or "").strip()
            out.append(TrendSignal(
                source=SRC_RSS,
                title=title,
                url=entry.get("link"),
                metric=1.0,
                metric_name="rss_item",
                published_at=published,
                extra={"feed": feed_url, "feed_title": feed_title, "summary": summary[:400]},
            ))
            if len(out) >= self.max_items:
                break
        return out

    def collect(self, cfg: ChannelConfig, now: datetime, warn: Warn) -> list[TrendSignal]:
        """Read every ``research.rss_feeds`` entry; one broken feed is a warning."""
        out: list[TrendSignal] = []
        for url in cfg.research.rss_feeds:
            try:
                out.extend(self.fetch(url, now))
            except SourceError as e:
                warn(f"feed {url}: {e}")
        return out
