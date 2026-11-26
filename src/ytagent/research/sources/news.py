"""Google News RSS search: emerging stories for a channel's news queries."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import feedparser

from ytagent.config import ChannelConfig
from ytagent.research.signals import SRC_NEWS, TrendSignal, Warn
from ytagent.research.sources import HttpSource, SourceError

GOOGLE_NEWS_SEARCH_URL = "https://news.google.com/rss/search"


def feed_entry_time(entry: Any) -> datetime | None:
    for key in ("published_parsed", "updated_parsed"):
        st = entry.get(key)
        if st:
            return datetime(*st[:6])  # feedparser normalises to a UTC struct_time
    return None


def _strip_publisher(title: str, publisher: str) -> str:
    """Google News titles end with ' - Publisher'; drop that suffix."""
    if publisher and title.endswith(f" - {publisher}"):
        return title[: -len(publisher) - 3].rstrip()
    return title


class GoogleNewsSource(HttpSource):
    """Searches Google News RSS. Each article becomes a ``TrendSignal`` (metric_name ``news_article``)."""

    name = "news"

    def __init__(self, client=None, *, hl: str = "en-US", gl: str = "US", ceid: str = "US:en",
                 window: str | None = "7d", max_items: int = 20, **kw: Any) -> None:
        super().__init__(client, **kw)
        self.hl, self.gl, self.ceid = hl, gl, ceid
        self.window = window  # appended as " when:7d" to restrict to recent coverage; None disables
        self.max_items = max_items

    def fetch(self, query: str, now: datetime | None = None, max_age_days: int = 14) -> list[TrendSignal]:
        """Return up to ``max_items`` recent articles for ``query`` (older than ``max_age_days`` dropped)."""
        q = f"{query} when:{self.window}" if self.window else query
        resp = self._get(GOOGLE_NEWS_SEARCH_URL, params={"q": q, "hl": self.hl, "gl": self.gl, "ceid": self.ceid})
        feed = feedparser.parse(resp.content)
        if feed.get("bozo") and not feed.get("entries"):
            raise SourceError(f"Google News feed for {query!r} could not be parsed: {feed.get('bozo_exception')}")
        cutoff = (now - timedelta(days=max_age_days)) if now else None
        out: list[TrendSignal] = []
        for entry in feed.entries:
            published = feed_entry_time(entry)
            if cutoff and published and published < cutoff:
                continue
            src = entry.get("source") or {}
            publisher = src.get("title", "") if hasattr(src, "get") else ""
            title = _strip_publisher((entry.get("title") or "").strip(), publisher)
            if not title:
                continue
            out.append(TrendSignal(
                source=SRC_NEWS,
                title=title,
                url=entry.get("link"),
                metric=1.0,
                metric_name="news_article",
                published_at=published,
                extra={"query": query, "publisher": publisher},
            ))
            if len(out) >= self.max_items:
                break
        return out

    def collect(self, cfg: ChannelConfig, now: datetime, warn: Warn) -> list[TrendSignal]:
        """Run every ``research.news_queries`` entry; a failed query is a warning, not an error."""
        out: list[TrendSignal] = []
        for q in cfg.research.news_queries:
            try:
                out.extend(self.fetch(q, now))
            except SourceError as e:
                warn(f"query {q!r}: {e}")
        return out
