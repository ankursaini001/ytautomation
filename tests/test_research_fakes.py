"""Shared fakes for the research tests (no tests of its own).

``FakePublicSource`` satisfies ``platforms.base.PublicVideoSource`` without any network access.
"""

from __future__ import annotations

from datetime import datetime

from ytagent.config import ChannelConfig, ResearchSources
from ytagent.platforms.base import PublicVideo, PublicVideoSource

NOW = datetime(2026, 11, 24, 12, 0, 0)


class FakePublicSource:
    def __init__(self, *, popular=None, search=None, details=None, subscribers=None, comments=None,
                 fail_search: set[str] | None = None, fail_comments: bool = False):
        self.popular = popular or {}  # (region, category) -> [PublicVideo]
        self.search = search or {}  # query -> [PublicVideo]
        self.details = {v.video_id: v for v in (details or [])}
        self.subscribers = subscribers or {}
        self.comments = comments or {}
        self.fail_search = fail_search or set()
        self.fail_comments = fail_comments
        self.calls: list[tuple] = []

    def most_popular(self, region, category_id=None, max_results=50):
        self.calls.append(("most_popular", region, category_id))
        return list(self.popular.get((region, category_id), []))[:max_results]

    def search_recent(self, query, published_after, max_results=25):
        self.calls.append(("search_recent", query, published_after))
        if query in self.fail_search:
            raise RuntimeError("quota exceeded")
        return list(self.search.get(query, []))[:max_results]

    def video_details(self, video_ids):
        self.calls.append(("video_details", tuple(video_ids)))
        return [self.details[i] for i in video_ids if i in self.details]

    def channel_subscribers(self, channel_ids):
        self.calls.append(("channel_subscribers", tuple(channel_ids)))
        return {c: self.subscribers.get(c) for c in channel_ids}

    def top_comments(self, video_id, max_results=50):
        self.calls.append(("top_comments", video_id))
        if self.fail_comments:
            raise RuntimeError("commentsDisabled")
        return list(self.comments.get(video_id, []))[:max_results]


def vid(video_id: str, *, title: str = "A video", channel_id: str = "UC_other", views: int | None = 10_000,
        published_at: datetime | None = datetime(2026, 11, 20, 12, 0), subs: int | None = None,
        **kw) -> PublicVideo:
    """Build a ``PublicVideo`` with sensible defaults (ids are padded to 11 chars by the caller)."""
    return PublicVideo(video_id=video_id, title=title, channel_id=channel_id, channel_title=kw.pop("channel_title", "Other"),
                       published_at=published_at, view_count=views, channel_subscriber_count=subs, **kw)


def make_cfg(**kw) -> ChannelConfig:
    research = kw.pop("research", None) or ResearchSources(
        youtube_regions=["US"], youtube_category_ids=["28"], seed_keywords=["AI agent"],
        subreddits=["LocalLLaMA"], news_queries=["new AI model"], rss_feeds=[],
    )
    defaults = dict(key="ai_tech", name="AI & Tech", niche="ai_tech", persona="A calm hands-on engineer.",
                    timezone="America/New_York", youtube_channel_id="UC_test", relative_ad_value=0.85,
                    topic_categories=["ai_tools", "llm_news", "tutorials"], research=research)
    defaults.update(kw)
    return ChannelConfig(**defaults)


def test_fake_satisfies_protocol():
    assert isinstance(FakePublicSource(), PublicVideoSource)
