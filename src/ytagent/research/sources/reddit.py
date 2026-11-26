"""Reddit: the week's top posts in a channel's subreddits (public JSON listing, read-only)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from ytagent.config import ChannelConfig
from ytagent.research.signals import SRC_REDDIT, TrendSignal, Warn
from ytagent.research.sources import HttpSource, SourceError

REDDIT_BASE = "https://www.reddit.com"


class RedditSource(HttpSource):
    """Top posts per subreddit. ``metric`` is the post score; comments count goes in ``extra``.

    Reddit rate-limits unauthenticated clients hard (HTTP 429); the shared retry honours ``Retry-After``.
    Stickied and NSFW posts are skipped.
    """

    name = "reddit"

    def __init__(self, client=None, *, timeframe: str = "week", limit: int = 25, min_score: int = 10,
                 **kw: Any) -> None:
        settings = kw.get("settings")
        if "user_agent" not in kw:
            from ytagent.config import get_settings

            kw["user_agent"] = (settings or get_settings()).reddit_user_agent
        super().__init__(client, **kw)
        self.timeframe = timeframe
        self.limit = limit
        self.min_score = min_score

    def fetch(self, subreddit: str) -> list[TrendSignal]:
        """Return the top posts of ``r/<subreddit>`` for the configured timeframe."""
        sub = subreddit.strip().removeprefix("r/").strip("/")
        if not sub:
            raise SourceError("empty subreddit name")
        url = f"{REDDIT_BASE}/r/{sub}/top.json"
        data = self._get_json(url, params={"t": self.timeframe, "limit": self.limit, "raw_json": 1})
        try:
            children = data["data"]["children"]
        except (KeyError, TypeError) as e:
            raise SourceError(f"unexpected Reddit payload for r/{sub}") from e
        out: list[TrendSignal] = []
        for child in children:
            post = child.get("data") or {}
            if post.get("stickied") or post.get("over_18"):
                continue
            score = int(post.get("score") or 0)
            if score < self.min_score:
                continue
            created = post.get("created_utc")
            published = (datetime.fromtimestamp(float(created), tz=UTC).replace(tzinfo=None)
                         if created is not None else None)
            permalink = post.get("permalink") or ""
            out.append(TrendSignal(
                source=SRC_REDDIT,
                title=(post.get("title") or "").strip(),
                url=f"{REDDIT_BASE}{permalink}" if permalink else post.get("url"),
                metric=float(score),
                metric_name="reddit_score",
                published_at=published,
                extra={
                    "subreddit": sub,
                    "num_comments": int(post.get("num_comments") or 0),
                    "upvote_ratio": post.get("upvote_ratio"),
                    "link_url": post.get("url"),
                },
            ))
        return out

    def collect(self, cfg: ChannelConfig, now: datetime, warn: Warn) -> list[TrendSignal]:
        """Fetch every configured subreddit; a failing subreddit (429, 403, private) becomes a warning."""
        out: list[TrendSignal] = []
        for sub in cfg.research.subreddits:
            try:
                out.extend(self.fetch(sub))
            except SourceError as e:
                warn(f"r/{sub}: {e}")
        return out
