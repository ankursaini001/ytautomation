"""Trend signals and the collector that gathers them for one channel.

A ``TrendSignal`` is one piece of evidence that people care about something right now: a news article, a Reddit
post's score, a Wikipedia pageview spike, an outlier YouTube video. The ``Collector`` runs every configured source
for a channel and keeps going when one fails, so a Reddit outage never blocks the weekly backlog; each failure is
reported as a warning instead.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import httpx

from ytagent.config import ChannelConfig

if TYPE_CHECKING:  # pragma: no cover
    from ytagent.config import Settings
    from ytagent.platforms.base import PublicVideoSource

log = logging.getLogger(__name__)

# Canonical ``TrendSignal.source`` values.
SRC_NEWS = "google_news"
SRC_REDDIT = "reddit"
SRC_WIKIPEDIA = "wikipedia"
SRC_RSS = "rss"
SRC_TRENDS = "google_trends"
SRC_YT_CHART = "youtube_chart"
SRC_YT_OUTLIER = "youtube_outlier"


@dataclass
class TrendSignal:
    """One piece of trend evidence.

    ``metric`` is the source's own strength number (Reddit score, outlier ratio, spike ratio ...) and
    ``metric_name`` says what it is, so scoring can normalise per kind. ``published_at`` is naive UTC.
    """

    source: str
    title: str
    url: str | None = None
    metric: float | None = None
    metric_name: str = ""
    published_at: datetime | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation (used for ``Topic.signals`` and LLM prompts)."""
        d = asdict(self)
        d["published_at"] = self.published_at.isoformat() if self.published_at else None
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrendSignal:
        """Inverse of ``to_dict``."""
        pa = d.get("published_at")
        return cls(
            source=d["source"],
            title=d.get("title", ""),
            url=d.get("url"),
            metric=d.get("metric"),
            metric_name=d.get("metric_name", ""),
            published_at=datetime.fromisoformat(pa) if pa else None,
            extra=dict(d.get("extra") or {}),
        )


Warn = Callable[[str], None]


@runtime_checkable
class SignalSource(Protocol):
    """Anything the collector can run. ``collect`` reports partial failures through ``warn`` and returns what it got."""

    name: str

    def collect(self, cfg: ChannelConfig, now: datetime, warn: Warn) -> list[TrendSignal]: ...


@dataclass
class CollectionResult:
    signals: list[TrendSignal]
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)  # source name -> number of signals kept


def _naive_utc(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(UTC).replace(tzinfo=None)
    if now.tzinfo is not None:
        return now.astimezone(UTC).replace(tzinfo=None)
    return now


class Collector:
    """Runs a set of sources for a channel; one failing source never stops the others."""

    def __init__(self, sources: Sequence[SignalSource], *, per_source_limit: int | None = None) -> None:
        self.sources = list(sources)
        self.per_source_limit = per_source_limit
        self._owned_clients: list[httpx.Client] = []

    def close(self) -> None:
        """Close HTTP clients this collector created (``Collector.default`` without a client)."""
        for c in self._owned_clients:
            c.close()
        self._owned_clients.clear()

    def __enter__(self) -> Collector:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def collect(self, cfg: ChannelConfig, now: datetime | None = None) -> CollectionResult:
        """Collect signals from every source for ``cfg``. Failures become warnings; duplicates are dropped."""
        now = _naive_utc(now)
        result = CollectionResult(signals=[])
        seen: set[tuple[str, str]] = set()
        for src in self.sources:
            name = getattr(src, "name", type(src).__name__)

            def warn(msg: str, _name: str = name) -> None:
                result.warnings.append(f"{_name}: {msg}")
                log.warning("research source %s: %s", _name, msg)

            try:
                got = list(src.collect(cfg, now, warn))
            except Exception as e:  # isolation: any source error is a warning, never fatal
                from ytagent.research.sources import SourceDisabled

                if isinstance(e, SourceDisabled):
                    warn(f"disabled: {e}")
                else:
                    warn(f"failed: {type(e).__name__}: {e}")
                result.counts[name] = 0
                continue
            if self.per_source_limit is not None:
                got = got[: self.per_source_limit]
            kept = 0
            for sig in got:
                key = (sig.source, (sig.url or sig.title).strip().lower())
                if key in seen:
                    continue
                seen.add(key)
                result.signals.append(sig)
                kept += 1
            result.counts[name] = result.counts.get(name, 0) + kept
        return result

    @classmethod
    def default(
        cls,
        *,
        client: httpx.Client | None = None,
        public_source: PublicVideoSource | None = None,
        settings: Settings | None = None,
        outlier_threshold: float = 3.0,
    ) -> Collector:
        """Collector with every built-in source. YouTube sources are included only when ``public_source`` is given.

        All HTTP sources share one client; if none is passed, one is created and closed by ``Collector.close()``.
        """
        from ytagent.research.sources import build_client
        from ytagent.research.sources.news import GoogleNewsSource
        from ytagent.research.sources.reddit import RedditSource
        from ytagent.research.sources.rss import RssSource
        from ytagent.research.sources.trends import GoogleTrendsSource
        from ytagent.research.sources.wikipedia import WikipediaSource
        from ytagent.research.sources.youtube_trends import YouTubeTrendsSource

        owned = client is None
        if client is None:
            client = build_client(settings.http_user_agent if settings else None)
        sources: list[SignalSource] = [
            GoogleNewsSource(client, settings=settings),
            RedditSource(client, settings=settings),
            WikipediaSource(client, settings=settings),
            RssSource(client, settings=settings),
            GoogleTrendsSource(),
        ]
        if public_source is not None:
            sources.insert(0, YouTubeTrendsSource(public_source, outlier_threshold=outlier_threshold))
        collector = cls(sources)
        if owned:
            collector._owned_clients.append(client)
        return collector


__all__ = [
    "SRC_NEWS",
    "SRC_REDDIT",
    "SRC_RSS",
    "SRC_TRENDS",
    "SRC_WIKIPEDIA",
    "SRC_YT_CHART",
    "SRC_YT_OUTLIER",
    "CollectionResult",
    "Collector",
    "SignalSource",
    "TrendSignal",
    "Warn",
]
