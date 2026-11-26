"""Google Trends rising searches via the unofficial ``pytrends`` library.

The official Google Trends API is in limited release; ``pytrends`` scrapes the public site and breaks often. It is
an optional extra (``pip install ytagent[trends]``). When it is missing, or Google blocks it, the source is
reported as disabled/failed and research continues without it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from typing import Any
from urllib.parse import quote_plus

from ytagent.config import ChannelConfig
from ytagent.research.signals import SRC_TRENDS, TrendSignal, Warn
from ytagent.research.sources import SourceDisabled, SourceError

log = logging.getLogger(__name__)

BREAKOUT_VALUE = 5000.0  # Google labels >5000% growth "Breakout"
MAX_KEYWORDS_PER_PAYLOAD = 5  # Google Trends compares at most 5 terms at once


def _default_factory() -> Callable[..., Any]:
    try:
        from pytrends.request import TrendReq  # type: ignore[import-not-found]
    except ImportError as e:
        raise SourceDisabled("pytrends is not installed (optional extra 'trends'); Google Trends skipped") from e
    return TrendReq


def _records(frame: Any) -> list[dict[str, Any]]:
    """pytrends returns pandas DataFrames; accept DataFrames, lists of dicts or None."""
    if frame is None:
        return []
    if hasattr(frame, "to_dict"):
        return list(frame.to_dict("records"))
    if isinstance(frame, list):
        return [dict(r) for r in frame]
    return []


def _value(v: Any) -> float:
    if isinstance(v, str):
        return BREAKOUT_VALUE if v.strip().lower().startswith("breakout") else float(v.rstrip("%+").replace(",", ""))
    return float(v)


class GoogleTrendsSource:
    """Rising related queries for a channel's seed keywords (``metric_name='trends_rising_pct'``)."""

    name = "google_trends"

    def __init__(self, trendreq_factory: Callable[..., Any] | None = None, *, hl: str = "en-US", tz: int = 0,
                 timeframe: str = "now 7-d", per_keyword: int = 5) -> None:
        self._factory = trendreq_factory
        self.hl, self.tz, self.timeframe, self.per_keyword = hl, tz, timeframe, per_keyword

    def _client(self) -> Any:
        factory = self._factory or _default_factory()
        return factory(hl=self.hl, tz=self.tz)

    def fetch(self, keywords: list[str], geo: str = "US", now: datetime | None = None) -> list[TrendSignal]:
        """Rising related queries for up to 5 keywords per payload. Raises ``SourceDisabled`` without pytrends."""
        kws = [k for k in keywords if k.strip()]
        if not kws:
            return []
        client = self._client()
        out: list[TrendSignal] = []
        for i in range(0, len(kws), MAX_KEYWORDS_PER_PAYLOAD):
            batch = kws[i:i + MAX_KEYWORDS_PER_PAYLOAD]
            try:
                client.build_payload(batch, timeframe=self.timeframe, geo=geo)
                related = client.related_queries() or {}
            except Exception as e:  # pytrends raises assorted errors (429 ResponseError, JSON errors ...)
                raise SourceError(f"pytrends failed for {batch}: {type(e).__name__}: {e}") from e
            for kw in batch:
                rising = _records((related.get(kw) or {}).get("rising"))
                for row in rising[: self.per_keyword]:
                    q = str(row.get("query") or "").strip()
                    if not q:
                        continue
                    try:
                        val = _value(row.get("value", 0))
                    except (TypeError, ValueError):
                        val = 0.0
                    out.append(TrendSignal(
                        source=SRC_TRENDS,
                        title=q,
                        url=f"https://trends.google.com/trends/explore?q={quote_plus(q)}&geo={geo}",
                        metric=val,
                        metric_name="trends_rising_pct",
                        published_at=now,
                        extra={"seed": kw, "geo": geo, "timeframe": self.timeframe},
                    ))
        return out

    def collect(self, cfg: ChannelConfig, now: datetime, warn: Warn) -> list[TrendSignal]:
        """Runs only when ``research.use_google_trends`` is on; geo = first configured YouTube region."""
        if not cfg.research.use_google_trends:
            return []
        geo = (cfg.research.youtube_regions or ["US"])[0]
        return self.fetch(list(cfg.research.seed_keywords), geo=geo, now=now)
