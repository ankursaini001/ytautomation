"""Wikipedia pageview spikes via the Wikimedia REST API.

Two endpoints:

* daily top articles: ``/metrics/pageviews/top/<project>/all-access/<yyyy>/<mm>/<dd>``
* per-article daily views: ``/metrics/pageviews/per-article/<project>/all-access/user/<article>/daily/<start>/<end>``

The spike ratio compares the mean of the last 7 days with the mean of the 28 days before them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from statistics import fmean
from typing import Any
from urllib.parse import quote

from ytagent.config import ChannelConfig
from ytagent.research.signals import SRC_WIKIPEDIA, TrendSignal, Warn
from ytagent.research.sources import HttpSource, SourceError

WIKIMEDIA_REST = "https://wikimedia.org/api/rest_v1"

# Non-article namespaces and housekeeping pages that dominate the top list.
_EXCLUDED_PREFIXES = (
    "Special:", "Wikipedia:", "File:", "Portal:", "Talk:", "User:", "Help:", "Template:", "Category:",
    "Draft:", "Module:", "MediaWiki:", "Book:",
)
_EXCLUDED_EXACT = {"Main_Page", "-", "Undefined"}


def is_content_article(article: str) -> bool:
    """True for ordinary encyclopedia articles (not Main_Page, Special:, other namespaces)."""
    if not article or article in _EXCLUDED_EXACT:
        return False
    return not article.startswith(_EXCLUDED_PREFIXES)


def spike_ratio(daily_views: list[int], recent_days: int = 7, baseline_days: int = 28) -> float | None:
    """Mean of the last ``recent_days`` divided by the mean of the ``baseline_days`` before them.

    The baseline mean is floored at 1 view/day so new articles don't divide by zero. Returns ``None`` when
    fewer than ``recent_days + 7`` days of data are available.
    """
    if len(daily_views) < recent_days + 7:
        return None
    recent = daily_views[-recent_days:]
    baseline = daily_views[-(recent_days + baseline_days):-recent_days]
    return fmean(recent) / max(fmean(baseline), 1.0)


@dataclass
class TopArticle:
    article: str
    views: int
    rank: int

    @property
    def title(self) -> str:
        return self.article.replace("_", " ")


class WikipediaSource(HttpSource):
    """Top articles of the day plus per-article spike ratios for the most relevant ones."""

    name = "wikipedia"

    def __init__(self, client=None, *, top_limit: int = 100, general_keep: int = 10, spike_check: int = 15,
                 min_spike: float = 1.5, **kw: Any) -> None:
        super().__init__(client, **kw)
        self.top_limit = top_limit  # how many top articles to consider
        self.general_keep = general_keep  # top general articles kept even without a keyword match
        self.spike_check = spike_check  # max per-article lookups per run
        self.min_spike = min_spike  # keyword-matched articles below this spike are still kept; general ones dropped

    # -------------------------------------------------------------- raw endpoints
    def top_articles(self, project: str, day: date) -> list[TopArticle]:
        """Most-viewed content articles for ``day`` (housekeeping pages removed)."""
        url = (f"{WIKIMEDIA_REST}/metrics/pageviews/top/{project}/all-access/"
               f"{day.year:04d}/{day.month:02d}/{day.day:02d}")
        data = self._get_json(url)
        try:
            articles = data["items"][0]["articles"]
        except (KeyError, IndexError, TypeError) as e:
            raise SourceError(f"unexpected top-articles payload for {project} {day}") from e
        out = [
            TopArticle(article=a["article"], views=int(a.get("views") or 0), rank=int(a.get("rank") or 0))
            for a in articles
            if is_content_article(a.get("article", ""))
        ]
        return out[: self.top_limit]

    def daily_views(self, project: str, article: str, start: date, end: date) -> list[int]:
        """Daily user (non-bot) views for one article between ``start`` and ``end`` inclusive."""
        art = quote(article.replace(" ", "_"), safe="")
        url = (f"{WIKIMEDIA_REST}/metrics/pageviews/per-article/{project}/all-access/user/{art}/daily/"
               f"{start:%Y%m%d}/{end:%Y%m%d}")
        data = self._get_json(url)
        try:
            items = data["items"]
        except (KeyError, TypeError) as e:
            raise SourceError(f"unexpected per-article payload for {article}") from e
        by_day = {str(it.get("timestamp", ""))[:8]: int(it.get("views") or 0) for it in items}
        # Fill gaps (days with zero views are omitted by the API) so the windows line up.
        days = (end - start).days + 1
        return [by_day.get(f"{start + timedelta(days=i):%Y%m%d}", 0) for i in range(days)]

    def article_spike(self, project: str, article: str, end: date) -> float | None:
        """Spike ratio (last 7 days vs previous 28) ending on ``end``."""
        start = end - timedelta(days=34)
        return spike_ratio(self.daily_views(project, article, start, end))

    # -------------------------------------------------------------- signals
    def fetch(self, project: str, now: datetime, keywords: list[str] | None = None,
              warn: Warn | None = None) -> list[TrendSignal]:
        """Signals for the latest complete day's top articles, keyword-relevant ones first, with spike ratios.

        The API publishes a day's data a few hours after UTC midnight, so yesterday is tried first, then the
        day before.
        """
        tops: list[TopArticle] = []
        day = (now - timedelta(days=1)).date()
        last_err: Exception | None = None
        for back in range(2):
            try:
                tops = self.top_articles(project, day - timedelta(days=back))
                day = day - timedelta(days=back)
                break
            except SourceError as e:
                last_err = e
        else:
            raise SourceError(f"no top-articles data for {project}: {last_err}")

        patterns = [re.compile(rf"\b{re.escape(k.lower())}", re.I) for k in (keywords or []) if k.strip()]
        matched = [a for a in tops if any(p.search(a.title) for p in patterns)]
        general = [a for a in tops if a not in matched][: self.general_keep]
        candidates = matched + general

        out: list[TrendSignal] = []
        for i, art in enumerate(candidates):
            ratio: float | None = None
            if i < self.spike_check:
                try:
                    ratio = self.article_spike(project, art.article, day)
                except SourceError as e:
                    if warn:
                        warn(f"spike lookup for {art.article}: {e}")
            is_match = art in matched
            if not is_match and ratio is not None and ratio < self.min_spike:
                continue  # a general top article without a spike is just a perennially popular page
            out.append(TrendSignal(
                source=SRC_WIKIPEDIA,
                title=art.title,
                url=f"https://{project}.org/wiki/{quote(art.article, safe='')}",
                metric=round(ratio, 3) if ratio is not None else float(art.views),
                metric_name="wiki_spike_ratio" if ratio is not None else "wiki_daily_views",
                published_at=datetime(day.year, day.month, day.day),
                extra={"daily_views": art.views, "rank": art.rank, "spike_ratio": ratio,
                       "keyword_match": is_match, "project": project},
            ))
        return out

    def collect(self, cfg: ChannelConfig, now: datetime, warn: Warn) -> list[TrendSignal]:
        """Top/spiking articles for the channel's Wikipedia project, matched against its seed keywords."""
        keywords = list(cfg.research.seed_keywords) + [c.replace("_", " ") for c in cfg.topic_categories]
        return self.fetch(cfg.research.wikipedia_project, now, keywords=keywords, warn=warn)
