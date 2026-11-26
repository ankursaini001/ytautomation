"""HTTP research sources (all traffic mocked with respx) and the failure-isolating Collector."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import httpx
import pytest
import respx
from test_research_fakes import NOW, make_cfg

from ytagent.config import ResearchSources
from ytagent.research.signals import (
    SRC_NEWS,
    SRC_REDDIT,
    SRC_RSS,
    SRC_TRENDS,
    SRC_WIKIPEDIA,
    Collector,
    TrendSignal,
)
from ytagent.research.sources import SourceDisabled, SourceError, request_with_retry
from ytagent.research.sources.news import GoogleNewsSource
from ytagent.research.sources.reddit import RedditSource
from ytagent.research.sources.rss import RssSource
from ytagent.research.sources.trends import GoogleTrendsSource
from ytagent.research.sources.wikipedia import WikipediaSource, is_content_article, spike_ratio

NO_SLEEP = dict(sleep=lambda s: None)


@pytest.fixture
def client():
    c = httpx.Client(timeout=5)
    yield c
    c.close()


NEWS_RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>new AI model - Google News</title>
<item><title>OpenWidget launches a new reasoning model - Tech Daily</title>
<link>https://news.google.com/rss/articles/abc</link>
<pubDate>Mon, 23 Nov 2026 10:00:00 GMT</pubDate>
<source url="https://techdaily.example">Tech Daily</source></item>
<item><title>Old story - Archive</title><link>https://news.google.com/rss/articles/old</link>
<pubDate>Mon, 02 Mar 2026 10:00:00 GMT</pubDate><source url="https://a.example">Archive</source></item>
</channel></rss>"""


# ---------------------------------------------------------------- retry helper
@respx.mock
def test_retry_on_503_then_success(client):
    route = respx.get("https://api.example/x").mock(side_effect=[httpx.Response(503), httpx.Response(200, json={})])
    sleeps: list[float] = []
    r = request_with_retry(client, "GET", "https://api.example/x", retries=2, backoff=0.5, sleep=sleeps.append)
    assert r.status_code == 200 and route.call_count == 2 and sleeps == [0.5]


@respx.mock
def test_retry_honours_retry_after_and_gives_up(client):
    respx.get("https://api.example/x").mock(return_value=httpx.Response(429, headers={"Retry-After": "7"}))
    sleeps: list[float] = []
    with pytest.raises(SourceError, match="429"):
        request_with_retry(client, "GET", "https://api.example/x", retries=2, sleep=sleeps.append)
    assert sleeps == [7.0, 7.0]


@respx.mock
def test_no_retry_on_404(client):
    route = respx.get("https://api.example/x").mock(return_value=httpx.Response(404))
    with pytest.raises(SourceError, match="404"):
        request_with_retry(client, "GET", "https://api.example/x", retries=3, sleep=lambda s: None)
    assert route.call_count == 1


@respx.mock
def test_retry_on_transport_error(client):
    respx.get("https://api.example/x").mock(side_effect=[httpx.ConnectError("boom"), httpx.Response(200)])
    assert request_with_retry(client, "GET", "https://api.example/x", sleep=lambda s: None).status_code == 200


# ---------------------------------------------------------------- news
@respx.mock
def test_google_news_parses_and_filters_old(client):
    route = respx.get("https://news.google.com/rss/search").mock(return_value=httpx.Response(200, content=NEWS_RSS))
    src = GoogleNewsSource(client, user_agent="test-agent/1", **NO_SLEEP)
    sigs = src.fetch("new AI model", now=NOW)
    assert len(sigs) == 1
    s = sigs[0]
    assert s.source == SRC_NEWS and s.title == "OpenWidget launches a new reasoning model"
    assert s.extra["publisher"] == "Tech Daily" and s.published_at == datetime(2026, 11, 23, 10, 0)
    req = route.calls.last.request
    assert req.url.params["q"] == "new AI model when:7d"
    assert req.url.params["ceid"] == "US:en" and req.url.params["hl"] == "en-US" and req.url.params["gl"] == "US"
    assert req.headers["User-Agent"] == "test-agent/1"


# ---------------------------------------------------------------- reddit
def _reddit_payload():
    return {"data": {"children": [
        {"data": {"title": "Local 70B model beats GPT on my laptop", "score": 2500, "num_comments": 340,
                  "created_utc": 1795000000, "permalink": "/r/LocalLLaMA/comments/abc/x/", "url": "https://i.redd.it/x"}},
        {"data": {"title": "Weekly thread", "score": 50, "stickied": True, "created_utc": 1795000000, "permalink": "/s"}},
        {"data": {"title": "nsfw", "score": 900, "over_18": True, "created_utc": 1795000000, "permalink": "/n"}},
    ]}}


@respx.mock
def test_reddit_top_posts(client):
    route = respx.get("https://www.reddit.com/r/LocalLLaMA/top.json").mock(
        return_value=httpx.Response(200, json=_reddit_payload()))
    sigs = RedditSource(client, user_agent="ua", **NO_SLEEP).fetch("r/LocalLLaMA")
    assert [s.title for s in sigs] == ["Local 70B model beats GPT on my laptop"]
    s = sigs[0]
    assert s.source == SRC_REDDIT and s.metric == 2500 and s.metric_name == "reddit_score"
    assert s.extra["num_comments"] == 340 and s.url == "https://www.reddit.com/r/LocalLLaMA/comments/abc/x/"
    assert s.published_at == datetime(2026, 11, 18, 11, 6, 40)
    params = route.calls.last.request.url.params
    assert params["t"] == "week" and params["limit"] == "25"


@respx.mock
def test_reddit_429_retried_then_ok(client):
    respx.get("https://www.reddit.com/r/space/top.json").mock(side_effect=[
        httpx.Response(429, headers={"Retry-After": "1"}), httpx.Response(200, json=_reddit_payload())])
    assert len(RedditSource(client, user_agent="ua", **NO_SLEEP).fetch("space")) == 1


@respx.mock
def test_reddit_persistent_429_becomes_warning(client):
    respx.get("https://www.reddit.com/r/a/top.json").mock(return_value=httpx.Response(429))
    respx.get("https://www.reddit.com/r/b/top.json").mock(return_value=httpx.Response(200, json=_reddit_payload()))
    cfg = make_cfg(research=ResearchSources(subreddits=["a", "b"]))
    warnings: list[str] = []
    sigs = RedditSource(client, user_agent="ua", retries=1, **NO_SLEEP).collect(cfg, NOW, warnings.append)
    assert len(sigs) == 1 and len(warnings) == 1 and "r/a" in warnings[0] and "429" in warnings[0]


# ---------------------------------------------------------------- wikipedia
def test_is_content_article():
    assert not is_content_article("Main_Page")
    assert not is_content_article("Special:Search")
    assert not is_content_article("Wikipedia:Featured_pictures")
    assert is_content_article("James_Webb_Space_Telescope")


def test_spike_ratio_math():
    views = [100] * 28 + [1000] * 7
    assert spike_ratio(views) == pytest.approx(10.0)
    assert spike_ratio([0] * 28 + [5] * 7) == pytest.approx(5.0)  # baseline floored at 1/day
    assert spike_ratio([1, 2, 3]) is None


def _per_article_items(start: date, recent: int, base: int, days: int = 35):
    return {"items": [
        {"timestamp": f"{start + timedelta(days=i):%Y%m%d}00", "views": recent if i >= days - 7 else base}
        for i in range(days)
    ]}


@respx.mock
def test_wikipedia_top_and_spikes(client):
    top = {"items": [{"articles": [
        {"article": "Main_Page", "views": 5_000_000, "rank": 1},
        {"article": "Special:Search", "views": 900_000, "rank": 2},
        {"article": "Comet_Example", "views": 400_000, "rank": 3},
        {"article": "Black_hole", "views": 120_000, "rank": 4},
        {"article": "Popular_Footballer", "views": 300_000, "rank": 5},
    ]}]}
    respx.get("https://wikimedia.org/api/rest_v1/metrics/pageviews/top/en.wikipedia/all-access/2026/11/23").mock(
        return_value=httpx.Response(200, json=top))
    start, end = date(2026, 10, 20), date(2026, 11, 23)
    base = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user"
    respx.get(f"{base}/Black_hole/daily/20261020/20261123").mock(
        return_value=httpx.Response(200, json=_per_article_items(start, 6000, 1000)))
    respx.get(f"{base}/Comet_Example/daily/20261020/20261123").mock(
        return_value=httpx.Response(200, json=_per_article_items(start, 40000, 1000)))
    respx.get(f"{base}/Popular_Footballer/daily/20261020/20261123").mock(
        return_value=httpx.Response(200, json=_per_article_items(start, 1000, 1000)))
    assert end == (NOW - timedelta(days=1)).date()

    sigs = WikipediaSource(client, user_agent="ua", **NO_SLEEP).fetch("en.wikipedia", NOW, keywords=["black hole"])
    by_title = {s.title: s for s in sigs}
    assert "Main Page" not in by_title and not any(t.startswith("Special") for t in by_title)
    assert by_title["Black hole"].metric == pytest.approx(6.0) and by_title["Black hole"].extra["keyword_match"]
    assert by_title["Comet Example"].metric == pytest.approx(40.0)
    assert "Popular Footballer" not in by_title  # general top article without a spike is dropped
    assert all(s.source == SRC_WIKIPEDIA and s.metric_name == "wiki_spike_ratio" for s in sigs)
    assert sigs[0].title == "Black hole"  # keyword matches first


@respx.mock
def test_wikipedia_falls_back_to_previous_day(client):
    respx.get("https://wikimedia.org/api/rest_v1/metrics/pageviews/top/en.wikipedia/all-access/2026/11/23").mock(
        return_value=httpx.Response(404))
    respx.get("https://wikimedia.org/api/rest_v1/metrics/pageviews/top/en.wikipedia/all-access/2026/11/22").mock(
        return_value=httpx.Response(200, json={"items": [{"articles": [{"article": "X", "views": 5, "rank": 1}]}]}))
    respx.get(url__regex=r".*/per-article/.*").mock(return_value=httpx.Response(404))
    warnings: list[str] = []
    sigs = WikipediaSource(client, user_agent="ua", **NO_SLEEP).fetch("en.wikipedia", NOW, keywords=["x"],
                                                                      warn=warnings.append)
    assert [s.title for s in sigs] == ["X"] and sigs[0].metric_name == "wiki_daily_views"
    assert warnings and "spike lookup" in warnings[0]


# ---------------------------------------------------------------- rss
RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>NASA News</title>
<item><title>Artemis update</title><link>https://www.nasa.gov/a</link><description>Crew news</description>
<pubDate>Sun, 22 Nov 2026 15:00:00 GMT</pubDate></item>
<item><title>Ancient item</title><link>https://www.nasa.gov/b</link><pubDate>Sun, 01 Jun 2025 15:00:00 GMT</pubDate></item>
</channel></rss>"""


@respx.mock
def test_rss_feed(client):
    respx.get("https://www.nasa.gov/news-release/feed/").mock(return_value=httpx.Response(200, content=RSS))
    sigs = RssSource(client, user_agent="ua", **NO_SLEEP).fetch("https://www.nasa.gov/news-release/feed/", NOW)
    assert [s.title for s in sigs] == ["Artemis update"]
    assert sigs[0].source == SRC_RSS and sigs[0].extra["feed_title"] == "NASA News"


@respx.mock
def test_rss_garbage_is_warning(client):
    respx.get("https://feeds.example/bad").mock(return_value=httpx.Response(200, content=b"\x00not xml at all<<<"))
    cfg = make_cfg(research=ResearchSources(rss_feeds=["https://feeds.example/bad"]))
    warnings: list[str] = []
    assert RssSource(client, user_agent="ua", **NO_SLEEP).collect(cfg, NOW, warnings.append) == []
    assert len(warnings) == 1


# ---------------------------------------------------------------- google trends (optional pytrends)
class FakeTrendReq:
    def __init__(self, hl, tz):
        self.payloads = []

    def build_payload(self, kw_list, timeframe, geo):
        self.payloads.append((tuple(kw_list), timeframe, geo))
        self.kws = kw_list

    def related_queries(self):
        return {k: {"rising": [{"query": f"{k} tutorial", "value": 250}, {"query": f"{k} free", "value": "Breakout"}],
                    "top": None} for k in self.kws}


def test_trends_with_fake_pytrends():
    src = GoogleTrendsSource(trendreq_factory=FakeTrendReq)
    sigs = src.fetch(["AI agent"], geo="GB", now=NOW)
    assert [(s.title, s.metric) for s in sigs] == [("AI agent tutorial", 250.0), ("AI agent free", 5000.0)]
    assert all(s.source == SRC_TRENDS and s.extra["geo"] == "GB" for s in sigs)


def test_trends_disabled_when_not_configured():
    cfg = make_cfg(research=ResearchSources(seed_keywords=["x"], use_google_trends=False))
    assert GoogleTrendsSource(trendreq_factory=FakeTrendReq).collect(cfg, NOW, lambda m: None) == []


def test_trends_missing_pytrends_is_disabled_warning(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name.startswith("pytrends"):
            raise ImportError("No module named 'pytrends'")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    cfg = make_cfg(research=ResearchSources(seed_keywords=["AI agent"], use_google_trends=True))
    with pytest.raises(SourceDisabled):
        GoogleTrendsSource().collect(cfg, NOW, lambda m: None)
    res = Collector([GoogleTrendsSource()]).collect(cfg, NOW)
    assert res.signals == [] and len(res.warnings) == 1 and "disabled" in res.warnings[0]


# ---------------------------------------------------------------- collector isolation
class Boom:
    name = "boom"

    def collect(self, cfg, now, warn):
        raise RuntimeError("source exploded")


class Static:
    def __init__(self, name, sigs):
        self.name, self.sigs = name, sigs

    def collect(self, cfg, now, warn):
        warn("partial failure")
        return list(self.sigs)


def test_collector_isolates_failures_and_dedupes():
    s1 = TrendSignal(source="x", title="A", url="https://a")
    s2 = TrendSignal(source="x", title="A again", url="https://a")  # same url -> duplicate
    s3 = TrendSignal(source="x", title="B", url="https://b")
    res = Collector([Boom(), Static("static", [s1, s2, s3])]).collect(make_cfg(), NOW)
    assert [s.title for s in res.signals] == ["A", "B"]
    assert res.counts == {"boom": 0, "static": 2}
    assert any("boom: failed: RuntimeError" in w for w in res.warnings)
    assert "static: partial failure" in res.warnings


@respx.mock
def test_collector_end_to_end_with_reddit_down(client):
    respx.get("https://news.google.com/rss/search").mock(return_value=httpx.Response(200, content=NEWS_RSS))
    respx.get("https://www.reddit.com/r/LocalLLaMA/top.json").mock(return_value=httpx.Response(503))
    respx.get(url__regex=r"https://wikimedia\.org/.*").mock(side_effect=httpx.ConnectError("down"))
    collector = Collector([
        GoogleNewsSource(client, user_agent="ua", **NO_SLEEP),
        RedditSource(client, user_agent="ua", retries=1, **NO_SLEEP),
        WikipediaSource(client, user_agent="ua", retries=0, **NO_SLEEP),
    ])
    res = collector.collect(make_cfg(), NOW)
    assert [s.source for s in res.signals] == [SRC_NEWS]
    assert res.counts["news"] == 1 and res.counts["reddit"] == 0 and res.counts["wikipedia"] == 0
    assert any(w.startswith("reddit:") and "503" in w for w in res.warnings)
    assert any(w.startswith("wikipedia:") for w in res.warnings)


def test_default_collector_includes_youtube_only_with_public_source():
    from test_research_fakes import FakePublicSource

    assert "youtube" not in [s.name for s in Collector.default().sources]
    assert Collector.default(public_source=FakePublicSource()).sources[0].name == "youtube"


def test_signal_roundtrip():
    s = TrendSignal(source="reddit", title="t", url="u", metric=3.0, metric_name="reddit_score",
                    published_at=NOW, extra={"a": 1})
    assert TrendSignal.from_dict(s.to_dict()) == s
