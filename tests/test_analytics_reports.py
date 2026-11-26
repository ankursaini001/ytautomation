"""Monthly net revenue and weekly KPIs."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest

from ytagent.analytics import reports
from ytagent.analytics.ledger import record_cost, record_policy_event
from ytagent.analytics.reports import (
    DIP_NOTE,
    JANUARY_NOTE,
    monthly_net_revenue,
    render_markdown,
    weekly_kpis,
    write_report,
)
from ytagent.db.models import (
    Channel,
    ChannelDailyMetric,
    CostCategory,
    DailyMetric,
    Platform,
    VideoFormat,
    VideoStatus,
)

KPI_NAMES = [
    "Net revenue (month to date)",
    "Revenue per video",
    "RPM",
    "Click-through rate",
    "Retention at 30 seconds",
    "Average view duration",
    "Shorts viewed vs swiped away",
    "Subscribers per 1,000 views",
    "Copyright claims, strikes, policy warnings",
]


def _dm(session, video, day, platform=Platform.YOUTUBE, **kw):
    m = DailyMetric(video_id=video.id, platform=platform, day=day, **kw)
    session.add(m)
    return m


def _cm(session, channel, day, platform=Platform.YOUTUBE, **kw):
    m = ChannelDailyMetric(channel_id=channel.id, platform=platform, day=day, **kw)
    session.add(m)
    return m


# ---------------------------------------------------------------- net revenue
def test_revenue_is_never_double_counted(session, channel, make_video):
    a = make_video(status=VideoStatus.IMPORTED, youtube_video_id="a")
    b = make_video(status=VideoStatus.IMPORTED, youtube_video_id="b", facebook_video_id="fa")
    d1, d2 = date(2026, 10, 5), date(2026, 10, 6)
    # day 1: channel-level revenue exists -> per-video revenue ignored for that (channel, platform, day)
    _cm(session, channel, d1, estimated_revenue=10.0)
    _dm(session, a, d1, estimated_revenue=4.0)
    _dm(session, b, d1, estimated_revenue=5.0)
    # day 2: no channel-level revenue (row exists but revenue None) -> sum of per-video revenue
    _cm(session, channel, d2, views=100, estimated_revenue=None)
    _dm(session, a, d2, estimated_revenue=1.5)
    _dm(session, b, d2, estimated_revenue=None)
    # facebook: only per-video revenue
    _dm(session, b, d1, platform=Platform.FACEBOOK, estimated_revenue=0.75)
    session.flush()

    r = monthly_net_revenue(session, 2026, 10, channel, today=date(2026, 11, 24))
    assert r.revenue == pytest.approx(10.0 + 1.5 + 0.75)
    assert r.by_platform == pytest.approx({"facebook": 0.75, "youtube": 11.5})
    assert r.data_through == d2


def test_net_revenue_with_costs_and_previous_month(session, channel, make_video):
    v = make_video(status=VideoStatus.IMPORTED, youtube_video_id="a")
    _cm(session, channel, date(2026, 9, 10), estimated_revenue=100.0)
    _cm(session, channel, date(2026, 10, 10), estimated_revenue=150.0)
    _dm(session, v, date(2026, 10, 10), estimated_revenue=999.0)  # ignored, channel-level present
    session.flush()
    record_cost(session, date(2026, 9, 3), CostCategory.LLM, 20, "Sep LLM", channel=channel)
    record_cost(session, date(2026, 10, 3), CostCategory.LLM, 30, "Oct LLM", channel=channel)
    record_cost(session, date(2026, 10, 4), CostCategory.SERVER, 15, "VPS (shared)")

    r = monthly_net_revenue(session, 2026, 10, today=date(2026, 11, 24))  # all channels
    assert (r.revenue, r.costs, r.net) == (150.0, 45.0, 105.0)
    assert r.by_category == {"llm": 30.0, "server": 15.0}
    assert r.previous_net == 80.0 and r.change_pct == pytest.approx(31.25)
    assert DIP_NOTE in r.notes and JANUARY_NOTE not in r.notes

    r = monthly_net_revenue(session, 2026, 10, channel, today=date(2026, 11, 24))
    assert (r.costs, r.net, r.shared_costs_excluded) == (30.0, 120.0, 15.0)
    assert any("shared (unallocated) costs are excluded" in n and "$15.00" in n for n in r.notes)


def test_january_note_dip_note_and_missing_previous(session, channel):
    _cm(session, channel, date(2026, 12, 15), estimated_revenue=200.0)
    _cm(session, channel, date(2027, 1, 15), estimated_revenue=120.0)
    session.flush()
    r = monthly_net_revenue(session, 2027, 1, channel, today=date(2027, 3, 1))
    assert JANUARY_NOTE in r.notes
    assert any("a dip triggers diagnosis, not more uploads" in n for n in r.notes)
    assert r.change_pct == pytest.approx(-40.0)
    assert any("below December 2026" in n for n in r.notes)

    r = monthly_net_revenue(session, 2026, 12, channel, today=date(2027, 3, 1))
    assert r.previous_net is None and r.change_pct is None
    assert any("no month-over-month comparison" in n for n in r.notes)


def test_in_progress_month_and_facebook_export_note(session, channel):
    channel.facebook_page_id = "page"
    _cm(session, channel, date(2026, 11, 20), estimated_revenue=5.0)
    session.flush()
    r = monthly_net_revenue(session, 2026, 11, channel, today=date(2026, 11, 24))
    assert any("Month in progress" in n and "2026-11-20" in n for n in r.notes)
    assert any("Professional Dashboard" in n for n in r.notes)
    with pytest.raises(ValueError):
        monthly_net_revenue(session, 2026, 13)


def test_net_revenue_markdown(session, channel):
    _cm(session, channel, date(2026, 10, 1), estimated_revenue=12.5)
    session.flush()
    record_cost(session, date(2026, 10, 2), "gpu", 20.0, "render")
    md = render_markdown(monthly_net_revenue(session, 2026, 10, today=date(2026, 12, 1)))
    assert "# Net revenue - October 2026 (all channels)" in md
    assert "| **Net** | **-$7.50** |" in md and "| gpu | $20.00 |" in md
    assert "a dip triggers diagnosis, not more uploads" in md


# ---------------------------------------------------------------- weekly KPIs
WEEK_END = date(2026, 11, 22)  # Sunday


def _history(session, channel, long_v, short_v, *, weeks=13, scale_last_week=1.0, shorts=True):
    """Constant daily metrics for ``weeks`` weeks ending WEEK_END; the last week can be scaled."""
    first = WEEK_END - timedelta(days=7 * weeks - 1)
    day = first
    while day <= WEEK_END:
        s = scale_last_week if day > WEEK_END - timedelta(days=7) else 1.0
        _dm(session, long_v, day, views=1000, impressions=10000, ctr=0.05 * s, retention_30s=0.6 * s,
            avg_view_duration_s=240.0 * s, estimated_revenue=5.0 * s, subscribers_gained=10, subscribers_lost=0)
        _dm(session, short_v, day, views=1000, estimated_revenue=0.5 * s,
            shorts_viewed=700 if shorts else None, shorts_swiped_away=int(300 / s) if shorts else None)
        day += timedelta(days=1)
    session.flush()


@pytest.fixture
def pair(make_video):
    long_v = make_video(status=VideoStatus.IMPORTED, youtube_video_id="L", published_at=datetime(2026, 1, 1))
    short_v = make_video(status=VideoStatus.IMPORTED, youtube_video_id="S", format=VideoFormat.SHORT,
                         published_at=datetime(2026, 1, 1))
    return long_v, short_v


def test_weekly_kpis_exact_list_and_good_statuses(session, channel, pair):
    _history(session, channel, *pair, scale_last_week=1.2)
    report = weekly_kpis(session, channel, WEEK_END)
    assert [k.name for k in report.kpis] == KPI_NAMES
    assert report.week_start == date(2026, 11, 16)
    for name in KPI_NAMES[1:7]:
        assert report.get(name).status == "good", name
    rpv = report.get("Revenue per video")
    assert rpv.value == pytest.approx(7 * 5.5 * 1.2 / 2) and rpv.comparator == pytest.approx(7 * 5.5 / 2)
    assert rpv.comparator_label.startswith("channel average")
    assert report.get("RPM").value == pytest.approx(5.5 * 1.2 / 2000 * 1000)
    assert report.get("Click-through rate").comparator_label.startswith("channel median")
    assert report.get("Click-through rate").value == pytest.approx(0.06)
    assert report.get("Shorts viewed vs swiped away").value == pytest.approx(700 / (700 + 250))
    # constant subs rate both months -> good (equal to comparator)
    subs = report.get("Subscribers per 1,000 views")
    assert subs.value == pytest.approx(5.0) and subs.comparator == pytest.approx(5.0) and subs.status == "good"
    assert subs.comparator_label.startswith("previous month")
    safety = report.get("Copyright claims, strikes, policy warnings")
    assert (safety.value, safety.comparator, safety.status, safety.comparator_label) == (0, 0, "good", "target: zero")
    assert DIP_NOTE in report.notes


def test_weekly_kpis_bad_and_watch(session, channel, pair):
    _history(session, channel, *pair, scale_last_week=0.5)
    report = weekly_kpis(session, channel, WEEK_END)
    for name in ("Revenue per video", "RPM", "Click-through rate", "Retention at 30 seconds",
                 "Average view duration", "Shorts viewed vs swiped away"):
        assert report.get(name).status == "bad", name


def test_weekly_kpis_watch_band(session, channel, pair):
    _history(session, channel, *pair, scale_last_week=0.95)
    report = weekly_kpis(session, channel, WEEK_END)
    assert report.get("Click-through rate").status == "watch"
    assert report.get("Retention at 30 seconds").status == "watch"


def test_net_revenue_mtd_vs_previous_month_same_period(session, channel, pair):
    long_v, _ = pair
    for d in range(1, 31):
        _cm(session, channel, date(2026, 10, d), estimated_revenue=10.0)
    for d in range(1, 21):  # data through Nov 20 (2-day lag before WEEK_END)
        _cm(session, channel, date(2026, 11, d), estimated_revenue=12.0)
    session.flush()
    record_cost(session, date(2026, 11, 2), CostCategory.LLM, 40.0, "x", channel=channel)
    record_cost(session, date(2026, 10, 25), CostCategory.LLM, 999.0, "after same period", channel=channel)
    k = weekly_kpis(session, channel, WEEK_END).get("Net revenue (month to date)")
    assert k.value == pytest.approx(20 * 12.0 - 40.0)
    assert k.comparator == pytest.approx(20 * 10.0)  # Oct 1-20 only, the Oct 25 cost is outside
    assert k.status == "good" and "Oct 1-20" in k.comparator_label


def test_kpis_with_no_data_are_na_and_not_available(session, channel):
    report = weekly_kpis(session, channel, WEEK_END)
    for k in report.kpis[:-1]:
        assert k.status == "n/a" and k.value is None, k.name
    md = render_markdown(report)
    assert "not available" in md
    assert "| Shorts viewed vs swiped away | not available |" in md


def test_shorts_none_safe(session, channel, pair):
    _history(session, channel, *pair, shorts=False)
    k = weekly_kpis(session, channel, WEEK_END).get("Shorts viewed vs swiped away")
    assert k.value is None and k.status == "n/a" and "not available" in k.detail


def test_policy_kpi_statuses(session, channel):
    record_policy_event(session, channel, "claim", {"claimant": "x"}, "human:owner", occurred_at=date(2026, 11, 18))
    k = weekly_kpis(session, channel, WEEK_END).get("Copyright claims, strikes, policy warnings")
    assert (k.value, k.status) == (1, "watch")

    record_policy_event(session, channel, "strike", {}, "human:owner", occurred_at=date(2026, 10, 1))
    k = weekly_kpis(session, channel, WEEK_END).get("Copyright claims, strikes, policy warnings")
    assert k.status == "bad" and "strikes in the last 90 days: 1" in k.detail  # old strike still active

    other = Channel(key="space", name="Space", niche="space")
    session.add(other)
    session.flush()
    record_policy_event(session, other, "policy_warning", {}, "human:owner", occurred_at=date(2026, 11, 20))
    k = weekly_kpis(session, other, WEEK_END).get("Copyright claims, strikes, policy warnings")
    assert (k.value, k.status) == (1, "bad")


def test_january_week_note(session, channel):
    report = weekly_kpis(session, channel, date(2027, 1, 10))
    assert JANUARY_NOTE in report.notes


def test_write_report_paths(session, channel, tmp_path, monkeypatch):
    report = weekly_kpis(session, channel, WEEK_END)
    p = write_report(report, tmp_path / "out")
    assert p == tmp_path / "out" / "kpis_ai_tech_2026-11-22.md"
    assert p.read_text(encoding="utf-8").startswith("# Weekly KPIs - AI & Tech")
    exact = write_report(report, tmp_path / "x" / "custom.md")
    assert exact.name == "custom.md" and exact.exists()

    monkeypatch.setattr(reports, "get_settings", lambda: SimpleNamespace(data_dir=tmp_path / "data"))
    net = monthly_net_revenue(session, 2026, 10, today=date(2026, 12, 1))
    default = write_report(net)
    assert default == tmp_path / "data" / "reports" / "net_revenue_2026-10_all.md"
    assert default.exists()
    with pytest.raises(TypeError):
        render_markdown("nope")  # type: ignore[arg-type]
