"""Monthly net revenue and the weekly KPI report.

Primary metric (scope, "Purpose and goals"): **net revenue per month** = platform payouts - tool, API and GPU
costs, with a target of beating the previous month. Weekly KPIs follow the scope table "KPIs the agent reports
every week" exactly:

=============================================  ==============================
KPI                                             Judged against
=============================================  ==============================
Net revenue (month to date)                     previous month, same period
Revenue per video                               channel average
RPM                                             channel average
Click-through rate                              channel median
Retention at 30 seconds                         channel median
Average view duration                           channel median
Shorts viewed vs swiped away                    channel median
Subscribers per 1,000 views                     previous month
Copyright claims, strikes, policy warnings      zero
=============================================  ==============================

"Channel average / median" compare this week's figure with the average / median of the same weekly figure over
the previous 12 weeks of the channel's own history.

Revenue is never double counted: for each (channel, platform, day) the channel-level figure
(``ChannelDailyMetric.estimated_revenue``) is used when present, otherwise the sum of the per-video figures.
"""

from __future__ import annotations

import calendar
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ytagent.analytics.ledger import list_policy_events
from ytagent.config import get_settings
from ytagent.db.models import (
    Channel,
    ChannelDailyMetric,
    CostEntry,
    DailyMetric,
    Platform,
    Video,
    VideoFormat,
    utcnow,
)

__all__ = [
    "DIP_NOTE",
    "JANUARY_NOTE",
    "Kpi",
    "KpiReport",
    "NetRevenue",
    "monthly_net_revenue",
    "render_markdown",
    "weekly_kpis",
    "write_report",
]

JANUARY_NOTE = (
    "January seasonality: ad rates usually fall in January after the Q4 (October-December) advertising peak, "
    "so a drop against December is expected and is not by itself a sign of a content problem."
)
DIP_NOTE = (
    "Month-over-month growth is a target, not a guarantee: a dip triggers diagnosis, not more uploads "
    "(check seasonality, CTR, retention and policy first; upload caps stay unchanged)."
)
LAG_NOTE = "YouTube Analytics data lags about 2 days; recent days are revised on the next sync."
NOT_AVAILABLE = "not available"
COMPARISON_WEEKS = 12
WATCH_BAND = 0.10  # within 10% below the comparator -> "watch", further below -> "bad"

_RevKey = tuple[int, Platform, date]


# ---------------------------------------------------------------- data classes
@dataclass
class NetRevenue:
    """Net revenue for one calendar month (one channel, or all channels when ``channel_id`` is None)."""

    year: int
    month: int
    channel_id: int | None
    channel_key: str | None
    revenue: float
    costs: float
    net: float
    by_platform: dict[str, float]
    by_category: dict[str, float]
    previous_net: float | None
    change_pct: float | None
    notes: list[str] = field(default_factory=list)
    previous_revenue: float | None = None
    previous_costs: float | None = None
    shared_costs_excluded: float = 0.0
    data_through: date | None = None  # latest day with revenue data in the month


@dataclass
class Kpi:
    """One weekly KPI line."""

    name: str
    value: float | None
    comparator: float | None
    comparator_label: str
    status: str  # "good" | "watch" | "bad" | "n/a"
    unit: str = ""  # "usd" | "ratio" (0..1 shown as %) | "seconds" | "per_1000" | "count"
    detail: str = ""


@dataclass
class KpiReport:
    """The weekly KPI report for one channel."""

    channel_id: int
    channel_key: str
    channel_name: str
    week_start: date
    week_end: date
    kpis: list[Kpi]
    notes: list[str] = field(default_factory=list)
    generated_at: datetime = field(default_factory=utcnow)

    def get(self, name: str) -> Kpi:
        """Return the KPI called ``name`` (KeyError if absent)."""
        for k in self.kpis:
            if k.name == name:
                return k
        raise KeyError(name)


# ---------------------------------------------------------------- revenue and costs
def _month_bounds(year: int, month: int) -> tuple[date, date]:
    if not 1 <= month <= 12:
        raise ValueError(f"month must be 1..12 (got {month})")
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def _previous_month(year: int, month: int) -> tuple[int, int]:
    return (year - 1, 12) if month == 1 else (year, month - 1)


def _revenue_by_key(session: Session, start: date, end: date, channel_id: int | None) -> dict[_RevKey, float]:
    """Revenue per (channel, platform, day): channel-level when present, else the sum of per-video revenue."""
    ch_stmt = select(
        ChannelDailyMetric.channel_id, ChannelDailyMetric.platform, ChannelDailyMetric.day,
        ChannelDailyMetric.estimated_revenue,
    ).where(
        ChannelDailyMetric.day >= start, ChannelDailyMetric.day <= end,
        ChannelDailyMetric.estimated_revenue.is_not(None),
    )
    vid_stmt = (
        select(Video.channel_id, DailyMetric.platform, DailyMetric.day, func.sum(DailyMetric.estimated_revenue))
        .join(Video, Video.id == DailyMetric.video_id)
        .where(DailyMetric.day >= start, DailyMetric.day <= end, DailyMetric.estimated_revenue.is_not(None))
        .group_by(Video.channel_id, DailyMetric.platform, DailyMetric.day)
    )
    if channel_id is not None:
        ch_stmt = ch_stmt.where(ChannelDailyMetric.channel_id == channel_id)
        vid_stmt = vid_stmt.where(Video.channel_id == channel_id)

    out: dict[_RevKey, float] = {}
    for cid, plat, day, rev in session.execute(ch_stmt):
        out[(cid, Platform(plat), day)] = float(rev)
    for cid, plat, day, rev in session.execute(vid_stmt):
        out.setdefault((cid, Platform(plat), day), float(rev))
    return out


@dataclass
class _PeriodNet:
    revenue: float
    costs: float
    by_platform: dict[str, float]
    by_category: dict[str, float]
    shared_excluded: float
    has_revenue_data: bool
    has_cost_data: bool
    data_through: date | None

    @property
    def net(self) -> float:
        return self.revenue - self.costs

    @property
    def has_data(self) -> bool:
        return self.has_revenue_data or self.has_cost_data


def _period_net(session: Session, start: date, end: date, channel: Channel | None) -> _PeriodNet:
    channel_id = channel.id if channel is not None else None
    rev = _revenue_by_key(session, start, end, channel_id)
    by_platform: dict[str, float] = defaultdict(float)
    for (_, plat, _), amount in rev.items():
        by_platform[plat.value] += amount

    cost_stmt = select(CostEntry).where(CostEntry.day >= start, CostEntry.day <= end)
    by_category: dict[str, float] = defaultdict(float)
    shared_excluded = 0.0
    has_costs = False
    for entry in session.scalars(cost_stmt):
        if channel_id is not None and entry.channel_id != channel_id:
            if entry.channel_id is None:
                shared_excluded += entry.amount_usd
            continue
        has_costs = True
        by_category[entry.category.value] += entry.amount_usd

    return _PeriodNet(
        revenue=round(sum(rev.values()), 6),
        costs=round(sum(by_category.values()), 6),
        by_platform={k: round(v, 6) for k, v in sorted(by_platform.items())},
        by_category={k: round(v, 6) for k, v in sorted(by_category.items())},
        shared_excluded=round(shared_excluded, 6),
        has_revenue_data=bool(rev),
        has_cost_data=has_costs,
        data_through=max((k[2] for k in rev), default=None),
    )


def _change_pct(current: float, previous: float | None) -> float | None:
    if previous is None or previous == 0:
        return None
    return round((current - previous) / abs(previous) * 100.0, 2)


def _channels_with_facebook(session: Session, channel: Channel | None) -> bool:
    if channel is not None:
        return bool(channel.facebook_page_id)
    return session.scalar(select(func.count(Channel.id)).where(Channel.facebook_page_id.is_not(None))) > 0


def monthly_net_revenue(
    session: Session,
    year: int,
    month: int,
    channel: Channel | None = None,
    *,
    today: date | None = None,
) -> NetRevenue:
    """Net revenue (payouts - costs) for a calendar month, compared with the previous month.

    With ``channel=None`` all channels' revenue and every cost (channel-specific and shared) are included. With a
    channel, only that channel's revenue and its own costs; shared costs are excluded and the notes say so.
    """
    start, end = _month_bounds(year, month)
    today = today or utcnow().date()
    cur = _period_net(session, start, end, channel)
    py, pm = _previous_month(year, month)
    pstart, pend = _month_bounds(py, pm)
    prev = _period_net(session, pstart, pend, channel)
    previous_net = round(prev.net, 6) if prev.has_data else None
    net = round(cur.net, 6)
    change = _change_pct(net, previous_net)
    prev_label = date(py, pm, 1).strftime("%B %Y")

    notes: list[str] = []
    if channel is not None:
        notes.append(
            f"Only {channel.name}'s own costs are included; shared (unallocated) costs are excluded"
            f" (${cur.shared_excluded:,.2f} this month)."
        )
    if month == 1:
        notes.append(JANUARY_NOTE)
    if today <= end + timedelta(days=2):
        through = cur.data_through.isoformat() if cur.data_through else "no revenue data yet"
        notes.append(f"Month in progress or just ended: revenue through {through}. {LAG_NOTE}")
    if not cur.has_revenue_data:
        notes.append("No revenue data is stored for this month (not monetised yet, or analytics not synced).")
    elif "facebook" not in cur.by_platform and _channels_with_facebook(session, channel):
        notes.append(
            "No Facebook earnings are stored for this month; the Graph API may not expose them, so import the "
            "Professional Dashboard earnings export."
        )
    if previous_net is None:
        notes.append(f"No revenue or cost data for {prev_label}; no month-over-month comparison.")
    elif net < previous_net:
        pct = f" ({change:+.1f}%)" if change is not None else ""
        notes.append(f"Net revenue is below {prev_label}{pct}. Diagnose the cause before changing the plan.")
    notes.append(DIP_NOTE)

    return NetRevenue(
        year=year, month=month,
        channel_id=channel.id if channel is not None else None,
        channel_key=channel.key if channel is not None else None,
        revenue=cur.revenue, costs=cur.costs, net=net,
        by_platform=cur.by_platform, by_category=cur.by_category,
        previous_net=previous_net, change_pct=change, notes=notes,
        previous_revenue=prev.revenue if prev.has_data else None,
        previous_costs=prev.costs if prev.has_data else None,
        shared_costs_excluded=cur.shared_excluded,
        data_through=cur.data_through,
    )


# ---------------------------------------------------------------- weekly KPI data
@dataclass
class _Stats:
    revenue: float | None
    views: int | None
    subs_net: int | None
    active_videos: int
    ctr: float | None
    retention_30s: float | None
    avd: float | None
    shorts_viewed_share: float | None

    @property
    def revenue_per_video(self) -> float | None:
        if self.revenue is None or self.active_videos == 0:
            return None
        return self.revenue / self.active_videos

    @property
    def rpm(self) -> float | None:
        if self.revenue is None or not self.views:
            return None
        return self.revenue / self.views * 1000.0

    @property
    def subs_per_1000(self) -> float | None:
        if self.subs_net is None or not self.views:
            return None
        return self.subs_net / self.views * 1000.0


def _weighted(pairs: list[tuple[float, float | None]]) -> float | None:
    """Weighted mean of (value, weight) pairs; falls back to a plain mean when weights are missing."""
    if not pairs:
        return None
    weighted = [(v, w) for v, w in pairs if w is not None and w > 0]
    if weighted:
        total = sum(w for _, w in weighted)
        return sum(v * w for v, w in weighted) / total
    return statistics.fmean(v for v, _ in pairs)


class _ChannelData:
    """All of one channel's daily rows over a date range, loaded once and sliced per period."""

    def __init__(self, session: Session, channel: Channel, start: date, end: date):
        self.video_rows: list[tuple[DailyMetric, VideoFormat]] = [
            (m, fmt) for m, fmt in session.execute(
                select(DailyMetric, Video.format)
                .join(Video, Video.id == DailyMetric.video_id)
                .where(Video.channel_id == channel.id, DailyMetric.day >= start, DailyMetric.day <= end)
            )
        ]
        self.channel_rows: list[ChannelDailyMetric] = list(session.scalars(
            select(ChannelDailyMetric).where(
                ChannelDailyMetric.channel_id == channel.id,
                ChannelDailyMetric.day >= start, ChannelDailyMetric.day <= end,
            )
        ))

    def latest_day(self) -> date | None:
        days = [m.day for m, _ in self.video_rows] + [c.day for c in self.channel_rows]
        return max(days, default=None)

    def stats(self, start: date, end: date) -> _Stats:
        vrows = [(m, f) for m, f in self.video_rows if start <= m.day <= end]
        crows = {(c.platform, c.day): c for c in self.channel_rows if start <= c.day <= end}

        per_key: dict[tuple[Platform, date], list[DailyMetric]] = defaultdict(list)
        for m, _ in vrows:
            per_key[(m.platform, m.day)].append(m)
        keys = set(per_key) | set(crows)

        def pick(key: tuple[Platform, date], ch_attr: str, v_attr: str) -> float | None:
            ch = crows.get(key)
            if ch is not None and getattr(ch, ch_attr) is not None:
                return getattr(ch, ch_attr)
            vals = [getattr(m, v_attr) for m in per_key.get(key, []) if getattr(m, v_attr) is not None]
            return sum(vals) if vals else None

        def total(ch_attr: str, v_attr: str) -> float | None:
            vals = [x for x in (pick(k, ch_attr, v_attr) for k in keys) if x is not None]
            return sum(vals) if vals else None

        revenue = total("estimated_revenue", "estimated_revenue")
        views = total("views", "views")
        gained = total("subscribers_gained", "subscribers_gained")
        lost = total("subscribers_lost", "subscribers_lost")
        subs_net = None if gained is None and lost is None else int((gained or 0) - (lost or 0))

        ctr = _weighted([(m.ctr, m.impressions) for m, _ in vrows if m.ctr is not None])
        retention = _weighted([(m.retention_30s, m.views) for m, _ in vrows if m.retention_30s is not None])
        avd = _weighted([(m.avg_view_duration_s, m.views) for m, _ in vrows if m.avg_view_duration_s is not None])
        shorts = [(m.shorts_viewed, m.shorts_swiped_away) for m, f in vrows
                  if m.shorts_viewed is not None and m.shorts_swiped_away is not None]
        shown = sum(a + b for a, b in shorts)
        share = (sum(a for a, _ in shorts) / shown) if shown > 0 else None
        active = len({m.video_id for m, _ in vrows if (m.views or 0) > 0})

        return _Stats(
            revenue=float(revenue) if revenue is not None else None,
            views=int(views) if views is not None else None,
            subs_net=subs_net, active_videos=active,
            ctr=ctr, retention_30s=retention, avd=avd, shorts_viewed_share=share,
        )


def _status(value: float | None, comparator: float | None, *, band: float = WATCH_BAND) -> str:
    """Higher is better. good: at or above; watch: up to ``band`` below; bad: further below; n/a: missing."""
    if value is None or comparator is None:
        return "n/a"
    if value >= comparator:
        return "good"
    if comparator - value <= band * abs(comparator):
        return "watch"
    return "bad"


def _history(values: list[float | None], how: str) -> tuple[float | None, int]:
    present = [v for v in values if v is not None]
    if not present:
        return None, 0
    agg = statistics.fmean(present) if how == "average" else statistics.median(present)
    return float(agg), len(present)


# ---------------------------------------------------------------- weekly KPIs
def weekly_kpis(session: Session, channel: Channel, week_end: date) -> KpiReport:
    """Build the scope's weekly KPI report for ``channel`` for the 7 days ending ``week_end`` (inclusive)."""
    week_start = week_end - timedelta(days=6)
    month_start = week_end.replace(day=1)
    py, pm = _previous_month(week_end.year, week_end.month)
    pstart, pend = _month_bounds(py, pm)
    history_start = week_end - timedelta(days=7 * (COMPARISON_WEEKS + 1) - 1)
    data = _ChannelData(session, channel, min(pstart, history_start), week_end)

    this_week = data.stats(week_start, week_end)
    past_weeks = [
        data.stats(week_start - timedelta(days=7 * k), week_end - timedelta(days=7 * k))
        for k in range(1, COMPARISON_WEEKS + 1)
    ]
    kpis: list[Kpi] = []

    # 1. Net revenue, month to date vs previous month same period (aligned to the last day with data).
    latest = data.latest_day()
    cutoff = latest if latest is not None and month_start <= latest < week_end else week_end
    mtd = _period_net(session, month_start, cutoff, channel)
    span = cutoff.day
    prev_cut = min(pstart + timedelta(days=span - 1), pend)
    prev_mtd = _period_net(session, pstart, prev_cut, channel)
    value = round(mtd.net, 2) if mtd.has_data else None
    comp = round(prev_mtd.net, 2) if prev_mtd.has_data else None
    kpis.append(Kpi(
        "Net revenue (month to date)", value, comp,
        f"previous month, same period ({pstart:%b} 1-{prev_cut.day})", _status(value, comp), "usd",
        f"{month_start:%b} 1-{cutoff.day}: revenue ${mtd.revenue:,.2f} - own costs ${mtd.costs:,.2f}"
        + (f" (shared costs excluded: ${mtd.shared_excluded:,.2f})" if mtd.shared_excluded else ""),
    ))

    # 2-3. Revenue per video and RPM vs channel average.
    hist, n = _history([w.revenue_per_video for w in past_weeks], "average")
    v = this_week.revenue_per_video
    kpis.append(Kpi(
        "Revenue per video", v, hist, f"channel average (weekly, previous {COMPARISON_WEEKS} weeks)",
        _status(v, hist), "usd",
        f"{this_week.active_videos} videos with views this week; {n} comparison weeks",
    ))
    hist, n = _history([w.rpm for w in past_weeks], "average")
    v = this_week.rpm
    kpis.append(Kpi(
        "RPM", v, hist, f"channel average (weekly, previous {COMPARISON_WEEKS} weeks)", _status(v, hist), "usd",
        f"revenue per 1,000 views; {n} comparison weeks",
    ))

    # 4-7. Packaging, hook and Shorts quality vs channel median.
    for name, attr, unit, detail in (
        ("Click-through rate", "ctr", "ratio", "impression-weighted"),
        ("Retention at 30 seconds", "retention_30s", "ratio", "view-weighted share still watching at 30 s"),
        ("Average view duration", "avd", "seconds", "view-weighted"),
        ("Shorts viewed vs swiped away", "shorts_viewed_share", "ratio", "share of Shorts feed views not swiped away"),
    ):
        hist, n = _history([getattr(w, attr) for w in past_weeks], "median")
        v = getattr(this_week, attr)
        extra = "" if v is not None else f"; {NOT_AVAILABLE} this week"
        kpis.append(Kpi(
            name, v, hist, f"channel median (weekly, previous {COMPARISON_WEEKS} weeks)", _status(v, hist), unit,
            f"{detail}; {n} comparison weeks{extra}",
        ))

    # 8. Subscribers per 1,000 views, month to date vs previous month.
    mtd_stats = data.stats(month_start, week_end)
    prev_stats = data.stats(pstart, pend)
    v, comp = mtd_stats.subs_per_1000, prev_stats.subs_per_1000
    kpis.append(Kpi(
        "Subscribers per 1,000 views", v, comp, f"previous month ({pstart:%B %Y})", _status(v, comp), "per_1000",
        f"net subscribers (gained - lost) per 1,000 views, {month_start:%b} 1-{week_end.day}",
    ))

    # 9. Copyright claims, strikes, policy warnings vs zero.
    safety = {"claim", "strike", "policy_warning"}
    week_events = list_policy_events(session, channel, week_start, week_end, kinds=safety)
    strikes_90d = list_policy_events(session, channel, week_end - timedelta(days=89), week_end, kinds={"strike"})
    counts = {k: sum(1 for e in week_events if e.kind == k) for k in ("claim", "strike", "policy_warning")}
    if counts["strike"] or counts["policy_warning"] or strikes_90d:
        status = "bad"
    elif counts["claim"]:
        status = "watch"
    else:
        status = "good"
    kpis.append(Kpi(
        "Copyright claims, strikes, policy warnings", float(len(week_events)), 0.0, "target: zero", status, "count",
        f"this week: {counts['claim']} claims, {counts['strike']} strikes, {counts['policy_warning']} policy "
        f"warnings; strikes in the last 90 days: {len(strikes_90d)}",
    ))

    notes: list[str] = []
    if latest is None or latest < week_end:
        notes.append(f"Data through {latest.isoformat() if latest else 'n/a (nothing synced)'}. {LAG_NOTE}")
    monetisation = list_policy_events(session, channel, week_start, week_end, kinds={"monetisation_change"})
    if monetisation:
        notes.append(f"{len(monetisation)} monetisation change(s) logged this week; see the policy event log.")
    if week_end.month == 1:
        notes.append(JANUARY_NOTE)
    notes.append(DIP_NOTE)

    return KpiReport(
        channel_id=channel.id, channel_key=channel.key, channel_name=channel.name,
        week_start=week_start, week_end=week_end, kpis=kpis, notes=notes,
    )


# ---------------------------------------------------------------- rendering
def _fmt(value: float | None, unit: str) -> str:
    if value is None:
        return NOT_AVAILABLE
    if unit == "usd":
        return f"-${abs(value):,.2f}" if value < 0 else f"${value:,.2f}"
    if unit == "ratio":
        return f"{value * 100:.1f}%"
    if unit == "seconds":
        return f"{value:.0f} s"
    if unit == "count":
        return f"{int(value)}"
    return f"{value:.2f}"


_STATUS_LABEL = {"good": "good", "watch": "watch", "bad": "bad", "n/a": "n/a"}


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _render_net(r: NetRevenue) -> str:
    scope = r.channel_key or "all channels"
    title = f"# Net revenue - {date(r.year, r.month, 1):%B %Y} ({scope})"
    lines = [title, "", "| | USD |", "|---|---:|",
             f"| Revenue | {_fmt(r.revenue, 'usd')} |",
             f"| Costs | {_fmt(r.costs, 'usd')} |",
             f"| **Net** | **{_fmt(r.net, 'usd')}** |",
             f"| Previous month net | {_fmt(r.previous_net, 'usd')} |",
             f"| Change | {'n/a' if r.change_pct is None else f'{r.change_pct:+.1f}%'} |", ""]
    if r.by_platform:
        lines += ["## Revenue by platform", "", "| Platform | USD |", "|---|---:|"]
        lines += [f"| {p} | {_fmt(v, 'usd')} |" for p, v in r.by_platform.items()] + [""]
    if r.by_category:
        lines += ["## Costs by category", "", "| Category | USD |", "|---|---:|"]
        lines += [f"| {c} | {_fmt(v, 'usd')} |" for c, v in r.by_category.items()] + [""]
    if r.notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in r.notes] + [""]
    return "\n".join(lines)


def _render_kpis(r: KpiReport) -> str:
    lines = [
        f"# Weekly KPIs - {r.channel_name} ({r.week_start.isoformat()} to {r.week_end.isoformat()})", "",
        "| KPI | This period | Judged against | Comparator | Status | Detail |",
        "|---|---:|---|---:|---|---|",
    ]
    for k in r.kpis:
        lines.append(
            f"| {_md_cell(k.name)} | {_fmt(k.value, k.unit)} | {_md_cell(k.comparator_label)} | "
            f"{_fmt(k.comparator, k.unit)} | {_STATUS_LABEL.get(k.status, k.status)} | {_md_cell(k.detail)} |"
        )
    lines.append("")
    if r.notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in r.notes] + [""]
    lines.append(f"_Generated {r.generated_at:%Y-%m-%d %H:%M} UTC._")
    lines.append("")
    return "\n".join(lines)


def render_markdown(report: NetRevenue | KpiReport) -> str:
    """Render a :class:`NetRevenue` or :class:`KpiReport` as Markdown."""
    if isinstance(report, NetRevenue):
        return _render_net(report)
    if isinstance(report, KpiReport):
        return _render_kpis(report)
    raise TypeError(f"cannot render {type(report).__name__}")


def _default_name(report: NetRevenue | KpiReport) -> str:
    if isinstance(report, NetRevenue):
        return f"net_revenue_{report.year:04d}-{report.month:02d}_{report.channel_key or 'all'}.md"
    return f"kpis_{report.channel_key}_{report.week_end.isoformat()}.md"


def write_report(report: NetRevenue | KpiReport, path: Path | str | None = None) -> Path:
    """Write ``report`` as Markdown and return the file path.

    ``path`` may be a file path, a directory (the standard file name is used), or None for
    ``<settings.data_dir>/reports/<standard name>``.
    """
    if path is None:
        target = get_settings().data_dir / "reports" / _default_name(report)
    else:
        p = Path(path)
        target = p / _default_name(report) if (p.is_dir() or p.suffix == "") else p
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_markdown(report), encoding="utf-8")
    return target
