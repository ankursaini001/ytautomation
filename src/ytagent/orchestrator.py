"""Orchestrator: the multi-channel operations the CLI and the scheduler both run.

Each operation opens its own short transaction per channel (and per platform), so one channel's failure (an
expired token, a quota error, a flaky API) is reported and rolled back without losing the others' work.

Production (Module 8) renders Shorts and the weekly compilation up to READY_FOR_REVIEW and stops there.

What the orchestrator never does: approve a video, change caps or disclosure flags, or make anything public.
Publishing still requires a human approval recorded through the dashboard or CLI, and every publish path goes
through :func:`ytagent.guardrails.assert_publishable`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.config import ChannelConfig, Settings, load_channels
from ytagent.db.models import Channel, Platform, utcnow
from ytagent.db.usage import rollback_preserving_usage

log = logging.getLogger(__name__)

SessionFactory = Callable[[], Session]

__all__ = [
    "ChannelOutcome",
    "analytics_window",
    "default_week_end",
    "policy_check",
    "production_channels",
    "refresh_publishing",
    "run_production_day",
    "run_research",
    "run_weekly_compilation",
    "select_channels",
    "sync_analytics",
    "weekly_reports",
]

#: YouTube Analytics data settles about two days after the fact.
ANALYTICS_LAG_DAYS = 2


@dataclass
class ChannelOutcome:
    """Result of one operation for one channel (and platform, where relevant)."""

    channel_key: str
    platform: str | None = None
    result: Any = None
    error: str | None = None
    path: Path | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.error is None


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def select_channels(session: Session, keys: Iterable[str] | None = None) -> list[Channel]:
    """Channel rows for ``keys`` (all channels when None). Unknown keys raise ``KeyError``."""
    rows = list(session.scalars(select(Channel).order_by(Channel.key)).all())
    if keys is None:
        return rows
    wanted = list(dict.fromkeys(keys))
    by_key = {c.key: c for c in rows}
    missing = [k for k in wanted if k not in by_key]
    if missing:
        raise KeyError(f"unknown channel(s) {', '.join(missing)}; run `ytagent channels sync` after editing "
                       "channels.yaml")
    return [by_key[k] for k in wanted]


# ---------------------------------------------------------------- analytics
def analytics_window(platform: Platform, days: int | None = None, today: date | None = None) -> tuple[date, date]:
    """Sync window for a platform.

    YouTube: ``days`` (default 28) ending two days ago, when Analytics data has settled. Facebook: ending today,
    because Page video insights are lifetime totals *as of now* and the sync dates them on ``end``.
    """
    today = today or utcnow().date()
    n = 28 if days is None else days
    if n < 1:
        raise ValueError("days must be >= 1")
    end = today if platform == Platform.FACEBOOK else today - timedelta(days=ANALYTICS_LAG_DAYS)
    return end - timedelta(days=n - 1), end


def sync_analytics(
    session_factory: SessionFactory,
    settings: Settings,
    *,
    channel_keys: Iterable[str] | None = None,
    days: int | None = None,
    actor: str = audit.agent("analytics"),
    today: date | None = None,
    sources_fn: Callable[..., list] | None = None,
) -> list[ChannelOutcome]:
    """Sync every configured platform of every (or the given) channel. One transaction per channel/platform."""
    from ytagent import factories
    from ytagent.analytics.sync import sync_channel

    sources_fn = sources_fn or factories.metrics_sources
    with session_factory() as s:
        keys = [c.key for c in select_channels(s, channel_keys)]
    outcomes: list[ChannelOutcome] = []
    for key in keys:
        with session_factory() as s:
            ch = select_channels(s, [key])[0]
            try:
                specs = sources_fn(s, ch, settings)
            except Exception as exc:  # noqa: BLE001
                outcomes.append(ChannelOutcome(key, error=_err(exc)))
                continue
            if not specs:
                outcomes.append(ChannelOutcome(key, warnings=[
                    "no platform configured (set youtube_channel_id / facebook_page_id in channels.yaml)"]))
                continue
            for spec in specs:
                platform = spec.platform.value
                if spec.error or spec.source is None:
                    outcomes.append(ChannelOutcome(key, platform, error=spec.error or "no source"))
                    continue
                start, end = analytics_window(spec.platform, days, today)
                try:
                    res = sync_channel(s, ch, spec.source, start, end, actor)
                    s.commit()
                except Exception as exc:  # noqa: BLE001 - next platform / channel still runs
                    rollback_preserving_usage(s)  # Data API units already spent stay counted
                    log.warning("analytics sync %s/%s failed: %s", key, platform, exc)
                    outcomes.append(ChannelOutcome(key, platform, error=_err(exc)))
                    continue
                outcomes.append(ChannelOutcome(key, platform, result=res, warnings=list(res.warnings)))
    return outcomes


# ---------------------------------------------------------------- research
def _configs_by_key(settings: Settings) -> dict[str, ChannelConfig]:
    return {c.key: c for c in load_channels(settings.channels_file)}


def run_research(
    session_factory: SessionFactory,
    settings: Settings,
    *,
    channel_keys: Iterable[str] | None = None,
    now: datetime | None = None,
    max_topics: int = 15,
    llm_fn: Callable[..., Any] | None = None,
    public_fn: Callable[..., Any] | None = None,
    collector_fn: Callable[..., Any] | None = None,
) -> list[ChannelOutcome]:
    """Build this week's ranked topic backlog for every (or the given) channel. One transaction per channel."""
    from ytagent import factories
    from ytagent.llm import bind_usage_session
    from ytagent.research.backlog import build_weekly_backlog

    llm_fn = llm_fn or factories.llm
    public_fn = public_fn or factories.public_source
    collector_fn = collector_fn or factories.research_collector
    configs = _configs_by_key(settings)
    with session_factory() as s:
        keys = [c.key for c in select_channels(s, channel_keys)]
    outcomes: list[ChannelOutcome] = []
    for key in keys:
        cfg = configs.get(key)
        if cfg is None:
            outcomes.append(ChannelOutcome(key, error="not in channels.yaml"))
            continue
        with session_factory() as s:
            ch = select_channels(s, [key])[0]
            collector = None
            try:
                public = public_fn(s, settings, channel=ch)
                collector = collector_fn(settings, public=public)
                llm = llm_fn(settings, channel_id=ch.id)
                with bind_usage_session(s):  # LLM cost rows go into this transaction (no second SQLite writer)
                    res = build_weekly_backlog(s, cfg, ch, collector, public, llm, now=now, max_topics=max_topics)
                s.commit()
            except Exception as exc:  # noqa: BLE001
                rollback_preserving_usage(s)  # quota units and LLM cost already spent stay recorded
                log.warning("research for %s failed: %s", key, exc)
                outcomes.append(ChannelOutcome(key, error=_err(exc)))
                continue
            finally:
                if collector is not None and hasattr(collector, "close"):
                    collector.close()
            outcomes.append(ChannelOutcome(key, result=res, warnings=list(res.warnings)))
    return outcomes


# ---------------------------------------------------------------- reports
def default_week_end(today: date | None = None) -> date:
    """Last day of the weekly report window: two days ago, the last day with settled analytics."""
    return (today or utcnow().date()) - timedelta(days=ANALYTICS_LAG_DAYS)


def weekly_reports(
    session_factory: SessionFactory,
    settings: Settings,
    *,
    channel_keys: Iterable[str] | None = None,
    week_end: date | None = None,
    write: bool = True,
) -> list[ChannelOutcome]:
    """Weekly KPI report per channel, written to ``data/reports`` (``result`` holds the ``KpiReport``)."""
    from ytagent.analytics.reports import weekly_kpis, write_report

    week_end = week_end or default_week_end()
    outcomes: list[ChannelOutcome] = []
    with session_factory() as s:
        for ch in select_channels(s, channel_keys):
            try:
                report = weekly_kpis(s, ch, week_end)
                path = write_report(report, settings.data_dir / "reports") if write else None
            except Exception as exc:  # noqa: BLE001
                log.warning("weekly report for %s failed: %s", ch.key, exc)
                outcomes.append(ChannelOutcome(ch.key, error=_err(exc)))
                continue
            outcomes.append(ChannelOutcome(ch.key, result=report, path=path))
    return outcomes


# ---------------------------------------------------------------- publishing
def refresh_publishing(
    session_factory: SessionFactory,
    settings: Settings,
    *,
    actor: str | None = None,
    publisher_fn: Callable[..., Any] | None = None,
) -> list[Any]:
    """Poll the platforms for every SCHEDULED video and mark published ones. Returns ``RefreshResult`` objects.

    This only *observes* platform state: the publish time was set after a human approval and the guardrails.
    """
    from ytagent import factories

    publisher_fn = publisher_fn or factories.build_publisher
    with session_factory() as s:
        publisher = publisher_fn(s, settings, actor=actor)
        try:
            results = publisher.refresh_all()
            s.commit()
        except Exception:
            rollback_preserving_usage(s)
            raise
    return results


# ---------------------------------------------------------------- policy watch
def policy_check(
    session_factory: SessionFactory,
    settings: Settings,
    *,
    actor: str = audit.agent("policy_watch"),
    check_fn: Callable[..., Any] | None = None,
    write: bool = True,
) -> tuple[Any, Path | None]:
    """Run the monthly policy-page check and write its Markdown report. Returns ``(PolicyCheckResult, path)``."""
    from ytagent import policy_watch

    check_fn = check_fn or policy_watch.check_policies
    with session_factory() as s:
        try:
            result = check_fn(s, actor=actor, snapshot_dir=settings.data_dir / "policy_snapshots")
            s.commit()
        except Exception:
            s.rollback()
            raise
    path = None
    if write:
        path = policy_watch.write_policy_report(
            result, settings.data_dir / "reports" / f"policy_check_{result.checked_at:%Y-%m-%d}.md"
        )
    return result, path


# ---------------------------------------------------------------- production (Module 8)
def production_channels(settings: Settings, channel_keys: Iterable[str] | None = None) -> list[ChannelConfig]:
    """channels.yaml entries with an enabled ``production:`` block (all of ``channel_keys`` when given).

    Explicitly named channels are returned even when production is off, so the caller reports why it refused.
    """
    configs = load_channels(settings.channels_file)
    if channel_keys is not None:
        wanted = list(dict.fromkeys(channel_keys))
        by_key = {c.key: c for c in configs}
        missing = [k for k in wanted if k not in by_key]
        if missing:
            raise KeyError(f"channel(s) {', '.join(missing)} not in channels.yaml")
        return [by_key[k] for k in wanted]
    return [c for c in configs if c.production is not None and c.production.enabled]


def run_production_day(
    session_factory: SessionFactory,
    settings: Settings,
    *,
    channel_keys: Iterable[str] | None = None,
    day: date | None = None,
    count: int | None = None,
    llm: Any = None,
    actor: str | None = None,
    dry_run: bool = False,
) -> list[ChannelOutcome]:
    """Produce the day's Shorts for every production channel (or the given ones), one channel after another.

    ``result`` is the channel's list of :class:`~ytagent.production.types.ProductionOutcome`. Videos stop at
    READY_FOR_REVIEW: a human approves each one.
    """
    from ytagent.production import pipeline

    outcomes: list[ChannelOutcome] = []
    for cfg in production_channels(settings, channel_keys):
        try:
            res = pipeline.produce_day(session_factory, cfg.key, day, settings=settings, llm=llm, count=count,
                                       actor=actor, dry_run=dry_run)
        except Exception as exc:  # noqa: BLE001 - the next channel still runs
            log.warning("production for %s failed: %s", cfg.key, exc)
            outcomes.append(ChannelOutcome(cfg.key, error=_err(exc)))
            continue
        warnings = [o.message for o in res if o.status == "warning"]
        outcomes.append(ChannelOutcome(cfg.key, result=[o for o in res if o.status != "warning"],
                                       warnings=warnings))
    return outcomes


def run_weekly_compilation(
    session_factory: SessionFactory,
    settings: Settings,
    *,
    channel_keys: Iterable[str] | None = None,
    week_end: date | None = None,
    llm: Any = None,
    actor: str | None = None,
) -> list[ChannelOutcome]:
    """Build the weekly landscape compilation for every production channel (or the given ones).

    ``result`` is a :class:`~ytagent.production.types.ProductionOutcome` (status ``skipped`` with the reason when
    there are too few approved Shorts or the week is already compiled).
    """
    from ytagent.production import pipeline

    outcomes: list[ChannelOutcome] = []
    for cfg in production_channels(settings, channel_keys):
        if channel_keys is None and not cfg.production.weekly_compilation:
            continue
        try:
            res = pipeline.produce_weekly_compilation(session_factory, cfg.key, week_end, settings=settings,
                                                      llm=llm, actor=actor)
        except Exception as exc:  # noqa: BLE001
            log.warning("weekly compilation for %s failed: %s", cfg.key, exc)
            outcomes.append(ChannelOutcome(cfg.key, error=_err(exc)))
            continue
        outcomes.append(ChannelOutcome(cfg.key, result=res))
    return outcomes
