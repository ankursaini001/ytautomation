"""Background scheduler (APScheduler 3, blocking): the agent's recurring jobs.

==============================  ==========================  ===============================================
Job                             When (scheduler timezone)   What
==============================  ==========================  ===============================================
``analytics_sync``              daily 06:00                 sync every channel's YouTube / Facebook metrics
``research_backlog``            Monday 07:00                build each channel's weekly topic backlog
``weekly_kpi_report``           Monday 08:00                write each channel's weekly KPI report
``publish_refresh``             hourly at :05               mark scheduled videos published once public
``policy_check``                1st of the month 09:00      snapshot YouTube / Meta policy pages, flag changes
``production_day``              daily 04:00                 render the next day's Shorts for every production
                                                            channel (only when one exists in channels.yaml)
``production_compilation:<ch>`` weekly, 21:00 the day       build channel ``<ch>``'s weekly landscape compilation
                                before compilation_weekday
==============================  ==========================  ===============================================

Every job is isolated: an exception is logged (and audited) and the scheduler keeps running. Production jobs stop
at READY_FOR_REVIEW. No job approves a video, changes a cap or a disclosure flag, or makes anything public: publish times are only ever set after a human
approval through the guardrailed publish paths; ``publish_refresh`` only observes what the platforms report.

The timezone is ``YTAGENT_SCHEDULER_TIMEZONE`` (IANA name) or, when unset, the machine's local zone.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ytagent import audit
from ytagent.config import Settings, get_settings

log = logging.getLogger(__name__)

__all__ = ["JOB_SPECS", "JobSpec", "build_scheduler", "make_jobs", "production_job_specs", "run", "run_job"]

SessionFactory = Callable[[], Any]


@dataclass(frozen=True)
class JobSpec:
    id: str
    name: str
    trigger: str  # APScheduler trigger alias
    trigger_args: dict[str, Any]


JOB_SPECS: tuple[JobSpec, ...] = (
    JobSpec("analytics_sync", "Daily analytics sync", "cron", {"hour": 6, "minute": 0}),
    JobSpec("research_backlog", "Weekly research backlog", "cron", {"day_of_week": "mon", "hour": 7, "minute": 0}),
    JobSpec("weekly_kpi_report", "Weekly KPI report", "cron", {"day_of_week": "mon", "hour": 8, "minute": 0}),
    JobSpec("publish_refresh", "Hourly publish status refresh", "cron", {"minute": 5}),
    JobSpec("policy_check", "Monthly policy page check", "cron", {"day": 1, "hour": 9, "minute": 0}),
)

_CRON_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
PRODUCTION_DAY_JOB = "production_day"
COMPILATION_JOB_PREFIX = "production_compilation:"


def _production_configs(settings: Settings) -> list[Any]:
    """Production-enabled channels.yaml entries; none when the file is missing or invalid (logged)."""
    from ytagent.orchestrator import production_channels

    try:
        return production_channels(settings)
    except FileNotFoundError:
        return []
    except Exception:  # noqa: BLE001 - a broken channels.yaml must not stop the other jobs
        log.exception("could not read channels.yaml for production jobs")
        return []


def production_job_specs(settings: Settings) -> list[JobSpec]:
    """Module 8 jobs for the production channels in channels.yaml.

    One ``production_day`` job (daily 04:00, channels one after another so renders never compete for the CPU) and
    one ``production_compilation:<key>`` per channel with ``weekly_compilation``, at 21:00 the day before
    ``production.compilation_weekday``.
    """
    configs = _production_configs(settings)
    if not configs:
        return []
    specs = [JobSpec(PRODUCTION_DAY_JOB, "Daily Shorts production", "cron", {"hour": 4, "minute": 0})]
    for cfg in configs:
        if cfg.production.weekly_compilation:
            day = _CRON_DAYS[(cfg.production.compilation_weekday - 1) % 7]
            specs.append(JobSpec(f"{COMPILATION_JOB_PREFIX}{cfg.key}", f"Weekly compilation ({cfg.key})", "cron",
                                 {"day_of_week": day, "hour": 21, "minute": 0}))
    return specs


def _audit_job(session_factory: SessionFactory | None, job_id: str, status: str, **details: Any) -> None:
    if session_factory is None:
        return
    try:
        with session_factory() as s:
            audit.record(s, audit.SYSTEM, f"scheduler.job_{status}", "scheduler_job", job_id, **details)
            s.commit()
    except Exception:  # noqa: BLE001 - auditing a job must never kill the scheduler
        log.exception("could not audit scheduler job %s", job_id)


def run_job(job_id: str, fn: Callable[[], Any], session_factory: SessionFactory | None = None) -> bool:
    """Run one job, never letting an exception escape. Returns True on success."""
    log.info("scheduler: starting %s", job_id)
    try:
        summary = fn()
    except Exception as exc:  # noqa: BLE001 - isolation: log, audit, keep the scheduler alive
        log.exception("scheduler job %s failed", job_id)
        _audit_job(session_factory, job_id, "failed", error=f"{type(exc).__name__}: {exc}")
        return False
    log.info("scheduler: %s finished: %s", job_id, summary)
    _audit_job(session_factory, job_id, "finished", summary=summary)
    return True


def _summarise(outcomes: list[Any]) -> dict[str, Any]:
    return {
        "ok": [f"{o.channel_key}/{o.platform}" if o.platform else o.channel_key for o in outcomes if o.ok],
        "failed": {(f"{o.channel_key}/{o.platform}" if o.platform else o.channel_key): o.error
                   for o in outcomes if not o.ok},
    }


def make_jobs(settings: Settings, session_factory: SessionFactory) -> dict[str, Callable[[], Any]]:
    """The job bodies, keyed by job id. Each returns a small JSON-able summary."""
    from ytagent import orchestrator

    def analytics_sync() -> dict[str, Any]:
        return _summarise(orchestrator.sync_analytics(session_factory, settings))

    def research_backlog() -> dict[str, Any]:
        return _summarise(orchestrator.run_research(session_factory, settings))

    def weekly_kpi_report() -> dict[str, Any]:
        outcomes = orchestrator.weekly_reports(session_factory, settings)
        out = _summarise(outcomes)
        out["paths"] = [str(o.path) for o in outcomes if o.path]
        return out

    def publish_refresh() -> dict[str, Any]:
        results = orchestrator.refresh_publishing(session_factory, settings)
        return {"checked": len(results), "published": [r.video_id for r in results if r.published],
                "errors": {str(r.video_id): r.errors for r in results if r.errors}}

    def policy_check() -> dict[str, Any]:
        result, path = orchestrator.policy_check(session_factory, settings)
        return {"changed": [p.page.name for p in result.changed], "failed": [p.page.name for p in result.failed],
                "report": str(path) if path else None}

    def production_day() -> dict[str, Any]:
        outcomes = orchestrator.run_production_day(session_factory, settings)
        out = _summarise(outcomes)
        out["items"] = {o.channel_key: [f"{r.item_id}:{r.status}" for r in (o.result or [])]
                        for o in outcomes if o.ok}
        return out

    def compilation(key: str) -> Callable[[], dict[str, Any]]:
        def body() -> dict[str, Any]:
            outcomes = orchestrator.run_weekly_compilation(session_factory, settings, channel_keys=[key])
            out = _summarise(outcomes)
            out["result"] = {o.channel_key: f"{o.result.status}: {o.result.message}" for o in outcomes if o.ok}
            return out
        return body

    bodies: dict[str, Callable[[], Any]] = {
        "analytics_sync": analytics_sync,
        "research_backlog": research_backlog,
        "weekly_kpi_report": weekly_kpi_report,
        "publish_refresh": publish_refresh,
        "policy_check": policy_check,
    }
    for spec in production_job_specs(settings):
        if spec.id == PRODUCTION_DAY_JOB:
            bodies[spec.id] = production_day
        else:
            bodies[spec.id] = compilation(spec.id.removeprefix(COMPILATION_JOB_PREFIX))
    return bodies


def build_scheduler(
    settings: Settings | None = None,
    session_factory: SessionFactory | None = None,
    *,
    scheduler: Any = None,
    jobs: dict[str, Callable[[], Any]] | None = None,
) -> Any:
    """Create a ``BlockingScheduler`` (or configure ``scheduler``) with every job in :data:`JOB_SPECS` plus the
    production jobs for the channels.yaml production channels (:func:`production_job_specs`).

    Jobs run one at a time per id (``max_instances=1``), missed runs coalesce, and a run up to an hour late
    (e.g. after a sleep / reboot) still fires.
    """
    from apscheduler.schedulers.blocking import BlockingScheduler

    settings = settings or get_settings()
    if session_factory is None:
        from ytagent.db.session import init_db, make_session_factory

        session_factory = make_session_factory(init_db())
    tz = settings.scheduler_timezone
    if scheduler is None:
        scheduler = BlockingScheduler(timezone=tz) if tz else BlockingScheduler()
    bodies = jobs if jobs is not None else make_jobs(settings, session_factory)
    for spec in (*JOB_SPECS, *production_job_specs(settings)):
        body = bodies[spec.id]
        trigger_args = dict(spec.trigger_args)
        if tz:
            trigger_args["timezone"] = tz
        scheduler.add_job(
            run_job, spec.trigger, args=[spec.id, body, session_factory], id=spec.id, name=spec.name,
            replace_existing=True, max_instances=1, coalesce=True, misfire_grace_time=3600, **trigger_args,
        )
    return scheduler


def run(settings: Settings | None = None) -> None:
    """Start the blocking scheduler (Ctrl+C to stop)."""
    sched = build_scheduler(settings)
    for job in sched.get_jobs():
        log.info("scheduled %s (%s)", job.id, job.trigger)
    try:
        sched.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("scheduler stopped")
