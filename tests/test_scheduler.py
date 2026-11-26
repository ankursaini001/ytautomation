"""Scheduler wiring: job ids, triggers, isolation and job bodies. Nothing sleeps and the scheduler never starts."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from apscheduler.schedulers.blocking import BlockingScheduler
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from ytagent import orchestrator, scheduler
from ytagent.config import Settings
from ytagent.db.models import AuditLog, Video, VideoStatus
from ytagent.orchestrator import ChannelOutcome


@pytest.fixture
def factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path, channels_file=tmp_path / "channels.yaml", scheduler_timezone="UTC",
                    _env_file=None)


def _fields(trigger) -> dict[str, str]:
    return {f.name: str(f) for f in trigger.fields if not f.is_default}


def test_all_jobs_registered_with_expected_triggers(settings, factory):
    noop = {spec.id: (lambda: None) for spec in scheduler.JOB_SPECS}
    sched = scheduler.build_scheduler(settings, factory, scheduler=BlockingScheduler(timezone="UTC"), jobs=noop)
    jobs = {j.id: j for j in sched.get_jobs()}
    assert set(jobs) == {"analytics_sync", "research_backlog", "weekly_kpi_report", "publish_refresh",
                         "policy_check"}
    assert _fields(jobs["analytics_sync"].trigger) == {"hour": "6", "minute": "0"}
    assert _fields(jobs["research_backlog"].trigger) == {"day_of_week": "mon", "hour": "7", "minute": "0"}
    assert _fields(jobs["weekly_kpi_report"].trigger) == {"day_of_week": "mon", "hour": "8", "minute": "0"}
    assert _fields(jobs["publish_refresh"].trigger) == {"minute": "5"}
    assert _fields(jobs["policy_check"].trigger) == {"day": "1", "hour": "9", "minute": "0"}
    for j in jobs.values():
        assert j.func is scheduler.run_job and j.max_instances == 1 and j.coalesce
        assert str(j.trigger.timezone) == "UTC"


def test_run_job_isolates_failures_and_audits(factory):
    def boom():
        raise RuntimeError("API down")

    assert scheduler.run_job("analytics_sync", boom, factory) is False
    assert scheduler.run_job("policy_check", lambda: {"changed": []}, factory) is True
    with factory() as s:
        rows = {a.action: a for a in s.scalars(select(AuditLog)).all()}
    assert rows["scheduler.job_failed"].entity_id == "analytics_sync"
    assert "API down" in rows["scheduler.job_failed"].details["error"]
    assert rows["scheduler.job_finished"].details["summary"] == {"changed": []}
    assert rows["scheduler.job_failed"].actor == "system"


def test_run_job_survives_a_broken_audit_session():
    def broken_factory():
        raise RuntimeError("db locked")

    assert scheduler.run_job("x", lambda: 1, broken_factory) is True
    assert scheduler.run_job("x", lambda: 1 / 0, broken_factory) is False


def test_job_bodies_call_the_orchestrator(settings, factory, monkeypatch):
    calls: list[str] = []

    def outcome(name):
        def fn(*a, **kw):
            calls.append(name)
            return [ChannelOutcome("ai_tech", "youtube", result=object()), ChannelOutcome("space", error="boom")]
        return fn

    monkeypatch.setattr(orchestrator, "sync_analytics", outcome("sync"))
    monkeypatch.setattr(orchestrator, "run_research", outcome("research"))
    monkeypatch.setattr(orchestrator, "weekly_reports", outcome("reports"))
    monkeypatch.setattr(orchestrator, "refresh_publishing", lambda *a, **kw: calls.append("refresh") or [
        SimpleNamespace(video_id=7, published=True, errors={})])
    page = SimpleNamespace(page=SimpleNamespace(name="yt_reused"))
    monkeypatch.setattr(orchestrator, "policy_check", lambda *a, **kw: calls.append("policy") or (
        SimpleNamespace(changed=[page], failed=[]), None))

    jobs = scheduler.make_jobs(settings, factory)
    assert jobs["analytics_sync"]() == {"ok": ["ai_tech/youtube"], "failed": {"space": "boom"}}
    jobs["research_backlog"]()
    assert jobs["weekly_kpi_report"]()["paths"] == []
    assert jobs["publish_refresh"]() == {"checked": 1, "published": [7], "errors": {}}
    assert jobs["policy_check"]()["changed"] == ["yt_reused"]
    assert calls == ["sync", "research", "reports", "refresh", "policy"]


def test_publish_refresh_job_never_touches_unapproved_videos(settings, factory, make_video, session, monkeypatch):
    """The hourly job only polls SCHEDULED videos; drafts and review items are left exactly as they are."""
    v = make_video(status=VideoStatus.READY_FOR_REVIEW)
    session.commit()
    polled: list[int] = []

    class Pub:
        def refresh_all(self):
            with factory() as s:
                polled.extend(x.id for x in s.scalars(select(Video).where(Video.status == VideoStatus.SCHEDULED)))
            return []

    real = orchestrator.refresh_publishing
    monkeypatch.setattr(orchestrator, "refresh_publishing",
                        lambda sf, st, **kw: real(sf, st, publisher_fn=lambda s, se, actor=None: Pub()))
    assert scheduler.make_jobs(settings, factory)["publish_refresh"]()["checked"] == 0
    assert polled == []
    with factory() as s:
        assert s.get(Video, v.id).status == VideoStatus.READY_FOR_REVIEW
