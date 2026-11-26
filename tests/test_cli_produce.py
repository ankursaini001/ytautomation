"""``ytagent produce`` end to end with a temp DB / data dir and the fake production collaborators."""

from __future__ import annotations

import random
from datetime import date
from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session
from test_production_pipeline import KIDS_YAML, Fakes
from typer.testing import CliRunner

from ytagent import audit
from ytagent.cli import app
from ytagent.config import get_settings
from ytagent.db.models import Channel, DecisionType, ProductionItem, ProductionStatus, Video, VideoStatus
from ytagent.pipeline.states import record_decision
from ytagent.production import pipeline

runner = CliRunner()


def run(*args: str):
    return runner.invoke(app, list(args))


def ok(*args: str):
    res = run(*args)
    assert res.exit_code == 0, f"{args}: exit {res.exit_code}\n{res.output}\n{res.exception!r}"
    return res


@pytest.fixture
def env(tmp_path, monkeypatch):
    db_url = f"sqlite:///{(tmp_path / 'cli.db').as_posix()}"
    channels = tmp_path / "channels.yaml"
    channels.write_text(KIDS_YAML.replace("DISCLOSURE", "false"), encoding="utf-8")
    monkeypatch.setenv("YTAGENT_DATABASE_URL", db_url)
    monkeypatch.setenv("YTAGENT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("YTAGENT_CHANNELS_FILE", str(channels))
    monkeypatch.setenv("YTAGENT_SECRETS_BACKEND", "file")
    monkeypatch.setenv("YTAGENT_APPROVER_NAME", "tester")
    monkeypatch.setenv("YTAGENT_YOUTUBE_API_AUDITED", "false")
    monkeypatch.setenv("YTAGENT_RENDER_WORKERS", "1")
    monkeypatch.setenv("YTAGENT_VOICE_MODEL_DIR", str(tmp_path / "voice"))
    monkeypatch.delenv("YTAGENT_DASHBOARD_TOKEN", raising=False)
    get_settings.cache_clear()
    Fakes().install(monkeypatch)
    ok("channels", "sync")

    def session() -> Session:
        from ytagent.db.session import get_engine

        return Session(get_engine(db_url), expire_on_commit=False)

    yield session
    get_settings.cache_clear()
    from ytagent.db import session as dbs

    eng = dbs._engines.pop(db_url, None)
    if eng is not None:
        eng.dispose()


def test_produce_help_lists_commands():
    out = ok("produce", "--help").output
    for cmd in ("templates", "preview", "day", "compilation", "list", "show", "retry", "voice-setup",
                "schedule-approved"):
        assert cmd in out


def test_produce_day_queues_videos_as_the_agent(env):
    res = ok("produce", "day", "-c", "sensory_kids", "--date", "2026-12-01", "--no-llm")
    assert "sensory_kids: 5 ready for review" in res.output and "/batch" in res.output
    with env() as s:
        vids = s.scalars(select(Video)).all()
        assert len(vids) == 5 and {v.status for v in vids} == {VideoStatus.READY_FOR_REVIEW}
        from ytagent.db.models import AuditLog

        actors = {a.actor for a in s.scalars(select(AuditLog).where(AuditLog.action == "production.ready"))}
        assert actors == {"agent:production"}
    again = ok("produce", "day", "--date", "2026-12-01", "--no-llm")  # all production channels; idempotent
    assert "already ready" in again.output


def test_produce_day_dry_run_and_refusal(env):
    res = ok("produce", "day", "-c", "sensory_kids", "--date", "2026-12-01", "--dry-run", "--no-llm")
    assert "(dry run)" in res.output and "ball_multiply" in res.output
    with env() as s:
        assert s.scalars(select(ProductionItem)).all() == []
    bad = run("produce", "day", "-c", "ai_tech", "--no-llm")
    assert bad.exit_code == 1 and "no production" in bad.output
    assert run("produce", "day", "-c", "nope").exit_code == 1


def test_list_show_and_retry(env, monkeypatch):
    fakes = Fakes().install(monkeypatch)
    fakes.crash_seeds = {pipeline._stable_seed("sensory_kids", "2026-12-01", 0)}
    res = run("produce", "day", "-c", "sensory_kids", "--date", "2026-12-01", "--count", "1", "--no-llm")
    assert res.exit_code == 0 and "[failed]" in res.output
    with env() as s:
        item_id = s.scalars(select(ProductionItem)).one().id
    listing = ok("produce", "list", "--status", "failed").output
    assert f"#{item_id}" in listing and "ffmpeg exploded" in listing
    shown = ok("produce", "show", str(item_id)).output
    assert "ball_multiply" in shown and "Which color wins?" in shown and "Error:" in shown
    fakes.crash_seeds = set()
    retried = ok("produce", "retry", str(item_id), "--no-llm")
    assert "[ready]" in retried.output
    assert run("produce", "retry", str(item_id)).exit_code == 1  # READY items are not retried
    assert run("produce", "show", "999").exit_code == 1


class _P(BaseModel):
    balls: int = 3


class FakeTemplate:
    key: ClassVar[str] = "demo"
    title: ClassVar[str] = "Demo balls"
    description: ClassVar[str] = "Balls move."
    params_model: ClassVar[type[BaseModel]] = _P
    kid_safe: ClassVar[bool] = True
    default_series: ClassVar[str] = "Demo"
    hook_kinds: ClassVar[tuple[str, ...]] = ("winner_color",)
    countable: ClassVar[bool] = True

    def sample_params(self, rng: random.Random, hints=None) -> BaseModel:
        return _P(balls=rng.randint(2, 5))

    def variation_key(self, params):
        return (params.balls,)

    def render(self, spec, target, out):  # pragma: no cover - render_scene is faked
        raise NotImplementedError


def test_templates_and_preview_without_db(env, monkeypatch, tmp_path):
    import ytagent.production.templates as registry

    monkeypatch.setattr(registry, "all_templates", lambda: {"demo": FakeTemplate()})
    assert "Demo balls" in ok("produce", "templates").output
    monkeypatch.setattr(pipeline, "get_template", lambda key: FakeTemplate())
    out = tmp_path / "prev"
    res = ok("produce", "preview", "demo", "--seed", "4", "--seconds", "2", "--palette", "ocean", "--out", str(out))
    assert "QA passed" in res.output and "Blue wins!" in res.output and str(out / "final.mp4") in res.output
    assert "270x480@30" in res.output  # quick quarter-size render by default
    full = ok("produce", "preview", "demo", "--seconds", "1", "--landscape", "--full", "--out", str(out))
    assert "1920x1080@60" in full.output
    with env() as s:
        assert s.scalars(select(ProductionItem)).all() == []


def test_voice_setup_explains_files(env, tmp_path):
    res = ok("produce", "voice-setup")
    assert "kokoro" in res.output.lower() and str(tmp_path / "voice") in res.output and "missing" in res.output


def test_schedule_approved_exports_with_distinct_times(env):
    ok("produce", "day", "-c", "sensory_kids", "--date", "2026-12-01", "--no-llm")
    with env() as s:
        vids = s.scalars(select(Video).order_by(Video.id)).all()
        for v in vids:
            record_decision(s, v, DecisionType.APPROVED, audit.human("tester"))
        s.commit()
    res = ok("produce", "schedule-approved", "-c", "sensory_kids")
    assert "Exported 5 video(s)" in res.output
    times = [line.split()[2:5] for line in res.output.splitlines() if line.strip().startswith("#")]
    assert len(times) == 5 and len({tuple(t) for t in times}) == 5
    assert [t[:2] for t in times] == [["2026-12-01", hm] for hm in ("07:30", "11:30", "15:30", "17:30", "19:00")]
    with env() as s:
        vids = s.scalars(select(Video)).all()
        assert {v.status for v in vids} == {VideoStatus.MANUAL_EXPORTED}
    exports = list((Path(get_settings().data_dir) / "exports").glob("video_*/PUBLISH_AT.txt"))
    assert len(exports) == 5
    assert "No approved production videos" in ok("produce", "schedule-approved").output


def test_compilation_skips_with_too_few(env):
    res = ok("produce", "compilation", "-c", "sensory_kids", "--week-end", "2026-11-29", "--no-llm")
    assert "[skipped]" in res.output and "only 0" in res.output
    with env() as s:
        assert s.scalars(select(ProductionItem).where(ProductionItem.status == ProductionStatus.READY)).all() == []


def test_reset_frees_a_stopped_runs_slots_and_prune_reports(env):
    with env() as s:
        ch = s.scalars(select(Channel).where(Channel.key == "sensory_kids")).one()
        for slot in range(5):  # a run killed a minute ago: its rows still look in progress
            s.add(ProductionItem(channel_id=ch.id, template="slime", plan_date=date(2026, 12, 1),
                                 slot_index=slot, status=ProductionStatus.RENDERING))
        s.commit()
    held = ok("produce", "day", "-c", "sensory_kids", "--date", "2026-12-01", "--no-llm")
    assert "still being made by another run" in held.output and "produce reset" in held.output
    res = ok("produce", "reset", "-c", "sensory_kids", "--date", "2026-12-01")
    assert "Marked 5 item(s) failed" in res.output
    assert "5 ready for review" in ok("produce", "day", "-c", "sensory_kids", "--date", "2026-12-01",
                                      "--no-llm").output
    assert "Nothing in progress" in ok("produce", "reset", "-c", "sensory_kids", "--date", "2026-12-01").output
    assert "Would free 0.00 GB from 0 item(s)" in ok("produce", "prune", "--dry-run").output
    assert run("produce", "prune", "--older-than-days", "3").exit_code != 0  # refused: compilations need a week
