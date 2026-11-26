"""Module 8 pipeline: plan -> render -> QA -> uniqueness -> Video in review; weekly compilation; scheduler jobs.

The collaborators (planner, assembly, QA, uniqueness, packaging, compilation, thumbnails) are replaced with fakes
that write real small files, so these tests exercise the pipeline's own rules: transactions, retries, idempotency,
inherited compliance flags and audit rows.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from apscheduler.schedulers.blocking import BlockingScheduler
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from ytagent import audit, orchestrator, scheduler
from ytagent.config import Settings, get_channel_config
from ytagent.db.models import (
    ApprovalDecision,
    AuditLog,
    Channel,
    DecisionType,
    ProductionItem,
    ProductionStatus,
    Video,
    VideoFormat,
    VideoStatus,
)
from ytagent.pipeline.states import record_decision
from ytagent.production import pipeline
from ytagent.production.base import RenderResult
from ytagent.production.frames import FrameProbe
from ytagent.production.palettes import get_palette
from ytagent.production.spec import HookSpec, RenderTarget, SceneSpec
from ytagent.production.types import (
    CompilationResult,
    Packaging,
    PlannedShort,
    QAFinding,
    QAReport,
    RenderedScene,
)

KIDS_YAML = """
channels:
  - key: sensory_kids
    name: "Satisfying Sensory Play"
    niche: satisfying_sensory_kids
    timezone: America/New_York
    youtube_category_id: "24"
    made_for_kids: true
    caps: {long_per_day: 1, shorts_per_day: 5}
    publish_slots: ["16:00"]
    shorts_publish_slots: ["07:30", "11:30", "15:30", "17:30", "19:00"]
    long_publish_slots: ["09:00"]
    production:
      shorts_per_day: 5
      short_duration_s: [30, 58]
      contains_synthetic_media: DISCLOSURE
      voice: false
      compilation_weekday: 5
  - key: ai_tech
    name: "AI & Tech"
    niche: ai_tech
    timezone: America/New_York
"""
ME = audit.human("tester")
DAY = date(2026, 12, 1)


def write_channels(path: Path, disclosure: str = "false") -> Path:
    path.write_text(KIDS_YAML.replace("DISCLOSURE", disclosure), encoding="utf-8")
    return path


class Fakes:
    """Stand-ins for the other production modules. Behaviour is steered by the sets below (keyed by seed)."""

    def __init__(self, media: bytes = b"\x00\x00\x00\x18ftypmp42fake"):
        self.media = media
        self.qa_fail_seeds: set[int] = set()
        self.qa_fail_all = False
        self.dup_seeds: set[int] = set()
        self.crash_seeds: set[int] = set()
        self.plans: list[dict] = []
        self.renders: list[tuple[int, RenderTarget, Path]] = []
        self.compilations: list[dict] = []

    # planner
    def plan_day(self, session, channel, cfg, day, count, *, llm, rng_seed=None, exclude_fingerprints=None,
                 trends=None, start_slot=0):
        if llm is not None:
            llm.complete("system", "plan", purpose="production_plan")
        self.plans.append({"count": count, "seed": rng_seed, "exclude": set(exclude_fingerprints or ()),
                           "start_slot": start_slot, "day": day, "llm": llm})
        out = []
        for i in range(count):
            seed = (rng_seed or 0) + i
            spec = SceneSpec(template="ball_multiply", seed=seed, duration_s=40.0, params={"balls": 3},
                             palette=get_palette("ocean"), series="Ball Multiply", episode=len(self.plans) * 10 + i,
                             hook=HookSpec(question="Which color wins?", answer_kind="winner_color"))
            out.append(PlannedShort(spec=spec, slot_index=start_slot + i, rationale="test plan", hints={"i": i}))
        return out

    # assembly / QA / uniqueness
    def render_scene(self, spec, target, out_dir, *, voice=None, settings=None, **_):
        if spec.seed in self.crash_seeds:
            raise RuntimeError(f"ffmpeg exploded for seed {spec.seed}")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "final.mp4"
        path.write_bytes(self.media)
        self.renders.append((spec.seed, target, out_dir))
        probe = FrameProbe()
        probe.keyframes = {0: np.zeros((64, 64), np.float32), 30: np.ones((64, 64), np.float32)}
        result = RenderResult(frames=target.frames_for(spec.duration_s), duration_s=spec.duration_s,
                              outcome={"winner_color": "blue", "winner_color_hex": "#3D8BFF",
                                       "answer_text": "Blue wins!"},
                              stats={"max_objects": 12}, chapters=[(0.0, "Start")])
        return RenderedScene(spec=spec, target=target, video_path=path, silent_video_path=None, audio_path=None,
                             result=result, probe=probe, audio=None, render_seconds=2.5,
                             keyframe_paths=[out_dir / "key_0.png"])

    def run_qa(self, scene, *, kids, duration_range=None):
        assert kids is True
        seed = getattr(getattr(scene, "spec", None), "seed", None)
        if self.qa_fail_all or seed in self.qa_fail_seeds:
            return QAReport(False, [QAFinding("glitch", "error", "a ball left the jar", 3.0)])
        return QAReport(True, [QAFinding("loudness", "warning", "a little quiet", None)], {"lufs": -15.0})

    def check_unique(self, session, channel_id, fp, hashes, *, lookback_days=60, max_distance=10,
                     exclude_item_id=None):
        assert len(hashes) == 2
        item = session.get(ProductionItem, exclude_item_id)
        return ["too similar to item #1"] if item.scene_spec["seed"] in self.dup_seeds else []

    # packaging
    def package_short(self, spec, outcome, cfg, *, llm):
        return Packaging(title=f"Which Color Wins? Ball Multiply #{spec.episode}",
                         title_options=[f"Which Color Wins? Ball Multiply #{spec.episode}", f"{outcome['answer_text']}"],
                         description="Watch the balls multiply. Which color fills the jar?", tags=["satisfying"])

    def package_compilation(self, items, chapters, cfg, week_label, *, llm):
        return Packaging(title=f"Satisfying Videos for Kids - {week_label}"[:100], title_options=["Calm Week"],
                         description="A calm compilation.", tags=["compilation"])

    def build_compilation(self, specs, out_dir, *, title, target=None, rerender=True, source_videos=None,
                          labels=None, voice=None, settings=None, audio_renderer=None):
        out_dir = Path(out_dir)
        path = out_dir / "compilation.mp4"
        path.write_bytes(self.media)
        key = out_dir / "key.png"
        key.write_bytes(b"png")
        self.compilations.append({"specs": specs, "title": title, "target": target, "rerender": rerender,
                                  "sources": source_videos, "labels": labels})
        chapters = [(0.0, "Intro")] + [(5.0 + 40.0 * i, lbl) for i, lbl in enumerate(labels or [])]
        return CompilationResult(video_path=path, duration_s=5.0 + 40.0 * len(specs), chapters=chapters,
                                 segments=[], keyframe_paths=[key], probe=None, render_seconds=9.0)

    def make_thumbnail(self, frame_png, out_path, *, text, palette, size=(1280, 720)):
        Path(out_path).write_bytes(b"thumb")
        return Path(out_path)

    def install(self, monkeypatch) -> Fakes:
        for name in ("plan_day", "render_scene", "run_qa", "check_unique", "package_short", "package_compilation",
                     "build_compilation", "make_thumbnail"):
            monkeypatch.setattr(pipeline, name, getattr(self, name))
        monkeypatch.setattr(pipeline, "phash", lambda thumb: f"{int(np.asarray(thumb).mean()):016x}")
        monkeypatch.setattr(pipeline, "spec_fingerprint", lambda spec: f"fp-{spec.seed}")
        monkeypatch.setattr(pipeline, "get_voice_provider", lambda settings: None)
        monkeypatch.setattr(pipeline, "niche_trends", lambda run: None)
        return self


# ---------------------------------------------------------------- fixtures
@pytest.fixture
def channels_file(tmp_path) -> Path:
    return write_channels(tmp_path / "channels.yaml")


@pytest.fixture
def settings(tmp_path, channels_file) -> Settings:
    return Settings(data_dir=tmp_path / "data", channels_file=channels_file, scheduler_timezone="UTC",
                    render_workers=1, _env_file=None)


@pytest.fixture
def factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


@pytest.fixture
def kids_channel(factory) -> int:
    with factory() as s:
        ch = Channel(key="sensory_kids", name="Satisfying Sensory Play", niche="satisfying_sensory_kids",
                     timezone="America/New_York", made_for_kids=True, cap_long_per_day=1, cap_shorts_per_day=5)
        s.add(ch)
        s.commit()
        return ch.id


@pytest.fixture
def fakes(monkeypatch) -> Fakes:
    return Fakes().install(monkeypatch)


def produce(factory, settings, day=DAY, **kw):
    return pipeline.produce_day(factory, "sensory_kids", day, settings=settings, llm=kw.pop("llm", False), **kw)


def statuses(outcomes):
    return [o.status for o in outcomes]


# ---------------------------------------------------------------- produce_day
def test_happy_path_queues_five_shorts_for_review(factory, settings, kids_channel, fakes):
    outcomes = produce(factory, settings)
    assert statuses(outcomes) == ["ready"] * 5
    with factory() as s:
        items = s.scalars(select(ProductionItem).order_by(ProductionItem.id)).all()
        assert [i.slot_index for i in items] == [0, 1, 2, 3, 4]
        for it in items:
            v = it.video
            assert it.status == ProductionStatus.READY and it.qa_passed is True and it.plan_date == DAY
            assert it.video_path == v.file_path and Path(v.file_path).is_file()
            assert Path(v.file_path).is_relative_to(settings.production_dir / "sensory_kids" / DAY.isoformat())
            assert it.outcome["winner_color"] == "blue" and it.keyframe_hashes and it.render_seconds == 2.5
            assert it.stats["frames"] == 2400 and it.stats["target"] == "1080x1920@60"
            assert it.qa["findings"][0]["code"] == "loudness" and it.chapters == [[0.0, "Start"]]
            assert v.status == VideoStatus.READY_FOR_REVIEW and v.format == VideoFormat.SHORT
            assert v.made_for_kids is True  # inherited from the human-owned channel setting
            assert v.contains_synthetic_media is False  # production.contains_synthetic_media
            assert v.category_id == "24" and v.language == "en" and v.thumbnail_paths == []
            assert v.title.startswith("Which Color Wins?") and len(v.title_options) == 2
            assert v.duration_s == 40.0
        assert s.scalars(select(ApprovalDecision)).all() == []  # never approves
        created = s.scalars(select(AuditLog).where(AuditLog.action == "production.video_created")).all()
        assert len(created) == 5 and all(a.actor == "agent:production" for a in created)
        assert "inherited" in created[0].details["made_for_kids_source"]
        moves = s.scalars(select(AuditLog).where(AuditLog.action == "video.transition")).all()
        assert {(a.details["dst"], a.actor) for a in moves} == {("ready_for_review", "agent:production")}
        assert {a.action for a in s.scalars(select(AuditLog))} >= {
            "production.planned", "production.rendering", "production.rendered", "production.ready"}
    target = fakes.renders[0][1]
    assert (target.width, target.height, target.fps) == (1080, 1920, 60)


def test_refuses_when_disclosure_undecided(factory, settings, kids_channel, fakes, channels_file):
    write_channels(channels_file, "null")
    with pytest.raises(pipeline.ProductionRefused, match="decide production.contains_synthetic_media"):
        produce(factory, settings)
    with factory() as s:
        assert s.scalars(select(ProductionItem)).all() == []


def test_refuses_channel_without_production(factory, settings, fakes):
    with pytest.raises(pipeline.ProductionRefused, match="no production"):
        pipeline.produce_day(factory, "ai_tech", DAY, settings=settings, llm=False)


def test_refuses_when_db_out_of_sync_with_yaml(factory, settings, kids_channel, fakes):
    with factory() as s:
        s.get(Channel, kids_channel).made_for_kids = False
        s.commit()
    with pytest.raises(pipeline.ProductionRefused, match="channels sync"):
        produce(factory, settings)


def test_rerun_is_idempotent(factory, settings, kids_channel, fakes):
    produce(factory, settings)
    again = produce(factory, settings)
    assert statuses(again) == ["skipped"] and "already ready" in again[0].message
    with factory() as s:
        assert len(s.scalars(select(Video)).all()) == 5


def test_failed_slot_is_replanned_on_rerun(factory, settings, kids_channel, fakes):
    first_seed = pipeline._stable_seed("sensory_kids", DAY.isoformat(), 0)
    fakes.crash_seeds = {first_seed + 2}
    out = produce(factory, settings)
    assert statuses(out) == ["ready", "ready", "failed", "ready", "ready"]  # an exception is not retried
    assert "ffmpeg exploded" in out[2].message
    fakes.crash_seeds = set()
    again = produce(factory, settings)
    assert statuses(again) == ["ready"]
    assert fakes.plans[-1]["count"] == 1 and fakes.plans[-1]["start_slot"] == 2
    with factory() as s:
        failed = s.scalars(select(ProductionItem).where(ProductionItem.status == ProductionStatus.FAILED)).one()
        assert "ffmpeg exploded" in failed.error and failed.video_id is None
        ready = s.scalars(select(ProductionItem).where(ProductionItem.status == ProductionStatus.READY)).all()
        assert sorted(i.slot_index for i in ready) == [0, 1, 2, 3, 4]


def test_qa_failure_replans_once_then_succeeds(factory, settings, kids_channel, fakes):
    first_seed = pipeline._stable_seed("sensory_kids", DAY.isoformat(), 0)
    fakes.qa_fail_seeds = {first_seed}
    out = produce(factory, settings, count=1)
    assert statuses(out) == ["qa_failed", "ready"]
    assert "a ball left the jar" in out[0].message
    assert fakes.plans[1]["exclude"] >= {f"fp-{first_seed}"} and fakes.plans[1]["seed"] != first_seed
    with factory() as s:
        bad, good = s.scalars(select(ProductionItem).order_by(ProductionItem.id)).all()
        assert bad.status == ProductionStatus.QA_FAILED and bad.qa_passed is False and bad.video_id is None
        assert good.plan_notes["replaces_item"] == bad.id and good.plan_notes["attempt"] == 2
        assert good.slot_index == bad.slot_index == 0 and good.video.status == VideoStatus.READY_FOR_REVIEW


def test_qa_failure_twice_gives_up(factory, settings, kids_channel, fakes):
    fakes.qa_fail_all = True
    out = produce(factory, settings, count=1)
    assert statuses(out) == ["qa_failed", "qa_failed"]  # at most two attempts per slot
    with factory() as s:
        assert s.scalars(select(Video)).all() == []


def test_duplicate_is_replanned(factory, settings, kids_channel, fakes):
    first_seed = pipeline._stable_seed("sensory_kids", DAY.isoformat(), 0)
    fakes.dup_seeds = {first_seed}
    out = produce(factory, settings, count=1)
    assert statuses(out) == ["duplicate", "ready"]
    with factory() as s:
        dup = s.scalars(select(ProductionItem).where(ProductionItem.status == ProductionStatus.DUPLICATE)).one()
        assert "too similar" in dup.error and dup.qa_passed is True


def test_packaging_error_marks_item_failed_and_rolls_back_video(factory, settings, kids_channel, fakes,
                                                                monkeypatch):
    def bad_package(spec, outcome, cfg, *, llm):
        return Packaging(title="x" * 150, title_options=[], description="", tags=[])

    monkeypatch.setattr(pipeline, "package_short", bad_package)
    out = produce(factory, settings, count=1)
    assert statuses(out) == ["failed"] and "title" in out[0].message
    with factory() as s:
        assert s.scalars(select(Video)).all() == []  # the guardrail refused review; nothing half-made is left
        assert s.scalars(select(ProductionItem)).one().status == ProductionStatus.FAILED


def test_dry_run_plans_without_rows(factory, settings, kids_channel, fakes):
    out = produce(factory, settings, dry_run=True)
    assert statuses(out) == ["planned"] * 5 and "ball_multiply" in out[0].message and "slot 0" in out[0].message
    assert fakes.renders == []
    with factory() as s:
        assert s.scalars(select(ProductionItem)).all() == []


def test_llm_failure_falls_back_to_deterministic(factory, settings, kids_channel, fakes):
    class BrokenLLM:
        def complete(self, *a, **kw):
            raise RuntimeError("no credentials")

    out = produce(factory, settings, count=1, llm=BrokenLLM())
    assert statuses(out) == ["ready", "warning"] and "no credentials" in out[-1].message
    assert fakes.plans[-1]["llm"] is None


def test_stale_rendering_rows_are_failed_and_slot_reused(factory, settings, kids_channel, fakes):
    with factory() as s:
        s.add(ProductionItem(channel_id=kids_channel, template="slime", plan_date=DAY, slot_index=0,
                             status=ProductionStatus.RENDERING, updated_at=datetime(2026, 1, 1)))
        s.add(ProductionItem(channel_id=kids_channel, template="slime", plan_date=DAY, slot_index=1,
                             status=ProductionStatus.RENDERING))  # fresh: another run is on it
        s.commit()
    out = produce(factory, settings)
    assert statuses(out) == ["ready"] * 4
    assert fakes.plans[0]["start_slot"] == 0
    with factory() as s:
        stale = s.scalars(select(ProductionItem).where(ProductionItem.slot_index == 0)
                          .order_by(ProductionItem.id)).first()
        assert stale.status == ProductionStatus.FAILED and "interrupted" in stale.error
        slots = sorted(i.slot_index for i in s.scalars(select(ProductionItem).where(
            ProductionItem.status == ProductionStatus.READY)))
        assert slots == [0, 2, 3, 4]


def test_retry_failed_item_rerenders_same_spec(factory, settings, kids_channel, fakes):
    first_seed = pipeline._stable_seed("sensory_kids", DAY.isoformat(), 0)
    fakes.crash_seeds = {first_seed}
    out = produce(factory, settings, count=1)
    fakes.crash_seeds = set()
    res = pipeline.retry_item(factory, out[0].item_id, settings=settings, llm=False)
    assert statuses(res) == ["ready"] and res[0].item_id == out[0].item_id
    assert fakes.renders[-1][0] == first_seed
    with pytest.raises(ValueError, match="only failed"):
        pipeline.retry_item(factory, out[0].item_id, settings=settings, llm=False)


def test_default_days(channels_file):
    cfg = get_channel_config("sensory_kids", channels_file)
    now = datetime(2026, 11, 25, 3, 0)  # 22:00 on Tue Nov 24 in New York
    assert pipeline.channel_today(cfg, now) == date(2026, 11, 24)
    assert pipeline.default_production_day(cfg, now) == date(2026, 11, 25)
    assert pipeline.default_week_end(cfg, now) == date(2026, 11, 22)  # the Sunday before
    assert pipeline.default_week_end(cfg, datetime(2026, 11, 29, 18, 0)) == date(2026, 11, 22)  # Sunday itself


def test_with_chapters_appends_when_missing():
    text = pipeline._with_chapters("Calm videos.", [(0.0, "Intro"), (65.0, "Slime"), (3725.0, "End")])
    assert "0:00 Intro" in text and "1:05 Slime" in text and "1:02:05 End" in text
    assert pipeline._with_chapters("0:00 Intro", [(0.0, "Intro")]) == "0:00 Intro"


# ---------------------------------------------------------------- weekly compilation
def _week_of_shorts(factory, settings, approve: int, reject: int = 0) -> list[int]:
    """Produce Mon + Tue Shorts of the week ending Sun 2026-11-29, then approve / reject some."""
    produce(factory, settings, day=date(2026, 11, 23))
    produce(factory, settings, day=date(2026, 11, 24))
    with factory() as s:
        vids = s.scalars(select(Video).order_by(Video.id)).all()
        for i, v in enumerate(vids[:approve]):
            record_decision(s, v, DecisionType.APPROVED, ME)
            v.scheduled_publish_at = datetime(2026, 11, 30, 12, 0) - timedelta(hours=i)  # reverse publish order
        for v in vids[approve:approve + reject]:
            record_decision(s, v, DecisionType.REJECTED, ME)
        s.commit()
        return [v.id for v in vids]


def test_weekly_compilation_builds_long_video_for_review(factory, settings, kids_channel, fakes):
    ids = _week_of_shorts(factory, settings, approve=7, reject=1)
    out = pipeline.produce_weekly_compilation(factory, "sensory_kids", date(2026, 11, 29), settings=settings,
                                              llm=False)
    assert out.status == "ready", out.message
    call = fakes.compilations[0]
    assert len(call["specs"]) == 7 and call["rerender"] is True
    assert (call["target"].width, call["target"].height) == (1920, 1080)
    assert all(lbl.startswith("Ball Multiply #") for lbl in call["labels"])
    with factory() as s:
        item = s.get(ProductionItem, out.item_id)
        approved_items = [s.scalars(select(ProductionItem).where(ProductionItem.video_id == i)).one().id
                          for i in ids[:7]]
        assert item.compiled_from == list(reversed(approved_items))  # ordered by publish time
        assert item.format == VideoFormat.LONG and item.template == "compilation" and item.qa_passed
        assert item.plan_date == date(2026, 11, 29) and item.chapters[0] == [0.0, "Intro"]
        v = item.video
        assert v.format == VideoFormat.LONG and v.status == VideoStatus.READY_FOR_REVIEW
        assert v.made_for_kids is True and v.contains_synthetic_media is False
        assert v.thumbnail_paths == [v.chosen_thumbnail] and Path(v.chosen_thumbnail).is_file()
        assert "0:00 Intro" in v.description and "0:05 Ball Multiply" in v.description
    again = pipeline.produce_weekly_compilation(factory, "sensory_kids", date(2026, 11, 29), settings=settings,
                                                llm=False)
    assert again.status == "skipped" and "already exists" in again.message


def test_weekly_compilation_needs_six_approved_shorts(factory, settings, kids_channel, fakes):
    _week_of_shorts(factory, settings, approve=5, reject=3)
    out = pipeline.produce_weekly_compilation(factory, "sensory_kids", date(2026, 11, 29), settings=settings,
                                              llm=False)
    assert out.status == "skipped" and "only 5" in out.message
    assert fakes.compilations == []


def test_weekly_compilation_ignores_other_weeks(factory, settings, kids_channel, fakes):
    _week_of_shorts(factory, settings, approve=7)
    out = pipeline.produce_weekly_compilation(factory, "sensory_kids", date(2026, 11, 22), settings=settings,
                                              llm=False)
    assert out.status == "skipped" and "only 0" in out.message


def test_weekly_compilation_qa_failure(factory, settings, kids_channel, fakes):
    _week_of_shorts(factory, settings, approve=6)
    fakes.qa_fail_all = True
    out = pipeline.produce_weekly_compilation(factory, "sensory_kids", date(2026, 11, 29), settings=settings,
                                              llm=False)
    assert out.status == "qa_failed"
    with factory() as s:
        item = s.get(ProductionItem, out.item_id)
        assert item.qa_passed is False and item.video_id is None


# ---------------------------------------------------------------- orchestrator + scheduler
def test_orchestrator_runs_only_production_channels(factory, settings, kids_channel, fakes):
    outcomes = orchestrator.run_production_day(factory, settings, day=DAY, llm=False)
    assert [o.channel_key for o in outcomes] == ["sensory_kids"]
    assert statuses(outcomes[0].result) == ["ready"] * 5
    named = orchestrator.run_production_day(factory, settings, channel_keys=["ai_tech"], day=DAY, llm=False)
    assert named[0].error and "no production" in named[0].error


def _fields(trigger) -> dict[str, str]:
    return {f.name: str(f) for f in trigger.fields if not f.is_default}


def test_scheduler_registers_production_jobs(settings, factory):
    specs = scheduler.production_job_specs(settings)
    noop = {spec.id: (lambda: None) for spec in (*scheduler.JOB_SPECS, *specs)}
    sched = scheduler.build_scheduler(settings, factory, scheduler=BlockingScheduler(timezone="UTC"), jobs=noop)
    jobs = {j.id: j for j in sched.get_jobs()}
    assert _fields(jobs["production_day"].trigger) == {"hour": "4", "minute": "0"}
    assert _fields(jobs["production_compilation:sensory_kids"].trigger) == {
        "day_of_week": "fri", "hour": "21", "minute": "0"}  # the day before Saturday's compilation
    assert jobs["production_day"].func is scheduler.run_job and jobs["production_day"].max_instances == 1


def test_scheduler_production_bodies_call_orchestrator(settings, factory, monkeypatch):
    calls = []
    monkeypatch.setattr(orchestrator, "run_production_day", lambda sf, st, **kw: calls.append(("day", kw)) or [
        orchestrator.ChannelOutcome("sensory_kids", result=[SimpleNamespace(item_id=1, status="ready")])])
    monkeypatch.setattr(orchestrator, "run_weekly_compilation", lambda sf, st, **kw: calls.append(("comp", kw)) or [
        orchestrator.ChannelOutcome("sensory_kids", result=SimpleNamespace(status="skipped", message="too few"))])
    jobs = scheduler.make_jobs(settings, factory)
    assert jobs["production_day"]() == {"ok": ["sensory_kids"], "failed": {}, "items": {"sensory_kids": ["1:ready"]}}
    assert jobs["production_compilation:sensory_kids"]()["result"] == {"sensory_kids": "skipped: too few"}
    assert calls[1] == ("comp", {"channel_keys": ["sensory_kids"]})


def test_no_production_jobs_without_channels_file(tmp_path):
    s = Settings(data_dir=tmp_path, channels_file=tmp_path / "missing.yaml", _env_file=None)
    assert scheduler.production_job_specs(s) == []


# ---------------------------------------------------------------- worker pool
def test_render_many_keeps_order_and_reports_failures():
    from ytagent.production.worker import render_many

    assert render_many([-3, 2, -1], 2, fn=abs) == [3, 2, 1]
    out = render_many(["7", "x"], 2, fn=int)
    assert out[0] == 7 and out[1].startswith("worker failed: ValueError")


# ---------------------------------------------------------------- reviewer regressions
def _ready_slots(factory) -> list[int]:
    with factory() as s:
        return sorted(i.slot_index for i in s.scalars(select(ProductionItem).where(
            ProductionItem.status == ProductionStatus.READY, ProductionItem.format == VideoFormat.SHORT)))


def test_retry_refuses_a_slot_that_was_already_remade(factory, settings, kids_channel, fakes):
    first_seed = pipeline._stable_seed("sensory_kids", DAY.isoformat(), 0)
    fakes.crash_seeds = {first_seed + 2}
    out = produce(factory, settings)
    crashed = out[2].item_id
    fakes.crash_seeds = set()
    assert statuses(produce(factory, settings)) == ["ready"]  # the re-run re-made slot 2
    with pytest.raises(pipeline.ProductionRefused, match=r"slot 3 of 2026-12-01 was already re-made as item #"):
        pipeline.retry_item(factory, crashed, settings=settings, llm=False)
    assert _ready_slots(factory) == [0, 1, 2, 3, 4]
    with factory() as s:
        item = s.get(ProductionItem, crashed)
        assert item.status == ProductionStatus.FAILED and item.plan_notes["superseded_by"]


def test_retry_of_a_replanned_qa_failure_is_refused(factory, settings, kids_channel, fakes):
    first_seed = pipeline._stable_seed("sensory_kids", DAY.isoformat(), 0)
    fakes.qa_fail_seeds = {first_seed}
    out = produce(factory, settings, count=1)
    assert statuses(out) == ["qa_failed", "ready"]
    with pytest.raises(pipeline.ProductionRefused, match="already re-made"):
        pipeline.retry_item(factory, out[0].item_id, settings=settings, llm=False)
    assert _ready_slots(factory) == [0]


def test_retry_refuses_while_a_live_run_makes_the_slot(factory, settings, kids_channel, fakes):
    first_seed = pipeline._stable_seed("sensory_kids", DAY.isoformat(), 0)
    fakes.crash_seeds = {first_seed}
    out = produce(factory, settings, count=1)
    with factory() as s:
        s.add(ProductionItem(channel_id=kids_channel, template="slime", plan_date=DAY, slot_index=0,
                             status=ProductionStatus.RENDERING))
        s.commit()
    with pytest.raises(pipeline.ProductionRefused, match="being made right now"):
        pipeline.retry_item(factory, out[0].item_id, settings=settings, llm=False)


def test_interrupted_run_frees_its_slots_at_once(factory, settings, kids_channel, fakes, monkeypatch):
    real = fakes.render_scene
    calls = []

    def stop_on_third(spec, target, out_dir, **kw):
        calls.append(spec.seed)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(spec, target, out_dir, **kw)

    monkeypatch.setattr(pipeline, "render_scene", stop_on_third)
    with pytest.raises(KeyboardInterrupt):
        produce(factory, settings)
    with factory() as s:
        items = s.scalars(select(ProductionItem).order_by(ProductionItem.id)).all()
        # every slot is rendered before any is finished, so none of the five reached review
        assert [i.status for i in items] == [ProductionStatus.FAILED] * 5
        assert all("interrupted" in i.error for i in items)
    monkeypatch.setattr(pipeline, "render_scene", real)
    again = produce(factory, settings)  # well within STALE_AFTER: the slots are free anyway
    assert statuses(again) == ["ready"] * 5
    assert _ready_slots(factory) == [0, 1, 2, 3, 4]


def test_skip_message_names_work_in_progress_and_reset_frees_it(factory, settings, kids_channel, fakes):
    with factory() as s:
        for slot in range(5):
            s.add(ProductionItem(channel_id=kids_channel, template="slime", plan_date=DAY, slot_index=slot,
                                 status=ProductionStatus.RENDERING))  # a run killed a minute ago
        s.commit()
    out = produce(factory, settings)
    assert statuses(out) == ["skipped"]
    assert "0 Short(s) ready and 5 still being made" in out[0].message and "produce reset" in out[0].message
    assert "already ready" not in out[0].message
    ids = pipeline.reset_day(factory, "sensory_kids", DAY, settings=settings)
    assert len(ids) == 5
    assert statuses(produce(factory, settings)) == ["ready"] * 5


def test_explicit_count_never_reuses_extra_slots(factory, settings, kids_channel, fakes):
    assert statuses(produce(factory, settings, count=6)) == ["ready"] * 6
    assert statuses(produce(factory, settings, count=2)) == ["ready"] * 2
    assert _ready_slots(factory) == list(range(8))


def test_stale_compilation_row_does_not_allow_a_second_build(factory, settings, kids_channel, fakes):
    _week_of_shorts(factory, settings, approve=7)
    with factory() as s:
        stale = ProductionItem(channel_id=kids_channel, format=VideoFormat.LONG, template="compilation",
                               plan_date=date(2026, 11, 29), status=ProductionStatus.RENDERING,
                               updated_at=datetime(2026, 1, 1))
        s.add(stale)
        s.commit()
        stale_id = stale.id
    first = pipeline.produce_weekly_compilation(factory, "sensory_kids", date(2026, 11, 29), settings=settings,
                                                llm=False)
    second = pipeline.produce_weekly_compilation(factory, "sensory_kids", date(2026, 11, 29), settings=settings,
                                                 llm=False)
    assert first.status == "ready" and second.status == "skipped" and "already exists" in second.message
    assert len(fakes.compilations) == 1
    with factory() as s:
        assert s.get(ProductionItem, stale_id).status == ProductionStatus.FAILED
        assert len(s.scalars(select(Video).where(Video.format == VideoFormat.LONG)).all()) == 1


def test_live_compilation_run_is_not_duplicated(factory, settings, kids_channel, fakes):
    _week_of_shorts(factory, settings, approve=7)
    with factory() as s:
        s.add(ProductionItem(channel_id=kids_channel, format=VideoFormat.LONG, template="compilation",
                             plan_date=date(2026, 11, 29), status=ProductionStatus.RENDERING))
        s.commit()
    out = pipeline.produce_weekly_compilation(factory, "sensory_kids", date(2026, 11, 29), settings=settings,
                                              llm=False)
    assert out.status == "skipped" and "being built by another run" in out.message
    assert fakes.compilations == []


def test_compilation_fails_qa_when_a_rerendered_scene_changed(factory, settings, kids_channel, fakes,
                                                             monkeypatch):
    _week_of_shorts(factory, settings, approve=6)
    real = fakes.build_compilation

    def changed(specs, out_dir, **kw):
        comp = real(specs, out_dir, **kw)
        comp.scene_outcomes = [{"winner_color": "blue", "answer_text": "Blue wins!"} for _ in specs]
        comp.scene_outcomes[3] = {"winner_color": "red", "answer_text": "Red wins!"}
        return comp

    monkeypatch.setattr(pipeline, "build_compilation", changed)
    out = pipeline.produce_weekly_compilation(factory, "sensory_kids", date(2026, 11, 29), settings=settings,
                                              llm=False)
    assert out.status == "qa_failed" and "outcome_changed" in out.message and "scene 4" in out.message
    with factory() as s:
        assert s.get(ProductionItem, out.item_id).video_id is None


def test_compilation_qa_fails_on_rerender_glitches():
    from ytagent.production.qa import run_qa

    comp = CompilationResult(video_path=Path("missing.mp4"), duration_s=100.0, chapters=[(0.0, "a"), (50.0, "b")],
                             segments=[], keyframe_paths=[], probe=None, render_seconds=1.0,
                             scene_glitches=[[], ["not_full: the jar never filled"]], scene_outcomes=[{}, {}])
    rep = run_qa(comp, kids=True)
    glitch = [f for f in rep.findings if f.code == "glitch"]
    assert not rep.passed and glitch and glitch[0].t == 50.0 and "scene 2" in glitch[0].message


def test_compilation_thumbnail_is_chosen_from_all_keyframes(factory, settings, kids_channel, fakes, monkeypatch):
    _week_of_shorts(factory, settings, approve=6)
    chosen = []
    monkeypatch.setattr(pipeline, "best_frame", lambda frames: chosen.append(list(frames)) or frames[0])
    out = pipeline.produce_weekly_compilation(factory, "sensory_kids", date(2026, 11, 29), settings=settings,
                                              llm=False)
    assert out.status == "ready" and len(chosen) == 1 and chosen[0]


def test_prune_deletes_only_dead_renders(factory, settings, kids_channel, fakes):
    first_seed = pipeline._stable_seed("sensory_kids", DAY.isoformat(), 0)
    fakes.crash_seeds = {first_seed + 1}
    out = produce(factory, settings, count=3)
    ok_a, crashed, ok_b = (o.item_id for o in out)
    crashed_dir = settings.production_dir / "sensory_kids" / DAY.isoformat() / str(crashed)
    crashed_dir.mkdir(parents=True, exist_ok=True)
    (crashed_dir / "partial.wav").write_bytes(b"x" * 100)
    with factory() as s:
        folders = {i.id: Path(i.video_path).parent for i in s.scalars(select(ProductionItem)) if i.video_path}
        record_decision(s, s.get(ProductionItem, ok_a).video, DecisionType.REJECTED, ME)
        s.commit()
        old = datetime(2026, 1, 1)
        for item in s.scalars(select(ProductionItem)):
            item.updated_at = old
            if item.video:
                item.video.updated_at = old
        s.commit()
    with pytest.raises(ValueError):
        pipeline.prune_renders(factory, settings, older_than_days=3)
    dry = pipeline.prune_renders(factory, settings, dry_run=True)
    assert sorted(dry.items) == sorted([ok_a, crashed]) and crashed_dir.is_dir()
    res = pipeline.prune_renders(factory, settings)
    assert sorted(res.items) == sorted([ok_a, crashed]) and res.bytes >= 100
    assert not crashed_dir.exists() and not folders[ok_a].exists()
    assert folders[ok_b].is_dir()  # still waiting for review
    with factory() as s:
        assert s.get(ProductionItem, ok_a).stats["pruned_at"]
        assert s.scalars(select(AuditLog).where(AuditLog.action == "production.pruned")).all()
