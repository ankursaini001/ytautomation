"""Module 8 end to end with the real modules: planner, templates, audio, assembly, QA, uniqueness, packaging,
pipeline, compilation and thumbnails (small preview targets and 5-6 s Shorts keep it fast).

Two days of three Shorts each (one planned and packaged by rules, one through a scripted LLM), a human
approves them, then the weekly landscape compilation re-renders all six. Every video must pass the publishing
guardrails.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from ytagent import audit
from ytagent.channels import sync_channels
from ytagent.config import Settings, load_channels
from ytagent.db.models import DecisionType, ProductionItem, ProductionStatus, Video, VideoFormat, VideoStatus
from ytagent.guardrails import check_content
from ytagent.llm import ScriptedLLM
from ytagent.pipeline.states import record_decision
from ytagent.production import pipeline
from ytagent.production.spec import Aspect, RenderTarget

CHANNELS_YAML = """
channels:
  - key: sensory_kids
    name: "Satisfying Sensory Play"
    niche: satisfying_sensory_kids
    language: en
    timezone: America/New_York
    youtube_category_id: "24"
    made_for_kids: true
    caps: {long_per_day: 1, shorts_per_day: 5}
    shorts_publish_slots: ["07:30", "11:30", "15:30", "17:30", "19:00"]
    long_publish_slots: ["09:00"]
    production:
      shorts_per_day: 5
      short_duration_s: [5, 6]   # test only: real channels use 30-58 s
      fps: 24
      contains_synthetic_media: false
      voice: true                # no model in the test's voice dir -> runs without a voice
      music_bed: true
      weekly_compilation: true
      compilation_rerender_landscape: true
"""
DAY1, DAY2, WEEK_END = date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 6)
OWNER = audit.human("owner")
SHORT_TARGET = RenderTarget.preview(Aspect.PORTRAIT, fps=24)
LONG_TARGET = RenderTarget.preview(Aspect.LANDSCAPE, fps=24)


def scripted_plan(system: str, prompt: str) -> dict:
    """A valid production_plan answer for the slots in the prompt (palette, audio, an honest count hook)."""
    palettes = ["ocean", "sunset", "galaxy", "rainbow_night", "candy_pastel"]
    instruments = ["kalimba", "music_box", "xylophone", "marimba", "celesta"]
    slots = [i for i in range(5) if f"slot {i}" in prompt.lower() or f'"slot": {i}' in prompt]
    return {"slots": [
        {"slot": s, "hook_question": "How many can you count?", "answer_kind": "final_count",
         "palette": palettes[s % 5], "instrument": instruments[s % 5], "melody": "", "music_bed": "",
         "param_hints": [], "rationale": "Calm colors and a counting question for young viewers."}
        for s in (slots or range(5))
    ]}


LLM_RESPONSES = {
    "production_plan": scripted_plan,
    "packaging_short": {
        "title_options": ["Calm Satisfying Sensory Play for Kids", "Relaxing Sensory Video for Kids"],
        "description": "A calm and colorful sensory video for kids. Watch, listen and relax.",
        "tags": ["satisfying", "sensory play", "calm video for kids"],
    },
    "packaging_compilation": {
        "title_options": ["A Calm Week of Satisfying Sensory Play"],
        "intro": "A calm collection of this week's satisfying sensory videos. Watch, listen and relax.",
        "tags": ["satisfying compilation", "sensory play"],
    },
}


@pytest.fixture
def env(tmp_path, engine, monkeypatch):
    channels_file = tmp_path / "channels.yaml"
    channels_file.write_text(CHANNELS_YAML, encoding="utf-8")
    settings = Settings(data_dir=tmp_path / "data", channels_file=channels_file,
                        voice_model_dir=tmp_path / "no_voice", render_workers=1, _env_file=None)
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    with factory() as s:
        sync_channels(s, load_channels(channels_file), OWNER)
        s.commit()
    monkeypatch.setattr(pipeline, "niche_trends", lambda run: None)  # no network or YouTube credentials
    return settings, factory


def ready_shorts(outcomes) -> list[int]:
    return [o.video_id for o in outcomes if o.status == ProductionStatus.READY.value]


def test_two_days_of_shorts_then_weekly_compilation(env):
    settings, factory = env
    llm = ScriptedLLM(LLM_RESPONSES)

    day1 = pipeline.produce_day(factory, "sensory_kids", DAY1, settings=settings, llm=False, count=3,
                                target=SHORT_TARGET)
    day2 = pipeline.produce_day(factory, "sensory_kids", DAY2, settings=settings, llm=llm, count=3,
                                target=SHORT_TARGET)
    shorts = ready_shorts(day1) + ready_shorts(day2)
    messages = [f"{o.status}: {o.message}" for o in day1 + day2 if o.status != "ready"]
    assert len(shorts) == 6, messages
    purposes = {c["purpose"] for c in llm.calls}
    assert {"production_plan", "packaging_short"} <= purposes

    with factory() as s:
        for vid in shorts:
            v = s.get(Video, vid)
            item = v.production
            assert v.status == VideoStatus.READY_FOR_REVIEW and v.format == VideoFormat.SHORT
            assert v.made_for_kids is True and v.contains_synthetic_media is False
            assert item.qa_passed is True and item.status == ProductionStatus.READY
            assert Path(v.file_path).is_file() and item.video_path == v.file_path
            assert 4.5 <= v.duration_s <= 6.5 and v.title and v.description and v.tags
            assert item.template in {"ball_multiply", "bubble_pop", "kinetic_sand", "squishy"}  # fit 5-6 s
            assert item.outcome.get("answer_text") and len(item.keyframe_hashes) == 5
            assert all(Path(p).is_file() for p in item.stats["keyframes"])
            assert item.qa["measures"]["max_flashes_per_s"] <= 3 and item.qa["measures"]["true_peak"] <= -1.0
            assert check_content(v) == [], check_content(v)
            record_decision(s, v, DecisionType.APPROVED, OWNER)
        s.commit()
        assert len({s.get(Video, vid).production.fingerprint for vid in shorts}) == 6  # all different

    comp = pipeline.produce_weekly_compilation(factory, "sensory_kids", WEEK_END, settings=settings, llm=llm,
                                               target=LONG_TARGET)
    assert comp.status == ProductionStatus.READY.value, comp.message
    with factory() as s:
        v = s.get(Video, comp.video_id)
        item = v.production
        assert v.format == VideoFormat.LONG and v.status == VideoStatus.READY_FOR_REVIEW
        assert v.made_for_kids is True and item.qa_passed is True and item.template == "compilation"
        assert sorted(item.compiled_from) == sorted(s.get(Video, vid).production.id for vid in shorts)
        assert "0:00" in v.description and len(item.chapters) == 6  # one per Short (intro in the first)
        assert v.thumbnail_paths and Path(v.thumbnail_paths[0]).is_file()
        assert v.duration_s > 6 * 5 and Path(v.file_path).is_file()
        assert check_content(v) == [], check_content(v)
        assert "packaging_compilation" in {c["purpose"] for c in llm.calls}
        failed = select(ProductionItem).where(ProductionItem.status == ProductionStatus.FAILED)
        assert s.scalars(failed).all() == []
