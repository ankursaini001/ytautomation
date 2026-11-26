"""Weekly landscape compilation: 3 tiny scenes, re-rendered and pillarboxed."""

from __future__ import annotations

import wave

import pytest
from test_assembly import FakeTemplate, fake_audio, make_spec

from ytagent.config import Settings
from ytagent.production import assembly
from ytagent.production.compilation import (
    CARD_S,
    INTRO_S,
    OUTRO_S,
    _concat_wav,
    _Piece,
    build_compilation,
    default_label,
    estimate_render_seconds,
    segment_ends,
)
from ytagent.production.frames import FrameProbe
from ytagent.production.palettes import get_palette
from ytagent.production.qa import run_qa
from ytagent.production.spec import Aspect, RenderTarget
from ytagent.production.types import AudioTrack

FPS = 20
SCENE_S = 1.0
LAND = RenderTarget.preview(Aspect.LANDSCAPE, fps=FPS, scale=0.125)  # 240x134
PORT = RenderTarget.preview(Aspect.PORTRAIT, fps=FPS, scale=0.125)


@pytest.fixture
def specs():
    return [
        make_spec(seed=i, duration_s=SCENE_S, palette=get_palette(p), episode=10 + i)
        for i, p in enumerate(["candy_pastel", "kinetic_sand", "ocean"])
    ]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "data")


def _check(result, specs, labels, *, kept: bool = False):
    expected = INTRO_S + OUTRO_S + len(specs) * (CARD_S + SCENE_S)
    assert result.duration_s == pytest.approx(expected)
    assert result.media.duration_s == pytest.approx(expected, abs=1e-6)
    assert (result.media.width, result.media.height) == (LAND.width, LAND.height) and result.media.has_audio
    assert result.chapters == [
        (0.0, labels[0]),
        (INTRO_S + CARD_S + SCENE_S, labels[1]),
        (INTRO_S + 2 * (CARD_S + SCENE_S), labels[2]),
    ]
    assert result.probe.frames == round(expected * FPS) == len(result.probe.luma)
    if kept:
        assert len(result.segments) == 3 and all(p.is_file() for p in result.segments)
    else:  # piece videos and WAVs are deleted once the program is muxed; only keyframes stay
        assert result.segments == []
        assert not [f for f in (result.video_path.parent / "segments").iterdir() if f.is_file()]
    assert len(result.scene_glitches) == len(result.scene_outcomes) == 3
    assert result.keyframe_paths and all(p.is_file() for p in result.keyframe_paths)
    assert abs(result.loudness.integrated_lufs + 14) <= 1.0 and result.loudness.true_peak_dbtp <= -1.0
    assert not list(result.video_path.parent.glob("segments/*_program.*"))
    rep = run_qa(result, kids=True)
    # tiny test scenes make chapters shorter than YouTube's 10 s minimum: only that may be reported
    assert rep.passed, rep.findings
    assert {f.code for f in rep.findings if f.severity == "warning"} <= {"chapters", "startle"}
    assert rep.measures["max_flashes_per_s"] <= 3


def test_rerendered_compilation(tmp_path, specs, settings, monkeypatch):
    monkeypatch.setattr(assembly, "_resolve_template", lambda key: FakeTemplate())
    result = build_compilation(
        specs,
        tmp_path,
        title="Satisfying Ball Escapes: Week 47",
        target=LAND,
        settings=settings,
        audio_renderer=fake_audio,
        keep_segments=True,
    )
    assert result.video_path == tmp_path / "satisfying_ball_escapes_week_47.mp4"
    _check(result, specs, ["Ball Escape #10", "Ball Escape #11", "Ball Escape #12"], kept=True)
    assert result.scene_glitches == [[], [], []] and all(isinstance(o, dict) for o in result.scene_outcomes)
    assert result.render_seconds > 0


def test_pillarboxed_compilation(tmp_path, specs, settings):
    sources = [
        assembly.render_scene(
            s,
            PORT,
            tmp_path / "shorts",
            template=FakeTemplate(),
            settings=settings,
            audio_renderer=fake_audio,
        ).video_path
        for s in specs
    ]
    labels = ["Ball Escape #10", "Sand Cutting #11", "Bubble Pop #12"]
    result = build_compilation(
        specs,
        tmp_path / "weekly",
        title="Week 47",
        target=LAND,
        rerender=False,
        source_videos=sources,
        labels=labels,
        settings=settings,
        audio_renderer=fake_audio,
    )
    _check(result, specs, labels)
    assert result.scene_outcomes == [None, None, None]  # the original Shorts, exactly as approved


def test_input_validation(tmp_path, specs):
    with pytest.raises(ValueError):
        build_compilation([], tmp_path, title="x")
    with pytest.raises(ValueError):
        build_compilation(specs, tmp_path, title="x", rerender=False, source_videos=[tmp_path / "a.mp4"])
    with pytest.raises(ValueError):
        build_compilation(specs, tmp_path, title="x", labels=["only one"])


def test_helpers(tmp_path):
    assert default_label(make_spec(series="Slime Time", episode=4), 0) == "Slime Time #4"
    assert default_label(make_spec(series="", episode=None), 2) == "Part 3"
    assert segment_ends([(0.0, "a"), (40.0, "b"), (80.0, "c")], 130.0) == [40.0, 80.0, 126.0, 130.0]
    assert estimate_render_seconds(1800, 60, rerender=True) > estimate_render_seconds(
        1800, 60, rerender=False
    )


def test_concat_wav_is_sample_exact(tmp_path):
    pieces = []
    for i, (frames, seconds) in enumerate([(7, 0.2), (13, 0.9)]):  # one WAV too long, one too short
        wav = AudioTrack.silence(seconds).write_wav(tmp_path / f"{i}.wav")
        pieces.append(_Piece("scene", tmp_path / "v.mp4", wav, frames, FrameProbe()))
    out = _concat_wav(pieces, tmp_path / "all.wav", fps=30)
    with wave.open(str(out)) as w:
        assert w.getnframes() == round(20 * 48_000 / 30)
