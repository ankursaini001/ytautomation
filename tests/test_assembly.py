"""Assembly: render_scene (frames -> FFmpeg, probe, keyframes, audio, mux), mux loudness, media probing.

Also home of the fake template and fake audio renderer the other production assembly/QA tests import.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import skia
from pydantic import BaseModel

from ytagent.config import Settings
from ytagent.production import draw
from ytagent.production.assembly import (
    FadeWriter,
    ProbeWriter,
    fade_audio,
    measure_loudness,
    mux,
    probe_media,
    render_scene,
)
from ytagent.production.base import NOTE, AudioEvent, RenderResult, validate_params
from ytagent.production.frames import FFmpegVideoWriter, FrameProbe, FrameSink
from ytagent.production.palettes import get_palette
from ytagent.production.spec import Aspect, HookSpec, RenderTarget, SceneSpec
from ytagent.production.types import AudioTrack

SR = 48_000


class FakeParams(BaseModel):
    balls: int = 5


class FakeTemplate:
    """Balls circling inside a ring, a note every 0.25 s. Deterministic, target-independent timing."""

    key: ClassVar[str] = "fake_balls"
    title: ClassVar[str] = "Fake balls"
    description: ClassVar[str] = "Balls circle inside a ring."
    params_model: ClassVar[type[BaseModel]] = FakeParams
    kid_safe: ClassVar[bool] = True
    default_series: ClassVar[str] = "Fake Balls"
    hook_kinds: ClassVar[tuple[str, ...]] = ("winner_color",)
    countable: ClassVar[bool] = False

    def __init__(self, fail_at: int | None = None, glitches: list[str] | None = None):
        self.fail_at = fail_at
        self.glitches = glitches or []

    def sample_params(self, rng: random.Random, hints=None) -> BaseModel:
        return FakeParams(**(hints or {}))

    def variation_key(self, params: BaseModel) -> tuple:
        return (params.balls,)

    def render(self, spec, target, out) -> RenderResult:
        p = validate_params(self, spec.params)
        lay = draw.Layout.for_target(target)
        cam = draw.Camera.fit((-1, -1, 1, 1), lay.stage)
        sprites = draw.SpriteCache()
        rng = random.Random(spec.seed)
        phases = [rng.uniform(0, math.tau) for _ in range(p.balls)]
        draw.paint_background(out.canvas(), spec.palette, target.width, target.height)
        bg = out.array.copy()  # gradients are slow in Skia here: paint once, copy per frame
        ring = skia.Paint(
            AntiAlias=True,
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=lay.unit,
            Color=draw.argb(spec.palette.accent),
        )
        n = target.frames_for(spec.duration_s)
        for f in range(n):
            if f == self.fail_at:
                raise RuntimeError("template crashed")
            t = f / target.fps
            np.copyto(out.array, bg)
            c = out.canvas()
            c.drawCircle(*cam.px(0, 0), cam.length(0.95), ring)
            for i, ph in enumerate(phases):
                a = ph + t * (1.5 + 0.4 * i)
                x, y = cam.px(0.7 * math.cos(a), 0.7 * math.sin(1.3 * a))
                sprites.draw(c, x, y, cam.length(0.09), spec.palette.colors[i % len(spec.palette.colors)])
            if spec.hook:
                draw.draw_text_block(c, spec.hook.question, lay.hook, lay.unit * 7, spec.palette.text)
            out.emit()
        events = [
            AudioEvent(k * 0.25, NOTE, 0.7, pitch=60 + (2 * k) % 12) for k in range(int(spec.duration_s * 4))
        ]
        return RenderResult(
            frames=n,
            duration_s=spec.duration_s,
            events=events,
            glitches=list(self.glitches),
            outcome={"winner_color": spec.palette.color_names[0]},
        )


def fake_audio(events, spec, duration_s, *, sample_rate: int = SR, voice=None) -> AudioTrack:
    """Plucked sine notes at the event times over a quiet hum (never silent)."""
    n = round(duration_s * sample_rate)
    t = np.arange(n) / sample_rate
    x = 0.02 * np.sin(2 * np.pi * 110 * t)
    for e in events:
        i = int(e.t * sample_rate)
        if i >= n:
            continue
        tt = t[: n - i]
        f = 440.0 * 2 ** (((e.pitch or 69) - 69) / 12)
        x[i:] += 0.5 * e.velocity * np.sin(2 * np.pi * f * tt) * np.exp(-tt * 9)
    return AudioTrack(x.astype(np.float32), sample_rate)


def make_spec(**kw) -> SceneSpec:
    base = dict(
        template="fake_balls",
        seed=7,
        duration_s=1.5,
        params={"balls": 5},
        palette=get_palette("candy_pastel"),
        hook=HookSpec(question="Which color escapes first?"),
        series="Ball Escape",
        episode=3,
    )
    base.update(kw)
    return SceneSpec(**base)


def write_video(path: Path, target: RenderTarget, seconds: float) -> Path:
    """A small moving-gradient video with no audio."""
    w = FFmpegVideoWriter(path, target)
    sink = FrameSink(target, w)
    for f in range(target.frames_for(seconds)):
        sink.array[...] = (f * 7) % 255
        sink.array[..., 3] = 255
        sink.emit()
    sink.close()
    return path


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "data")


# ---------------------------------------------------------------- render_scene
def test_render_scene_preview(tmp_path, settings):
    target = RenderTarget.preview(Aspect.PORTRAIT, fps=24)
    spec = make_spec()
    r = render_scene(
        spec, target, tmp_path, template=FakeTemplate(), settings=settings, audio_renderer=fake_audio
    )
    n = target.frames_for(spec.duration_s)
    assert r.video_path == tmp_path / "fake_balls_s7_270x480.mp4" and r.video_path.is_file()
    assert r.silent_video_path is None and r.audio_path is None  # intermediates are deleted after the mux
    assert sorted(f.name for f in tmp_path.iterdir() if f.is_file()) == [r.video_path.name]
    assert r.result.frames == r.probe.frames == n
    assert r.media.width == 270 and r.media.height == 480 and r.media.fps == 24
    assert r.media.duration_s == pytest.approx(n / 24, abs=1e-6)
    assert r.media.has_audio and r.media.audio_codec == "aac" and r.media.audio_sample_rate == SR
    assert r.media.video_codec == "h264"
    assert abs(r.loudness.integrated_lufs + 14) <= 0.7 and r.loudness.true_peak_dbtp <= -1.0
    assert len(r.keyframe_paths) == 5 and all(p.is_file() for p in r.keyframe_paths)
    img = skia.Image.open(str(r.keyframe_paths[0]))
    assert (img.width(), img.height()) == (270, 480)
    assert sorted(r.probe.keyframes) == [int(p.stem.rsplit("_", 1)[1]) for p in r.keyframe_paths]
    assert r.audio.duration_s == pytest.approx(spec.duration_s, abs=1e-3)
    assert r.render_seconds > 0 and max(r.probe.motion) > 0


def test_render_scene_cleans_up_on_failure(tmp_path, settings):
    target = RenderTarget.preview(Aspect.PORTRAIT, fps=12)
    with pytest.raises(RuntimeError, match="crashed"):
        render_scene(
            make_spec(),
            target,
            tmp_path,
            template=FakeTemplate(fail_at=5),
            settings=settings,
            audio_renderer=fake_audio,
        )
    assert not any(tmp_path.iterdir())


def test_probe_writer_samples_like_stride_8():
    target = RenderTarget(1080, 1920, 30)
    frame = np.random.default_rng(1).integers(0, 255, (1920, 1080, 4), dtype=np.uint8)
    full = FrameProbe(stride=8)
    full.write(frame)
    fast = ProbeWriter(target)
    fast.write(frame)
    assert fast.sub == 8
    assert fast.probe.luma[0] == pytest.approx(full.luma[0], rel=1e-6)
    assert fast.probe.red_frac[0] == pytest.approx(full.red_frac[0])


def test_fade_writer_dips_to_black_without_touching_the_sink():
    got = []

    class Keep:
        def write(self, f):
            got.append(f[..., :3].mean())

        def close(self):
            pass

    w = FadeWriter(Keep(), total_frames=10, fade_in=0, fade_out=4)
    frame = np.full((4, 4, 4), 200, np.uint8)
    for _ in range(10):
        w.write(frame)
    assert got[:6] == [200.0] * 6 and got[6] > got[7] > got[8] > got[9] > 0
    assert frame[..., :3].min() == 200  # the sink's buffer is untouched
    tr = fade_audio(AudioTrack(np.ones(1000, np.float32), 1000), 0.1, 0.2)
    assert tr.samples[0, 0] < 0.1 and tr.samples[500, 0] == 1.0 and tr.samples[-1, 0] < 0.01


# ---------------------------------------------------------------- mux / loudness
def _tone(seconds: float, level_db: float) -> AudioTrack:
    t = np.arange(round(seconds * SR)) / SR
    return AudioTrack((10 ** (level_db / 20) * np.sin(2 * np.pi * 330 * t)).astype(np.float32))


def _sparse_clicks(seconds: float) -> AudioTrack:
    """Short loud plucks with long gaps: too much peak headroom for a plain gain to reach -14 LUFS at -1
    dBTP."""
    t = np.arange(round(seconds * SR)) / SR
    x = 0.003 * np.sin(2 * np.pi * 220 * t)
    for k, st in enumerate(np.arange(0, seconds, 0.7)):
        m = t >= st
        x[m] += 0.9 * np.sin(2 * np.pi * (660 + 40 * k) * (t[m] - st)) * np.exp(-(t[m] - st) * 40)
    return AudioTrack(x.astype(np.float32))


@pytest.mark.parametrize(
    "audio", [_tone(3.0, -32.0), _sparse_clicks(4.0)], ids=["quiet_tone", "sparse_peaks"]
)
def test_mux_normalises_loudness_and_matches_video_length(tmp_path, audio):
    video = write_video(tmp_path / "v.mp4", RenderTarget(64, 64, 25), 2.0 if audio.duration_s < 3.5 else 4.4)
    out = mux(video, audio, tmp_path / "out.mp4")
    info = probe_media(out)
    expected = probe_media(video).duration_s
    assert info.duration_s == pytest.approx(expected, abs=1e-6) and info.has_audio
    loud = measure_loudness(out)
    assert loud.integrated_lufs == pytest.approx(-14.0, abs=0.6)
    assert loud.true_peak_dbtp <= -1.0
    assert not list(tmp_path.glob("*.mux-tmp.wav"))


def test_mux_accepts_a_wav_path_and_pads_short_audio(tmp_path):
    video = write_video(tmp_path / "v.mp4", RenderTarget(64, 64, 25), 2.0)
    wav = _tone(1.0, -20.0).write_wav(tmp_path / "a.wav")
    out = mux(video, wav, tmp_path / "out.mp4", target_lufs=-16.0)
    assert measure_loudness(out).integrated_lufs == pytest.approx(-16.0, abs=0.7)
    assert probe_media(out).duration_s == pytest.approx(2.0, abs=1e-6)


def test_probe_media_without_audio_and_missing_file(tmp_path):
    video = write_video(tmp_path / "v.mp4", RenderTarget(64, 48, 10), 1.0)
    info = probe_media(video)
    assert (info.width, info.height, info.fps, info.has_audio) == (64, 48, 10.0, False)
    assert info.duration_s == pytest.approx(1.0)
    with pytest.raises(FileNotFoundError):
        probe_media(tmp_path / "nope.mp4")
