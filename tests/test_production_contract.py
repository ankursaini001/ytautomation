"""Contract tests for the production core (spec, frames, draw, palettes, registry, guardrail hook)."""

from __future__ import annotations

import random
import subprocess
from typing import ClassVar

import numpy as np
import pytest
from pydantic import BaseModel

from ytagent.production import draw
from ytagent.production.base import NOTE, AudioEvent, RenderResult, Template, validate_params
from ytagent.production.frames import (
    FFmpegVideoWriter,
    FrameProbe,
    FrameSink,
    PngWriter,
    evenly_spaced,
    ffmpeg_exe,
)
from ytagent.production.palettes import PALETTES, get_palette, light_background
from ytagent.production.spec import Aspect, HookSpec, RenderTarget, SceneSpec, fingerprint
from ytagent.production.templates import all_templates


class _Params(BaseModel):
    balls: int = 5


class DemoTemplate:
    """Minimal template used to exercise the contract (not registered)."""

    key: ClassVar[str] = "demo"
    title: ClassVar[str] = "Demo"
    description: ClassVar[str] = "A ball moves across the stage."
    params_model: ClassVar[type[BaseModel]] = _Params
    kid_safe: ClassVar[bool] = True
    default_series: ClassVar[str] = "Demo"
    hook_kinds: ClassVar[tuple[str, ...]] = ("none",)
    countable: ClassVar[bool] = False

    def sample_params(self, rng: random.Random, hints=None) -> BaseModel:
        return _Params(balls=rng.randint(3, 8), **(hints or {}))

    def variation_key(self, params: BaseModel) -> tuple:
        return (params.balls,)

    def render(self, spec, target, out) -> RenderResult:
        p = validate_params(self, spec.params)
        layout = draw.Layout.for_target(target)
        cam = draw.Camera.fit((-1, -1, 1, 1), layout.stage)
        sprites = draw.SpriteCache()
        n = target.frames_for(spec.duration_s)
        events = []
        for f in range(n):
            t = f / target.fps
            c = out.canvas()
            draw.paint_background(c, spec.palette, target.width, target.height)
            for i in range(p.balls):
                x, y = cam.px(-0.8 + 1.6 * ((t / spec.duration_s + i / p.balls) % 1), 0.0)
                sprites.draw(c, x, y, cam.length(0.08), spec.palette.colors[i % len(spec.palette.colors)])
            if spec.hook:
                draw.draw_text_block(c, spec.hook.question, layout.hook, layout.unit * 7, spec.palette.text)
            out.emit()
            if f % target.fps == 0:
                events.append(AudioEvent(t, NOTE))
        return RenderResult(frames=n, duration_s=spec.duration_s, events=events)


def _spec(**kw) -> SceneSpec:
    base = dict(template="demo", seed=1, duration_s=1.0, params={"balls": 4}, palette=get_palette("rainbow_night"),
                hook=HookSpec(question="Which colour wins?", answer_kind="none"))
    base.update(kw)
    return SceneSpec(**base)


def test_demo_satisfies_protocol():
    assert isinstance(DemoTemplate(), Template)


def test_render_to_mp4_with_probe(tmp_path):
    target = RenderTarget.preview(Aspect.PORTRAIT, fps=24)
    n = target.frames_for(1.0)
    probe = FrameProbe(keyframe_indices=evenly_spaced(n, 3))
    path = tmp_path / "demo.mp4"
    sink = FrameSink(target, FFmpegVideoWriter(path, target), probe)
    res = DemoTemplate().render(_spec(), target, sink)
    sink.close()
    assert res.frames == n == probe.frames == sink.frames_written
    assert path.stat().st_size > 1000
    assert len(probe.keyframes) == 3 and all(k.shape == (64, 64) for k in probe.keyframes.values())
    assert 0.0 <= min(probe.luma) <= max(probe.luma) <= 1.0
    assert max(probe.motion) > 0.0  # balls move
    out = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    assert f"{target.width}x{target.height}" in out and "h264" in out


def test_png_writer_and_landscape_layout(tmp_path):
    target = RenderTarget.preview(Aspect.LANDSCAPE, fps=10)
    w = PngWriter(tmp_path, [0, 5])
    sink = FrameSink(target, w)
    DemoTemplate().render(_spec(), target, sink)
    assert [p.name for p in w.saved] == ["frame_00000.png", "frame_00005.png"]
    lay = draw.Layout.for_target(target)
    assert lay.footer is not None and lay.stage.width() == pytest.approx(lay.stage.height())


def test_portrait_layout_keeps_clear_of_shorts_ui():
    lay = draw.Layout.for_target(RenderTarget.short())
    assert lay.hook.top() >= 0.06 * 1920 and lay.hud.bottom() <= 0.82 * 1920
    assert lay.stage.left() > 0 and lay.stage.right() < 1080


def test_sink_pixels_are_bgra():
    target = RenderTarget(8, 8, 10)
    sink = FrameSink(target)
    sink.canvas().clear(draw.argb("#FF0000"))
    sink.emit()
    assert sink.array[0, 0].tolist() == [0, 0, 255, 255]


def test_probe_flags_red_and_luma():
    probe = FrameProbe()
    red = np.zeros((16, 16, 4), np.uint8)
    red[..., 2] = 255
    red[..., 3] = 255
    white = np.full((16, 16, 4), 255, np.uint8)
    probe.write(red)
    probe.write(white)
    assert probe.red_frac[0] == pytest.approx(1.0) and probe.red_frac[1] == 0.0
    assert probe.luma[1] == pytest.approx(1.0, abs=1e-3)
    assert probe.motion[1] > 50


def test_fingerprint_ignores_seed_but_not_visible_change():
    a, b = _spec(seed=1), _spec(seed=999)
    assert fingerprint(a, (4,)) == fingerprint(b, (4,))
    assert fingerprint(a, (4,)) != fingerprint(a, (5,))
    assert fingerprint(a, (4,)) != fingerprint(_spec(palette=get_palette("ocean")), (4,))


def test_palettes_valid_and_named():
    assert len(PALETTES) >= 10
    for p in PALETTES.values():
        assert len(p.colors) == len(p.color_names)
        for c in p.colors:  # objects stay visible on their background
            assert max(draw.contrast_ratio(c, bg) for bg in p.background) >= 1.5, (p.name, c)
        text_contrast = min(draw.contrast_ratio(p.text, bg) for bg in p.background)
        assert text_contrast >= 3.0, (p.name, text_contrast)
    assert light_background(get_palette("kinetic_sand")) and not light_background(get_palette("neon"))


# hue ranges (degrees) a 3-year-old would accept for the color words the learning layer says
HUE_NAMES = {"red": ((0, 12), (345, 360)), "orange": ((18, 40),), "yellow": ((44, 62),), "gold": ((38, 52),)}


def _hue_lightness(c: str) -> tuple[float, float]:
    import colorsys

    r, g, b = draw.rgb(c)
    h, lum, _ = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
    return h * 360, lum


def _lab_distance(a: str, b: str) -> float:
    """CIE76 color difference (sRGB, D65)."""
    def lab(c: str) -> tuple[float, float, float]:
        lin = [v / 255 / 12.92 if v / 255 <= 0.04045 else ((v / 255 + 0.055) / 1.055) ** 2.4 for v in draw.rgb(c)]
        x = (0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2]) / 0.95047
        y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
        z = (0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2]) / 1.08883
        f = [t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116 for t in (x, y, z)]
        return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])

    return sum((p - q) ** 2 for p, q in zip(lab(a), lab(b), strict=True)) ** 0.5


def test_palette_color_names_match_their_colors():
    """Color naming is the learning layer: an amber "yellow" or a brown-looking "red" teaches the wrong word."""
    for p in PALETTES.values():
        for c, name in zip(p.colors, p.color_names, strict=True):
            if name in HUE_NAMES:
                hue, _ = _hue_lightness(c)
                assert any(lo <= hue <= hi for lo, hi in HUE_NAMES[name]), (p.name, name, c, round(hue))


def test_palette_colors_are_easy_to_tell_apart_and_to_see():
    for p in PALETTES.values():
        for i, a in enumerate(p.colors):
            for b in p.colors[i + 1:]:
                assert _lab_distance(a, b) >= 20, (p.name, a, b)
        if not light_background(p):  # on dark backgrounds every object color stands out from every stop
            for c in p.colors:
                assert min(draw.contrast_ratio(c, bg) for bg in p.background) >= 3.0, (p.name, c)


def test_registry_discovers_only_valid_templates():
    for key, t in all_templates().items():
        assert isinstance(t, Template) and t.key == key


def test_audio_event_validation():
    with pytest.raises(ValueError):
        AudioEvent(0.0, "explosion")
    e = AudioEvent(0.0, NOTE, velocity=3, pan=-5)
    assert e.velocity == 1.0 and e.pan == -1.0


def test_production_qa_guardrail(session, channel, make_video, tmp_path):
    from ytagent.db.models import ProductionItem, VideoFormat
    from ytagent.guardrails import check_content

    v = make_video(made_for_kids=False, contains_synthetic_media=False)
    item = ProductionItem(channel=channel, video=v, format=VideoFormat.SHORT, template="demo",
                          plan_date=__import__("datetime").date(2026, 12, 1), video_path=v.file_path, qa_passed=None)
    session.add(item)
    session.flush()
    codes = {x.code for x in check_content(v)}
    assert "production_qa_failed" in codes
    item.qa_passed = True
    assert "production_qa_failed" not in {x.code for x in check_content(v)}
    item.video_path = str(tmp_path / "other.mp4")
    assert "production_file_mismatch" in {x.code for x in check_content(v)}


def test_audio_track_wav_roundtrip(tmp_path):
    from ytagent.production.types import AudioTrack

    t = np.linspace(0, 1, 48_000, endpoint=False)
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    tr = AudioTrack(tone)
    assert tr.samples.shape == (48_000, 2) and tr.duration_s == pytest.approx(1.0)
    back = AudioTrack.read_wav(tr.write_wav(tmp_path / "a.wav"))
    assert back.sample_rate == 48_000 and np.abs(back.samples - tr.samples).max() < 1e-3
    assert AudioTrack.silence(0.5).samples.shape == (24_000, 2)
