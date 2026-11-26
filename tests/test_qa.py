"""QA: synthetic probe / audio / media data for each rule, plus a compilation report."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from test_assembly import make_spec

from ytagent.production.assembly import run_ffmpeg
from ytagent.production.base import RenderResult
from ytagent.production.frames import FrameProbe
from ytagent.production.qa import (
    flash_stats,
    luminance_transitions,
    max_in_window,
    run_qa,
    silence_threshold_db,
    window_levels_db,
)
from ytagent.production.spec import Aspect, RenderTarget
from ytagent.production.types import AudioTrack, CompilationResult, Loudness, MediaInfo, RenderedScene

FPS = 30
SR = 48_000


def probe_from(luma, *, grid=None, red=None, motion=None) -> FrameProbe:
    n = len(luma)
    return FrameProbe(
        luma=list(luma),
        luma_grid=grid or [[v] * 9 for v in luma],
        red_frac=red or [0.0] * n,
        motion=motion or [0.0] + [1.0] * (n - 1),
        _index=n,
    )


def calm_luma(n: int) -> list[float]:
    return [0.2 + 0.02 * math.sin(i / 20) for i in range(n)]


def notes_audio(
    seconds: float,
    *,
    gap: tuple[float, float] | None = None,
    burst: tuple[float, float] | None = None,
) -> AudioTrack:
    """Soft notes every 0.25 s; ``gap`` = (start, end) of digital silence; ``burst`` = (start, end) of a loud
    tone."""
    n = round(seconds * SR)
    t = np.arange(n) / SR
    tn = t[: SR // 4]
    note = 0.2 * np.sin(2 * np.pi * 523 * tn) * np.exp(-tn * 6)
    x = np.tile(note, -(-n // len(note)))[:n]
    if gap:
        x[(t >= gap[0]) & (t < gap[1])] = 0.0
    if burst:
        m = (t >= burst[0]) & (t < burst[1])
        x[m] = 0.9 * np.sin(2 * np.pi * 300 * t[m])
    return AudioTrack(x.astype(np.float32))


def scene(
    tmp_path: Path,
    *,
    seconds: float = 10.0,
    probe: FrameProbe | None = None,
    audio: AudioTrack | None = None,
    media: MediaInfo | None = None,
    loudness: Loudness | None = None,
    glitches=(),
    frames: int | None = None,
    target: RenderTarget | None = None,
) -> RenderedScene:
    target = target or RenderTarget.preview(Aspect.PORTRAIT, fps=FPS)
    n = target.frames_for(seconds)
    spec = make_spec(duration_s=seconds)
    return RenderedScene(
        spec=spec,
        target=target,
        video_path=tmp_path / "missing.mp4",
        silent_video_path=None,
        audio_path=None,
        result=RenderResult(frames=frames or n, duration_s=seconds, glitches=list(glitches)),
        probe=probe or probe_from(calm_luma(n)),
        audio=audio or notes_audio(seconds),
        render_seconds=1.0,
        media=media
        or MediaInfo(n / target.fps, target.width, target.height, float(target.fps), True, "h264", "aac", SR),
        loudness=loudness or Loudness(-14.0, -1.5, 3.0, -11.0, -12.0),
    )


def codes(report, severity="error") -> set[str]:
    return {f.code for f in report.findings if f.severity == severity}


def square(n: int, hz: float, lo: float = 0.05, hi: float = 0.9) -> list[float]:
    return [hi if math.floor(2 * hz * i / FPS) % 2 else lo for i in range(n)]


# ---------------------------------------------------------------- happy path
def test_clean_scene_passes(tmp_path):
    rep = run_qa(scene(tmp_path), kids=True, duration_range=(5, 15))
    assert rep.passed, rep.findings
    m = rep.measures
    assert m["max_flashes_per_s"] == 0 and m["longest_silence_s"] < 0.5 and m["lufs"] == -14.0
    assert m["longest_frozen_s"] < 0.1 and "max_jump_db" in m
    assert rep.to_dict()["passed"] is True


# ---------------------------------------------------------------- flashing
def test_flashing_5hz_fails_and_2hz_passes(tmp_path):
    n = 10 * FPS
    bad = run_qa(scene(tmp_path, probe=probe_from(square(n, 5))), kids=True)
    assert "flashing" in codes(bad) and bad.measures["max_flashes_per_s"] >= 4.5
    ok = run_qa(scene(tmp_path, seconds=4, probe=probe_from(square(4 * FPS, 2))), kids=True)
    assert "flashing" not in codes(ok) and ok.measures["max_flashes_per_s"] == pytest.approx(2.0)
    assert ok.passed


def test_sustained_flashing_over_5_s_fails_even_under_3_per_s(tmp_path):
    n = 10 * FPS
    long = run_qa(scene(tmp_path, probe=probe_from(square(n, 2))), kids=True)
    assert "flashing" in codes(long) and long.measures["sustained_flash_s"] > 5
    luma = square(4 * FPS, 2) + calm_luma(n - 4 * FPS)  # 4 s of flashing, then calm
    short = run_qa(scene(tmp_path, probe=probe_from(luma)), kids=True)
    assert "flashing" not in codes(short) and short.measures["sustained_flash_s"] <= 5
    slow = run_qa(scene(tmp_path, probe=probe_from(square(n, 1))), kids=True)  # 1 flash/s is not sustained
    assert slow.passed and slow.measures["sustained_flash_s"] == 0


def test_flashing_in_one_grid_cell_fails(tmp_path):
    n = 10 * FPS
    cell = square(n, 4)
    grid = [[0.2] * 4 + [cell[i]] + [0.2] * 4 for i in range(n)]
    luma = [sum(g) / 9 for g in grid]  # whole-frame change stays under 0.1
    rep = run_qa(scene(tmp_path, probe=probe_from(luma, grid=grid)), kids=True)
    assert "flashing" in codes(rep)


def test_bright_only_changes_are_not_flashes():
    # changes whose darker state stays >= 0.8 do not count (WCAG general flash definition)
    assert luminance_transitions(square(60, 5, lo=0.85, hi=1.0)) == []
    assert luminance_transitions(square(60, 2)) == [8, 15, 23, 30, 38, 45, 53]
    assert max_in_window([0, 5, 10, 40, 41], 30) == (3, 0)


def test_red_flash_fails(tmp_path):
    n = 10 * FPS
    red = [0.6 if v > 0.5 else 0.0 for v in square(n, 5)]
    rep = run_qa(scene(tmp_path, probe=probe_from(calm_luma(n), red=red)), kids=True)
    assert "red_flash" in codes(rep) and "flashing" not in codes(rep)
    assert flash_stats(probe_from(calm_luma(n), red=red), FPS)["max_red_flashes_per_s"] >= 4.5


# ---------------------------------------------------------------- frozen / black
def test_frozen_middle_fails_but_short_final_hold_passes(tmp_path):
    n = 10 * FPS
    motion = [0.0] + [1.0] * (n - 1)
    mid = motion.copy()
    mid[100:160] = [0.0] * 60  # 2 s frozen mid-video
    rep = run_qa(scene(tmp_path, probe=probe_from(calm_luma(n), motion=mid)), kids=True)
    assert "frozen_frames" in codes(rep) and rep.measures["longest_unexpected_frozen_s"] == pytest.approx(2.0)

    hold = motion.copy()
    hold[n - 75 :] = [0.0] * 75  # 2.5 s final hold
    rep = run_qa(scene(tmp_path, probe=probe_from(calm_luma(n), motion=hold)), kids=True)
    assert rep.passed and rep.measures["final_hold_s"] == pytest.approx(2.5)

    long_hold = motion.copy()
    long_hold[n - 120 :] = [0.0] * 120  # 4 s is too long
    assert "frozen_frames" in codes(
        run_qa(scene(tmp_path, probe=probe_from(calm_luma(n), motion=long_hold)), kids=True)
    )


def test_black_stretch_fails(tmp_path):
    n = 10 * FPS
    luma = calm_luma(n)
    luma[60:105] = [0.0] * 45
    rep = run_qa(scene(tmp_path, probe=probe_from(luma)), kids=True)
    assert "black_frames" in codes(rep) and rep.measures["longest_black_s"] == pytest.approx(1.5)


# ---------------------------------------------------------------- sound
def test_silence_fails_and_short_gap_warns(tmp_path):
    rep = run_qa(scene(tmp_path, audio=notes_audio(10, gap=(3.0, 6.2))), kids=True)
    assert "silence" in codes(rep) and rep.measures["longest_silence_s"] >= 2.5
    rep = run_qa(scene(tmp_path, audio=notes_audio(10, gap=(3.0, 5.0))), kids=True)
    assert "silence" not in codes(rep) and "silence" in codes(rep, "warning")


def test_loud_jump_fails_for_kids_only(tmp_path):
    audio = notes_audio(10, burst=(6.0, 6.3))
    kids = run_qa(scene(tmp_path, audio=audio), kids=True)
    assert "startle" in codes(kids) and kids.measures["max_jump_db"] >= 10
    adults = run_qa(scene(tmp_path, audio=audio), kids=False)
    assert "startle" not in codes(adults) and adults.passed


def test_loudness_and_peak_limits(tmp_path):
    assert "loudness" in codes(
        run_qa(scene(tmp_path, loudness=Loudness(-18.0, -3.0, 2.0, -15.0)), kids=False)
    )
    near = run_qa(scene(tmp_path, loudness=Loudness(-14.5, -1.2, 2.0, -12.0)), kids=False)
    assert "loudness" not in codes(near) | codes(near, "warning")
    assert "loudness" in codes(
        run_qa(scene(tmp_path, loudness=Loudness(-15.5, -2.0, 2.0, -13.0)), kids=False), "warning"
    )
    assert "true_peak" in codes(
        run_qa(scene(tmp_path, loudness=Loudness(-14.0, -0.4, 2.0, -12.0)), kids=False)
    )
    loud_moment = Loudness(-14.0, -1.5, 2.0, -6.5)  # momentary 7.5 LU over integrated
    assert "startle" in codes(run_qa(scene(tmp_path, loudness=loud_moment), kids=True))
    assert run_qa(scene(tmp_path, loudness=loud_moment), kids=False).passed


def test_window_levels_and_silence_threshold():
    lv = window_levels_db(np.full((SR, 2), 0.5, np.float32), SR)
    assert lv.shape == (10,) and lv[0] == pytest.approx(20 * math.log10(0.5), abs=0.01)
    assert silence_threshold_db(np.array([-10.0] * 10)) == -50.0
    assert silence_threshold_db(np.array([-35.0] * 10)) == pytest.approx(-75.0)
    assert silence_threshold_db(np.array([-120.0] * 10)) == -80.0


# ---------------------------------------------------------------- integrity / shorts
def test_glitches_frame_mismatch_and_media_errors(tmp_path):
    assert "glitch" in codes(run_qa(scene(tmp_path, glitches=["ball 3 left the jar at t=4.2"]), kids=True))
    assert "duration" in codes(run_qa(scene(tmp_path, frames=290), kids=True))
    no_audio = MediaInfo(10.0, 270, 480, 30.0, False, "h264")
    assert "media" in codes(run_qa(scene(tmp_path, media=no_audio), kids=True))
    wrong = MediaInfo(10.0, 480, 270, 30.0, True, "h264", "aac", SR)
    assert {"media", "shorts"} <= codes(run_qa(scene(tmp_path, media=wrong), kids=True))


def test_shorts_duration_rules(tmp_path):
    assert "duration" in codes(run_qa(scene(tmp_path), kids=True, duration_range=(30, 58)))
    long_target = RenderTarget(54, 96, 5)
    rep = run_qa(scene(tmp_path, seconds=190, target=long_target), kids=True)
    assert "shorts" in codes(rep)


def test_missing_file_without_media_is_an_error(tmp_path):
    s = scene(tmp_path)
    s.media, s.loudness = None, None
    rep = run_qa(s, kids=True)
    assert {"media", "loudness"} <= codes(rep) and not rep.passed


# ---------------------------------------------------------------- compilation
@pytest.fixture
def tone_file(tmp_path) -> Path:
    p = tmp_path / "tone.m4a"
    run_ffmpeg(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=440:d=40", "-c:a", "aac", str(p)])
    return p


def _compilation(path: Path, motion: list[float], chapters) -> CompilationResult:
    fps, n = 10, 400
    return CompilationResult(
        video_path=path,
        duration_s=40.0,
        chapters=chapters,
        segments=[],
        keyframe_paths=[],
        probe=probe_from([0.3] * n, motion=motion),
        render_seconds=1.0,
        media=MediaInfo(40.0, 192, 108, float(fps), True, "h264", "aac", SR),
        loudness=Loudness(-14.0, -1.6, 4.0, -11.0),
    )


def test_compilation_allows_holds_before_scene_ends_only(tmp_path, tone_file):
    chapters = [(0.0, "Ball Escape #1"), (15.0, "Slime Time #2"), (28.0, "Sand Cutting #3")]
    motion = [0.0] + [1.0] * 399
    motion[121:146] = [0.0] * 25  # 2.5 s hold ending at 14.6 s: just before the next title card
    rep = run_qa(_compilation(tone_file, motion, chapters), kids=True)
    assert rep.passed, rep.findings
    assert rep.measures["chapters"] == 3 and not codes(rep, "warning") & {"chapters"}

    motion[200:230] = [0.0] * 30  # 3 s frozen in the middle of a scene
    rep = run_qa(_compilation(tone_file, motion, chapters), kids=True)
    assert "frozen_frames" in codes(rep)


def test_compilation_chapter_warnings_and_portrait_error(tmp_path, tone_file):
    comp = _compilation(tone_file, [0.0] + [1.0] * 399, [(0.0, "a"), (35.0, "b")])
    comp.media = MediaInfo(40.0, 108, 192, 10.0, True, "h264", "aac", SR)
    rep = run_qa(comp, kids=False)
    assert "chapters" in codes(rep, "warning") and "media" in codes(rep)


# ---------------------------------------------------------------- probe windows (small-area flashes anywhere)
def _srgb_for_luminance(lum: float) -> int:
    v = 12.92 * lum if lum <= 0.0031308 else 1.055 * lum ** (1 / 2.4) - 0.055
    return int(round(v * 255))


def _probe_patch(x0: int, y0: int, on_color, off_color, bg, w: int = 180, h: int = 320, fps: int = FPS,
                 seconds: float = 2.0) -> FrameProbe:
    """A cell-sized patch (a third of the frame each way) toggling 5 times a second at (x0, y0)."""
    probe = FrameProbe(stride=1)
    frame = np.zeros((h, w, 4), np.uint8)
    frame[..., 3] = 255
    period = fps // 10  # 5 flashes (10 changes) per second
    for i in range(round(seconds * fps)):
        frame[..., :3] = bg
        frame[y0:y0 + h // 3, x0:x0 + w // 3, :3] = on_color if (i // period) % 2 == 0 else off_color
        probe.write(frame)
    return probe


def test_cell_sized_flash_straddling_the_grid_corner_fails():
    lo, hi = _srgb_for_luminance(0.10), _srgb_for_luminance(0.45)
    w, h = 180, 320
    corner = _probe_patch(w // 3 - w // 6, h // 3 - h // 6, (hi,) * 3, (lo,) * 3, (lo,) * 3)
    aligned = _probe_patch(0, 0, (hi,) * 3, (lo,) * 3, (lo,) * 3)
    for probe in (corner, aligned):
        assert flash_stats(probe, FPS)["max_flashes_per_s"] >= 5.0


def test_small_red_flash_with_steady_luminance_fails():
    g = _srgb_for_luminance(0.2126)  # grey as bright as pure red: the general rule cannot see it
    red, grey = (0, 0, 255), (g, g, g)  # BGR
    for x0, y0 in ((0, 0), (40, 70)):
        stats = flash_stats(_probe_patch(x0, y0, red, grey, grey), FPS)
        assert stats["max_flashes_per_s"] <= 0.5 and stats["max_red_flashes_per_s"] >= 5.0


def test_probe_windows_cover_the_grid_and_the_shifted_grid():
    from ytagent.production.frames import window_means

    values = np.zeros((60, 60), np.float32)
    values[10:30, 10:30] = 1.0  # exactly the window shifted half a cell right and down
    means = window_means(values)
    assert len(means) == 25 and max(means) == pytest.approx(1.0) and means[0] == pytest.approx(0.25)
    assert window_means(np.ones((3, 3), np.float32)) == [1.0]
