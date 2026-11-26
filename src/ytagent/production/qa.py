"""Automatic QA for rendered scenes and weekly compilations (scope Module 8, step 6).

Errors fail QA and keep the video out of the approval queue; warnings are shown to the human reviewer.

* **Render integrity**: template glitches, frame count / duration, output size / fps / codecs / audio.
* **Picture**: frozen video, black stretches, and photosensitive-safety flashing per WCAG 2.3.1 /
  ITU-R BT.1702 (simplified): a *flash* is a pair of opposing changes in relative luminance of >= 0.1
  where the darker state is below 0.8; more than 3 flashes in any one-second window fails, measured on the
  whole frame and on 25 overlapping windows a third of the frame wide and tall (~11% of the frame, close to
  WCAG's 25%-of-a-10-degree-field area), stepped by half a window so a flash that size is mostly inside one
  window wherever it sits. Flashing at 2+ per second for more than 5 s also fails (ITU-R BT.1702 / Ofcom). Red
  flashes (saturated red, R/(R+G+B) >= 0.8, entering / leaving >= 25% coverage) are counted separately on the
  whole frame and on each of the same windows, keeping the worst.
* **Sound**: silent stretches, integrated loudness (-16..-12 LUFS), true peak (<= -1 dBTP) and, for kids,
  no startling jumps (momentary loudness > +6 LU over integrated, or a sudden 10 dB onset within 100 ms).
* **Shorts**: portrait, <= 180 s (warning over 60 s: Content ID claims block longer Shorts), within the
  channel's duration range.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ytagent.production.frames import FrameProbe, ffmpeg_exe
from ytagent.production.spec import Aspect
from ytagent.production.types import (
    AudioTrack,
    CompilationResult,
    Loudness,
    MediaInfo,
    QAFinding,
    QAReport,
    RenderedScene,
)

# thresholds
FLASH_DELTA = 0.1  # relative luminance change that counts as one transition
FLASH_DARK_LIMIT = 0.8  # the darker state of a flash must be below this
MAX_FLASHES_PER_S = 3.0
SUSTAINED_FLASHES_PER_S = 2.0  # flashing at this rate or more ...
MAX_SUSTAINED_FLASH_S = 5.0  # ... for longer than this fails even under 3/s (ITU-R BT.1702 / Ofcom guidance)
RED_ON, RED_OFF = 0.25, 0.20  # saturated-red coverage (with hysteresis)
FROZEN_MOTION = 0.005  # FrameProbe.motion below this = frame identical to the previous one
MAX_FROZEN_S, WARN_FROZEN_S = 1.5, 1.0
MAX_FINAL_HOLD_S = 3.0
HOLD_BOUNDARY_TOLERANCE_S = (
    0.75  # compilations: a held end frame may sit just before the fade to the next part
)
BLACK_LUMA = 0.0012  # every grid cell darker than this = black frame
MAX_BLACK_S = 1.0
WINDOW_S = 0.1  # audio analysis window
MAX_SILENCE_S, WARN_SILENCE_S = 2.5, 1.5
LUFS_TARGET, LUFS_RANGE, LUFS_WARN = -14.0, (-16.0, -12.0), 1.0
MAX_TRUE_PEAK = -1.0
MAX_MOMENTARY_OVER, WARN_MOMENTARY_OVER = 6.0, 5.0
STARTLE_JUMP_DB, WARN_JUMP_DB = 10.0, 7.0
SHORTS_MAX_S = 180.0
SHORTS_CLAIM_SAFE_S = 60.0  # Shorts over 1 minute are blocked worldwide while any Content ID claim is open


# ---------------------------------------------------------------- flashing
def luminance_transitions(
    series: Sequence[float], *, delta: float = FLASH_DELTA, dark_limit: float = FLASH_DARK_LIMIT
) -> list[int]:
    """Frame indices where the luminance completes a change of >= ``delta`` against the previous extreme
    (a zig-zag with hysteresis), counting only changes whose darker state is below ``dark_limit``."""
    out: list[int] = []
    if len(series) < 2:
        return out
    x = [float(v) for v in series]
    lo = hi = x[0]
    lo_i = hi_i = 0
    direction = 0  # +1 rising, -1 falling, 0 not yet known
    pending = False  # falling change found while the darker state was still >= dark_limit
    for i in range(1, len(x)):
        v = x[i]
        if direction == 0:
            if v < lo:
                lo, lo_i = v, i
            if v > hi:
                hi, hi_i = v, i
            if hi - lo >= delta:
                direction = 1 if hi_i > lo_i else -1
                if direction == 1 and lo < dark_limit:
                    out.append(i)
                elif direction == -1:
                    if lo < dark_limit:
                        out.append(i)
                    else:
                        pending = True
        elif direction == 1:
            if v >= hi:
                hi = v
            elif hi - v >= delta:
                direction, lo, pending = -1, v, False
                if v < dark_limit:
                    out.append(i)
                else:
                    pending = True
        else:
            if v <= lo:
                lo = v
                if pending and v < dark_limit:
                    out.append(i)
                    pending = False
            elif v - lo >= delta:
                if lo < dark_limit:
                    out.append(i)
                direction, hi, pending = 1, v, False
    return out


def max_in_window(indices: Sequence[int], window: int) -> tuple[int, int]:
    """Largest number of ``indices`` (sorted) inside any span of ``window`` frames, and where it starts."""
    best, at, i = 0, 0, 0
    for j in range(len(indices)):
        while indices[j] - indices[i] >= window:
            i += 1
        if j - i + 1 > best:
            best, at = j - i + 1, indices[i]
    return best, at


def red_transitions(red_frac: Sequence[float], *, on: float = RED_ON, off: float = RED_OFF) -> list[int]:
    """Frames where the frame enters (>= ``on``) or leaves (< ``off``) the saturated-red state."""
    out, red = [], False
    for i, v in enumerate(red_frac):
        if not red and v >= on:
            red = True
            out.append(i)
        elif red and v < off:
            red = False
            out.append(i)
    return out


def sustained_flashing(indices: Sequence[int], window: int, n_frames: int,
                       per_window: int = round(2 * SUSTAINED_FLASHES_PER_S)) -> tuple[float, int]:
    """Longest stretch (in windows, may be fractional) during which every ``window``-frame span ending in it holds
    at least ``per_window`` transitions, and the frame where it starts."""
    if not indices or n_frames <= 0:
        return 0.0, 0
    hits = np.zeros(n_frames + 1, np.int32)
    np.add.at(hits, np.clip(np.asarray(indices), 0, n_frames), 1)
    csum = np.cumsum(hits)
    trailing = csum - np.concatenate([np.zeros(window, np.int64), csum[:-window]])[: len(csum)]
    best, at = 0.0, 0
    for a, b in _runs((trailing >= per_window).tolist()):
        span = (b - a) / window + 1.0  # the first qualifying window already covers one window of flashing
        if span > best:
            best, at = span, max(0, a - window + 1)
    return best, at


def flash_stats(probe: FrameProbe, fps: float) -> dict[str, float]:
    """Max general and red flashes per second (whole frame and probe windows), where the worst window starts, and
    the longest stretch of sustained flashing (>= 2 per second)."""
    window = max(1, round(fps))
    regions: list[Sequence[float]] = [probe.luma]
    if probe.luma_grid:
        regions += [list(col) for col in zip(*probe.luma_grid, strict=False)]
    n_frames = probe.frames or len(probe.luma)
    worst, worst_at = 0, 0
    sustained, sustained_at = 0.0, 0
    for series in regions:
        transitions = luminance_transitions(series)
        n, at = max_in_window(transitions, window)
        if n > worst:
            worst, worst_at = n, at
        run, run_at = sustained_flashing(transitions, window, n_frames)
        if run > sustained:
            sustained, sustained_at = run, run_at
    red_regions: list[Sequence[float]] = [probe.red_frac]
    if probe.red_grid:
        red_regions += [list(col) for col in zip(*probe.red_grid, strict=False)]
    red_n, red_at = 0, 0
    for series in red_regions:
        n, at = max_in_window(red_transitions(series), window)
        if n > red_n:
            red_n, red_at = n, at
    return {
        "max_flashes_per_s": worst / 2,
        "flash_t": worst_at / fps,
        "max_red_flashes_per_s": red_n / 2,
        "red_flash_t": red_at / fps,
        "sustained_flash_s": sustained,
        "sustained_flash_t": sustained_at / fps,
    }


# ---------------------------------------------------------------- picture runs
def _runs(mask: Sequence[bool]) -> list[tuple[int, int]]:
    """(start, end_exclusive) of each run of True values."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def _check_picture(
    probe: FrameProbe, fps: float, boundaries: Sequence[float], out: list[QAFinding], measures: dict
) -> None:
    n = probe.frames or len(probe.luma)
    if n == 0:
        out.append(QAFinding("probe", "error", "no frame measurements recorded"))
        return
    fs = flash_stats(probe, fps)
    measures.update({k: round(v, 3) for k, v in fs.items()})
    if fs["max_flashes_per_s"] > MAX_FLASHES_PER_S:
        out.append(
            QAFinding(
                "flashing",
                "error",
                f"{fs['max_flashes_per_s']:g} flashes in one second "
                f"(limit {MAX_FLASHES_PER_S:g}, WCAG 2.3.1)",
                fs["flash_t"],
            )
        )
    elif fs["max_flashes_per_s"] >= 2.5:
        out.append(
            QAFinding(
                "flashing",
                "warning",
                f"{fs['max_flashes_per_s']:g} flashes in one second (close to the limit of 3)",
                fs["flash_t"],
            )
        )
    if fs["sustained_flash_s"] > MAX_SUSTAINED_FLASH_S:
        out.append(
            QAFinding(
                "flashing",
                "error",
                f"flashing at {SUSTAINED_FLASHES_PER_S:g}+ per second for {fs['sustained_flash_s']:.1f} s "
                f"(limit {MAX_SUSTAINED_FLASH_S:g} s)",
                fs["sustained_flash_t"],
            )
        )
    if fs["max_red_flashes_per_s"] > MAX_FLASHES_PER_S:
        out.append(
            QAFinding(
                "red_flash",
                "error",
                f"{fs['max_red_flashes_per_s']:g} saturated red flashes in one second",
                fs["red_flash_t"],
            )
        )
    elif fs["max_red_flashes_per_s"] >= 2:
        out.append(
            QAFinding(
                "red_flash",
                "warning",
                f"{fs['max_red_flashes_per_s']:g} saturated red flashes in one second",
                fs["red_flash_t"],
            )
        )

    # frozen: motion[0] is always 0 (no previous frame), so runs start at frame 1
    motion = list(probe.motion[:n])
    frozen = [False] + [m < FROZEN_MOTION for m in motion[1:]]
    end_t = n / fps
    longest = longest_bad = final_hold = 0.0
    for a, b in _runs(frozen):
        dur = (b - a) / fps
        longest = max(longest, dur)
        run_end = b / fps
        if b >= n:
            final_hold = dur
            if dur <= MAX_FINAL_HOLD_S:
                continue
        elif dur <= MAX_FINAL_HOLD_S and any(
            0 <= t - run_end <= HOLD_BOUNDARY_TOLERANCE_S for t in boundaries
        ):
            continue
        longest_bad = max(longest_bad, dur)
        if dur > MAX_FROZEN_S:
            out.append(QAFinding("frozen_frames", "error", f"picture frozen for {dur:.1f} s", a / fps))
        elif dur > WARN_FROZEN_S:
            out.append(QAFinding("frozen_frames", "warning", f"picture still for {dur:.1f} s", a / fps))
    measures.update(
        longest_frozen_s=round(longest, 3),
        longest_unexpected_frozen_s=round(longest_bad, 3),
        final_hold_s=round(final_hold, 3),
        video_end_s=round(end_t, 3),
    )

    grid = probe.luma_grid[:n] if probe.luma_grid else [[v] for v in probe.luma[:n]]
    black = [max(cells) < BLACK_LUMA for cells in grid]
    longest_black = 0.0
    for a, b in _runs(black):
        dur = (b - a) / fps
        longest_black = max(longest_black, dur)
        if dur > MAX_BLACK_S:
            out.append(QAFinding("black_frames", "error", f"black screen for {dur:.1f} s", a / fps))
    if black and black[0]:
        out.append(
            QAFinding(
                "black_frames", "warning", "the first frame is black (it is what viewers see first)", 0.0
            )
        )
    measures["longest_black_s"] = round(longest_black, 3)


# ---------------------------------------------------------------- sound
def window_levels_db(samples: np.ndarray, sample_rate: int, window_s: float = WINDOW_S) -> np.ndarray:
    """RMS level (dBFS, floor -120) of each full ``window_s`` window, channels averaged."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = (x * x).mean(axis=1)
    else:
        x = x * x
    w = max(1, round(window_s * sample_rate))
    k = len(x) // w
    if k == 0:
        return np.zeros(0, np.float32)
    ms = x[: k * w].reshape(k, w).mean(axis=1)
    return (10 * np.log10(np.maximum(ms, 1e-12))).astype(np.float32)


def decode_levels_db(path: str | Path, window_s: float = WINDOW_S, sample_rate: int = 16_000) -> np.ndarray:
    """:func:`window_levels_db` of a media file's audio, decoded in a streaming pass (mono, 16 kHz)."""
    w = round(window_s * sample_rate)
    cmd = [
        ffmpeg_exe(),
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-",
    ]
    levels: list[np.ndarray] = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        chunk = w * 4 * 600  # one minute of windows at a time
        rest = b""
        while data := proc.stdout.read(chunk):
            data = rest + data
            usable = len(data) // (w * 4) * (w * 4)
            rest = data[usable:]
            if usable:
                levels.append(window_levels_db(np.frombuffer(data[:usable], "<f4"), sample_rate, window_s))
    return np.concatenate(levels) if levels else np.zeros(0, np.float32)


def silence_threshold_db(levels: np.ndarray) -> float:
    """Windows quieter than this count as silence: 40 dB under the loud level, at most -50 dBFS."""
    active = levels[levels > -80]
    if active.size == 0:
        return -80.0
    return float(max(-80.0, min(-50.0, np.percentile(active, 90) - 40.0)))


def _check_sound_levels(levels: np.ndarray, kids: bool, out: list[QAFinding], measures: dict) -> None:
    if levels.size == 0:
        out.append(QAFinding("silence", "error", "no audio samples to check"))
        return
    thr = silence_threshold_db(levels)
    longest = 0.0
    for a, b in _runs((levels < thr).tolist()):
        dur = (b - a) * WINDOW_S
        longest = max(longest, dur)
        if dur > MAX_SILENCE_S:
            out.append(QAFinding("silence", "error", f"silent for {dur:.1f} s", a * WINDOW_S))
        elif dur > WARN_SILENCE_S:
            out.append(QAFinding("silence", "warning", f"quiet gap of {dur:.1f} s", a * WINDOW_S))
    measures["longest_silence_s"] = round(longest, 3)
    if not kids:
        return
    # startle: an onset >= 10 dB over the previous 100 ms window and over (loud level - 4 dB), i.e. at least 6
    # dB louder than the program's usual loud level, arriving within one window.
    active = levels[levels >= thr]
    ref = float(np.percentile(active, 90)) if active.size else -80.0
    floor = ref - 4.0
    jumps = levels[1:] - np.maximum(levels[:-1], floor) if levels.size > 1 else np.zeros(0)
    worst = float(jumps.max()) if jumps.size else 0.0
    measures["max_jump_db"] = round(max(0.0, worst), 2)
    if worst >= STARTLE_JUMP_DB:
        i = int(jumps.argmax()) + 1
        out.append(
            QAFinding("startle", "error", f"sudden loud sound: +{worst:.1f} dB within 100 ms", i * WINDOW_S)
        )
    elif worst >= WARN_JUMP_DB:
        i = int(jumps.argmax()) + 1
        out.append(
            QAFinding("startle", "warning", f"abrupt loud onset: +{worst:.1f} dB within 100 ms", i * WINDOW_S)
        )


def _check_loudness(loud: Loudness, kids: bool, out: list[QAFinding], measures: dict) -> None:
    i, tp = loud.integrated_lufs, loud.true_peak_dbtp
    measures.update(lufs=i, true_peak=tp, lra=loud.lra, max_momentary_lufs=loud.max_momentary_lufs)
    lo, hi = LUFS_RANGE
    if not (lo <= i <= hi):
        out.append(
            QAFinding("loudness", "error", f"integrated loudness {i:.1f} LUFS (expected {lo:g}..{hi:g})")
        )
    elif abs(i - LUFS_TARGET) > LUFS_WARN:
        out.append(
            QAFinding("loudness", "warning", f"integrated loudness {i:.1f} LUFS (target {LUFS_TARGET:g})")
        )
    if not tp <= MAX_TRUE_PEAK:
        out.append(QAFinding("true_peak", "error", f"true peak {tp:.1f} dBTP (limit {MAX_TRUE_PEAK:g})"))
    if kids and loud.max_momentary_lufs is not None and i > -70:
        over = loud.max_momentary_lufs - i
        measures["max_momentary_over_lu"] = round(over, 2)
        if over > MAX_MOMENTARY_OVER:
            out.append(
                QAFinding(
                    "startle",
                    "error",
                    f"a loud moment is {over:.1f} LU above the program "
                    f"(limit {MAX_MOMENTARY_OVER:g} for kids)",
                )
            )
        elif over > WARN_MOMENTARY_OVER:
            out.append(QAFinding("startle", "warning", f"a loud moment is {over:.1f} LU above the program"))


# ---------------------------------------------------------------- media
def _check_media(
    media: MediaInfo,
    *,
    width: int,
    height: int,
    fps: float,
    duration_s: float,
    out: list[QAFinding],
    measures: dict,
) -> None:
    measures.update(
        duration_s=round(media.duration_s, 3), width=media.width, height=media.height, fps=media.fps
    )
    if (media.width, media.height) != (width, height):
        out.append(
            QAFinding("media", "error", f"video is {media.width}x{media.height}, expected {width}x{height}")
        )
    if abs(media.fps - fps) > 0.01:
        out.append(QAFinding("media", "error", f"video is {media.fps:g} fps, expected {fps:g}"))
    if media.video_codec != "h264":
        out.append(
            QAFinding("media", "error", f"video codec {media.video_codec or 'missing'}, expected h264")
        )
    if not media.has_audio:
        out.append(QAFinding("media", "error", "the video has no audio track"))
    else:
        if media.audio_codec != "aac":
            out.append(QAFinding("media", "error", f"audio codec {media.audio_codec}, expected aac"))
        if media.audio_sample_rate not in (None, 48_000):
            out.append(QAFinding("media", "warning", f"audio sample rate {media.audio_sample_rate} Hz"))
    if abs(media.duration_s - duration_s) > 1.5 / max(fps, 1) + 0.02:
        out.append(
            QAFinding(
                "duration", "error", f"file lasts {media.duration_s:.3f} s, expected {duration_s:.3f} s"
            )
        )


def _media(path: Path | None, media: MediaInfo | None, out: list[QAFinding]) -> MediaInfo | None:
    if media is not None:
        return media
    if path is not None and Path(path).is_file():
        from ytagent.production.assembly import probe_media

        return probe_media(path)
    out.append(QAFinding("media", "error", "the output file is missing"))
    return None


def _loudness(path: Path | None, loud: Loudness | None, out: list[QAFinding]) -> Loudness | None:
    if loud is not None:
        return loud
    if path is not None and Path(path).is_file():
        from ytagent.production.assembly import measure_loudness

        return measure_loudness(path)
    out.append(QAFinding("loudness", "error", "loudness was not measured"))
    return None


def _levels(path: Path | None, audio: AudioTrack | None) -> np.ndarray:
    if audio is not None:
        return window_levels_db(audio.samples, audio.sample_rate)
    if path is not None and Path(path).is_file():
        return decode_levels_db(path)
    return np.zeros(0, np.float32)


# ---------------------------------------------------------------- entry point
def run_qa(
    scene: RenderedScene | CompilationResult, *, kids: bool, duration_range: tuple[float, float] | None = None
) -> QAReport:
    """Check a render (or a weekly compilation) and return the report. ``passed`` is False on any error."""
    out: list[QAFinding] = []
    measures: dict = {}
    if isinstance(scene, CompilationResult):
        _qa_compilation(scene, kids, duration_range, out, measures)
    else:
        _qa_scene(scene, kids, duration_range, out, measures)
    return QAReport(passed=not any(f.severity == "error" for f in out), findings=out, measures=measures)


def _qa_scene(
    scene: RenderedScene,
    kids: bool,
    duration_range: tuple[float, float] | None,
    out: list[QAFinding],
    measures: dict,
) -> None:
    spec, target, res = scene.spec, scene.target, scene.result
    for g in res.glitches:
        out.append(QAFinding("glitch", "error", f"simulation glitch: {g}"))
    measures["glitches"] = len(res.glitches)
    expected_frames = target.frames_for(spec.duration_s)
    measures["frames"] = res.frames
    if res.frames != expected_frames:
        out.append(
            QAFinding("duration", "error", f"template drew {res.frames} frames, expected {expected_frames}")
        )
    if scene.probe.frames != res.frames:
        out.append(
            QAFinding(
                "duration",
                "error",
                f"{scene.probe.frames} frames reached the encoder, the template reported {res.frames}",
            )
        )
    if abs(res.duration_s - spec.duration_s) > 1.0 / target.fps:
        out.append(
            QAFinding(
                "duration", "error", f"scene lasts {res.duration_s:.3f} s, spec says {spec.duration_s:.3f} s"
            )
        )
    expected_s = expected_frames / target.fps
    media = _media(scene.video_path, scene.media, out)
    if media is not None:
        _check_media(
            media,
            width=target.width,
            height=target.height,
            fps=target.fps,
            duration_s=expected_s,
            out=out,
            measures=measures,
        )
    _check_picture(scene.probe, target.fps, (), out, measures)
    loud = _loudness(scene.video_path, scene.loudness, out)
    if loud is not None:
        _check_loudness(loud, kids, out, measures)
    _check_sound_levels(_levels(scene.video_path, scene.audio), kids, out, measures)

    length = media.duration_s if media is not None else expected_s
    if target.aspect == Aspect.PORTRAIT:  # a Short
        if media is not None and media.height <= media.width:
            out.append(QAFinding("shorts", "error", "a Short must be vertical"))
        if length > SHORTS_MAX_S:
            out.append(
                QAFinding(
                    "shorts", "error", f"{length:.1f} s is longer than a Short may be ({SHORTS_MAX_S:g} s)"
                )
            )
        elif length > SHORTS_CLAIM_SAFE_S:
            out.append(QAFinding(
                "shorts", "warning", f"{length:.1f} s: a Short over {SHORTS_CLAIM_SAFE_S:g} s is blocked "
                "worldwide while any Content ID claim (even a false one) is open"))
    if duration_range is not None:
        lo, hi = duration_range
        if not (lo - 0.05 <= length <= hi + 0.05):
            out.append(QAFinding("duration", "error", f"{length:.1f} s is outside {lo:g}..{hi:g} s"))


def _qa_compilation(
    comp: CompilationResult,
    kids: bool,
    duration_range: tuple[float, float] | None,
    out: list[QAFinding],
    measures: dict,
) -> None:
    for i, glitches in enumerate(comp.scene_glitches):
        t = float(comp.chapters[i][0]) if i < len(comp.chapters) else None
        for g in glitches:
            out.append(QAFinding("glitch", "error", f"scene {i + 1} re-rendered with a simulation glitch: {g}", t))
    measures["glitches"] = sum(len(g) for g in comp.scene_glitches)
    media = _media(comp.video_path, comp.media, out)
    fps = media.fps if media is not None and media.fps > 0 else 0.0
    if not fps and comp.probe is not None and comp.duration_s > 0:
        fps = comp.probe.frames / comp.duration_s
    if media is not None:
        _check_media(
            media,
            width=media.width,
            height=media.height,
            fps=fps,
            duration_s=comp.duration_s,
            out=out,
            measures=measures,
        )
        if media.width <= media.height:
            out.append(
                QAFinding(
                    "media", "error", f"a compilation must be landscape, got {media.width}x{media.height}"
                )
            )
    _check_chapters(comp.chapters, comp.duration_s, out, measures)
    if comp.probe is not None and fps:
        from ytagent.production.compilation import segment_ends

        _check_picture(comp.probe, fps, segment_ends(comp.chapters, comp.duration_s), out, measures)
    else:
        out.append(
            QAFinding("probe", "warning", "no frame measurements: flashing and frozen frames not checked")
        )
    loud = _loudness(comp.video_path, comp.loudness, out)
    if loud is not None:
        _check_loudness(loud, kids, out, measures)
    _check_sound_levels(_levels(comp.video_path, None), kids, out, measures)
    if duration_range is not None:
        lo, hi = duration_range
        if not (lo <= comp.duration_s <= hi):
            out.append(QAFinding("duration", "error", f"{comp.duration_s:.1f} s is outside {lo:g}..{hi:g} s"))


def _check_chapters(
    chapters: Sequence[tuple[float, str]], duration_s: float, out: list[QAFinding], measures: dict
) -> None:
    """YouTube shows chapters only with >= 3 of them, the first at 0:00 and each >= 10 s long."""
    measures["chapters"] = len(chapters)
    starts = [float(t) for t, _ in chapters]
    problems = []
    if len(starts) < 3:
        problems.append(f"{len(starts)} chapters (YouTube needs at least 3)")
    if starts and starts[0] != 0.0:
        problems.append("the first chapter does not start at 0:00")
    lengths = [b - a for a, b in zip(starts, [*starts[1:], duration_s], strict=True)]
    if any(d < 10.0 for d in lengths):
        problems.append(f"a chapter is shorter than 10 s ({min(lengths):.1f} s)")
    if any(b <= a for a, b in zip(starts, starts[1:], strict=False)):
        problems.append("chapter times are not increasing")
    for p in problems:
        out.append(QAFinding("chapters", "warning", f"YouTube will not show chapters: {p}"))
