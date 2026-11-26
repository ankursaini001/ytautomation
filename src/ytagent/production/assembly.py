"""Render one scene to a finished MP4: frames -> FFmpeg, a frame probe and PNG keyframes, physics-synced
audio, then a loudness-normalised mux.

Everything FFmpeg reports is parsed from its stderr (no ffprobe is bundled). Loudness follows EBU R128 /
YouTube: -14 LUFS integrated, true peak <= -1 dBTP, normalised with two-pass ``loudnorm`` in linear mode (a
constant gain, so the physics sounds keep their dynamics). Sparse percussive audio can have too much peak
headroom for a pure gain to reach -14 LUFS under the peak ceiling; then a gentle look-ahead limiter runs
first.
"""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ytagent.production.frames import (
    FFmpegError,
    FFmpegVideoWriter,
    FrameProbe,
    FrameSink,
    FrameWriter,
    MultiWriter,
    PngWriter,
    evenly_spaced,
    ffmpeg_exe,
)
from ytagent.production.spec import RenderTarget, SceneSpec
from ytagent.production.types import AudioTrack, Loudness, MediaInfo, RenderedScene

if TYPE_CHECKING:
    from ytagent.config import Settings
    from ytagent.production.base import RenderResult, Template

log = logging.getLogger(__name__)

SAMPLE_RATE = 48_000
AUDIO_BITRATE = "384k"  # YouTube recommends AAC-LC 384 kbps stereo for uploads
PEAK_MARGIN_DB = (
    0.5  # AAC encoding can lift inter-sample peaks; normalise this far below the requested ceiling
)
PROBE_SAMPLES = 135  # the probe samples ~135 px across the short side at any resolution (= stride 8 at 1080p)

AudioRenderer = Callable[..., AudioTrack]


# ---------------------------------------------------------------- writers
class ProbeWriter:
    """Feeds a :class:`FrameProbe` a subsampled view of each frame.

    ``FrameProbe.write`` on a full 1080x1920 frame costs ~60 ms (its thumbnails average every pixel); on the
    subsampled view it costs ~1 ms and samples exactly the pixels a stride-8 probe would at 1080p.
    """

    def __init__(self, target: RenderTarget, keyframe_indices: Sequence[int] = ()):
        self.sub = max(1, min(target.width, target.height) // PROBE_SAMPLES)
        self.probe = FrameProbe(keyframe_indices=keyframe_indices, stride=1)

    def write(self, frame: np.ndarray) -> None:
        self.probe.write(frame[:: self.sub, :: self.sub])

    def close(self) -> None:
        pass


class FadeWriter:
    """Fades the first ``fade_in`` frames from black and the last ``fade_out`` frames to black before passing
    frames on (compilation pieces). The sink's own buffer is never modified."""

    def __init__(self, inner: FrameWriter, total_frames: int, fade_in: int, fade_out: int | None = None):
        self.inner = inner
        self.total = total_frames
        self.fade_in = max(0, min(fade_in, total_frames // 2))
        self.fade_out = max(0, min(fade_in if fade_out is None else fade_out, total_frames // 2))
        self.index = 0
        self._buf: np.ndarray | None = None

    def write(self, frame: np.ndarray) -> None:
        i, a = self.index, 1.0
        if self.fade_in:
            a = min(a, (i + 0.5) / self.fade_in)
        if self.fade_out:
            a = min(a, (self.total - i - 0.5) / self.fade_out)
        self.index += 1
        if a >= 1.0:
            self.inner.write(frame)
            return
        if self._buf is None or self._buf.shape != frame.shape:
            self._buf = np.empty_like(frame)
        np.multiply(frame, max(0.0, a), out=self._buf, casting="unsafe")
        self._buf[..., 3] = 255
        self.inner.write(self._buf)

    def close(self) -> None:
        self.inner.close()


# ---------------------------------------------------------------- rendering
@dataclass
class SceneFrames:
    """Frames and raw audio of one scene, before the final mux (also used for compilation segments)."""

    silent_path: Path
    wav_path: Path
    audio: AudioTrack
    result: RenderResult
    probe: FrameProbe
    keyframe_paths: list[Path] = field(default_factory=list)
    frames: int = 0


def scene_name(spec: SceneSpec, target: RenderTarget) -> str:
    """File stem for a scene render, e.g. ``ball_multiply_s42_1080x1920``."""
    return f"{spec.template}_s{spec.seed}_{target.width}x{target.height}"


def _resolve_template(key: str) -> Template:
    from ytagent.production.templates import get_template

    return get_template(key)


def _default_audio_renderer() -> AudioRenderer:
    from ytagent.production.audio import render_audio

    return render_audio


def _settings(settings: Settings | None) -> Settings:
    if settings is not None:
        return settings
    from ytagent.config import get_settings

    return get_settings()


def fade_audio(track: AudioTrack, fade_in_s: float, fade_out_s: float | None = None) -> AudioTrack:
    """Linear fade-in and fade-out (``fade_out_s`` defaults to ``fade_in_s``); returns a new track."""
    n = len(track.samples)
    s = track.samples.copy()
    for seconds, at_end in ((fade_in_s, False), (fade_in_s if fade_out_s is None else fade_out_s, True)):
        k = min(n // 2, round(seconds * track.sample_rate))
        if k <= 0:
            continue
        ramp = ((np.arange(k, dtype=np.float32) + 0.5) / k)[:, None]
        if at_end:
            s[n - k :] *= ramp[::-1]
        else:
            s[:k] *= ramp
    return AudioTrack(s, track.sample_rate)


def render_frames(
    spec: SceneSpec,
    target: RenderTarget,
    out_dir: Path,
    name: str,
    *,
    template: Template,
    settings: Settings,
    keyframes: int = 5,
    audio_renderer: AudioRenderer | None = None,
    voice: Any = None,
    fade_s: float = 0.0,
) -> SceneFrames:
    """Render frames to ``<name>_silent.mp4`` (+ probe and PNG keyframes) and the mixed audio to
    ``<name>.wav``.

    ``fade_s`` > 0 dips picture and sound from/to black (used for compilation segments). Partial files are
    removed if anything fails.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = target.frames_for(spec.duration_s)
    kf = evenly_spaced(n, keyframes) if keyframes > 0 else []
    silent = out_dir / f"{name}_silent.mp4"
    wav = out_dir / f"{name}.wav"
    kf_dir = out_dir / f"{name}_keyframes"
    video = FFmpegVideoWriter(
        silent,
        target,
        encoder=settings.render_encoder,
        crf=settings.render_crf,
        preset=settings.render_preset,
    )
    probe_w = ProbeWriter(target, kf)
    png = PngWriter(kf_dir, kf, prefix=name)
    chain: FrameWriter = MultiWriter(video, png, probe_w)
    if fade_s > 0:
        chain = FadeWriter(chain, n, round(fade_s * target.fps))
    sink = FrameSink(target, chain)
    try:
        try:
            result = template.render(spec, target, sink)
        except BaseException:
            video.abort()
            raise
        sink.close()
        renderer = audio_renderer or _default_audio_renderer()
        audio = renderer(result.events, spec, result.duration_s, voice=voice)
        if fade_s > 0:
            audio = fade_audio(audio, fade_s)
        audio.write_wav(wav)
    except BaseException:
        silent.unlink(missing_ok=True)
        wav.unlink(missing_ok=True)
        shutil.rmtree(kf_dir, ignore_errors=True)
        raise
    return SceneFrames(silent, wav, audio, result, probe_w.probe, list(png.saved), sink.frames_written)


def render_scene(
    spec: SceneSpec,
    target: RenderTarget,
    out_dir: Path,
    *,
    template: Template | None = None,
    voice: Any = None,
    settings: Settings | None = None,
    keyframes: int = 5,
    audio_renderer: AudioRenderer | None = None,
    keep_intermediates: bool = False,
) -> RenderedScene:
    """Render ``spec`` at ``target`` into ``out_dir``: ``<name>.mp4`` (final, -14 LUFS) and
    ``<name>_keyframes/*.png`` (full resolution).

    The intermediate ``<name>_silent.mp4`` and ``<name>.wav`` (the mix before normalisation) are deleted after a
    successful mux (they double the disk use of every Short) unless ``keep_intermediates``; QA reads the mix from
    ``RenderedScene.audio`` in memory.
    """
    t0 = time.perf_counter()
    settings = _settings(settings)
    template = template or _resolve_template(spec.template)
    name = scene_name(spec, target)
    fr = render_frames(
        spec,
        target,
        Path(out_dir),
        name,
        template=template,
        settings=settings,
        keyframes=keyframes,
        audio_renderer=audio_renderer,
        voice=voice,
    )
    final = Path(out_dir) / f"{name}.mp4"
    try:
        mux(fr.silent_path, fr.wav_path, final)
        media = probe_media(final)
        loudness = measure_loudness(final)
    except BaseException:
        final.unlink(missing_ok=True)
        raise
    if not keep_intermediates:
        fr.silent_path.unlink(missing_ok=True)
        fr.wav_path.unlink(missing_ok=True)
    seconds = time.perf_counter() - t0
    log.info(
        "rendered %s: %d frames in %.1f s (%.1f fps)",
        name,
        fr.frames,
        seconds,
        fr.frames / max(seconds, 1e-9),
    )
    return RenderedScene(
        spec=spec,
        target=target,
        video_path=final,
        silent_video_path=fr.silent_path if keep_intermediates else None,
        audio_path=fr.wav_path if keep_intermediates else None,

        result=fr.result,
        probe=fr.probe,
        audio=fr.audio,
        render_seconds=seconds,
        keyframe_paths=fr.keyframe_paths,
        media=media,
        loudness=loudness,
    )


# ---------------------------------------------------------------- ffmpeg helpers
def run_ffmpeg(args: Sequence[str], *, what: str = "ffmpeg") -> str:
    """Run FFmpeg and return its stderr; raise :class:`FFmpegError` on failure."""
    proc = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-nostdin", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise FFmpegError(f"{what} failed ({proc.returncode}): {proc.stderr.strip()[-1500:]}")
    return proc.stderr


def _num(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("-inf") if str(v).strip().startswith("-") else float("nan")


def _input_section(stderr: str) -> str:
    cut = [i for i in (stderr.find("Stream mapping:"), stderr.find("Output #0")) if i >= 0]
    return stderr[: min(cut)] if cut else stderr


_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO = re.compile(r"Stream #\d+:\d+\S*: Video: (\w+)(.*)")
_AUDIO = re.compile(r"Stream #\d+:\d+\S*: Audio: (\w+)(.*)")
_SIZE = re.compile(r"[\s,](\d{2,5})x(\d{2,5})[\s,\[]")
_FPS = re.compile(r"([\d.]+) fps")
_HZ = re.compile(r"(\d+) Hz")
_FRAME = re.compile(r"frame=\s*(\d+)")


def probe_media(path: str | Path) -> MediaInfo:
    """Duration, size, frame rate and codecs of a media file, parsed from FFmpeg's output.

    The duration of a file with video is ``frames / fps`` (counted by a stream-copy pass, so exact).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    err = run_ffmpeg(
        ["-i", str(path), "-map", "0:v:0?", "-c", "copy", "-f", "null", "-"], what=f"probe {path.name}"
    )
    head = _input_section(err)
    m = _DURATION.search(head)
    duration = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    info = MediaInfo(duration_s=duration, width=0, height=0, fps=0.0, has_audio=False)
    if v := _VIDEO.search(head):
        info.video_codec = v[1]
        if s := _SIZE.search(v[2] + " "):
            info.width, info.height = int(s[1]), int(s[2])
        if f := _FPS.search(v[2]):
            info.fps = float(f[1])
        frames = _FRAME.findall(err[len(head) :])
        if frames and info.fps > 0 and int(frames[-1]) > 0:
            info.duration_s = int(frames[-1]) / info.fps
    if a := _AUDIO.search(head):
        info.has_audio = True
        info.audio_codec = a[1]
        if hz := _HZ.search(a[2]):
            info.audio_sample_rate = int(hz[1])
    return info


_SUMMARY_I = re.compile(r"Integrated loudness:\s*I:\s*(-?[\d.]+|-?inf)")
_SUMMARY_LRA = re.compile(r"Loudness range:\s*LRA:\s*(-?[\d.]+|-?inf)")
_SUMMARY_TP = re.compile(r"True peak:\s*Peak:\s*(-?[\d.]+|-?inf)")
_MOMENTARY = re.compile(r"\bM:\s*(-?[\d.]+|-?inf)\s+S:\s*(-?[\d.]+|-?inf)")


def measure_loudness(path: str | Path) -> Loudness:
    """EBU R128 integrated loudness, true peak, LRA and max momentary / short-term loudness of the first audio
    stream (FFmpeg ``ebur128`` with per-100 ms frame log)."""
    err = run_ffmpeg(
        [
            "-nostats",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-af",
            "ebur128=peak=true:framelog=info",
            "-f",
            "null",
            "-",
        ],
        what=f"loudness {Path(path).name}",
    )
    k = err.rfind("Summary:")
    summary, frames = (err[k:], err[:k]) if k >= 0 else (err, err)
    if not (mi := _SUMMARY_I.search(summary)):
        raise FFmpegError(f"no ebur128 summary for {path}")
    tp = _SUMMARY_TP.search(summary)
    lra = _SUMMARY_LRA.search(summary)
    ms = [(_num(a), _num(b)) for a, b in _MOMENTARY.findall(frames)]
    return Loudness(
        integrated_lufs=_num(mi[1]),
        true_peak_dbtp=_num(tp[1]) if tp else float("nan"),
        lra=_num(lra[1]) if lra else None,
        # ebur128 logs -120.7 until a window has filled (400 ms momentary, 3 s short-term)
        max_momentary_lufs=max((a for a, _ in ms if a > -120), default=None),
        max_short_term_lufs=max((b for _, b in ms if b > -120), default=None),
    )


# ---------------------------------------------------------------- loudness normalisation
def _base_chain(duration_s: float) -> str:
    d = f"{duration_s:.6f}"
    return (
        f"aformat=sample_fmts=fltp:sample_rates={SAMPLE_RATE}:channel_layouts=stereo,"
        f"apad=whole_dur={d},atrim=duration={d}"
    )


def _measure_loudnorm(src: Path, chain: str, target_lufs: float, tp: float) -> dict[str, float]:
    err = run_ffmpeg(
        [
            "-nostats",
            "-i",
            str(src),
            "-map",
            "0:a:0",
            "-af",
            f"{chain},loudnorm=I={target_lufs}:TP={tp}:LRA=20:print_format=json",
            "-f",
            "null",
            "-",
        ],
        what="loudness measurement",
    )
    j = json.loads(err[err.rfind("{") : err.rfind("}") + 1])
    return {k: _num(v) for k, v in j.items() if k != "normalization_type"}


def loudness_filter(
    src: str | Path, duration_s: float, *, target_lufs: float = -14.0, true_peak_db: float = -1.0
) -> str:
    """An FFmpeg audio filter chain that pads/trims ``src`` to ``duration_s`` at 48 kHz stereo and brings it
    to ``target_lufs`` with peaks under ``true_peak_db`` (minus a small encoding margin).

    Two-pass EBU R128: measure, then ``loudnorm`` in linear mode with the measured values. When a plain gain
    would push the peaks over the ceiling, a look-ahead limiter (pre-gain found by a few secant steps) goes
    first. Silent input is passed through unchanged.
    """
    src = Path(src)
    tp = true_peak_db - PEAK_MARGIN_DB
    base = _base_chain(duration_s)
    m = _measure_loudnorm(src, base, target_lufs, tp)
    if not math.isfinite(m["input_i"]) or m["input_i"] < -60 or not math.isfinite(m["input_tp"]):
        return base  # silence: nothing to normalise
    pre = ""
    gain = target_lufs - m["input_i"]
    if m["input_tp"] + gain > tp - 0.05:
        limit = 10 ** ((tp - 1.0) / 20)
        g_prev, i_prev = 0.0, m["input_i"]
        for _ in range(6):
            pre = f",volume={gain:.3f}dB,alimiter=limit={limit:.5f}:attack=1.5:release=60:level=0:latency=1"
            m = _measure_loudnorm(src, base + pre, target_lufs, tp)
            short = target_lufs - m["input_i"]
            if m["input_tp"] + short <= tp - 0.05 and abs(short) < 0.75:
                break
            slope = (m["input_i"] - i_prev) / (gain - g_prev) if gain != g_prev else 1.0
            g_prev, i_prev = gain, m["input_i"]
            gain = min(48.0, gain + short / min(1.0, max(0.2, slope)))
    measured = (
        f"measured_I={m['input_i']:.2f}:measured_TP={m['input_tp']:.2f}:"
        f"measured_LRA={max(0.1, m['input_lra']):.2f}:measured_thresh={m['input_thresh']:.2f}:"
        f"offset={m['target_offset']:.2f}"
    )
    d = f"{duration_s:.6f}"
    return (
        f"{base}{pre},loudnorm=I={target_lufs}:TP={tp}:LRA=20:{measured}:linear=true,"
        f"aresample={SAMPLE_RATE},apad=whole_dur={d},atrim=duration={d}"
    )


def normalize_audio(
    src: str | Path,
    dst: str | Path,
    duration_s: float,
    *,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.0,
) -> Path:
    """Loudness-normalise an audio (or media) file into a 16-bit 48 kHz stereo WAV of exactly
    ``duration_s``."""
    dst = Path(dst)
    af = loudness_filter(src, duration_s, target_lufs=target_lufs, true_peak_db=true_peak_db)
    run_ffmpeg(
        [
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-map",
            "0:a:0",
            "-af",
            af,
            "-c:a",
            "pcm_s16le",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            str(dst),
        ],
        what="audio normalisation",
    )
    return dst


def mux(
    video_path: str | Path,
    audio: AudioTrack | Path,
    out_path: str | Path,
    *,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.0,
) -> Path:
    """Copy the video stream and add the audio as AAC 384k 48 kHz stereo, loudness-normalised (two-pass EBU
    R128) and padded/trimmed to exactly the video's length. ``audio`` may be a WAV or any file with an audio
    stream."""
    video_path, out_path = Path(video_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav: Path | None = None
    if isinstance(audio, AudioTrack):
        tmp_wav = audio.write_wav(out_path.with_name(out_path.stem + ".mux-tmp.wav"))
        audio = tmp_wav
    try:
        duration = probe_media(video_path).duration_s
        af = loudness_filter(audio, duration, target_lufs=target_lufs, true_peak_db=true_peak_db)
        run_ffmpeg(
            [
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-i",
                str(audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-af",
                af,
                "-c:a",
                "aac",
                "-b:a",
                AUDIO_BITRATE,
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                "-t",
                f"{duration:.6f}",
                "-movflags",
                "+faststart",
                str(out_path),
            ],
            what="mux",
        )
    except BaseException:
        out_path.unlink(missing_ok=True)
        raise
    finally:
        if tmp_wav is not None:
            tmp_wav.unlink(missing_ok=True)
    return out_path
