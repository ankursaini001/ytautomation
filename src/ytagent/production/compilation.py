"""The weekly long-form video: the week's Shorts as one landscape (16:9) compilation with chapters.

Program: intro title card (3 s) -> for each Short: a title card ("Ball Escape #12", 2 s) and the scene ->
outro card ("See you next week!", 4 s). Every piece dips gently from/to black (no flashes).

Two ways to make the scenes:

* ``rerender=True`` (default): each SceneSpec is rendered again at the landscape target. Templates simulate
  independently of the target, so the outcome, sounds and timing match the Short exactly; only the layout uses
  the wide frame (hook and counter in side panels).
* ``rerender=False``: each finished vertical Short is pillarboxed onto a 16:9 frame over a blurred, dimmed
  copy of itself, with the series name and episode in the side panels (FFmpeg filters only, faster).

Pieces are written to disk one at a time (nothing holds the whole program in memory): video-only MP4s with
identical codec parameters are joined with FFmpeg's concat demuxer (stream copy; re-encoded only if that
fails), and their WAVs are appended sample-exactly into one program WAV, which is loudness-normalised once in
the final mux. Each chapter starts at its title card; the first chapter starts at 0:00 and includes the intro.
"""

from __future__ import annotations

import logging
import math
import random
import re
import shutil
import subprocess
import tempfile
import time
import wave
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import skia

from ytagent.production import assembly, draw
from ytagent.production.base import CHIME, NOTE, SPARKLE, VOICE, AudioEvent
from ytagent.production.frames import (
    FFmpegError,
    FFmpegVideoWriter,
    FrameProbe,
    FrameSink,
    MultiWriter,
    evenly_spaced,
    ffmpeg_exe,
    gop_frames,
    video_encoder_args,
)
from ytagent.production.palettes import light_background
from ytagent.production.spec import AudioSpec, Palette, RenderTarget, SceneSpec
from ytagent.production.types import AudioTrack, CompilationResult

if TYPE_CHECKING:
    from ytagent.config import Settings

log = logging.getLogger(__name__)

INTRO_S, CARD_S, OUTRO_S = 3.0, 2.0, 4.0
FADE_S = 0.35  # dip to/from black at every piece boundary
CARD_LUFS = -18.0  # title cards sit a little under the scenes (-14)
SEGMENT_KEYFRAMES = 3
# Measured end-to-end throughput (frames per second of output) on the reference machine, for planning.
RERENDER_FPS = 18.0  # bound by the templates' drawing
PILLARBOX_FPS = 55.0


# ---------------------------------------------------------------- helpers
def default_label(spec: SceneSpec, index: int) -> str:
    """Chapter / card label for a scene: "Ball Escape #12", the series alone, or "Part 3"."""
    if spec.series and spec.episode:
        return f"{spec.series} #{spec.episode}"
    return spec.series or f"Part {index + 1}"


def segment_ends(chapters: Sequence[tuple[float, str]], duration_s: float) -> list[float]:
    """Where each scene of a compilation ends (the next title card, or the outro), from its chapters."""
    starts = [float(t) for t, _ in chapters]
    return [*starts[1:], max(0.0, duration_s - OUTRO_S), duration_s]


def estimate_render_seconds(video_seconds: float, fps: int = 60, *, rerender: bool = True) -> float:
    """Rough wall time to build a compilation of ``video_seconds`` (rerender is bound by template drawing)."""
    frames = video_seconds * fps
    return frames / (RERENDER_FPS if rerender else PILLARBOX_FPS) + 0.02 * video_seconds + 10.0


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (s or "compilation")[:60]


def _even(v: float) -> int:
    return max(2, int(round(v / 2)) * 2)


def _probe_sub(target: RenderTarget) -> int:
    return max(1, min(target.width, target.height) // assembly.PROBE_SAMPLES)


@dataclass
class _Piece:
    kind: str  # intro | card | scene | outro
    video: Path
    wav: Path
    frames: int
    probe: FrameProbe
    keyframes: list[Path] = field(default_factory=list)
    glitches: list[str] = field(default_factory=list)  # re-rendered scenes: the simulation's glitches
    outcome: dict[str, Any] | None = None  # re-rendered scenes: the outcome the scene shows

    def remove_media(self) -> None:
        """Delete the piece's video and WAV (the program file has them); keyframes stay."""
        self.video.unlink(missing_ok=True)
        self.wav.unlink(missing_ok=True)


def _text_colors(palette: Palette) -> tuple[str, str, str]:
    """(title fill, accent fill, outline) readable on the palette's background."""
    if light_background(palette):
        return palette.text, draw.darken(palette.accent, 0.1), "#FFFFFF"
    accent = max(palette.colors, key=draw.relative_luminance)
    return "#FFFFFF", draw.lighten(accent, 0.15), draw.darken(palette.background[-1], 0.6)


# ---------------------------------------------------------------- title cards
class _CardArt:
    """Draws one animated title card: palette background, drifting glossy balls, pop-in text, bouncing
    dots."""

    def __init__(self, target: RenderTarget, palette: Palette, seed: int):
        self.target, self.palette = target, palette
        w, h = target.width, target.height
        self.unit = min(w, h) / 100
        self.bg = np.zeros((h, w, 4), np.uint8)
        surf = skia.Surface(self.bg)
        draw.paint_background(surf.getCanvas(), palette, w, h, vignette=0.3)
        surf.flushAndSubmit()
        self.sprites = draw.SpriteCache()
        rng = random.Random(seed)
        u = self.unit
        self.balls = [
            (
                rng.uniform(0, w),
                rng.uniform(0, h),
                u * rng.uniform(2.0, 6.5),
                u * rng.uniform(2.0, 4.5),
                u * rng.uniform(1.0, 3.0),
                rng.uniform(0.25, 0.6),
                rng.uniform(0, math.tau),
                palette.colors[i % len(palette.colors)],
            )
            for i in range(14)
        ]

    def frame(self, sink: FrameSink, t: float, title: str, above: str, below: str) -> None:
        np.copyto(sink.array, self.bg)
        c = sink.canvas()
        w, h, u = self.target.width, self.target.height, self.unit
        for x0, y0, r, speed, amp, freq, phase, color in self.balls:
            span = h + 4 * r
            y = (y0 - speed * t) % span - 2 * r
            x = x0 + amp * math.sin(math.tau * freq * t + phase)
            self.sprites.draw(c, x, y, r, color, "glossy", alpha=0.42)

        fill, accent, outline = _text_colors(self.palette)
        pop = draw.ease_out_back(t / 0.55)
        alpha = min(1.0, t / 0.3)
        cx, cy = w / 2, h * 0.47
        c.save()
        c.translate(cx, cy)
        c.scale(0.7 + 0.3 * pop, 0.7 + 0.3 * pop)
        c.translate(-cx, -cy)
        title_rect = skia.Rect.MakeLTRB(w * 0.12, h * 0.33, w * 0.88, h * 0.61)
        draw.draw_text_block(
            c, title, title_rect, u * 13, fill, max_lines=2, stroke=outline, stroke_frac=0.14, alpha=alpha
        )
        if above:
            draw.draw_text(
                c, above, cx, h * 0.25, u * 5.5, accent, max_width=w * 0.7, stroke=outline, alpha=alpha
            )
        if below:
            draw.draw_text(
                c, below, cx, h * 0.69, u * 5.0, accent, max_width=w * 0.7, stroke=outline, alpha=alpha
            )
        c.restore()

        colors = self.palette.colors
        gap = u * 7
        x0 = cx - gap * (len(colors) - 1) / 2
        dot_y = h * (0.80 if below else 0.72)
        for i, color in enumerate(colors):
            bounce = max(0.0, math.sin(math.tau * (0.8 * t - i * 0.12)))
            self.sprites.draw(
                c,
                x0 + i * gap,
                dot_y - u * 2.2 * bounce,
                u * 2.2,
                color,
                "glossy",
                alpha=min(1.0, max(0.0, (t - 0.15 * i / len(colors)) / 0.3)),
            )


def _card_events(kind: str) -> list[AudioEvent]:
    """A soft, friendly jingle: a few rising notes and a sparkle; the outro says goodbye (if a voice
    exists)."""
    if kind == "intro":
        return [
            AudioEvent(0.25, SPARKLE, 0.4),
            *[AudioEvent(0.4 + 0.2 * k, NOTE, 0.5) for k in range(4)],
            AudioEvent(1.5, CHIME, 0.35),
        ]
    if kind == "outro":
        return [
            *[AudioEvent(0.3 + 0.2 * k, NOTE, 0.5) for k in range(4)],
            AudioEvent(1.2, VOICE, 0.8, data={"say": "See you next week!"}),
            AudioEvent(2.2, SPARKLE, 0.35),
            AudioEvent(2.8, CHIME, 0.3),
        ]
    return [AudioEvent(0.3, NOTE, 0.45), AudioEvent(0.35, SPARKLE, 0.3), AudioEvent(0.5, NOTE, 0.45)]


def _render_card(
    kind: str,
    out_dir: Path,
    name: str,
    target: RenderTarget,
    *,
    palette: Palette,
    audio_spec: AudioSpec,
    title: str,
    above: str,
    below: str,
    duration: float,
    seed: int,
    settings: Settings,
    audio_renderer: assembly.AudioRenderer,
    voice: Any,
) -> _Piece:
    n = target.frames_for(duration)
    video = out_dir / f"{name}.mp4"
    writer = FFmpegVideoWriter(
        video, target, encoder=settings.render_encoder, crf=settings.render_crf, preset=settings.render_preset
    )
    probe_w = assembly.ProbeWriter(target)
    fade = round(FADE_S * target.fps)
    fade_in = 0 if kind == "intro" else fade  # the program opens on a fully visible title
    sink = FrameSink(target, assembly.FadeWriter(MultiWriter(writer, probe_w), n, fade_in, fade))
    art = _CardArt(target, palette, seed)
    try:
        for f in range(n):
            art.frame(sink, f / target.fps, title, above, below)
            sink.emit()
        sink.close()
    except BaseException:
        writer.abort()
        video.unlink(missing_ok=True)
        raise
    spec = SceneSpec(
        template="title_card",
        seed=seed,
        duration_s=max(0.5, n / target.fps),
        palette=palette,
        audio=audio_spec,
    )
    track = assembly.fade_audio(
        audio_renderer(_card_events(kind), spec, n / target.fps, voice=voice),
        0.0 if kind == "intro" else FADE_S,
        FADE_S,
    )
    wav = _normalised_wav(track, out_dir / f"{name}.wav", n / target.fps, CARD_LUFS)
    return _Piece(kind, video, wav, n, probe_w.probe)


def _normalised_wav(track: AudioTrack | Path, dst: Path, duration: float, lufs: float) -> Path:
    raw = dst.with_name(dst.stem + ".raw.wav")
    if isinstance(track, AudioTrack):
        track.write_wav(raw)
    else:
        shutil.move(str(track), raw)
    try:
        assembly.normalize_audio(raw, dst, duration, target_lufs=lufs)
    finally:
        raw.unlink(missing_ok=True)
    return dst


# ---------------------------------------------------------------- scenes
def _rerender_scene(
    spec: SceneSpec,
    out_dir: Path,
    name: str,
    target: RenderTarget,
    *,
    settings: Settings,
    audio_renderer: assembly.AudioRenderer,
    voice: Any,
) -> _Piece:
    fr = assembly.render_frames(
        spec,
        target,
        out_dir,
        name,
        template=assembly._resolve_template(spec.template),
        settings=settings,
        keyframes=SEGMENT_KEYFRAMES,
        audio_renderer=audio_renderer,
        voice=voice,
        fade_s=FADE_S,
    )
    if fr.result.glitches:
        log.warning("compilation scene %s re-rendered with glitches: %s", name, fr.result.glitches)
    wav = _normalised_wav(fr.wav_path, out_dir / f"{name}.wav", fr.frames / target.fps, -14.0)
    return _Piece("scene", fr.silent_path, wav, fr.frames, fr.probe, fr.keyframe_paths,
                  glitches=list(fr.result.glitches), outcome=dict(fr.result.outcome or {}))


def _side_panels(path: Path, target: RenderTarget, video_w: int, spec: SceneSpec, label: str) -> Path:
    """Transparent overlay for a pillarboxed Short: a soft shadow beside the video, series name on the left,
    the episode number on the right."""
    w, h = target.width, target.height
    u = min(w, h) / 100
    surf = skia.Surface(w, h)
    c = surf.getCanvas()
    c.clear(0x00000000)
    left = (w - video_w) / 2
    shadow = skia.Paint(
        AntiAlias=True,
        Color=draw.argb("#000000", 0.55),
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, u * 2.5),
    )
    c.drawRect(skia.Rect.MakeXYWH(left, -u * 5, video_w, h + u * 10), shadow)
    fill = "#FFFFFF"
    accent = draw.lighten(max(spec.palette.colors, key=draw.relative_luminance), 0.15)
    outline = draw.darken(spec.palette.background[-1], 0.6)
    series = spec.series or label
    panel_l = skia.Rect.MakeLTRB(w * 0.04, h * 0.30, left - w * 0.04, h * 0.62)
    draw.draw_text_block(c, series, panel_l, u * 9, fill, max_lines=3, stroke=outline, stroke_frac=0.14)
    gap, r = u * 5.5, u * 1.6
    x0 = panel_l.centerX() - gap * (len(spec.palette.colors) - 1) / 2
    sprites = draw.SpriteCache()
    for i, color in enumerate(spec.palette.colors):
        sprites.draw(c, x0 + i * gap, h * 0.70, r, color, "glossy")
    right_cx = (left + video_w + w) / 2
    if spec.episode:
        draw.draw_text(
            c, "Episode", right_cx, h * 0.40, u * 5.5, accent, max_width=left * 0.8, stroke=outline
        )
        draw.draw_text(
            c,
            f"#{spec.episode}",
            right_cx,
            h * 0.53,
            u * 15,
            fill,
            max_width=left * 0.8,
            stroke=outline,
            stroke_frac=0.1,
        )
    surf.makeImageSnapshot().save(str(path), skia.kPNG)
    return path


def _pillarbox_scene(
    src: Path,
    spec: SceneSpec,
    label: str,
    out_dir: Path,
    name: str,
    target: RenderTarget,
    *,
    settings: Settings,
) -> _Piece:
    """Place a finished vertical Short on a 16:9 frame with FFmpeg; measure frames through a small raw
    pipe."""
    info = assembly.probe_media(src)
    if info.width <= 0 or info.height <= 0:
        raise FFmpegError(f"{src} has no video stream")
    w, h, fps = target.width, target.height, target.fps
    n = target.frames_for(info.duration_s)
    dur = n / fps
    vw = min(w, _even(h * info.width / info.height))
    bw, bh = _even(w / 8), _even(h / 8)
    sub = _probe_sub(target)
    pw, ph = max(1, w // sub), max(1, h // sub)
    k = min(n // 2, round(FADE_S * fps))
    overlay = _side_panels(out_dir / f"{name}_panels.png", target, vw, spec, label)
    enc = video_encoder_args(settings.render_encoder, settings.render_crf, settings.render_preset)
    i = enc.index("-vf")
    vf = enc[i + 1]
    enc = enc[:i] + enc[i + 2 :]
    fc = (
        f"[0:v]fps={fps},setsar=1,tpad=stop_mode=clone:stop=2,trim=end_frame={n},setpts=PTS-STARTPTS,"
        f"split=2[a][b];"
        f"[a]scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh},gblur=sigma=4,"
        f"eq=brightness=-0.07:saturation=1.15,scale={w}:{h}:flags=bicubic[bg];"
        f"[bg][1:v]overlay=0:0:format=auto[bg2];"
        f"[b]scale={vw}:{h}:flags=lanczos[fg];"
        f"[bg2][fg]overlay=({w}-{vw})/2:0,fade=t=in:s=0:n={k},fade=t=out:s={n - k}:n={k},split=2[v0][p0];"
        f"[v0]{vf}[v];[p0]scale={pw}:{ph}:flags=area,format=bgra[p]"
    )
    video = out_dir / f"{name}_silent.mp4"
    raw_wav = out_dir / f"{name}.raw.wav"
    cmd = [
        ffmpeg_exe(),
        "-hide_banner",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-i",
        str(overlay),
        "-filter_complex",
        fc,
        "-map",
        "[v]",
        "-an",
        *enc,
        "-r",
        str(fps),
        "-g",
        str(gop_frames(fps)),
        "-movflags",
        "+faststart",
        str(video),
    ]
    if info.has_audio:
        d = f"{dur:.6f}"
        cmd += [
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            f"{assembly._base_chain(dur)},afade=t=in:d={FADE_S},afade=t=out:st={dur - FADE_S:.6f}:d={FADE_S},"
            f"atrim=duration={d}",
            "-c:a",
            "pcm_s16le",
            "-ar",
            str(assembly.SAMPLE_RATE),
            "-ac",
            "2",
            str(raw_wav),
        ]
    cmd += ["-map", "[p]", "-an", "-f", "rawvideo", "-pix_fmt", "bgra", "pipe:1"]
    probe = FrameProbe(keyframe_indices=evenly_spaced(n, SEGMENT_KEYFRAMES), stride=1)
    frame_bytes = pw * ph * 4
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        try:
            while len(buf := proc.stdout.read(frame_bytes)) == frame_bytes:
                probe.write(np.frombuffer(buf, np.uint8).reshape(ph, pw, 4))
        finally:
            proc.stdout.close()
            rc = proc.wait()
            overlay.unlink(missing_ok=True)  # only FFmpeg needed it
        if rc != 0:
            err.seek(0)
            video.unlink(missing_ok=True)
            raw_wav.unlink(missing_ok=True)
            raise FFmpegError(f"pillarbox {src.name} failed: {err.read().decode(errors='replace')[-1500:]}")
    if not info.has_audio:
        AudioTrack.silence(dur).write_wav(raw_wav)
    wav = _normalised_wav(raw_wav, out_dir / f"{name}.wav", dur, -14.0)
    keyframes = _extract_keyframes(video, out_dir / f"{name}_keyframes", name, n, fps)
    return _Piece("scene", video, wav, n, probe, keyframes)


def _extract_keyframes(video: Path, out_dir: Path, name: str, frames: int, fps: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for idx in evenly_spaced(frames, SEGMENT_KEYFRAMES):
        p = out_dir / f"{name}_{idx:05d}.png"
        assembly.run_ffmpeg(
            [
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{idx / fps:.4f}",
                "-i",
                str(video),
                "-frames:v",
                "1",
                "-update",
                "1",
                str(p),
            ],
            what="keyframe",
        )
        if p.is_file():
            paths.append(p)
    return paths


# ---------------------------------------------------------------- joining
def _concat_video(pieces: Sequence[_Piece], out: Path, target: RenderTarget, settings: Settings) -> Path:
    total = sum(p.frames for p in pieces)
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p.video.resolve().as_posix()}'\n" for p in pieces), encoding="utf-8")
    try:
        try:
            assembly.run_ffmpeg(
                [
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(lst),
                    "-map",
                    "0:v:0",
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(out),
                ],
                what="concat",
            )
            got = assembly.probe_media(out)
            if abs(got.duration_s * target.fps - total) <= 1 and (got.width, got.height) == (
                target.width,
                target.height,
            ):
                return out
            log.warning(
                "stream-copy concat gave %.3f s, expected %d frames: re-encoding", got.duration_s, total
            )
        except FFmpegError as e:
            log.warning("stream-copy concat failed (%s): re-encoding", e)
        enc = video_encoder_args(settings.render_encoder, settings.render_crf, settings.render_preset)
        assembly.run_ffmpeg(
            [
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(lst),
                "-map",
                "0:v:0",
                "-an",
                *enc,
                "-r",
                str(target.fps),
                "-g",
                str(gop_frames(target.fps)),
                "-movflags",
                "+faststart",
                str(out),
            ],
            what="concat re-encode",
        )
        return out
    finally:
        lst.unlink(missing_ok=True)


def _concat_wav(pieces: Sequence[_Piece], out: Path, fps: int) -> Path:
    """Append the pieces' WAVs, each padded/trimmed so audio stays sample-exact with the video frames."""
    sr = assembly.SAMPLE_RATE
    frames_done = written = 0
    with wave.open(str(out), "wb") as dst:
        dst.setnchannels(2)
        dst.setsampwidth(2)
        dst.setframerate(sr)
        for p in pieces:
            frames_done += p.frames
            want = round(frames_done * sr / fps) - written
            got = 0
            with wave.open(str(p.wav), "rb") as src:
                if (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (2, 2, sr):
                    raise ValueError(f"{p.wav} is not 16-bit 48 kHz stereo")
                while got < want and (chunk := src.readframes(min(sr * 10, want - got))):
                    dst.writeframes(chunk)
                    got += len(chunk) // 4
            if got < want:
                dst.writeframes(b"\x00" * 4 * (want - got))
            written += want
    return out


def _concat_probes(pieces: Sequence[_Piece]) -> FrameProbe:
    luma: list[float] = []
    grid: list[list[float]] = []
    red: list[float] = []
    red_grid: list[list[float]] = []
    motion: list[float] = []
    keyframes: dict[int, np.ndarray] = {}
    offset = 0
    for p in pieces:
        q = p.probe
        luma += q.luma
        grid += q.luma_grid
        red += q.red_frac
        red_grid += q.red_grid
        motion += q.motion
        keyframes.update({offset + k: v for k, v in q.keyframes.items()})
        offset += q.frames
    return FrameProbe(
        keyframe_indices=sorted(keyframes),
        stride=1,
        luma=luma,
        luma_grid=grid,
        red_frac=red,
        red_grid=red_grid,
        motion=motion,
        keyframes=keyframes,
        _index=offset,
    )


# ---------------------------------------------------------------- entry point
def build_compilation(
    specs: list[SceneSpec],
    out_dir: Path,
    *,
    title: str,
    target: RenderTarget | None = None,
    rerender: bool = True,
    source_videos: list[Path] | None = None,
    labels: list[str] | None = None,
    voice: Any = None,
    settings: Settings | None = None,
    audio_renderer: assembly.AudioRenderer | None = None,
    keep_segments: bool = False,
) -> CompilationResult:
    """Build the weekly landscape compilation of ``specs`` into ``out_dir/<title slug>.mp4``.

    ``rerender=False`` needs ``source_videos`` (the finished Shorts, same order as ``specs``). ``labels`` name
    the title cards and chapters (default "Series #episode"). The pieces' videos and WAVs are deleted once the
    program is muxed (a 35-scene week leaves gigabytes otherwise) unless ``keep_segments``; the scene keyframes
    (``out_dir/segments/*_keyframes``) stay for the thumbnail.
    """
    t0 = time.perf_counter()
    if not specs:
        raise ValueError("a compilation needs at least one scene")
    if not rerender and (source_videos is None or len(source_videos) != len(specs)):
        raise ValueError("rerender=False needs one source video per spec")
    labels = list(labels) if labels is not None else [default_label(s, i) for i, s in enumerate(specs)]
    if len(labels) != len(specs):
        raise ValueError("labels must match specs")
    settings = assembly._settings(settings)
    target = target or RenderTarget.landscape(60)
    renderer = audio_renderer or assembly._default_audio_renderer()
    out_dir = Path(out_dir)
    work = out_dir / "segments"
    work.mkdir(parents=True, exist_ok=True)
    total_s = INTRO_S + OUTRO_S + sum(CARD_S + s.duration_s for s in specs)
    log.info(
        "compilation %r: %d scenes, %.0f s of video, expected ~%.0f min to render",
        title,
        len(specs),
        total_s,
        estimate_render_seconds(total_s, target.fps, rerender=rerender) / 60,
    )

    card_kw = dict(settings=settings, audio_renderer=renderer, voice=voice)
    pieces: list[_Piece] = [
        _render_card(
            "intro",
            work,
            "00_intro",
            target,
            palette=specs[0].palette,
            audio_spec=specs[0].audio,
            title=title,
            above="",
            below=f"{len(specs)} satisfying videos" if len(specs) > 1 else "",
            duration=INTRO_S,
            seed=0,
            **card_kw,
        )
    ]
    chapter_starts: list[int] = []
    for i, (spec, label) in enumerate(zip(specs, labels, strict=True)):
        chapter_starts.append(sum(p.frames for p in pieces))
        stem = f"{i + 1:02d}_{_slug(label)}"
        pieces.append(
            _render_card(
                "card",
                work,
                f"{stem}_card",
                target,
                palette=spec.palette,
                audio_spec=spec.audio,
                title=label,
                above="Up next",
                below="",
                duration=CARD_S,
                seed=i + 1,
                **card_kw,
            )
        )
        if rerender:
            pieces.append(
                _rerender_scene(
                    spec, work, stem, target, settings=settings, audio_renderer=renderer, voice=voice
                )
            )
        else:
            pieces.append(
                _pillarbox_scene(Path(source_videos[i]), spec, label, work, stem, target, settings=settings)
            )
    pieces.append(
        _render_card(
            "outro",
            work,
            "99_outro",
            target,
            palette=specs[-1].palette,
            audio_spec=specs[-1].audio,
            title="See you next week!",
            above="",
            below="Thanks for watching!",
            duration=OUTRO_S,
            seed=99,
            **card_kw,
        )
    )

    name = _slug(title)
    program_video = work / f"{name}_program.mp4"
    program_wav = work / f"{name}_program.wav"
    final = out_dir / f"{name}.mp4"
    try:
        _concat_video(pieces, program_video, target, settings)
        _concat_wav(pieces, program_wav, target.fps)
        assembly.mux(program_video, program_wav, final)
    finally:
        program_video.unlink(missing_ok=True)
        program_wav.unlink(missing_ok=True)
        if not keep_segments:
            for p in pieces:
                p.remove_media()
    media = assembly.probe_media(final)
    loudness = assembly.measure_loudness(final)
    total_frames = sum(p.frames for p in pieces)
    chapters = [
        (0.0 if j == 0 else round(f / target.fps, 3), labels[j]) for j, f in enumerate(chapter_starts)
    ]
    scenes = [p for p in pieces if p.kind == "scene"]
    seconds = time.perf_counter() - t0
    log.info("compilation %s: %d frames in %.0f s", final.name, total_frames, seconds)
    return CompilationResult(
        video_path=final,
        duration_s=total_frames / target.fps,
        chapters=chapters,
        segments=[p.video for p in scenes] if keep_segments else [],
        keyframe_paths=[k for p in scenes for k in p.keyframes],
        probe=_concat_probes(pieces),
        render_seconds=seconds,
        media=media,
        loudness=loudness,
        scene_glitches=[list(p.glitches) for p in scenes],
        scene_outcomes=[p.outcome for p in scenes],
    )

