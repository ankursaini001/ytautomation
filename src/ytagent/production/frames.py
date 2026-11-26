"""Frame plumbing: a Skia canvas backed by a numpy buffer, writers (FFmpeg / PNG / null) and a cheap per-frame
probe that records what QA needs (luminance for flash detection, motion for frozen frames, keyframes for
near-duplicate hashes) without a second decoding pass.

Pixel format: Skia's N32 colour type, which is BGRA on little-endian machines (asserted at import), so frames go to
FFmpeg as ``-pix_fmt bgra`` with no conversion in Python.
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import skia

from ytagent.production.spec import RenderTarget

log = logging.getLogger(__name__)

if skia.kN32_ColorType != skia.kBGRA_8888_ColorType:  # pragma: no cover - big-endian machines only
    raise ImportError("ytagent.production expects Skia N32 = BGRA (little-endian)")
PIX_FMT = "bgra"


def ffmpeg_exe() -> str:
    """The FFmpeg binary: $YTAGENT_FFMPEG if set, else the one bundled with imageio-ffmpeg."""
    exe = os.environ.get("YTAGENT_FFMPEG")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


# ---------------------------------------------------------------- writers
class FrameWriter(Protocol):
    def write(self, frame: np.ndarray) -> None:
        """``frame`` is (H, W, 4) uint8 BGRA. The buffer is reused for the next frame: copy if you keep it."""

    def close(self) -> None: ...


class NullWriter:
    def write(self, frame: np.ndarray) -> None:
        pass

    def close(self) -> None:
        pass


class FFmpegError(RuntimeError):
    pass


def video_encoder_args(encoder: str = "libx264", crf: int = 18, preset: str = "veryfast") -> list[str]:
    """Encoder flags. Output is BT.709 yuv420p H.264, which YouTube expects for HD uploads."""
    if encoder == "h264_qsv":
        codec = ["-c:v", "h264_qsv", "-global_quality", str(crf + 2), "-look_ahead", "0"]
        pix = "nv12"
    elif encoder == "h264_nvenc":
        codec = ["-c:v", "h264_nvenc", "-cq", str(crf + 1), "-preset", "p5"]
        pix = "yuv420p"
    else:
        codec = ["-c:v", "libx264", "-crf", str(crf), "-preset", preset, "-profile:v", "high"]
        pix = "yuv420p"
    return [
        *codec,
        "-vf", f"scale=out_color_matrix=bt709:out_range=tv,format={pix}",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    ]


def gop_frames(fps: int) -> int:
    """Keyframe interval: YouTube's upload guide asks for a closed GOP of half the frame rate."""
    return max(1, int(fps) // 2)


class FFmpegVideoWriter:
    """Pipes raw frames into FFmpeg and writes a video-only MP4 (audio is muxed later)."""

    def __init__(self, path: str | Path, target: RenderTarget, *, encoder: str = "libx264", crf: int = 18,
                 preset: str = "veryfast"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr = tempfile.TemporaryFile()
        cmd = [
            ffmpeg_exe(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", PIX_FMT, "-s", f"{target.width}x{target.height}", "-r", str(target.fps),
            "-i", "-", "-an", *video_encoder_args(encoder, crf, preset),
            "-r", str(target.fps), "-g", str(gop_frames(target.fps)), "-movflags", "+faststart",
            str(self.path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self._stderr)
        self.frames = 0

    def write(self, frame: np.ndarray) -> None:
        try:
            self._proc.stdin.write(memoryview(frame).cast("B"))  # no copy
        except (BrokenPipeError, OSError) as e:
            self._fail(f"ffmpeg stopped accepting frames: {e}")
        self.frames += 1

    def close(self) -> None:
        if self._proc.stdin and not self._proc.stdin.closed:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        rc = self._proc.wait()
        if rc != 0:
            self._fail(f"ffmpeg exited with {rc}")
        self._stderr.close()

    def abort(self) -> None:
        try:
            self._proc.kill()
        finally:
            self._proc.wait()
            self._stderr.close()

    def _fail(self, msg: str) -> None:
        self._stderr.seek(0)
        err = self._stderr.read().decode(errors="replace")[-2000:]
        raise FFmpegError(f"{msg}: {err.strip()}")


class PngWriter:
    """Saves selected frames as PNG (previews, visual checks, thumbnails)."""

    def __init__(self, directory: str | Path, frame_indices: Sequence[int], prefix: str = "frame"):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.wanted = set(int(i) for i in frame_indices)
        self.prefix = prefix
        self.index = 0
        self.saved: list[Path] = []

    def write(self, frame: np.ndarray) -> None:
        if self.index in self.wanted:
            p = self.dir / f"{self.prefix}_{self.index:05d}.png"
            save_png(frame, p)
            self.saved.append(p)
        self.index += 1

    def close(self) -> None:
        pass


class MultiWriter:
    def __init__(self, *writers: FrameWriter):
        self.writers = list(writers)

    def write(self, frame: np.ndarray) -> None:
        for w in self.writers:
            w.write(frame)

    def close(self) -> None:
        for w in self.writers:
            w.close()


def save_png(frame: np.ndarray, path: str | Path) -> Path:
    img = skia.Image.fromarray(np.ascontiguousarray(frame), colorType=skia.kBGRA_8888_ColorType)
    img.save(str(path), skia.kPNG)
    return Path(path)


# ---------------------------------------------------------------- probe
# sRGB -> linear lookup, for relative luminance (WCAG / ITU-R BT.709 weights)
_LIN = np.array([(c / 255 / 12.92) if c <= 10 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in range(256)],
                dtype=np.float32)


@dataclass
class FrameProbe:
    """Per-frame measurements taken from the frame buffer as it is written.

    * ``luma``: mean relative luminance (0..1) of the whole frame
    * ``luma_grid``: the same for 25 overlapping windows, each a third of the frame wide and tall, stepped by a
      sixth (the 3x3 grid cells plus the windows shifted half a cell), so a flash the size of one cell lies
      mostly inside at least one window wherever it sits (flashes that cover part of the screen)
    * ``red_frac``: fraction of sampled pixels that are saturated red (red-flash rule), whole frame
    * ``red_grid``: the same fraction for each window of ``luma_grid`` (small-area red flashes)
    * ``motion``: mean absolute change of a tiny grey thumbnail (of the strided sample) vs the previous frame
      (0..255; ~0 = frozen)
    * ``keyframes``: tiny grey thumbnails (``thumb_size``) at ``keyframe_indices`` for perceptual hashing
    """

    keyframe_indices: Sequence[int] = ()
    stride: int = 8
    thumb_size: tuple[int, int] = (64, 64)  # (w, h) of keyframe thumbnails
    luma: list[float] = field(default_factory=list)
    luma_grid: list[list[float]] = field(default_factory=list)
    red_frac: list[float] = field(default_factory=list)
    red_grid: list[list[float]] = field(default_factory=list)
    motion: list[float] = field(default_factory=list)
    keyframes: dict[int, np.ndarray] = field(default_factory=dict)
    _prev_tiny: np.ndarray | None = None
    _index: int = 0
    _wanted: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        self._wanted = frozenset(int(i) for i in self.keyframe_indices)

    def write(self, frame: np.ndarray) -> None:  # FrameWriter
        s = frame[:: self.stride, :: self.stride]
        b, g, r = s[..., 0], s[..., 1], s[..., 2]
        lum = 0.0722 * _LIN[b] + 0.7152 * _LIN[g] + 0.2126 * _LIN[r]
        self.luma.append(float(lum.mean()))
        self.luma_grid.append(window_means(lum))
        ri, gi, bi = r.astype(np.int32), g.astype(np.int32), b.astype(np.int32)
        tot = ri + gi + bi + 1
        red = ((ri * 100 >= tot * 80) & (ri > 128)).astype(np.float32)
        self.red_frac.append(float(red.mean()))
        self.red_grid.append(window_means(red))
        tiny = _thumb(s, (32, 32))  # from the strided sample: ~1 ms instead of ~50 ms per 1080p frame
        self.motion.append(0.0 if self._prev_tiny is None else float(np.abs(tiny - self._prev_tiny).mean()))
        self._prev_tiny = tiny
        if self._index in self._wanted:
            self.keyframes[self._index] = _thumb(frame, self.thumb_size)
        self._index += 1

    def close(self) -> None:
        pass

    @property
    def frames(self) -> int:
        return self._index


#: The probe's windows: a 6x6 grid of fine cells, each window the sum of a 2x2 block of them (5x5 windows).
WINDOW_GRID = 6


def window_means(values: np.ndarray) -> list[float]:
    """Means of ``values`` (2-D) over the 25 overlapping third-of-a-frame windows described in
    :class:`FrameProbe`; the whole-frame mean alone when the array is too small to split."""
    h, w = values.shape[:2]
    if h < WINDOW_GRID or w < WINDOW_GRID:
        return [float(values.mean())]
    ys = np.arange(WINDOW_GRID) * h // WINDOW_GRID
    xs = np.arange(WINDOW_GRID) * w // WINDOW_GRID
    sums = np.add.reduceat(np.add.reduceat(values.astype(np.float64), ys, axis=0), xs, axis=1)
    counts = np.outer(np.diff([*ys, h]), np.diff([*xs, w])).astype(np.float64)

    def blocks(a: np.ndarray) -> np.ndarray:
        return a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:]

    return (blocks(sums) / blocks(counts)).ravel().tolist()


def _thumb(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Box-downsampled grey thumbnail (float32 0..255), shape (h, w)."""
    h, w = frame.shape[:2]
    tw, th = min(size[0], w), min(size[1], h)
    ys = (np.arange(th + 1) * h // th)
    xs = (np.arange(tw + 1) * w // tw)
    grey = frame[..., :3].astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32)  # BGR weights
    # mean over each cell via cumulative sums
    c = np.pad(grey.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    cell = c[ys[1:]][:, xs[1:]] - c[ys[:-1]][:, xs[1:]] - c[ys[1:]][:, xs[:-1]] + c[ys[:-1]][:, xs[:-1]]
    area = np.outer(np.diff(ys), np.diff(xs)).astype(np.float32)
    return (cell / area).astype(np.float32)


def evenly_spaced(n_frames: int, k: int = 5) -> list[int]:
    """``k`` frame indices spread over the video, avoiding the very first and last frame."""
    if n_frames <= 0:
        return []
    return sorted({min(n_frames - 1, max(0, round((i + 1) * n_frames / (k + 1)))) for i in range(k)})


# ---------------------------------------------------------------- sink
class FrameSink:
    """What a template draws into. Draw on :meth:`canvas`, then call :meth:`emit` once per frame."""

    def __init__(self, target: RenderTarget, writer: FrameWriter | None = None, probe: FrameProbe | None = None):
        self.target = target
        self.array = np.zeros((target.height, target.width, 4), dtype=np.uint8)
        # Draws straight into self.array (BGRA). Premultiplied: frames are opaque, so the bytes are the same as
        # unpremultiplied, but Skia's blending is 3-40x faster (sprites, image blits).
        self.surface = skia.Surface(self.array, skia.kBGRA_8888_ColorType, skia.kPremul_AlphaType)
        self._canvas = self.surface.getCanvas()
        self.writer = writer or NullWriter()
        self.probe = probe
        self.frames_written = 0

    @property
    def width(self) -> int:
        return self.target.width

    @property
    def height(self) -> int:
        return self.target.height

    @property
    def t(self) -> float:
        """Time of the frame being drawn, in seconds."""
        return self.frames_written / self.target.fps

    def canvas(self) -> skia.Canvas:
        return self._canvas

    def emit(self) -> None:
        self.surface.flushAndSubmit()
        self.writer.write(self.array)
        if self.probe is not None:
            self.probe.write(self.array)
        self.frames_written += 1

    def close(self) -> None:
        self.writer.close()
