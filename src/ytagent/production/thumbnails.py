"""Honest thumbnails: a real frame of the video with big, friendly text.

YouTube's duration stamp covers the bottom-right corner, so text stays in the left/center 80% and upper part.
The scene's stage (the square where the action is) is shown sharp on the right over a blurred copy of the
whole frame, with the text on the left, for vertical and landscape frames alike. Output is a 1280x720 JPEG
under YouTube's 2 MB limit.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import skia

from ytagent.production import draw
from ytagent.production.palettes import light_background
from ytagent.production.spec import Palette, RenderTarget

MAX_BYTES = 2 * 1024 * 1024
TEXT_RIGHT_LIMIT = 0.80  # fraction of the width text may reach


def _text_colors(palette: Palette) -> tuple[str, str]:
    """(fill, outline): the brightest palette colour, lifted towards white, on a deep outline."""
    fill = draw.lighten(max(palette.colors, key=draw.relative_luminance), 0.2)
    if draw.relative_luminance(fill) < 0.35:
        fill = "#FFFFFF"
    dark_bg = palette.background[-1] if not light_background(palette) else draw.darken(palette.accent, 0.4)
    return fill, draw.darken(dark_bg, 0.55)


def _cover(canvas: skia.Canvas, img: skia.Image, rect: skia.Rect, paint: skia.Paint | None = None) -> None:
    """Draw ``img`` scaled to cover ``rect`` (centre crop)."""
    s = max(rect.width() / img.width(), rect.height() / img.height())
    w, h = img.width() * s, img.height() * s
    dst = skia.Rect.MakeXYWH(rect.centerX() - w / 2, rect.centerY() - h / 2, w, h)
    canvas.save()
    canvas.clipRect(rect)
    canvas.drawImageRect(img, dst, skia.SamplingOptions(skia.CubicResampler.Mitchell()), paint)
    canvas.restore()


def _stage_rect(img: skia.Image) -> skia.Rect:
    """The square where the scene happens in a frame of our own layout (slightly enlarged), in image
    pixels."""
    iw, ih = img.width(), img.height()
    stage = draw.Layout.for_target(RenderTarget(iw, ih)).stage
    side = min(stage.width() * 1.06, iw, ih)
    x = min(max(0.0, stage.centerX() - side / 2), iw - side)
    y = min(max(0.0, stage.centerY() - side / 2), ih - side)
    return skia.Rect.MakeXYWH(x, y, side, side)


def frame_score(path: Path) -> float:
    """How much a frame shows (higher is better): colour variety plus edge density of its stage, so a full jar
    or a busy board beats an empty jar or an idle material. -1 for an unreadable file."""
    try:
        img = skia.Image.open(str(path))
    except Exception:  # noqa: BLE001 - skia raises RuntimeError / ValueError depending on the file
        return -1.0
    if img is None:
        return -1.0
    surf = skia.Surface(96, 96)
    surf.getCanvas().drawImageRect(img, _stage_rect(img), skia.Rect.MakeWH(96, 96),
                                   skia.SamplingOptions(skia.FilterMode.kLinear))
    px = surf.makeImageSnapshot().toarray()[..., :3].astype(np.float32)  # BGRA -> BGR
    b, g, r = px[..., 0], px[..., 1], px[..., 2]
    colorfulness = float(np.hypot((r - g).std(), (0.5 * (r + g) - b).std()))  # Hasler & Suesstrunk, spread only
    grey = px @ np.array([0.114, 0.587, 0.299], np.float32)
    edges = float(np.abs(np.diff(grey, axis=0)).mean() + np.abs(np.diff(grey, axis=1)).mean())
    return colorfulness / 60.0 + edges / 12.0


def best_frame(paths: Sequence[Path]) -> Path:
    """The keyframe that shows the most (see :func:`frame_score`); the middle one when none can be read. It is
    always a real frame of the video, so the thumbnail stays honest."""
    if not paths:
        raise ValueError("no frames to choose a thumbnail from")
    mid = len(paths) // 2
    order = sorted(range(len(paths)), key=lambda i: abs(i - mid))  # ties go to the middle of the video
    best = max(order, key=lambda i: frame_score(paths[i]))
    return paths[best]


def make_thumbnail(

    frame_png: Path, out_path: Path, *, text: str, palette: Palette, size: tuple[int, int] = (1280, 720)
) -> Path:
    """Compose ``text`` over a real video frame and save a JPEG (< 2 MB) at ``out_path``."""
    try:
        img = skia.Image.open(str(frame_png))
    except RuntimeError as e:
        raise ValueError(f"cannot read image {frame_png}: {e}") from None
    if img is None:
        raise ValueError(f"cannot read image {frame_png}")
    w, h = size
    surface = skia.Surface(w, h)
    c = surface.getCanvas()
    c.clear(draw.argb(palette.background[-1]))
    full = skia.Rect.MakeWH(w, h)
    unit = min(w, h) / 100

    # background: the whole frame, blurred and dimmed
    blur = skia.Paint(ImageFilter=skia.ImageFilters.Blur(unit * 3, unit * 3, skia.TileMode.kClamp))
    _cover(c, img, full, blur)
    shade = draw.darken(palette.background[-1], 0.75)
    c.drawRect(full, skia.Paint(Color=draw.argb(shade, 0.30)))
    # foreground: the scene's stage, sharp, as a rounded square on the right
    side = h * 0.88
    panel = skia.Rect.MakeXYWH(w * 0.965 - side, (h - side) / 2, side, side)
    rr = skia.RRect.MakeRectXY(panel, unit * 3, unit * 3)
    c.drawRRect(
        rr.makeOffset(unit * 0.6, unit * 1.0),
        skia.Paint(
            AntiAlias=True,
            Color=draw.argb("#000000", 0.45),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, unit * 1.5),
        ),
    )
    c.save()
    c.clipRRect(rr, True)
    c.drawImageRect(img, _stage_rect(img), panel, skia.SamplingOptions(skia.CubicResampler.Mitchell()))
    c.restore()
    c.drawRRect(
        rr,
        skia.Paint(
            AntiAlias=True,
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=unit * 0.5,
            Color=draw.argb("#FFFFFF", 0.55),
        ),
    )
    text_rect = skia.Rect.MakeLTRB(
        w * 0.05, h * 0.12, min(panel.left() - w * 0.035, w * TEXT_RIGHT_LIMIT), h * 0.70
    )

    # readability scrim behind the text: soft darkening from the left / top
    scrim = skia.GradientShader.MakeLinear(
        [skia.Point(0, 0), skia.Point(text_rect.right() + w * 0.12, h * 0.6)],
        [draw.argb(shade, 0.55), draw.argb(shade, 0.0)],
    )
    c.drawRect(full, skia.Paint(Shader=scrim))

    fill, outline = _text_colors(palette)
    size_px = h * 0.15
    shadow = text_rect.makeOffset(unit * 0.5, unit * 0.8)
    used = draw.draw_text_block(
        c, text, shadow, size_px, "#000000", max_lines=3, stroke="#000000", stroke_frac=0.2, alpha=0.35
    )
    draw.draw_text_block(c, text, text_rect, used, fill, max_lines=3, stroke=outline, stroke_frac=0.2)

    inset = unit * 1.2
    border = skia.RRect.MakeRectXY(full.makeInset(inset, inset), unit * 2.5, unit * 2.5)
    c.drawRRect(
        border,
        skia.Paint(
            AntiAlias=True,
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=unit * 0.9,
            Color=draw.argb(palette.accent, 0.85),
        ),
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = surface.makeImageSnapshot()
    for quality in (92, 85, 75, 65, 50):
        data = snapshot.encodeToData(skia.kJPEG, quality)
        if data is not None and data.size() < MAX_BYTES:
            out_path.write_bytes(bytes(data))
            return out_path
    raise ValueError("thumbnail could not be encoded under 2 MB")
