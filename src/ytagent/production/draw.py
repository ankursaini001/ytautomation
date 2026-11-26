"""Shared drawing helpers: colours, backgrounds, a sprite cache for fast anti-aliased balls, a world->pixel camera,
the on-screen layout (Shorts UI safe areas) and text.

Performance notes (measured on the target machine, premultiplied surfaces): Skia's anti-aliased ``drawCircle``
costs ~0.2 ms per small circle, so hundreds of balls per frame are drawn as cached sprites (``drawImage`` ~8 us
each) or as one batched path per colour. Gradient and translucent full-frame fills cost 100-500 ms at 1080x1920,
so static layers (the background) are painted once and blitted. Large opaque shapes are cheap.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import skia

from ytagent.production.spec import Aspect, Palette, RenderTarget


# ---------------------------------------------------------------- colour
def rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def argb(hex_color: str, alpha: float = 1.0) -> int:
    r, g, b = rgb(hex_color)
    a = max(0, min(255, round(alpha * 255)))
    return (a << 24) | (r << 16) | (g << 8) | b


def mix(c1: str, c2: str, t: float) -> str:
    a, b = rgb(c1), rgb(c2)
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b, strict=True))


def lighten(c: str, t: float) -> str:
    return mix(c, "#FFFFFF", t)


def darken(c: str, t: float) -> str:
    return mix(c, "#000000", t)


def relative_luminance(c: str) -> float:
    def lin(v: int) -> float:
        s = v / 255
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb(c)
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast_ratio(c1: str, c2: str) -> float:
    l1, l2 = sorted((relative_luminance(c1), relative_luminance(c2)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


# ---------------------------------------------------------------- background
def paint_background(canvas: skia.Canvas, palette: Palette, width: int, height: int,
                     vignette: float = 0.25) -> None:
    """Vertical gradient from the palette's background stops, with a soft vignette.

    Gradient shaders cost 300-500 ms per 1080x1920 frame in this Skia build, so the background is painted once
    per (stops, size, vignette) and then blitted as a cached image (~1 ms on a premultiplied surface).
    """
    canvas.drawImage(_background_image(tuple(palette.background), width, height, round(vignette, 4)), 0, 0)


def background_array(palette: Palette, width: int, height: int, vignette: float = 0.25) -> np.ndarray:
    """The cached background as a read-only (H, W, 4) BGRA array, for ``np.copyto(sink.array, ...)``."""
    return _background_pixels(tuple(palette.background), width, height, round(vignette, 4))


@lru_cache(maxsize=16)
def _background_image(stops: tuple[str, ...], width: int, height: int, vignette: float) -> skia.Image:
    surf = skia.Surface(width, height)
    canvas = surf.getCanvas()
    if len(stops) == 1:
        canvas.clear(argb(stops[0]))
    else:
        shader = skia.GradientShader.MakeLinear([skia.Point(0, 0), skia.Point(0, height)], [argb(c) for c in stops])
        canvas.drawRect(skia.Rect.MakeWH(width, height), skia.Paint(Shader=shader))
    if vignette > 0:
        r = math.hypot(width, height) / 2
        shader = skia.GradientShader.MakeRadial(
            skia.Point(width / 2, height / 2), r, [0x00000000, argb("#000000", vignette)], [0.55, 1.0]
        )
        canvas.drawRect(skia.Rect.MakeWH(width, height), skia.Paint(Shader=shader))
    return surf.makeImageSnapshot()


@lru_cache(maxsize=8)
def _background_pixels(stops: tuple[str, ...], width: int, height: int, vignette: float) -> np.ndarray:
    arr = np.zeros((height, width, 4), np.uint8)
    _background_image(stops, width, height, vignette).readPixels(
        skia.ImageInfo.Make(width, height, skia.kBGRA_8888_ColorType, skia.kPremul_AlphaType), arr, width * 4, 0, 0)
    arr.setflags(write=False)
    return arr


# ---------------------------------------------------------------- sprites
class SpriteCache:
    """Pre-rendered, anti-aliased round sprites keyed by (radius, colour, style).

    Radii are quantised to 0.25 px. ``draw`` centres the sprite on (x, y) with sub-pixel placement.
    Styles: ``glossy`` (3D ball with highlight), ``flat`` (solid with a soft rim), ``bubble`` (translucent soap
    bubble), ``jelly`` (soft gummy ball), ``glow`` (soft additive halo for sparkles/particles).
    """

    def __init__(self, max_items: int = 768):
        self._items: OrderedDict[tuple, skia.Image] = OrderedDict()
        self.max_items = max_items
        self._sampling = skia.SamplingOptions(skia.FilterMode.kLinear)

    def sprite(self, radius: float, color: str, style: str = "glossy") -> skia.Image:
        rq = max(0.5, round(radius * 4) / 4)
        key = (rq, color, style)
        img = self._items.get(key)
        if img is None:
            img = _make_sprite(rq, color, style)
            self._items[key] = img
            if len(self._items) > self.max_items:
                self._items.popitem(last=False)
        else:
            self._items.move_to_end(key)
        return img

    def draw(self, canvas: skia.Canvas, x: float, y: float, radius: float, color: str, style: str = "glossy",
             alpha: float = 1.0) -> None:
        img = self.sprite(radius, color, style)
        half = img.width() / 2
        paint = None if alpha >= 1.0 else skia.Paint(Alphaf=max(0.0, alpha))
        canvas.drawImage(img, x - half, y - half, self._sampling, paint)


def _make_sprite(r: float, color: str, style: str) -> skia.Image:
    pad = 2 + (r * 0.8 if style == "glow" else 0)
    size = int(math.ceil(2 * (r + pad)))
    surf = skia.Surface(size, size)
    c = surf.getCanvas()
    c.clear(0x00000000)
    cx = cy = size / 2
    if style == "glossy":
        shader = skia.GradientShader.MakeRadial(
            skia.Point(cx - r * 0.35, cy - r * 0.4), r * 1.35,
            [argb(lighten(color, 0.55)), argb(color), argb(darken(color, 0.35))], [0.0, 0.45, 1.0],
        )
        c.drawCircle(cx, cy, r, skia.Paint(AntiAlias=True, Shader=shader))
        c.drawCircle(cx - r * 0.32, cy - r * 0.36, r * 0.22, skia.Paint(AntiAlias=True, Color=argb("#FFFFFF", 0.55)))
    elif style == "flat":
        c.drawCircle(cx, cy, r, skia.Paint(AntiAlias=True, Color=argb(color)))
        c.drawCircle(cx, cy, r - max(0.75, r * 0.08), skia.Paint(
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, r * 0.12),
            Color=argb(lighten(color, 0.3), 0.8)))
    elif style == "bubble":
        shader = skia.GradientShader.MakeRadial(
            skia.Point(cx, cy), r, [argb(color, 0.06), argb(color, 0.18), argb(lighten(color, 0.4), 0.75)],
            [0.0, 0.75, 1.0],
        )
        c.drawCircle(cx, cy, r, skia.Paint(AntiAlias=True, Shader=shader))
        c.drawCircle(cx, cy, r - 0.5, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                                                  StrokeWidth=max(1.0, r * 0.06), Color=argb("#FFFFFF", 0.5)))
        c.drawOval(skia.Rect.MakeXYWH(cx - r * 0.55, cy - r * 0.62, r * 0.45, r * 0.28),
                   skia.Paint(AntiAlias=True, Color=argb("#FFFFFF", 0.7)))
    elif style == "jelly":
        shader = skia.GradientShader.MakeRadial(
            skia.Point(cx - r * 0.2, cy - r * 0.25), r * 1.2,
            [argb(lighten(color, 0.35), 0.95), argb(color, 0.9), argb(darken(color, 0.2), 0.95)], [0.0, 0.6, 1.0],
        )
        c.drawCircle(cx, cy, r, skia.Paint(AntiAlias=True, Shader=shader))
        c.drawOval(skia.Rect.MakeXYWH(cx - r * 0.5, cy - r * 0.6, r * 0.6, r * 0.3),
                   skia.Paint(AntiAlias=True, Color=argb("#FFFFFF", 0.35)))
    elif style == "glow":
        shader = skia.GradientShader.MakeRadial(
            skia.Point(cx, cy), r + pad - 1, [argb(lighten(color, 0.6)), argb(color, 0.6), argb(color, 0.0)],
            [0.0, r / (r + pad), 1.0],
        )
        c.drawCircle(cx, cy, r + pad - 1, skia.Paint(AntiAlias=True, Shader=shader))
    else:
        raise ValueError(f"unknown sprite style {style!r}")
    return surf.makeImageSnapshot()


# ---------------------------------------------------------------- camera
@dataclass(frozen=True)
class Camera:
    """Maps world coordinates (y down) onto a pixel rectangle, preserving aspect ratio."""

    scale: float  # pixels per world unit
    ox: float  # pixel x of world x = 0
    oy: float  # pixel y of world y = 0

    @classmethod
    def fit(cls, world: tuple[float, float, float, float], rect: skia.Rect) -> Camera:
        """``world`` = (x0, y0, x1, y1) in world units, fitted and centred inside the pixel ``rect``."""
        x0, y0, x1, y1 = world
        s = min(rect.width() / (x1 - x0), rect.height() / (y1 - y0))
        ox = rect.centerX() - s * (x0 + x1) / 2
        oy = rect.centerY() - s * (y0 + y1) / 2
        return cls(s, ox, oy)

    def px(self, x: float, y: float) -> tuple[float, float]:
        return self.ox + x * self.scale, self.oy + y * self.scale

    def length(self, d: float) -> float:
        return d * self.scale


# ---------------------------------------------------------------- layout
@dataclass(frozen=True)
class Layout:
    """Where things go on screen.

    Portrait (Shorts): the top ~6% is covered by the search bar and the bottom ~18% by the title/channel overlay,
    and the right edge by the like/comment buttons, so the stage sits in the middle and text stays out of those
    areas. Landscape: a centred square stage with side panels for the hook and the counter.
    """

    stage: skia.Rect  # square area for the scene
    hook: skia.Rect  # question text
    hud: skia.Rect  # counter / timer / answer
    footer: skia.Rect | None  # series + episode (landscape only; Shorts show the title already)
    width: int
    height: int

    @classmethod
    def for_target(cls, target: RenderTarget) -> Layout:
        w, h = target.width, target.height
        if target.aspect == Aspect.PORTRAIT:
            side = 0.88 * w
            stage = skia.Rect.MakeXYWH((w - side) / 2, 0.50 * h - side / 2, side, side)
            hook = skia.Rect.MakeLTRB(0.07 * w, 0.075 * h, 0.93 * w, stage.top() - 0.02 * h)
            hud = skia.Rect.MakeLTRB(0.10 * w, stage.bottom() + 0.012 * h, 0.90 * w, 0.80 * h)
            return cls(stage, hook, hud, None, w, h)
        side = 0.88 * h
        stage = skia.Rect.MakeXYWH((w - side) / 2, (h - side) / 2, side, side)
        hook = skia.Rect.MakeLTRB(0.03 * w, 0.18 * h, stage.left() - 0.025 * w, 0.62 * h)
        hud = skia.Rect.MakeLTRB(stage.right() + 0.025 * w, 0.30 * h, 0.97 * w, 0.70 * h)
        footer = skia.Rect.MakeLTRB(0.03 * w, 0.82 * h, stage.left() - 0.025 * w, 0.95 * h)
        return cls(stage, hook, hud, footer, w, h)

    @property
    def unit(self) -> float:
        """A size unit (1% of the short side) for strokes and fonts, so layouts scale with resolution."""
        return min(self.width, self.height) / 100


# ---------------------------------------------------------------- text
_FONT_CANDIDATES = ("Fredoka", "Nunito", "Baloo 2", "Arial Rounded MT Bold", "Arial Rounded MT", "Segoe UI",
                    "Arial")


@lru_cache(maxsize=8)
def typeface(bold: bool = True, font_path: str | None = None) -> skia.Typeface:
    """Font for on-screen text: ``font_path`` (or Settings.font_path) if set, else the first installed candidate."""
    if font_path is None:
        try:
            from ytagent.config import get_settings

            fp = get_settings().font_path
            font_path = str(fp) if fp else None
        except Exception:  # settings unavailable in some test contexts
            font_path = None
    if font_path and Path(font_path).is_file():
        tf = skia.Typeface.MakeFromFile(font_path)
        if tf is not None:
            return tf
    style = skia.FontStyle(900, 5, skia.FontStyle.kUpright_Slant) if bold else skia.FontStyle.Normal()
    mgr = skia.FontMgr()
    for name in _FONT_CANDIDATES:
        tf = mgr.matchFamilyStyle(name, style)
        if tf is not None and tf.getFamilyName() == name:
            return tf
    return skia.Typeface.MakeDefault()


def text_width(text: str, size: float, bold: bool = True) -> float:
    return skia.Font(typeface(bold), size).measureText(text)


def wrap_lines(text: str, size: float, max_width: float, bold: bool = True) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if not cur or text_width(trial, size, bold) <= max_width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_text(canvas: skia.Canvas, text: str, cx: float, cy: float, size: float, color: str = "#FFFFFF", *,
              max_width: float | None = None, stroke: str | None = "#000000", stroke_frac: float = 0.12,
              alpha: float = 1.0, bold: bool = True, align: str = "center") -> float:
    """One line of text vertically centred on ``cy``; shrinks to ``max_width``. Returns the size used.

    A dark outline (``stroke``) keeps text readable on any background, which matters on bright palettes.
    """
    if max_width:
        w = text_width(text, size, bold)
        if w > max_width:
            size *= max_width / w
    font = skia.Font(typeface(bold), size)
    font.setEdging(skia.Font.Edging.kAntiAlias)
    w = font.measureText(text)
    x = cx - w / 2 if align == "center" else (cx - w if align == "right" else cx)
    m = font.getMetrics()
    y = cy - (m.fAscent + m.fDescent) / 2
    blob = skia.TextBlob.MakeFromString(text, font)
    if stroke:
        canvas.drawTextBlob(blob, x, y, skia.Paint(
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=size * stroke_frac,
            StrokeJoin=skia.Paint.kRound_Join, Color=argb(stroke, 0.85 * alpha)))
    canvas.drawTextBlob(blob, x, y, skia.Paint(AntiAlias=True, Color=argb(color, alpha)))
    return size


def draw_text_block(canvas: skia.Canvas, text: str, rect: skia.Rect, size: float, color: str = "#FFFFFF", *,
                    max_lines: int = 3, line_gap: float = 1.15, **kw) -> float:
    """Word-wrapped, centred text that fits ``rect`` (shrinks until it does). Returns the size used."""
    while size > 8:
        lines = wrap_lines(text, size, rect.width(), kw.get("bold", True))
        total = len(lines) * size * line_gap
        if len(lines) <= max_lines and total <= rect.height():
            break
        size *= 0.92
    lines = wrap_lines(text, size, rect.width(), kw.get("bold", True))
    y0 = rect.centerY() - (len(lines) - 1) * size * line_gap / 2
    for i, line in enumerate(lines):
        draw_text(canvas, line, rect.centerX(), y0 + i * size * line_gap, size, color, max_width=rect.width(), **kw)
    return size


def ease_out_back(t: float) -> float:
    """0..1 -> 0..1 with a small overshoot: a friendly 'pop in' for text and counters."""
    t = min(1.0, max(0.0, t))
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2


def ease_in_out(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)
