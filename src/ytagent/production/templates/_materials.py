"""Shared helpers for the material templates (kinetic sand, slime, squishy, oddly satisfying).

Performance note (measured on the target machine): in this Skia build every *blended* pixel (gradients, alpha,
image draws) costs ~100-190 ns, so a full-screen gradient costs ~200 ms, while opaque solid fills are nearly free.
The templates therefore:

* paint the background, the hook text and other static things ONCE into numpy layers (:class:`Backdrop`) and
  copy them into the frame buffer each frame (~0.5 ms);
* draw moving objects in a clean cel-shaded style: opaque solid fills, clipped solid highlight/shadow shapes;
* draw numerous small things as cached sprites or point batches.

Simulation timing (:func:`run_scene`): the physics advances in fixed steps of ``1 / PHYSICS_HZ``; frame ``f`` is
drawn after step ``f * PHYSICS_HZ // fps``; once the last frame is drawn the physics keeps stepping to
``round(duration * PHYSICS_HZ)`` so events and outcome never depend on the render target.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import skia
from pydantic import BaseModel, ValidationError

from ytagent.production import draw
from ytagent.production.base import NOTE, PHYSICS_HZ, SPARKLE, VOICE, AudioEvent
from ytagent.production.frames import FrameSink
from ytagent.production.spec import Palette, RenderTarget, SceneSpec

WORLD = (-1.0, -1.0, 1.0, 1.0)  # world box mapped onto the square stage (y down)
DT = 1.0 / PHYSICS_HZ
HOOK_SOUND_T = 0.1  # a soft sparkle as the hook pops in
HOOK_VOICE_T = 0.3  # the hook question is spoken here when the voice layer is on

# ---------------------------------------------------------------- words
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def number_word(n: int) -> str:
    """American English number words for counting aloud (0..9999)."""
    n = int(n)
    if n < 0:
        return "minus " + number_word(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + (f"-{_ONES[o]}" if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" + (f" {number_word(r)}" if r else "")
    th, r = divmod(n, 1000)
    return f"{number_word(th)} thousand" + (f" {number_word(r)}" if r else "")


def plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def paced_count(requested: int, duration_s: float, *, every_s: float = 2.5, most: int = 20) -> int:
    """How many actions (squeezes, squishes, slices) a scene of ``duration_s`` gets: at least ``requested``, and
    enough that one lands about every ``every_s`` seconds at any length (a long Short never crawls)."""
    paced = round((duration_s - 6.0) / every_s)
    return int(max(requested, min(paced, max(most, requested))))


def count_step(interval_s: float, *, min_gap_s: float = 1.7) -> int:
    """A friendly counting step (1, 2, 5, 10, 25, 50 ...) so spoken milestones come at most every ``min_gap_s``
    when one item arrives every ``interval_s`` seconds."""
    for step in (1, 2, 5, 10, 25, 50, 100, 250, 500):
        if step * interval_s >= min_gap_s:
            return step
    return 1000


# ---------------------------------------------------------------- params
def build_params(model: type[BaseModel], sampled: dict[str, Any], hints: dict[str, Any] | None) -> BaseModel:
    """``sampled`` overridden by every hint that is a known field and keeps the params valid."""
    values = dict(sampled)
    for key, val in (hints or {}).items():
        if key not in model.model_fields:
            continue
        trial = {**values, key: val}
        try:
            model.model_validate(trial)
        except ValidationError:
            continue
        values = trial
    return model.model_validate(values)


def count_bucket(n: int, edges: Sequence[int]) -> int:
    """Coarse bucket index of ``n`` (a viewer notices 6 vs 20 slices, not 11 vs 12)."""
    return sum(1 for e in edges if n > e)


# ---------------------------------------------------------------- timeline
@dataclass(frozen=True)
class Arc:
    """The satisfying arc of a scene, relative to its duration (any 0.5-1800 s works)."""

    duration: float
    start: float  # hook shown, action begins (at once: the first second decides whether a viewer stays)
    climax: float  # the big moment, a short fixed lead before the reveal
    reveal: float  # answer card + voice, until the end (3 s in every Short)

    @classmethod
    def for_duration(cls, d: float) -> Arc:
        reveal_len = min(3.0, max(min(2.0, 0.2 * d), 0.1 * d))
        reveal = d - reveal_len
        start = min(0.3, 0.1 * d)
        # anchored to the reveal, not to a fraction of the duration: the build-up fills the whole video and
        # nothing goes still before the payoff
        climax = max(start + 0.05 * d, reveal - min(2.5, 0.1 * d))
        return cls(d, start, climax, reveal)

    @property
    def answer_voice_t(self) -> float:
        return min(self.duration - 0.05, self.reveal + min(0.25, 0.05 * self.duration))


def total_steps(duration_s: float) -> int:
    return round(duration_s * PHYSICS_HZ)


def run_scene(spec: SceneSpec, target: RenderTarget, out: FrameSink, step: Callable[[int], None],
              draw_frame: Callable[[skia.Canvas, float], None]) -> dict[str, Any]:
    """Drive the fixed-step physics and draw ``target.frames_for(duration)`` frames. Returns timing stats."""
    n_frames = target.frames_for(spec.duration_s)
    total = total_steps(spec.duration_s)
    k = 0
    sim_s = draw_s = 0.0
    for f in range(n_frames):
        goal = min(total, f * PHYSICS_HZ // target.fps)
        t0 = time.perf_counter()
        while k < goal:
            step(k)
            k += 1
        t1 = time.perf_counter()
        draw_frame(out.canvas(), k * DT)
        out.emit()
        sim_s += t1 - t0
        draw_s += time.perf_counter() - t1
    t0 = time.perf_counter()
    while k < total:
        step(k)
        k += 1
    sim_s += time.perf_counter() - t0
    return {"frames": n_frames, "physics_steps": total, "sim_seconds": round(sim_s, 3),
            "draw_seconds": round(draw_s, 3)}


# ---------------------------------------------------------------- sounds
class SoundLog:
    """Collects AudioEvents with musical rate limits and well-spaced voice lines."""

    def __init__(self, arc: Arc, *, max_notes_per_s: int = 12, voice_gap: float = 1.2,
                 spec: SceneSpec | None = None):
        self.arc = arc
        self.max_notes = max_notes_per_s
        self.voice_gap = voice_gap
        self.events: list[AudioEvent] = []
        self._notes: list[AudioEvent] = []
        self._voice_free = -1e9
        self._counting: bool | None = None  # None: no count spoken yet; False: stopped (see count)
        if spec is not None and spec.hook is not None and spec.hook.question.strip():
            self.add(HOOK_SOUND_T, SPARKLE, 0.35, 0.0)  # the hook pops in with a soft sparkle
            if spec.learning.count_aloud or spec.learning.name_colors:
                self.say(HOOK_VOICE_T, spec.hook.question)  # read aloud: many viewers cannot read yet

    def add(self, t: float, kind: str, velocity: float = 0.7, pan: float = 0.0, pitch: int | None = None,
            **data: Any) -> None:
        if kind == NOTE:
            self.note(t, velocity, pan, pitch)
            return
        self.events.append(AudioEvent(round(t, 5), kind, velocity, pan, pitch, dict(data)))

    def note(self, t: float, velocity: float = 0.7, pan: float = 0.0, pitch: int | None = None) -> bool:
        """A melodic hit; beyond ``max_notes_per_s`` it is merged into the previous note (louder, not denser)."""
        recent = [e for e in self._notes[-self.max_notes:] if e.t > t - 1.0]
        if len(recent) >= self.max_notes:
            last = self._notes[-1]
            last.velocity = min(1.0, max(last.velocity, velocity) + 0.03)
            return False
        e = AudioEvent(round(t, 5), NOTE, velocity, pan, pitch)
        self._notes.append(e)
        self.events.append(e)
        return True

    def say(self, t: float, text: str, *, final: bool = False) -> bool:
        """A spoken line, once the previous one has had time to finish (at least ``voice_gap``, longer for long
        lines); only the final answer may follow the reveal cutoff."""
        if t < self._voice_free:
            return False
        if not final and t > self.arc.answer_voice_t - self.voice_gap:
            return False
        self._voice_free = t + max(self.voice_gap, 0.32 * len(text.split()) + 0.6)
        self.events.append(AudioEvent(round(t, 5), VOICE, 0.9, 0.0, None, {"say": text}))
        return True

    def free_at(self, t: float) -> float:
        """The first time from ``t`` on when a new line can start (after the line being spoken)."""
        return max(t, self._voice_free)

    def count(self, t: float, n: int) -> bool:
        """Say a counting milestone. Once counting has started, it stops for good at the first milestone that
        cannot be spoken, so children never hear a sequence that skips a step ("one, three, five")."""
        if self._counting is False:
            return False
        spoken = self.say(t, number_word(n))
        if spoken:
            self._counting = True
        elif self._counting:
            self._counting = False
        return spoken

    def sorted_events(self) -> list[AudioEvent]:
        return sorted(self.events, key=lambda e: e.t)


def first_counted(spec: SceneSpec, sounds: SoundLog, t: float, latest: float) -> float:
    """When the first counted action may peak: ``t``, or just after the spoken hook while counting aloud, so the
    count starts at "one" (never later than ``latest``)."""
    free = sounds.free_at(t)
    if not spec.learning.count_aloud or free <= t:
        return t
    return max(t, min(free + 0.1, latest))


def pan_of(x: float) -> float:
    return max(-1.0, min(1.0, x * 0.8))


# ---------------------------------------------------------------- geometry
def smooth_path(pts: np.ndarray, closed: bool = True) -> skia.Path:
    """Catmull-Rom spline through ``pts`` (N, 2) as cubic Beziers."""
    path = skia.Path()
    n = len(pts)
    if n < 3:
        return path
    p = np.asarray(pts, dtype=np.float64)
    prev = np.roll(p, 1, axis=0)
    nxt = np.roll(p, -1, axis=0)
    nxt2 = np.roll(p, -2, axis=0)
    c1 = p + (nxt - prev) / 6.0
    c2 = nxt - (nxt2 - p) / 6.0
    path.moveTo(float(p[0, 0]), float(p[0, 1]))
    last = n if closed else n - 1
    for i in range(last):
        j = (i + 1) % n
        path.cubicTo(float(c1[i, 0]), float(c1[i, 1]), float(c2[i, 0]), float(c2[i, 1]),
                     float(p[j, 0]), float(p[j, 1]))
    if closed:
        path.close()
    return path


def poly_path(pts: np.ndarray, closed: bool = True) -> skia.Path:
    path = skia.Path()
    if len(pts) == 0:
        return path
    path.addPoly([skia.Point(float(x), float(y)) for x, y in pts], closed)
    return path


def to_px(cam: draw.Camera, pts: np.ndarray) -> np.ndarray:
    return np.column_stack([cam.ox + pts[:, 0] * cam.scale, cam.oy + pts[:, 1] * cam.scale])


def clip_poly_x(poly: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Sutherland-Hodgman clip of a polygon to ``lo <= x <= hi``."""
    out = np.asarray(poly, dtype=np.float64)
    for bound, keep_le in ((hi, True), (lo, False)):
        if len(out) == 0:
            break
        res = []
        n = len(out)
        for i in range(n):
            a, b = out[i], out[(i + 1) % n]
            ina = a[0] <= bound if keep_le else a[0] >= bound
            inb = b[0] <= bound if keep_le else b[0] >= bound
            if ina:
                res.append(a)
            if ina != inb:
                f = (bound - a[0]) / (b[0] - a[0])
                res.append(np.array([bound, a[1] + f * (b[1] - a[1])]))
        out = np.array(res) if res else np.zeros((0, 2))
    return out


def clip_poly_y(poly: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Clip to ``lo <= y <= hi`` (swap axes, clip in x, swap back)."""
    if len(poly) == 0:
        return np.zeros((0, 2))
    flipped = clip_poly_x(np.asarray(poly)[:, ::-1], lo, hi)
    return flipped[:, ::-1] if len(flipped) else flipped


def points_in_polygon(x: np.ndarray, y: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorised even-odd point-in-polygon test."""
    px, py = poly[:, 0], poly[:, 1]
    qx, qy = np.roll(px, -1), np.roll(py, -1)
    xs, ys = x[:, None], y[:, None]
    cond = (py > ys) != (qy > ys)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = px + (ys - py) * (qx - px) / (qy - py)
    return (cond & (xs < xint)).sum(axis=1) % 2 == 1


def polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def rotate_about(pts: np.ndarray, pivot: tuple[float, float], angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    d = np.asarray(pts, dtype=np.float64) - pivot
    return np.column_stack([pivot[0] + c * d[:, 0] - s * d[:, 1], pivot[1] + s * d[:, 0] + c * d[:, 1]])


def all_finite(*arrays: np.ndarray) -> bool:
    return all(bool(np.all(np.isfinite(a))) for a in arrays)


# ---------------------------------------------------------------- colours / paints
def solid(color: str, alpha: float = 1.0) -> skia.Paint:
    return skia.Paint(AntiAlias=True, Color=draw.argb(color, alpha))


def stroke(color: str, width: float, alpha: float = 1.0, cap: str = "round") -> skia.Paint:
    caps = {"round": skia.Paint.kRound_Cap, "butt": skia.Paint.kButt_Cap, "square": skia.Paint.kSquare_Cap}
    return skia.Paint(AntiAlias=True, Color=draw.argb(color, alpha), Style=skia.Paint.kStroke_Style,
                      StrokeWidth=width, StrokeCap=caps[cap], StrokeJoin=skia.Paint.kRound_Join)


def is_light(color: str) -> bool:
    return draw.relative_luminance(color) > 0.35


def text_stroke(palette: Palette) -> str:
    """Outline colour that keeps ``palette.text`` readable on the palette background."""
    return "#FFFFFF" if not is_light(palette.text) else draw.darken(palette.background[-1], 0.55)


def card_color(palette: Palette) -> str:
    bg = palette.background[-1]
    return draw.mix(bg, "#FFFFFF", 0.65) if is_light(bg) else draw.mix(bg, "#FFFFFF", 0.13)


def floor_color(palette: Palette) -> str:
    """A table/shelf colour that sits well on the palette background."""
    bg = palette.background[-1]
    return draw.mix(bg, "#FFFFFF", 0.35) if is_light(bg) else draw.mix(bg, "#FFFFFF", 0.10)


def soften(color: str, t: float = 0.12) -> str:
    return draw.mix(color, "#FFFFFF", t)


def answer_colors(color: str) -> tuple[str, str]:
    """(fill, outline) for big answer text drawn in the answer colour."""
    return color, ("#FFFFFF" if draw.relative_luminance(color) < 0.12 else "#2A2238")


# ---------------------------------------------------------------- backdrop
class Backdrop:
    """Static numpy layers (background, footer, optionally the hook) copied into each frame.

    ``plain`` has no hook text (used while the hook pops in and during the reveal), ``hooked`` has it baked.
    ``bake`` draws something permanent (e.g. settled sand crumbs) into both layers.
    """

    def __init__(self, target: RenderTarget, palette: Palette):
        self.plain = np.zeros((target.height, target.width, 4), dtype=np.uint8)
        self._plain_surface = skia.Surface(self.plain)
        draw.paint_background(self._plain_surface.getCanvas(), palette, target.width, target.height)
        self.hooked = self.plain.copy()
        self._hooked_surface = skia.Surface(self.hooked)

    def bake(self, fn: Callable[[skia.Canvas], None], *, hooked_only: bool = False) -> None:
        surfaces = (self._hooked_surface,) if hooked_only else (self._plain_surface, self._hooked_surface)
        for s in surfaces:
            fn(s.getCanvas())
            s.flushAndSubmit()

    def blit(self, out: FrameSink, hooked: bool) -> None:
        np.copyto(out.array, self.hooked if hooked else self.plain)


# ---------------------------------------------------------------- overlay
@dataclass
class _Confetto:
    x: float
    y0: float
    speed: float
    sway: float
    phase: float
    spin: float
    size: float
    color: str


class Overlay:
    """Hook question, counter, answer reveal and (landscape) series footer, styled per palette."""

    HOOK_POP = 0.5  # seconds

    def __init__(self, spec: SceneSpec, target: RenderTarget, layout: draw.Layout, cam: draw.Camera, arc: Arc,
                 backdrop: Backdrop, rng: random.Random):
        self.spec, self.target, self.layout, self.cam, self.arc = spec, target, layout, cam, arc
        self.backdrop = backdrop
        pal = spec.palette
        self.text = pal.text
        self.outline = text_stroke(pal)
        self.card = card_color(pal)
        self.unit = layout.unit
        self.hook_size = self.unit * (8.2 if target.aspect.value == "portrait" else 6.0)
        self.confetti = [
            _Confetto(rng.uniform(-0.95, 0.95), rng.uniform(-1.45, -1.0), rng.uniform(0.35, 0.65),
                      rng.uniform(0.02, 0.07), rng.uniform(0, 6.28), rng.uniform(4, 9), rng.uniform(0.018, 0.03),
                      pal.colors[i % len(pal.colors)])
            for i in range(44)
        ]
        if layout.footer is not None and spec.series:
            label = spec.series + (f" #{spec.episode}" if spec.episode is not None else "")
            backdrop.bake(lambda c: draw.draw_text_block(
                c, label, layout.footer, self.unit * 5.0, self.text, max_lines=2, stroke=self.outline))
        if spec.hook:
            backdrop.bake(lambda c: self._hook_text(c, 1.0), hooked_only=True)

    # -- hook
    def _hook_text(self, c: skia.Canvas, scale: float) -> None:
        r = self.layout.hook
        c.save()
        c.translate(r.centerX(), r.centerY())
        c.scale(scale, scale)
        c.translate(-r.centerX(), -r.centerY())
        draw.draw_text_block(c, self.spec.hook.question, r, self.hook_size, self.text, max_lines=3,
                             stroke=self.outline, stroke_frac=0.14)
        c.restore()

    def begin(self, out: FrameSink, t: float) -> None:
        """Copy the static layers; pick the one with the hook baked in when it is fully shown."""
        hooked = self.spec.hook is not None and self.HOOK_POP <= t < self.arc.reveal
        self.backdrop.blit(out, hooked)

    def draw_hook(self, c: skia.Canvas, t: float) -> None:
        """The pop-in (first ``HOOK_POP`` s) and the fade-out at the reveal; otherwise it is baked."""
        if not self.spec.hook:
            return
        if t < self.HOOK_POP:
            self._hook_text(c, 0.55 + 0.45 * draw.ease_out_back(t / self.HOOK_POP))
        elif t >= self.arc.reveal:
            k = (t - self.arc.reveal) / 0.3
            if k < 1.0:
                self._hook_text(c, 1.0 - 0.6 * draw.ease_in_out(k))

    # -- counter
    def draw_counter(self, c: skia.Canvas, t: float, label: str, value: int, changed_t: float) -> None:
        if not self.spec.learning.show_counter:
            return
        r = self.layout.hud
        bump = 1.0 + 0.22 * max(0.0, 1.0 - (t - changed_t) / 0.25) if changed_t <= t else 1.0
        size = min(r.height() * 0.62, self.unit * 7.5)
        text = f"{label} {value}" if label else str(value)
        tw = draw.text_width(text, size)
        w = min(r.width(), tw + size * 1.4)
        h = min(r.height(), size * 1.45)
        cx = r.centerX()
        cy = r.top() + h / 2 + (r.height() - h) * (0.5 if self.target.aspect.value == "portrait" else 0.2)
        c.save()
        c.translate(cx, cy)
        c.scale(bump, bump)
        c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-w / 2, -h / 2, w, h), h / 2, h / 2),
                    solid(self.card))
        draw.draw_text(c, text, 0, 0, size, self.text, max_width=w - size * 0.6, stroke=None)
        c.restore()

    # -- reveal
    def draw_reveal(self, c: skia.Canvas, t: float, text: str, color: str | None = None,
                    swatch: str | None = None) -> None:
        """Celebratory answer card in the hook area plus falling confetti over the stage."""
        if t < self.arc.reveal:
            return
        k = (t - self.arc.reveal - 0.15) / 0.45
        if k <= 0:
            return
        self._confetti(c, t - self.arc.reveal)
        scale = 0.4 + 0.6 * draw.ease_out_back(k)
        r = self.layout.hook
        fill, outline = answer_colors(color) if color else (self.text, self.outline)
        size = min(self.unit * (11 if self.target.aspect.value == "portrait" else 8.0), r.height() * 0.45)
        pad = self.unit * 2.4
        sw = size * 0.85 if swatch else 0.0  # room for the colour swatch left of the text
        avail = r.width() - 2 * pad - sw
        one_line = avail / max(1.0, draw.text_width(text, size))
        if 0.7 <= one_line < 1.0:  # prefer one slightly smaller line over two
            size *= one_line
            sw = size * 0.85 if swatch else 0.0
            avail = r.width() - 2 * pad - sw
        lines = draw.wrap_lines(text, size, avail)
        while (len(lines) > 2 or max(draw.text_width(s, size) for s in lines) > avail) and size > 10:
            size *= 0.92
            sw = size * 0.85 if swatch else 0.0
            avail = r.width() - 2 * pad - sw
            lines = draw.wrap_lines(text, size, avail)
        line_h = size * 1.12
        tw = max(draw.text_width(s, size) for s in lines)
        card_w = min(r.width(), tw + sw + 2 * pad)
        card_h = min(r.height(), line_h * len(lines) + size * 0.7)
        c.save()
        c.translate(r.centerX(), r.centerY())
        c.scale(scale, scale)
        rect = skia.Rect.MakeXYWH(-card_w / 2, -card_h / 2, card_w, card_h)
        rad = min(card_h / 2, size * 0.6)
        c.drawRRect(skia.RRect.MakeRectXY(rect, rad, rad), solid(self.card))
        c.drawRRect(skia.RRect.MakeRectXY(rect, rad, rad), stroke(color or self.text, self.unit * 0.9))
        x_text = sw / 2
        if swatch:
            sr = size * 0.3
            sx = -card_w / 2 + pad + sr
            c.drawCircle(sx, 0, sr, solid(swatch))
            c.drawCircle(sx, 0, sr, stroke(outline, max(1.0, sr * 0.12)))
        y0 = -(len(lines) - 1) * line_h / 2
        for i, line in enumerate(lines):
            draw.draw_text(c, line, x_text, y0 + i * line_h, size, fill, stroke=outline, stroke_frac=0.12,
                           max_width=avail)
        c.restore()

    def _confetti(self, c: skia.Canvas, tau: float) -> None:
        cam = self.cam
        for p in self.confetti:
            y = p.y0 + p.speed * tau
            if y > 1.05:
                continue
            x = p.x + p.sway * math.sin(p.phase + 3.0 * tau)
            px, py = cam.px(x, y)
            s = cam.length(p.size)
            flip = abs(math.cos(p.phase + p.spin * tau))
            c.save()
            c.translate(px, py)
            c.rotate(math.degrees(p.phase + 0.8 * tau))
            c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-s / 2, -s * 0.3 * (0.25 + flip), s,
                                                                 s * 0.6 * (0.25 + flip)), s * 0.15, s * 0.15),
                        solid(p.color))
            c.restore()


def draw_balls(c: skia.Canvas, xs: np.ndarray, ys: np.ndarray, radius_px: float, colors: Sequence[str],
               color_idx: np.ndarray, *, shine: bool = True) -> None:
    """Glossy balls in pixel coordinates, one batched opaque path per colour and pass (~5x cheaper than separate
    anti-aliased circles or alpha sprites in this Skia build).

    Three passes per colour: a darker rim, a lighter body nudged up-left, a small white highlight.
    """
    if len(xs) == 0:
        return
    rp = float(radius_px)
    for ci in np.unique(color_idx):
        sel = color_idx == ci
        base = colors[int(ci)]
        px, py = xs[sel], ys[sel]
        passes = [(0.0, 0.0, rp, draw.darken(base, 0.22)),
                  (-0.12 * rp, -0.14 * rp, 0.81 * rp, base)]
        if shine:
            passes.append((-0.36 * rp, -0.4 * rp, 0.25 * rp, draw.mix(base, "#FFFFFF", 0.75)))
        for dx, dy, r, col in passes:
            if r < 0.4:
                continue
            path = skia.Path()
            for x, y in zip(px, py, strict=True):
                path.addCircle(float(x + dx), float(y + dy), r)
            c.drawPath(path, skia.Paint(AntiAlias=True, Color=draw.argb(col)))


def mat_color(palette: Palette) -> str:
    """A soft play-mat colour that sits well on the palette background."""
    bg = palette.background[-1]
    return draw.mix(bg, "#FFFFFF", 0.75) if is_light(bg) else draw.mix(bg, palette.accent, 0.32)


def paint_mat(c: skia.Canvas, cam: draw.Camera, palette: Palette, *, back: float, front: float,
              back_w: float, front_w: float) -> None:
    """A craft mat seen slightly from above (gentle perspective), drawn in world units."""
    mat = mat_color(palette)
    bg = palette.background[-1]
    lip = 0.045
    c.save()
    c.translate(cam.ox, cam.oy)
    c.scale(cam.scale, cam.scale)

    def quad(y0: float, w0: float, y1: float, w1: float) -> np.ndarray:
        return np.array([(-w0, y0), (w0, y0), (w1, y1), (-w1, y1)])

    c.drawPath(poly_path(quad(front + lip - 0.01, front_w + 0.005, front + lip + 0.035, front_w - 0.04)),
               solid(draw.mix(bg, "#000000", 0.25)))
    lip_rect = skia.Rect.MakeLTRB(-front_w, front - 0.01, front_w, front + lip)
    c.drawRRect(skia.RRect.MakeRectXY(lip_rect, 0.02, 0.02), solid(draw.darken(mat, 0.16)))
    c.drawPath(poly_path(quad(back, back_w, front, front_w)), solid(mat))
    grid = stroke(draw.darken(mat, 0.06), 0.004)
    for k in range(1, 10):  # a grid converging into the distance
        f = -1 + 2 * k / 10
        c.drawLine(f * back_w, back + 0.01, f * front_w, front - 0.01, grid)
    for j in range(1, 5):
        g = (j / 5) ** 1.3
        y = back + (front - back) * g
        w = back_w + (front_w - back_w) * g - 0.02
        c.drawLine(-w, y, w, y, grid)
    c.drawLine(-front_w + 0.02, front - 0.006, front_w - 0.02, front - 0.006,
               stroke(draw.lighten(mat, 0.35), 0.008))
    c.restore()


def sparkle_star(c: skia.Canvas, x: float, y: float, r: float, color: str) -> None:
    """A small four-point twinkle star (opaque, cheap)."""
    if r <= 0:
        return
    path = skia.Path()
    k = r * 0.28
    path.moveTo(x, y - r)
    path.quadTo(x + k, y - k, x + r, y)
    path.quadTo(x + k, y + k, x, y + r)
    path.quadTo(x - k, y + k, x - r, y)
    path.quadTo(x - k, y - k, x, y - r)
    path.close()
    c.drawPath(path, solid(color))


def outcome_answer(kind: str, texts: dict[str, str], default: str) -> str:
    """The answer line for the hook kind (``texts`` maps hook kinds to honest answer lines)."""
    return texts.get(kind, default)


def hook_kind(spec: SceneSpec) -> str:
    return spec.hook.answer_kind if spec.hook else "none"
