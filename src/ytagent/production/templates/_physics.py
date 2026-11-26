"""Shared machinery for the physics templates (ball_multiply, circle_escape, growing_ball, bubble_pop).

* :class:`Container`  - circle / rounded regular polygon jar as a signed distance field (vectorised, may spin)
* :func:`bounce_in`   - reflect balls off a container wall (numpy, many balls at once)
* :class:`Sparkles` / :class:`Fragments` / :class:`Ripples` - visual effects with *analytic* motion, so they look
  the same at any frame rate and never feed back into the simulation
* :class:`AudioLog`   - audio events with rate limiting (musical density) and well-spaced voice lines
* :class:`Stage`      - per-render drawing context: layout, camera, cached background, fast premultiplied canvas,
  sprite drawing, hook / counter / tally / reveal / footer overlays
* :class:`SimBase`    - fixed-step simulation clock (``PHYSICS_HZ``) that a frame loop advances to frame times

Simulations live in world units (the jar is about 1 unit in radius, y points down). Everything a viewer hears or that
decides the outcome happens inside ``SimBase.step``; drawing only reads state, so portrait, landscape and preview
renders of one spec give identical outcomes, events and glitches.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import skia

from ytagent.production import draw
from ytagent.production.base import (
    NOTE,
    PHYSICS_HZ,
    SPARKLE,
    VOICE,
    AudioEvent,
    RenderResult,
)
from ytagent.production.frames import FrameSink
from ytagent.production.palettes import light_background
from ytagent.production.spec import Aspect, Palette, RenderTarget, SceneSpec

DT = 1.0 / PHYSICS_HZ
TAU = 2 * math.pi


# ---------------------------------------------------------------- pacing
#: The climax (blast, escape, fill) lands this long before the reveal at most: its aftermath (pops, sparkles,
#: "Full!") fills the gap, so a video never goes quiet and still just before the payoff, at any length.
MAX_CLIMAX_LEAD_S = 2.5
HOOK_SOUND_T = 0.1  # a soft sparkle as the hook pops in (the first second decides whether viewers stay)
HOOK_VOICE_T = 0.3  # the hook question is spoken here when the voice layer is on (many viewers cannot read)


@dataclass(frozen=True)
class Pacing:
    """Where the arc of a video sits in time: hook, climax, reveal. Scales with any duration.

    The reveal card lasts 3 s in every Short (20 s and longer; shorter previews scale it down) and the climax is
    anchored to the reveal, not to a fraction of the duration, so the build-up stretches over the whole video.
    """

    duration: float
    climax: float  # the blast / escape / fill should land here
    reveal: float  # answer card from here to the end

    @classmethod
    def for_duration(cls, duration: float) -> Pacing:
        reveal_len = min(3.0, max(0.6, 0.065 * duration, 0.15 * duration - 1.5), 0.3 * duration)
        reveal = duration - reveal_len
        climax = reveal - min(MAX_CLIMAX_LEAD_S, 0.12 * duration)
        return cls(duration, max(0.2 * duration, climax), reveal)


# ---------------------------------------------------------------- words
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    """American English number words for 0..999,999 ("one hundred twenty-eight")."""
    if n < 0:
        return "minus " + number_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + (f"-{_ONES[o]}" if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" + (f" {number_words(r)}" if r else "")
    th, r = divmod(n, 1000)
    return f"{number_words(th)} thousand" + (f" {number_words(r)}" if r else "")


def color_title(name: str) -> str:
    return name[:1].upper() + name[1:]


def join_names(names: Sequence[str]) -> str:
    """"red", "red and blue", "red, blue and green"."""
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


# ---------------------------------------------------------------- container
SHAPE_SIDES = {"circle": 0, "hexagon": 6, "rounded_square": 4, "octagon": 8}


class Container:
    """A jar: circle or rounded regular polygon centred on the origin, optionally spinning.

    ``extent`` is the farthest wall point from the centre; ``inradius`` the nearest (what a ball can fill).
    ``sdf`` gives the signed distance to the wall (negative inside) and the outward wall normal.
    """

    def __init__(self, shape: str, extent: float = 1.0, *, omega: float = 0.0, angle0: float = math.pi / 2):
        if shape not in SHAPE_SIDES:
            raise ValueError(f"unknown container shape {shape!r}")
        self.shape = shape
        self.n = SHAPE_SIDES[shape]
        self.omega = omega if self.n else 0.0
        self.angle0 = angle0
        self.extent = extent
        if self.n == 0:
            self.apothem, self.rho = extent, 0.0
        else:
            round_frac = 0.28 if self.n == 4 else 0.12
            # extent = (a - rho) / cos(pi/n) + rho with rho = round_frac * a
            k = (1 - round_frac) / math.cos(math.pi / self.n) + round_frac
            self.apothem = extent / k
            self.rho = round_frac * self.apothem

    @property
    def inradius(self) -> float:
        return self.apothem

    def angle(self, t: float) -> float:
        return self.angle0 + self.omega * t

    def sdf(self, x: np.ndarray, y: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.n == 0:
            d = np.hypot(x, y)
            safe = np.where(d > 1e-12, d, 1.0)
            return d - self.apothem, np.where(d > 1e-12, x / safe, 1.0), np.where(d > 1e-12, y / safe, 0.0)
        ang = self.angle(t)
        ca, sa = math.cos(ang), math.sin(ang)
        lx, ly = ca * x + sa * y, -sa * x + ca * y  # into the polygon's frame
        sector = TAU / self.n
        phi0 = np.round(np.arctan2(ly, lx) / sector) * sector  # normal of the nearest edge
        cp, sp = np.cos(phi0), np.sin(phi0)
        qx, qy = cp * lx + sp * ly, -sp * lx + cp * ly
        a = self.apothem - self.rho
        h = a * math.tan(math.pi / self.n)
        dx, dy = qx - a, qy - np.clip(qy, -h, h)
        corner = (dx > 0) & (np.abs(qy) > h)
        dc = np.hypot(dx, dy)
        dcs = np.where(dc > 1e-12, dc, 1.0)
        d = np.where(corner, dc, dx) - self.rho
        nqx, nqy = np.where(corner, dx / dcs, 1.0), np.where(corner, dy / dcs, 0.0)
        # back to the world frame: rotate by phi0 + ang
        c2, s2 = np.cos(phi0 + ang), np.sin(phi0 + ang)
        return d, c2 * nqx - s2 * nqy, s2 * nqx + c2 * nqy

    def wall_velocity(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return -self.omega * y, self.omega * x

    def outline(self, t: float, offset: float = 0.0, per_corner: int = 10, circle_points: int = 160) -> np.ndarray:
        """Closed outline (k, 2) of the wall pushed outwards by ``offset``."""
        if self.n == 0:
            th = np.linspace(0, TAU, circle_points, endpoint=False)
            r = self.apothem + offset
            return np.stack([r * np.cos(th), r * np.sin(th)], 1)
        ang = self.angle(t)
        sector = TAU / self.n
        a = self.apothem - self.rho
        rv = a / math.cos(math.pi / self.n)
        rr = self.rho + offset
        pts = []
        for k in range(self.n):
            va = ang + (k + 0.5) * sector
            vx, vy = rv * math.cos(va), rv * math.sin(va)
            for j in range(per_corner + 1):
                phi = ang + k * sector + sector * j / per_corner
                pts.append((vx + rr * math.cos(phi), vy + rr * math.sin(phi)))
        return np.array(pts)


def resample_closed(points: np.ndarray, k: int) -> np.ndarray:
    """``k + 1`` points evenly spaced by arc length around a closed outline (first point repeated at the end)."""
    p = np.vstack([points, points[:1]])
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    u = np.linspace(0, s[-1], k + 1)
    return np.stack([np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])], 1)


def bounce_in(cont: Container, t: float, x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray,
              r: np.ndarray | float, active: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep balls inside ``cont``: push penetrating balls back and reflect them (elastic, moving wall aware).

    Arrays are modified in place. Returns (indices that hit while moving outwards, their normal impact speed,
    how many balls were found deeper than 2.5 radii inside the wall: tunnelling, a glitch).
    """
    d, nx, ny = cont.sdf(x, y, t)
    pen = d + r
    hit = pen > 0
    if active is not None:
        hit &= active
    idx = np.flatnonzero(hit)
    if idx.size == 0:
        return idx, np.zeros(0), 0
    deep = int((pen[idx] > 2.5 * (r[idx] if isinstance(r, np.ndarray) else r)).sum())
    nxi, nyi, pi = nx[idx], ny[idx], pen[idx]
    x[idx] -= pi * nxi
    y[idx] -= pi * nyi
    wx, wy = cont.wall_velocity(x[idx], y[idx])
    rvx, rvy = vx[idx] - wx, vy[idx] - wy
    vn = rvx * nxi + rvy * nyi
    out = vn > 0
    j = np.where(out, 2 * vn, 0.0)
    vx[idx] = rvx - j * nxi + wx
    vy[idx] = rvy - j * nyi + wy
    return idx[out], vn[out], deep


def set_speed(vx: np.ndarray, vy: np.ndarray, idx: np.ndarray, speed: float | np.ndarray) -> None:
    """Rescale velocities at ``idx`` to ``speed`` (constant-energy bouncing looks calm and even)."""
    s = np.hypot(vx[idx], vy[idx])
    s = np.where(s > 1e-9, s, 1.0)
    vx[idx] *= speed / s
    vy[idx] *= speed / s


def rotate(vx: float, vy: float, ang: float) -> tuple[float, float]:
    c, s = math.cos(ang), math.sin(ang)
    return c * vx - s * vy, s * vx + c * vy


# ---------------------------------------------------------------- audio
class AudioLog:
    """Collects audio events in time order, keeping dense sounds musical and voice lines well spaced."""

    def __init__(self, note_rate: float = 12.0, voice_gap: float = 1.2):
        self.events: list[AudioEvent] = []
        self.note_gap = 1.0 / note_rate
        self.voice_gap = voice_gap
        self._last: dict[str, AudioEvent] = {}
        self._voice_free = -1e9
        self._counting: bool | None = None  # None: no count spoken yet; False: stopped (see count)
        self.voice_cutoff = math.inf  # ordinary voice lines stop here so the answer is heard clearly
        self.end = math.inf  # no voice line starts this close to the end of the video (set by SimBase)

    def _add(self, ev: AudioEvent, min_gap: float) -> AudioEvent | None:
        prev = self._last.get(ev.kind)
        if prev is not None and ev.t - prev.t < min_gap:
            prev.velocity = min(1.0, max(prev.velocity, ev.velocity) + 0.02)  # merge: a slightly fuller hit
            return None
        self.events.append(ev)
        self._last[ev.kind] = ev
        return ev

    def note(self, t: float, velocity: float, pan: float = 0.0, **data) -> AudioEvent | None:
        return self._add(AudioEvent(t, NOTE, velocity, pan, None, dict(data)), self.note_gap)

    def sfx(self, t: float, kind: str, velocity: float = 0.6, pan: float = 0.0, *, min_gap: float = 0.08,
            pitch: int | None = None, **data) -> AudioEvent | None:
        return self._add(AudioEvent(t, kind, velocity, pan, pitch, dict(data)), min_gap)

    def voice_free(self, t: float) -> bool:
        return t >= self._voice_free and t < self.voice_cutoff

    def voice(self, t: float, text: str, *, force: bool = False) -> bool:
        """Say ``text`` at ``t``. Dropped if it would crowd the previous line, unless ``force`` (then delayed)."""
        if not force and not self.voice_free(t):
            return False
        t = max(t, self._voice_free) if force else t
        if t > self.end - 0.3:
            return False
        self.events.append(AudioEvent(t, VOICE, 0.9, 0.0, None, {"say": text}))
        self._voice_free = t + max(self.voice_gap, 0.32 * len(text.split()) + 0.6)
        return True

    def count(self, t: float, n: int) -> bool:
        """Say a counting milestone. Once counting has started, it stops for good at the first milestone that
        cannot be spoken in time, so children never hear a sequence that skips a step ("ten, twenty, forty");
        milestones before the first spoken one (e.g. during the hook line) are simply not counted aloud."""
        if self._counting is False:
            return False
        spoken = self.voice(t, number_words(n))
        if spoken:
            self._counting = True
        elif self._counting:
            self._counting = False
        return spoken

    def hook(self, spec: SceneSpec) -> None:
        """A soft sparkle as the hook question pops in and, with the voice layer on, the question read aloud."""
        if spec.hook is None or not spec.hook.question.strip():
            return
        self.sfx(HOOK_SOUND_T, SPARKLE, 0.35, 0.0, min_gap=0.0)
        if spec.learning.count_aloud or spec.learning.name_colors:
            self.voice(HOOK_VOICE_T, spec.hook.question)

    def sorted(self) -> list[AudioEvent]:
        return sorted(self.events, key=lambda e: e.t)


def pan_of(x: float, half_width: float = 1.0) -> float:
    return max(-1.0, min(1.0, 0.8 * x / half_width))


# ---------------------------------------------------------------- effects (analytic motion)
class Sparkles:
    """Glowing particles. Motion is analytic (drag + gravity) so any frame rate shows the same thing."""

    def __init__(self, rng: np.random.Generator, drag: float = 2.2, gravity: float = 0.35):
        self.rng = rng
        self.drag = drag
        self.gravity = gravity
        self._cols = ("x", "y", "vx", "vy", "t0", "life", "size", "color")
        self._data = {k: np.zeros(0) for k in self._cols}

    def burst(self, t: float, x: float, y: float, n: int, colors: Sequence[int], *, speed: tuple[float, float] = (
            0.3, 1.2), life: tuple[float, float] = (0.6, 1.3), size: tuple[float, float] = (0.008, 0.02),
              spread: float = TAU, direction: float = 0.0, radius: float = 0.0) -> None:
        rng = self.rng
        ang = direction + (rng.random(n) - 0.5) * spread
        sp = rng.uniform(*speed, n)
        off = rng.random(n) * radius
        new = {
            "x": x + off * np.cos(ang), "y": y + off * np.sin(ang), "vx": sp * np.cos(ang), "vy": sp * np.sin(ang),
            "t0": np.full(n, t), "life": rng.uniform(*life, n), "size": rng.uniform(*size, n),
            "color": np.asarray(colors, float)[rng.integers(0, len(colors), n)],
        }
        alive = self._data["t0"] + self._data["life"] > t
        self._data = {k: np.concatenate([self._data[k][alive], new[k]]) for k in self._cols}

    def ring(self, t: float, points: np.ndarray, colors: Sequence[int], per_point: int = 1, **kw) -> None:
        """A burst from every point of an outline (e.g. a jar that breaks), flying outwards."""
        for px, py in points:
            self.burst(t, float(px), float(py), per_point, colors, direction=math.atan2(py, px), spread=1.2, **kw)

    def state(self, t: float) -> tuple[np.ndarray, ...]:
        d = self._data
        tau = t - d["t0"]
        alive = (tau >= 0) & (tau < d["life"])
        if not alive.any():
            return (np.zeros(0),) * 5
        tau = tau[alive]
        k = self.drag
        f = (1 - np.exp(-k * tau)) / k
        x = d["x"][alive] + d["vx"][alive] * f
        y = d["y"][alive] + d["vy"][alive] * f + 0.5 * self.gravity * tau * tau
        u = tau / d["life"][alive]
        alpha = np.clip((1 - u) ** 1.4 * np.minimum(1.0, tau / 0.06), 0, 1)
        size = d["size"][alive] * (1 - 0.5 * u)
        return x, y, size, alpha, d["color"][alive]


@dataclass
class Piece:
    pts: np.ndarray  # (k, 2) polyline relative to its centre
    cx: float
    cy: float
    vx: float
    vy: float
    spin: float
    t0: float
    life: float
    color: str
    width: float  # world units


class Fragments:
    """Pieces of a broken wall or ring: stroked polylines that fly, spin, fall and fade."""

    def __init__(self, drag: float = 1.2, gravity: float = 1.6):
        self.pieces: list[Piece] = []
        self.drag = drag
        self.gravity = gravity

    def shatter(self, t: float, outline: np.ndarray, n: int, color: str, width: float, rng: np.random.Generator,
                *, speed: float = 0.9, life: float = 1.6, keep: Iterable[int] | None = None) -> None:
        """Cut a closed outline into ``n`` pieces flying outwards (``keep``: only these piece indices)."""
        pts = resample_closed(outline, n * 6)
        wanted = set(range(n)) if keep is None else set(keep)
        for i in range(n):
            if i not in wanted:
                continue
            seg = pts[i * 6: i * 6 + 7]
            c = seg.mean(0)
            ang = math.atan2(c[1], c[0]) + rng.uniform(-0.3, 0.3)
            sp = speed * rng.uniform(0.7, 1.3)
            self.pieces.append(Piece(seg - c, float(c[0]), float(c[1]), sp * math.cos(ang), sp * math.sin(ang),
                                     rng.uniform(-4, 4), t, life * rng.uniform(0.8, 1.2), color, width))

    def polyline(self, t: float, pts: np.ndarray, n: int, color: str, width: float, rng: np.random.Generator,
                 *, speed: float = 0.7, life: float = 1.4) -> None:
        """Break an open polyline into ``n`` flying pieces."""
        for seg in np.array_split(pts, n):
            if len(seg) < 2:
                continue
            c = seg.mean(0)
            ang = math.atan2(c[1], c[0]) + rng.uniform(-0.4, 0.4)
            sp = speed * rng.uniform(0.6, 1.4)
            self.pieces.append(Piece(seg - c, float(c[0]), float(c[1]), sp * math.cos(ang), sp * math.sin(ang),
                                     rng.uniform(-4, 4), t, life * rng.uniform(0.8, 1.2), color, width))

    def arc(self, t: float, radius: float, a0: float, a1: float, n: int, color: str, width: float,
            rng: np.random.Generator, *, speed: float = 0.7, life: float = 1.3) -> None:
        """Break the arc from angle ``a0`` to ``a1`` (radians, increasing) into ``n`` flying pieces."""
        span = (a1 - a0) / n
        for i in range(n):
            th = np.linspace(a0 + i * span, a0 + (i + 1) * span * 0.94, 7)
            seg = np.stack([radius * np.cos(th), radius * np.sin(th)], 1)
            c = seg.mean(0)
            ang = math.atan2(c[1], c[0]) + rng.uniform(-0.4, 0.4)
            sp = speed * rng.uniform(0.6, 1.4)
            self.pieces.append(Piece(seg - c, float(c[0]), float(c[1]), sp * math.cos(ang), sp * math.sin(ang),
                                     rng.uniform(-5, 5), t, life * rng.uniform(0.8, 1.2), color, width))

    def draw(self, canvas: skia.Canvas, cam: draw.Camera, t: float) -> None:
        k = self.drag
        for p in self.pieces:
            tau = t - p.t0
            if tau < 0 or tau >= p.life:
                continue
            f = (1 - math.exp(-k * tau)) / k
            cx = p.cx + p.vx * f
            cy = p.cy + p.vy * f + 0.5 * self.gravity * tau * tau
            a = p.spin * f
            ca, sa = math.cos(a), math.sin(a)
            path = skia.Path()
            for j, (px, py) in enumerate(p.pts):
                X, Y = cam.px(cx + ca * px - sa * py, cy + sa * px + ca * py)
                (path.moveTo if j == 0 else path.lineTo)(X, Y)
            alpha = max(0.0, 1 - tau / p.life) ** 1.2
            canvas.drawPath(path, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                                             StrokeWidth=cam.length(p.width), StrokeCap=skia.Paint.kRound_Cap,
                                             Color=draw.argb(p.color, alpha)))


class Ripples:
    """Thin expanding rings (a bubble popping, a ball's bounce echo)."""

    def __init__(self):
        self.items: list[tuple[float, float, float, float, str, float]] = []  # x, y, r0, t0, color, life

    def add(self, t: float, x: float, y: float, r0: float, color: str, life: float = 0.35) -> None:
        self.items.append((x, y, r0, t, color, life))
        if len(self.items) > 400:
            self.items = [it for it in self.items if it[3] + it[5] > t - 1.0]

    def draw(self, canvas: skia.Canvas, cam: draw.Camera, t: float, grow: float = 0.8, width: float = 0.008,
             ) -> None:
        for x, y, r0, t0, color, life in self.items:
            tau = t - t0
            if tau < 0 or tau >= life:
                continue
            u = tau / life
            X, Y = cam.px(x, y)
            r = cam.length(r0 * (1 + grow * draw.ease_in_out(u) + 0.15))
            canvas.drawCircle(X, Y, r, skia.Paint(
                AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, cam.length(width) * (1 - u)),
                Color=draw.argb(color, 0.85 * (1 - u) ** 1.5)))


# ---------------------------------------------------------------- simulation clock
class SimBase:
    """Fixed-step clock. Subclasses implement :meth:`step` (advance ``DT`` to ``self.t``)."""

    def __init__(self, spec: SceneSpec):
        self.spec = spec
        self.i = 0
        self.t = 0.0
        self.audio = AudioLog()
        self.audio.end = spec.duration_s
        self.audio.hook(spec)
        self.glitches: list[str] = []
        self.stats: dict = {"max_objects": 0}
        self._glitch_kinds: set[str] = set()

    def glitch(self, kind: str, detail: str) -> None:
        """Record a glitch once per kind (QA fails on any)."""
        if kind not in self._glitch_kinds:
            self._glitch_kinds.add(kind)
            self.glitches.append(f"{kind} at {self.t:.2f}s: {detail}")

    def advance_to(self, t: float) -> None:
        target_i = int(math.floor(t * PHYSICS_HZ + 1e-6))
        while self.i < target_i:
            self.i += 1
            self.t = self.i * DT
            self.step()

    def finish(self) -> None:
        self.advance_to(self.spec.duration_s)

    def step(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError


def pick_variant(make: Callable[[int], SimBase], climax_time: Callable[[SimBase], float | None], target: float,
                 tolerance: float, tries: int = 8) -> int:
    """Choose the starting variant whose climax (escape, fill ...) lands closest to ``target`` seconds.

    Each variant is simulated headless (no drawing) until its climax; glitchy variants are skipped. Deterministic:
    the choice depends only on the spec, so every render of a spec picks the same variant.
    """
    best, best_err = 0, math.inf
    for v in range(tries):
        sim = make(v)
        end = sim.spec.duration_s
        while climax_time(sim) is None and sim.t < end and not sim.glitches:
            sim.advance_to(min(end, sim.t + 0.25))
        when = climax_time(sim)
        err = abs(when - target) if when is not None and not sim.glitches else math.inf
        if err < best_err:
            best, best_err = v, err
        if err <= tolerance or (v >= 2 and best_err == math.inf):
            break  # good enough, or the video is too short for any variant to finish
    return best


# ---------------------------------------------------------------- stage (drawing)
class Stage:
    """Drawing context for one render: layout, camera, cached background, a fast canvas and the overlays.

    Performance notes (measured with skia-python 144 on the target machine): image blits are fast, while gradients,
    translucent vector fills and stroked text cost 15-100 ms at 1080p. So the background (gradient, vignette, glow,
    glass) is baked once, text and the answer card are rendered once into cached images, and big balls are drawn
    as scaled sprites. Frames are drawn into a premultiplied offscreen surface (the sink's buffer is unpremultiplied,
    which makes every draw several times slower) and copied into the sink before :meth:`FrameSink.emit`.
    """

    def __init__(self, spec: SceneSpec, target: RenderTarget, out: FrameSink, world_half: float = 1.1,
                 *, count_label: str = "", glow: float = 1.25, glass: Container | None = None):
        self.spec, self.target, self.out = spec, target, out
        self.palette: Palette = spec.palette
        self.layout = draw.Layout.for_target(target)
        self.cam = draw.Camera.fit((-world_half, -world_half, world_half, world_half), self.layout.stage)
        self.unit = self.layout.unit
        self.portrait = target.aspect == Aspect.PORTRAIT
        self.sprites = draw.SpriteCache()
        self.sampling = skia.SamplingOptions(skia.FilterMode.kLinear)
        self.light = light_background(self.palette)
        self.stroke = "#FFFFFF" if self.light else "#000000"
        self.count_label = count_label
        w, h = target.width, target.height
        self.surface = skia.Surface(w, h)
        self.canvas = self.surface.getCanvas()
        self._info = skia.ImageInfo.Make(w, h, skia.kBGRA_8888_ColorType, skia.kPremul_AlphaType)
        bg = skia.Surface(w, h)
        bc = bg.getCanvas()
        draw.paint_background(bc, self.palette, w, h)
        if glow > 0:
            X, Y = self.cam.px(0, 0)
            R = self.cam.length(glow)
            shader = skia.GradientShader.MakeRadial(skia.Point(X, Y), R, [
                draw.argb(self.palette.accent, 0.11), draw.argb(self.palette.accent, 0.0)], [0.55, 1.0])
            bc.drawCircle(X, Y, R, skia.Paint(AntiAlias=True, Shader=shader))
        self.plain_background = bg.makeImageSnapshot()
        if glass is not None and glass.omega == 0:
            bc.drawPath(self._path(glass.outline(0.0)),
                        skia.Paint(AntiAlias=True, Color=draw.argb(self.palette.accent, 0.07)))
        self.background = bg.makeImageSnapshot()  # switch to plain_background when the jar breaks
        self.n_frames = target.frames_for(spec.duration_s)
        self._sprite_local: dict[tuple, skia.Image] = {}
        self._text: dict[tuple, tuple[skia.Image, float]] = {}

    # -- frame loop
    def frames(self) -> Iterable[float]:
        """Yields each frame's time; the frame drawn on ``self.canvas`` in between is emitted to the sink."""
        for f in range(self.n_frames):
            self.canvas.drawImage(self.background, 0, 0)
            yield f / self.target.fps
            self.surface.readPixels(self._info, self.out.array)
            self.out.emit()

    # -- images
    def blit(self, img: skia.Image, cx: float, cy: float, scale: float = 1.0, alpha: float = 1.0) -> None:
        """Draw ``img`` centred on (cx, cy), optionally scaled and faded."""
        if alpha <= 0.004 or scale <= 0.001:
            return
        paint = None if alpha >= 0.996 else skia.Paint(Alphaf=alpha)
        if abs(scale - 1.0) < 1e-3:
            self.canvas.drawImage(img, cx - img.width() / 2, cy - img.height() / 2, self.sampling, paint)
            return
        w, h = img.width() * scale, img.height() * scale
        self.canvas.drawImageRect(img, skia.Rect.MakeXYWH(cx - w / 2, cy - h / 2, w, h), self.sampling, paint)

    def sprite(self, r_px: float, color: str, style: str = "glossy") -> skia.Image:
        key = (round(r_px * 4) / 4, color, style)
        img = self._sprite_local.get(key)
        if img is None:
            img = _bubble_sprite(key[0], color) if style == "bubble" else self.sprites.sprite(r_px, color, style)
            if len(self._sprite_local) > 2000:
                self._sprite_local.clear()
            self._sprite_local[key] = img
        return img

    def balls(self, x: np.ndarray, y: np.ndarray, r: np.ndarray, colors: Sequence[str], cidx: np.ndarray,
              style: str = "glossy", alpha: np.ndarray | None = None) -> None:
        """Draw many balls as sprites (world coordinates)."""
        if len(x) == 0:
            return
        cam, c, samp = self.cam, self.canvas, self.sampling
        X = cam.ox + x * cam.scale
        Y = cam.oy + y * cam.scale
        R = np.maximum(0.5, r * cam.scale)
        paint_cache: dict[int, skia.Paint] = {}
        for i in range(len(X)):
            img = self.sprite(float(R[i]), colors[int(cidx[i])], style)
            half = img.width() / 2
            paint = None
            if alpha is not None and alpha[i] < 0.995:
                q = int(alpha[i] * 20)
                if q <= 0:
                    continue
                paint = paint_cache.get(q)
                if paint is None:
                    paint = paint_cache[q] = skia.Paint(Alphaf=q / 20)
            c.drawImage(img, float(X[i]) - half, float(Y[i]) - half, samp, paint)

    def big_ball(self, x: float, y: float, r: float, color: str, alpha: float = 1.0, style: str = "glossy") -> None:
        """One ball of any size: small ones are exact sprites, large ones a scaled sprite from a 2^(1/4) ladder."""
        X, Y = self.cam.px(x, y)
        R = self.cam.length(r)
        if R < 40:
            self.blit(self.sprite(R, color, style), X, Y, 1.0, alpha)
            return
        level = 2 ** (math.ceil(math.log2(R) * 4) / 4)
        key = (level, color, "big_" + style)
        img = self._sprite_local.get(key)
        if img is None:
            img = self._sprite_local[key] = _big_sprite(level, color) if style == "glossy" else                 self.sprites.sprite(level, color, style)
        self.blit(img, X, Y, R / level, alpha)

    def halo(self, x: float, y: float, r: float, color: str, alpha: float) -> None:
        """Soft glow around a point (scaled glow sprite)."""
        X, Y = self.cam.px(x, y)
        img = self.sprite(48, color, "glow")
        self.blit(img, X, Y, self.cam.length(r) / (img.width() / 2), alpha)

    def sparkles(self, fx: Sparkles, t: float, colors: Sequence[str], style: str = "glow") -> None:
        """Draw a particle set: ``glow`` twinkles, or ``glossy`` / ``bubble`` droplets."""
        x, y, size, alpha, cidx = fx.state(t)
        if len(x) == 0:
            return
        cam, c, samp = self.cam, self.canvas, self.sampling
        X, Y = cam.ox + x * cam.scale, cam.oy + y * cam.scale
        S = np.round(np.maximum(1.0, size * cam.scale) * 2) / 2  # few sprite sizes
        paints = {q: skia.Paint(Alphaf=q / 16) for q in range(1, 17)}
        for i in range(len(X)):
            q = int(round(float(alpha[i]) * 16))
            if q <= 0:
                continue
            img = self.sprite(float(S[i]), colors[int(cidx[i])], style)
            half = img.width() / 2
            c.drawImage(img, float(X[i]) - half, float(Y[i]) - half, samp, paints[q])

    # -- container
    def jar(self, cont: Container, t: float, width: float, color: str, *, alpha: float = 1.0,
            scale: float = 1.0) -> None:
        """The jar wall drawn just outside the physical wall, with a glassy highlight."""
        c, cam = self.canvas, self.cam
        pts = cont.outline(t, width / 2) * scale
        c.drawPath(self._path(pts), skia.Paint(
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=cam.length(width),
            StrokeJoin=skia.Paint.kRound_Join, Color=draw.argb(color, alpha)))
        k = len(pts)
        start = int(np.argmin(np.abs(_wrap_angle(np.arctan2(pts[:, 1], pts[:, 0]) + 2.3))))
        arc = np.roll(pts, -start, axis=0)[: max(3, k // 7)] * 0.985
        c.drawPath(self._path(arc, close=False), skia.Paint(
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=cam.length(width * 0.32),
            StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
            Color=draw.argb("#FFFFFF", 0.6 * alpha)))

    def clip_to(self, cont: Container, t: float) -> None:
        """Clip drawing to the inside of ``cont`` (pair with ``canvas.restore()``)."""
        self.canvas.save()
        self.canvas.clipPath(self._path(cont.outline(t)), skia.ClipOp.kIntersect, True)

    def _path(self, pts: np.ndarray, close: bool = True) -> skia.Path:
        cam = self.cam
        P = np.column_stack([cam.ox + pts[:, 0] * cam.scale, cam.oy + pts[:, 1] * cam.scale])
        path = skia.Path()
        path.addPoly([skia.Point(float(a), float(b)) for a, b in P], close)
        return path

    # -- text (cached images)
    def text_image(self, text: str, size: float, color: str | None = None, *, stroke: str | None | bool = True,
                   max_width: float | None = None) -> tuple[skia.Image, float]:
        """``text`` rendered once into an image centred on the text; returns (image, text width)."""
        color = color or self.palette.text
        stroke_c = self.stroke if stroke is True else (stroke or None)
        if max_width:
            w = draw.text_width(text, size)
            if w > max_width:
                size *= max_width / w
        key = (text, round(size, 1), color, stroke_c)
        hit = self._text.get(key)
        if hit is not None:
            return hit
        w = draw.text_width(text, size)
        pad = size * 0.25
        W, H = int(math.ceil(w + 2 * pad)), int(math.ceil(size * 1.5 + 2 * pad))
        surf = skia.Surface(W, H)
        sc = surf.getCanvas()
        sc.clear(0)
        draw.draw_text(sc, text, W / 2, H / 2, size, color, stroke=stroke_c)
        if len(self._text) > 800:
            self._text.clear()
        self._text[key] = (surf.makeImageSnapshot(), w)
        return self._text[key]

    def text(self, text: str, x: float, cy: float, size: float, *, color: str | None = None, align: str = "center",
             max_width: float | None = None, alpha: float = 1.0, scale: float = 1.0, stroke: str | None | bool = True,
             ) -> None:
        img, w = self.text_image(text, size, color, stroke=stroke, max_width=max_width)
        cx = x if align == "center" else (x + w / 2 * scale if align == "left" else x - w / 2 * scale)
        self.blit(img, cx, cy, scale, alpha)

    def block_image(self, text: str, rect: skia.Rect, size: float, max_lines: int) -> skia.Image:
        key = ("block", text, int(rect.width()), int(rect.height()), round(size, 1), max_lines)
        hit = self._text.get(key)
        if hit is None:
            pad = size * 0.3
            surf = skia.Surface(int(rect.width() + 2 * pad), int(rect.height() + 2 * pad))
            sc = surf.getCanvas()
            sc.clear(0)
            draw.draw_text_block(sc, text, skia.Rect.MakeXYWH(pad, pad, rect.width(), rect.height()), size,
                                 self.palette.text, stroke=self.stroke, max_lines=max_lines)
            hit = self._text[key] = (surf.makeImageSnapshot(), 0.0)
        return hit[0]

    # -- overlays
    def hook(self, t: float) -> None:
        """The question, from the first frame, with a gentle pop-in."""
        hook = self.spec.hook
        if hook is None or not hook.question.strip():
            return
        rect = self.layout.hook
        size = self.unit * (8.2 if self.portrait else 5.6)
        img = self.block_image(hook.question, rect, size, 3 if self.portrait else 5)
        u = min(1.0, (t + 0.12) / 0.5)
        self.blit(img, rect.centerX(), rect.centerY(), 0.6 + 0.4 * draw.ease_out_back(u), min(1.0, 0.35 + u))

    def counter(self, value: int, t: float, bump_t: float = -10.0, label: str | None = None) -> None:
        """Big number in the HUD with a little bounce when ``bump_t`` (a milestone) just happened."""
        if not self.spec.learning.show_counter:
            return
        rect = self.layout.hud
        label = self.count_label if label is None else label
        b = max(0.0, 1 - (t - bump_t) / 0.35) if t >= bump_t else 0.0
        s = 1 + 0.2 * math.sin(math.pi * (1 - b)) * b
        if self.portrait:
            size = min(rect.height() * 0.95, self.unit * 8.5)
            num, num_w = self.text_image(str(value), size)
            lab, lab_w = self.text_image(label, size * 0.62) if label else (None, 0.0)
            gap = size * 0.3 if label else 0.0
            total = num_w + gap + lab_w
            x0 = rect.centerX() - total / 2
            self.blit(num, x0 + num_w / 2, rect.centerY(), s)
            if lab is not None:
                self.blit(lab, x0 + num_w + gap + lab_w / 2, rect.centerY() + size * 0.1, 1.0, 0.92)
        else:
            cy = rect.top() + rect.height() * 0.32
            self.text(str(value), rect.centerX(), cy, self.unit * 13, max_width=rect.width(), scale=s)
            if label:
                self.text(label, rect.centerX(), cy + self.unit * 10, self.unit * 5, max_width=rect.width(),
                          alpha=0.92)

    def tally(self, counts: Sequence[int], cidx: Sequence[int], t: float, suffix: str = "") -> None:
        """Per-colour counts (colour dot + number); in landscape also the colour names (learning layer)."""
        if not self.spec.learning.show_counter or not counts:
            return
        rect = self.layout.hud
        pal = self.palette
        lead = max(counts)
        n = len(counts)
        if self.portrait:
            cell = rect.width() / n
            size = min(rect.height() * 0.85, self.unit * 7, cell * 0.36)
            cy = rect.centerY()
            for k, (cnt, ci) in enumerate(zip(counts, cidx, strict=True)):
                cx = rect.left() + cell * (k + 0.5)
                self.blit(self.sprite(size * 0.4, pal.colors[ci]), cx - size * 0.55, cy)
                self.text(f"{cnt}{suffix}", cx - size * 0.05, cy, size, align="left", max_width=cell * 0.6,
                          alpha=1.0 if cnt == lead else 0.8)
            return
        row = min(self.unit * 8, rect.height() / max(1, n))
        y0 = rect.centerY() - row * (n - 1) / 2
        size = row * 0.6
        for k, (cnt, ci) in enumerate(zip(counts, cidx, strict=True)):
            cy = y0 + k * row
            x0 = rect.left() + size * 0.5
            self.blit(self.sprite(size * 0.42, pal.colors[ci]), x0, cy)
            self.text(pal.color_names[ci], x0 + size * 0.7, cy, size * 0.8, align="left",
                      max_width=rect.width() * 0.55)
            self.text(f"{cnt}{suffix}", rect.right(), cy, size, align="right", alpha=1.0 if cnt == lead else 0.8)

    def footer(self) -> None:
        rect = self.layout.footer
        if rect is None or not self.spec.series:
            return
        text = self.spec.series + (f" #{self.spec.episode}" if self.spec.episode is not None else "")
        img = self.block_image(text, rect, self.unit * 4.5, 2)
        self.blit(img, rect.centerX(), rect.centerY(), 1.0, 0.85)

    def card_image(self, text: str, color: str | None) -> skia.Image:
        key = ("card", text, color)
        hit = self._text.get(key)
        if hit is not None:
            return hit[0]
        st = self.layout.stage
        w, h = st.width() * 0.86, st.height() * 0.24
        pad = h * 0.1
        surf = skia.Surface(int(w + 2 * pad), int(h + 2 * pad))
        c = surf.getCanvas()
        c.clear(0)
        rect = skia.Rect.MakeXYWH(pad, pad, w, h)
        pal = self.palette
        fill = "#FFFFFF" if self.light else draw.darken(pal.background[-1], 0.3)
        c.drawRoundRect(rect, h * 0.3, h * 0.3, skia.Paint(AntiAlias=True, Color=draw.argb(fill, 0.88)))
        c.drawRoundRect(rect, h * 0.3, h * 0.3, skia.Paint(
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=h * 0.06,
            Color=draw.argb(color or pal.accent, 1.0)))
        tx, tw = rect.centerX(), w * 0.86
        if color is not None:
            rr = h * 0.27
            bx = rect.left() + h * 0.5
            img = self.sprites.sprite(rr, color)
            c.drawImage(img, bx - img.width() / 2, rect.centerY() - img.width() / 2, self.sampling)
            tx = (bx + rr + rect.right()) / 2
            tw = rect.right() - bx - rr - h * 0.3
        draw.draw_text(c, text, tx, rect.centerY(), h * 0.46, pal.text, stroke=None if self.light else "#000000",
                       stroke_frac=0.08, max_width=tw)
        img = surf.makeImageSnapshot()
        self._text[key] = (img, 0.0)
        return img

    def reveal(self, t: float, start: float, text: str, color: str | None = None, y_frac: float = 0.5) -> None:
        """Celebratory answer card over the arena (``y_frac`` down the stage): pops in, stays to the end."""
        if t < start or not text:
            return
        u = min(1.0, (t - start) / 0.45)
        st = self.layout.stage
        self.blit(self.card_image(text, color), st.centerX(), st.top() + y_frac * st.height(),
                  max(0.05, draw.ease_out_back(u)))


def _big_sprite(r: float, color: str) -> skia.Image:
    """A large glossy ball: soft body gradient, a diffuse specular highlight and a light rim (made once per size)."""
    pad = 3
    size = int(math.ceil(2 * (r + pad)))
    surf = skia.Surface(size, size)
    c = surf.getCanvas()
    c.clear(0)
    cx = cy = size / 2
    body = skia.GradientShader.MakeRadial(
        skia.Point(cx - r * 0.3, cy - r * 0.35), r * 1.45,
        [draw.argb(draw.lighten(color, 0.35)), draw.argb(color), draw.argb(draw.darken(color, 0.28))],
        [0.0, 0.5, 1.0])
    c.drawCircle(cx, cy, r, skia.Paint(AntiAlias=True, Shader=body))
    spec = skia.GradientShader.MakeRadial(
        skia.Point(cx - r * 0.38, cy - r * 0.42), r * 0.42,
        [draw.argb("#FFFFFF", 0.75), draw.argb("#FFFFFF", 0.25), draw.argb("#FFFFFF", 0.0)], [0.0, 0.45, 1.0])
    c.drawCircle(cx - r * 0.38, cy - r * 0.42, r * 0.42, skia.Paint(AntiAlias=True, Shader=spec))
    bounce = skia.GradientShader.MakeRadial(
        skia.Point(cx + r * 0.35, cy + r * 0.55), r * 0.55,
        [draw.argb(draw.lighten(color, 0.5), 0.35), draw.argb(color, 0.0)], [0.0, 1.0])
    c.drawCircle(cx + r * 0.35, cy + r * 0.55, r * 0.55, skia.Paint(AntiAlias=True, Shader=bounce))
    c.drawCircle(cx, cy, r - max(1.0, r * 0.012), skia.Paint(
        AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.5, r * 0.025),
        Color=draw.argb(draw.lighten(color, 0.45), 0.55)))
    return surf.makeImageSnapshot()


def _bubble_sprite(r: float, color: str) -> skia.Image:
    """A soap bubble with a clear colour tint and rim, so bubble colours are easy to tell apart."""
    r = max(0.5, r)
    pad = 2
    size = int(math.ceil(2 * (r + pad)))
    surf = skia.Surface(size, size)
    c = surf.getCanvas()
    c.clear(0)
    cx = cy = size / 2
    body = skia.GradientShader.MakeRadial(skia.Point(cx, cy), r, [
        draw.argb(color, 0.16), draw.argb(color, 0.30), draw.argb(draw.lighten(color, 0.25), 0.9)],
        [0.0, 0.72, 1.0])
    c.drawCircle(cx, cy, r, skia.Paint(AntiAlias=True, Shader=body))
    c.drawCircle(cx, cy, r - max(0.5, r * 0.04), skia.Paint(
        AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, r * 0.08),
        Color=draw.argb(draw.lighten(color, 0.45), 0.95)))
    c.drawOval(skia.Rect.MakeXYWH(cx - r * 0.58, cy - r * 0.62, r * 0.5, r * 0.3),
               skia.Paint(AntiAlias=True, Color=draw.argb("#FFFFFF", 0.85)))
    c.drawCircle(cx + r * 0.42, cy + r * 0.42, max(0.6, r * 0.09),
                 skia.Paint(AntiAlias=True, Color=draw.argb("#FFFFFF", 0.55)))
    return surf.makeImageSnapshot()


def _wrap_angle(a: np.ndarray) -> np.ndarray:
    return (a + math.pi) % TAU - math.pi


# ---------------------------------------------------------------- outcome helpers
def build_outcome(spec: SceneSpec, *, winner: int | None = None, count: int | None = None, count_noun: str = "",
                  duration_s: float | None = None) -> dict:
    """Outcome dict with whichever answers the template can give, plus ``answer_text``/``answer_say`` for the hook."""
    pal = spec.palette
    out: dict = {}
    texts: dict[str, tuple[str, str]] = {}
    if winner is not None:
        name = pal.color_names[winner]
        out["winner_color"] = name
        out["winner_color_hex"] = pal.colors[winner]
        texts["winner_color"] = (f"{color_title(name)} wins!", f"{color_title(name)} wins!")
    if count is not None:
        out["final_count"] = int(count)
        noun = count_noun[:-1] if count == 1 and count_noun.endswith("s") else count_noun
        texts["final_count"] = (f"{count} {noun}!".replace(" !", "!"),
                                f"{number_words(int(count))} {noun}!".replace(" !", "!"))
    if duration_s is not None:
        out["duration_s"] = round(float(duration_s), 2)
        secs = max(1, round(duration_s))
        texts["duration"] = (f"{secs} seconds!", f"{number_words(secs)} seconds!")
    kind = spec.hook.answer_kind if spec.hook else "none"
    if kind not in texts:
        kind = next(iter(texts), "")
    if kind:
        out["answer_text"], out["answer_say"] = texts[kind]
        out["answer_kind"] = kind
    return out


def reveal_color(spec: SceneSpec, outcome: dict) -> str | None:
    if outcome.get("answer_kind") == "winner_color":
        return outcome.get("winner_color_hex")
    return None


def show_reveal(spec: SceneSpec) -> bool:
    return spec.hook is None or spec.hook.reveal_answer


def result(sim: SimBase, frames: int, outcome: dict, chapters: list[tuple[float, str]] | None = None,
           draw_seconds: float = 0.0) -> RenderResult:
    stats = dict(sim.stats)
    stats.update(physics_steps=sim.i, sim_seconds=round(sim.t, 4), draw_seconds=round(draw_seconds, 3))
    return RenderResult(frames=frames, duration_s=sim.spec.duration_s, events=sim.audio.sorted(), outcome=outcome,
                        stats=stats, glitches=list(sim.glitches), chapters=chapters or [])


def reveal_events(sim: SimBase, pacing: Pacing, outcome: dict, sparkles: Sparkles | None = None,
                  n_colors: int = 1, cy: float = 0.0) -> None:
    """Sparkle + the spoken answer at the start of the reveal card (and a ring of sparkles around the card)."""
    t = pacing.reveal
    if t - sim.t > 1.2:  # a soft sparkle in the aftermath of the climax, so the lead-up to the reveal never goes quiet
        sim.audio.events.append(AudioEvent(sim.t + 0.55 * (t - sim.t), SPARKLE, 0.3, 0.0))
    sim.audio.sfx(t, SPARKLE, 0.65, 0.0, min_gap=0.0)
    if sparkles is not None:
        th = np.linspace(0, TAU, 28, endpoint=False)
        pts = np.stack([0.95 * np.cos(th), 0.42 * np.sin(th)], 1)
        sparkles.ring(t + 0.1, pts + [0.0, cy], list(range(n_colors)), per_point=2, speed=(0.15, 0.6),
                      life=(0.8, 1.6))
    if outcome.get("answer_say") and show_reveal(sim.spec):
        sim.audio.voice(t + 0.15, outcome["answer_say"], force=True)


@dataclass
class Trails:
    """Recent positions of the first few objects, sampled at a fixed sim rate (frame-rate independent)."""

    every: int = 4  # physics steps between samples (60 per second at 240 Hz)
    length: int = 10
    max_objects: int = 16
    hist: list[np.ndarray] = field(default_factory=list)

    def sample(self, i: int, x: np.ndarray, y: np.ndarray) -> None:
        if i % self.every:
            return
        k = min(len(x), self.max_objects)
        self.hist.append(np.stack([x[:k], y[:k]], 1).copy())
        if len(self.hist) > self.length:
            self.hist.pop(0)
