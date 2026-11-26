"""Kinetic sand cutting: a layered sand shape on a tray is sliced by a toy cutter; slices tip over and crumble,
and every cut face shows the inside - including a hidden core colour that is fully revealed by the last cut.

Drawn in a clean oblique 3D style (front face + depth), cel-shaded with opaque fills (see ``_materials``).
"""

from __future__ import annotations

import math
import random
from typing import Any, ClassVar, Literal

import numpy as np
import skia
from pydantic import BaseModel, Field

from ytagent.production import draw
from ytagent.production.base import (
    CHIME,
    CRUNCH,
    SPARKLE,
    SPLAT,
    THUD,
    RenderResult,
    validate_params,
)
from ytagent.production.frames import FrameSink
from ytagent.production.spec import RenderTarget, SceneSpec
from ytagent.production.templates import _materials as m

Shape = Literal["block", "dome", "star", "heart"]
Pattern = Literal["stripes", "rainbow", "swirl", "checker"]
Tool = Literal["blade", "wire", "comb", "scraper"]

FLOOR = 0.66
DEPTH = 0.52
DV = np.array([0.56, -0.33])  # screen offset per unit of depth (oblique projection)
BOX = (-0.92, 0.18)  # x range of the sand shape
HEIGHT = 0.64
TRAY = (-1.0, 0.76)  # front edge of the tray
TRAY_DEPTH = DEPTH + 0.08
GRAVITY = 3.2
MAX_CRUMBS = 3200
TRAY_COLORS = ("#E6C59A", "#BFE6D8", "#D9CCF2", "#BFDDF2", "#F6C9D3")
TOOL_COLORS = ("#FF9EBB", "#7FC8F8", "#9BE3A4", "#FFD36E", "#C9A7FF")


class KineticSandParams(BaseModel):
    shape: Shape = "block"
    pattern: Pattern = "stripes"
    tool: Tool = "blade"
    slices: int = Field(10, ge=5, le=18)


class _Piece:
    """A cut slice: tips (or slides) off the block, then crumbles into crumbs."""

    def __init__(self, poly: np.ndarray, x_left: float, x_right: float, t_cut: float, tip_s: float, mode: str):
        self.poly = poly
        self.x_left, self.x_right = x_left, x_right
        self.t_cut = t_cut
        self.tip_s = tip_s
        self.mode = mode  # tip | slide | cascade
        self.pivot = (x_right, FLOOR)
        self.crumbled = False

    def angle(self, t: float) -> float:
        k = min(1.0, max(0.0, (t - self.t_cut) / self.tip_s)) if self.tip_s > 0 else 1.0
        return 1.05 * k * k if self.mode != "cascade" else 0.0

    def shift(self, t: float) -> float:
        if self.mode != "slide" or self.tip_s <= 0:
            return 0.0
        k = min(1.0, max(0.0, (t - self.t_cut) / self.tip_s))
        return 0.07 * draw.ease_in_out(k)

    def omega(self, t: float) -> float:
        k = min(1.0, max(0.0, (t - self.t_cut) / self.tip_s)) if self.tip_s > 0 else 1.0
        return 2.1 * k / self.tip_s if self.mode != "cascade" and self.tip_s > 0 else 0.0


class _Crumbs:
    """Vectorised granular crumbs: fall under gravity, bounce off the cut face, settle onto a 2D heightfield
    pile over (x, depth) with a simple angle-of-repose slide."""

    NX, NZ = 100, 8
    BW = 2.0 / NX
    BZ = DEPTH / NZ

    def __init__(self) -> None:
        self.x = np.zeros(0)
        self.y = np.zeros(0)
        self.z = np.zeros(0)
        self.vx = np.zeros(0)
        self.vy = np.zeros(0)
        self.r = np.zeros(0)
        self.col = np.zeros(0, dtype=np.int32)
        self.height = np.zeros((self.NX, self.NZ))
        self.settled: list[tuple[float, float, float, float, int]] = []  # x, y, z, r, colour (bake queue)
        self.total = 0
        self.escaped = 0
        self.tunnelled = 0

    def spawn(self, x, y, z, vx, vy, r, col) -> None:
        self.x = np.concatenate([self.x, x])
        self.y = np.concatenate([self.y, y])
        self.z = np.concatenate([self.z, z])
        self.vx = np.concatenate([self.vx, vx])
        self.vy = np.concatenate([self.vy, vy])
        self.r = np.concatenate([self.r, r])
        self.col = np.concatenate([self.col, col]).astype(np.int32)
        self.total += len(x)

    def step(self, dt: float, wall_x: float) -> int:
        """Advance; returns how many crumbs settled this step."""
        if len(self.x) == 0:
            return 0
        self.vy += GRAVITY * dt
        self.vx *= 0.99
        self.x += self.vx * dt
        self.y += self.vy * dt
        hit = self.x < wall_x + self.r
        if hit.any():
            self.x[hit] = wall_x + self.r[hit]
            self.vx[hit] = np.abs(self.vx[hit]) * 0.25
        right = TRAY[1] - 0.03
        over = self.x > right - self.r
        if over.any():
            self.x[over] = right - self.r[over]
            self.vx[over] = -np.abs(self.vx[over]) * 0.3
        bx = np.clip(((self.x + 1.0) / self.BW).astype(int), 0, self.NX - 1)
        bz = np.clip((self.z / self.BZ).astype(int), 0, self.NZ - 1)
        ground = FLOOR - self.height[bx, bz] - self.r * 0.6
        landed = np.nonzero(self.y >= ground)[0]
        if len(landed) == 0:
            return 0
        h = self.height
        for i in landed:
            ix, iz = int(bx[i]), int(bz[i])
            ri = float(self.r[i])
            for _ in range(10):  # slide down the pile (angle of repose)
                best, bh = None, h[ix, iz] - ri * 1.2
                for jx, jz in ((ix + 1, iz), (ix - 1, iz), (ix, iz + 1), (ix, iz - 1)):
                    if not (0 <= jx < self.NX and 0 <= jz < self.NZ):
                        continue
                    cx = -1.0 + (jx + 0.5) * self.BW
                    if cx - self.BW / 2 < wall_x + ri or cx + self.BW / 2 > right:
                        continue
                    if h[jx, jz] < bh:
                        best, bh = (jx, jz), h[jx, jz]
                if best is None:
                    break
                ix, iz = best
            fx = (self.x[i] + 1.0) / self.BW - bx[i]
            fz = self.z[i] / self.BZ - bz[i]
            x = -1.0 + (ix + fx) * self.BW
            z = (iz + fz) * self.BZ
            y = FLOOR - h[ix, iz] - ri * 0.6
            if not (TRAY[0] - 0.05 <= x <= TRAY[1] + 0.05):
                self.escaped += 1
            if y > FLOOR + 0.01:
                self.tunnelled += 1
            h[ix, iz] += ri * 0.9
            self.settled.append((x, y, z, ri, int(self.col[i])))
        keep = np.ones(len(self.x), dtype=bool)
        keep[landed] = False
        for name in ("x", "y", "z", "vx", "vy", "r", "col"):
            setattr(self, name, getattr(self, name)[keep])
        return len(landed)


class KineticSandTemplate:
    key: ClassVar[str] = "kinetic_sand"
    title: ClassVar[str] = "Kinetic sand cutting"
    description: ClassVar[str] = (
        "A shape of layered, colorful kinetic sand sits on a tray. A toy cutter slices it from the right end "
        "toward the middle; each slice tips over (or slides off, or crumbles straight down for the comb) and "
        "breaks into soft crumbs that pile up on the tray, and every fresh cut face shows the layers inside. "
        "Hidden in the middle is a round core of a different color that grows on the cut faces and is fully "
        "revealed by the final cut (~2 s before the answer); the last 2-3 s show the answer. Params: shape "
        "(block/dome/star/heart outline), pattern (stripes = 2-3 colors repeating, rainbow = 4-5 colors once each, "
        "swirl = wavy layers, checker = 3D checkerboard), tool (blade = toy knife, slice tips over; wire = clay "
        "wire, slice slides then tips; comb = rake, slice crumbles straight down; scraper = wide plastic card), "
        "slices (5-18 cuts; at least this many: longer videos get one cut about every 2.5 s). Answerable hooks: winner_color 'What color is inside?' (outcome winner_color = the "
        "hidden core color name), final_count 'How many slices?' (outcome final_count = slices cut). Counting "
        "aloud says each slice number; name_colors says the core color after the final cut. Calm ASMR pacing; "
        "good durations 25-58 s (more slices for longer videos). Light palettes such as kinetic_sand and "
        "ice_cream look most like real sand."
    )
    params_model: ClassVar[type[BaseModel]] = KineticSandParams
    kid_safe: ClassVar[bool] = True
    default_series: ClassVar[str] = "Sand Cutting"
    hook_kinds: ClassVar[tuple[str, ...]] = ("winner_color", "final_count", "none")
    countable: ClassVar[bool] = True
    min_duration_s: ClassVar[float] = 5.0  # finishes honestly at any Shorts length
    light_background_ok: ClassVar[bool] = True

    def sample_params(self, rng: random.Random, hints: dict[str, Any] | None = None) -> BaseModel:
        sampled = {
            "shape": rng.choice(["block", "dome", "star", "heart"]),
            "pattern": rng.choice(["stripes", "rainbow", "swirl", "checker"]),
            "tool": rng.choice(["blade", "wire", "comb", "scraper"]),
            "slices": rng.randint(7, 14),
        }
        return m.build_params(KineticSandParams, sampled, hints)

    def variation_key(self, params: BaseModel) -> tuple:
        p = KineticSandParams.model_validate(params.model_dump())
        return (p.shape, p.pattern, p.tool, m.count_bucket(p.slices, (8, 13)))

    def render(self, spec: SceneSpec, target: RenderTarget, out: FrameSink) -> RenderResult:
        p = validate_params(self, spec.params)
        return _SandScene(spec, p, target, out).run()


# ---------------------------------------------------------------- shapes
def _shape_polygon(shape: str) -> np.ndarray:
    """Front profile (counter-clockwise on screen), sitting on the floor inside BOX."""
    x0, x1 = BOX
    w = x1 - x0
    if shape == "block":
        rx = ry = 0.06
        # bottom-right, top-right corner (going up), top-left corner, bottom-left
        tr = [(x1 - rx + rx * math.cos(a), FLOOR - HEIGHT + ry + ry * math.sin(a))
              for a in np.linspace(0.0, -math.pi / 2, 9)]
        tl = [(x0 + rx + rx * math.cos(a), FLOOR - HEIGHT + ry + ry * math.sin(a))
              for a in np.linspace(-math.pi / 2, -math.pi, 9)]
        poly = np.array([(x1, FLOOR), *tr, *tl, (x0, FLOOR)])
    elif shape == "dome":
        a = np.linspace(0.0, math.pi, 64)
        poly = np.column_stack([(x0 + x1) / 2 + w / 2 * np.cos(a), FLOOR - HEIGHT * np.sin(a) ** 0.8])
    elif shape == "star":
        k = np.arange(10)
        ang = -math.pi / 2 + k * math.pi / 5
        rad = np.where(k % 2 == 0, 1.0, 0.5)
        pts = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
        poly = _round_polygon(pts, 0.12)
        poly = _fit(poly, (x0 + x1) / 2 - 0.04, HEIGHT * 1.12, clip_bottom=0.1, stretch=1.25)
    else:  # heart
        t = np.linspace(0, 2 * math.pi, 120, endpoint=False)
        hx = 16 * np.sin(t) ** 3
        hy = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        poly = _fit(np.column_stack([hx, hy]), (x0 + x1) / 2, HEIGHT * 1.18, clip_bottom=0.16)
    return _ccw(poly)


def _round_polygon(pts: np.ndarray, r: float, n: int = 6) -> np.ndarray:
    """Rounds the corners of a polygon with small arcs (quadratic corner cuts)."""
    out = []
    m_ = len(pts)
    for i in range(m_):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % m_]
        p0 = b + (a - b) * min(0.45, r / max(1e-9, np.linalg.norm(a - b)))
        p2 = b + (c - b) * min(0.45, r / max(1e-9, np.linalg.norm(c - b)))
        for s in np.linspace(0, 1, n):
            out.append((1 - s) ** 2 * p0 + 2 * (1 - s) * s * b + s * s * p2)
    return np.array(out)


def _fit(poly: np.ndarray, cx: float, height: float, clip_bottom: float, stretch: float = 1.0) -> np.ndarray:
    """Scale a profile to ``height`` (before clipping ``clip_bottom`` of it under the floor), centred on cx."""
    y0, y1 = poly[:, 1].min(), poly[:, 1].max()
    s = height / (y1 - y0)
    xs = (poly[:, 0] - (poly[:, 0].min() + poly[:, 0].max()) / 2) * s * stretch + cx
    ys = (poly[:, 1] - y1) * s + FLOOR + clip_bottom * height
    clipped = m.clip_poly_y(np.column_stack([xs, ys]), -10.0, FLOOR)
    width = clipped[:, 0].max() - clipped[:, 0].min()
    limit = BOX[1] - BOX[0]
    if width > limit:  # keep inside the box
        f = limit / width
        clipped[:, 0] = (clipped[:, 0] - cx) * f + cx
    return clipped


def _ccw(poly: np.ndarray) -> np.ndarray:
    """Counter-clockwise *on screen* (y down) = positive shoelace sum in y-down coordinates reversed."""
    x, y = poly[:, 0], poly[:, 1]
    s = float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return poly if s < 0 else poly[::-1].copy()


def _outward_normals(poly: np.ndarray) -> np.ndarray:
    d = np.roll(poly, -1, axis=0) - poly
    n = np.column_stack([-d[:, 1], d[:, 0]])  # screen-CCW polygon (y down): this points outwards
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-12)


# ---------------------------------------------------------------- scene
class _SandScene:
    def __init__(self, spec: SceneSpec, p: KineticSandParams, target: RenderTarget, out: FrameSink):
        self.spec, self.p, self.target, self.out = spec, p, target, out
        self.rng = random.Random(spec.seed)
        self.nrng = np.random.default_rng(spec.seed)
        self.arc = m.Arc.for_duration(spec.duration_s)
        self.sounds = m.SoundLog(self.arc, spec=spec)
        self.layout = draw.Layout.for_target(target)
        self.cam = draw.Camera.fit((-1.02, -0.96, 1.06, 1.12), self.layout.stage)
        pal = spec.palette
        self.glitches: list[str] = []

        # colours: bands from the palette, a hidden core colour not used by the bands
        idx = list(range(len(pal.colors)))
        self.rng.shuffle(idx)
        self.core_idx = idx[0]
        n_bands = {"stripes": min(3, len(idx) - 1), "rainbow": min(5, len(idx) - 1), "swirl": min(3, len(idx) - 1),
                   "checker": 2}[p.pattern]
        if p.pattern == "stripes":
            n_bands = self.rng.choice([2, n_bands])
        band_idx = sorted(idx[1:1 + n_bands]) if p.pattern == "rainbow" else idx[1:1 + n_bands]
        self.band_hex = [m.soften(pal.colors[i], 0.10) for i in band_idx]
        self.core_hex = m.soften(pal.colors[self.core_idx], 0.06)
        self.colors = [*self.band_hex, self.core_hex]  # crumb colour table; core last
        self.core_name = pal.color_names[self.core_idx]
        self.tool_hex = max(TOOL_COLORS, key=lambda c: _color_dist(c, pal.colors[self.core_idx]))

        # geometry
        poly = _shape_polygon(p.shape)
        self.top_y = float(poly[:, 1].min())
        self.band_h = {"stripes": HEIGHT / 7, "rainbow": HEIGHT / max(1, n_bands), "swirl": HEIGHT / 6,
                       "checker": HEIGHT / 4}[p.pattern]
        self.poly = _subdivide(poly, self.top_y, self.band_h)
        self.x_right = float(self.poly[:, 0].max())
        self.x_left = float(self.poly[:, 0].min())
        self.swirl = (self.rng.uniform(5.0, 8.0), self.rng.uniform(0, 6.28), self.rng.uniform(0.035, 0.05))
        self.core_c, self.core_r = self._core()
        n = m.paced_count(p.slices, spec.duration_s)  # about one cut every 2.5 s at any length
        self.cuts = [self.x_right - (i + 1) * (self.x_right - self.core_c[0]) / n for i in range(n)]
        span = self.arc.climax - self.arc.start
        # the cutter starts down at once; while the hook is read aloud the first cut is slow, so the count
        # starts at "one" on the first slice
        first = m.first_counted(spec, self.sounds, self.arc.start + 0.55 * span / (n - 0.45),
                                self.arc.start + 0.35 * span)
        self.cut_period = max(0.05, (self.arc.climax - first) / (n - 1)) if n > 1 else max(0.05, span / 0.55)
        self.cut_times = [first + i * self.cut_period for i in range(n)]
        # when each cut's blade starts down (the first one right at the start)
        self.cut_starts = [self.arc.start] + [tc - 0.55 * self.cut_period for tc in self.cut_times[1:]]
        self.tip_s = min(0.6, 0.25 * spec.duration_s, 1.2 * self.cut_period + 0.15)
        self.mode = {"blade": "tip", "scraper": "tip", "wire": "slide", "comb": "cascade"}[p.tool]

        # state
        self.cut_done = 0
        self.wall_x = self.x_right  # crumbs stay right of the current cut face
        self.pieces: list[_Piece] = []
        self.crumbs = _Crumbs()
        self.crunch_flags: set[tuple[int, int]] = set()
        self.last_change_t = -10.0
        self.voice_core_t = self.arc.climax + 1.25

        # look
        self.tray_hex = max(TRAY_COLORS, key=lambda c: draw.contrast_ratio(c, pal.background[-1]) * 0.3
                            + _color_dist(c, self.core_hex) * 0.002)
        self.sprites: dict[tuple[int, float], skia.Image] = {}
        self.backdrop = m.Backdrop(target, pal)
        self.backdrop.bake(self._draw_tray)
        self.overlay = m.Overlay(spec, target, self.layout, self.cam, self.arc, self.backdrop, self.rng)
        self.speckles = self._make_speckles()
        grng = np.random.default_rng(spec.seed + 1)  # cut-face grain in unit (z, y) coordinates
        self._face_grain = np.column_stack([grng.random(260), grng.random(260), (grng.random(260) < 0.5).astype(float)])

    # -- material
    def _core(self) -> tuple[tuple[float, float], float]:
        xs, ys = self.poly[:, 0], self.poly[:, 1]
        cx = float((xs.min() + xs.max()) / 2)
        best = (cx, float((ys.min() + FLOOR) / 2)), 0.0
        for cy in np.linspace(ys.min() + 0.05, FLOOR - 0.05, 25):
            d = _dist_to_poly(cx, cy, self.poly)
            if m.points_in_polygon(np.array([cx]), np.array([cy]), self.poly)[0] and d > best[1]:
                best = (cx, float(cy)), d
        return best[0], float(min(0.8 * best[1], 0.42 * DEPTH, 0.21))

    def band_index(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Colour index of the material at (x, y, z); the core is the last index."""
        n = len(self.band_hex)
        v = y - self.top_y
        if self.p.pattern == "checker":
            idx = (np.floor((x - self.x_left) / self.band_h) + np.floor(v / self.band_h)
                   + np.floor(z / self.band_h)).astype(int) % 2
        elif self.p.pattern == "swirl":
            f, ph, amp = self.swirl
            off = amp * np.sin(f * x + ph) + 0.6 * amp * np.sin(f * 1.3 * z + ph * 0.5)
            idx = np.floor((v + off) / self.band_h).astype(int) % n
        else:
            idx = np.floor(v / self.band_h).astype(int) % n
        cx, cy = self.core_c
        inside = (x - cx) ** 2 + (y - cy) ** 2 + (z - DEPTH / 2) ** 2 <= self.core_r ** 2
        return np.where(inside, n, idx)

    def _make_speckles(self) -> np.ndarray:
        """Grain dots on the front face: (x, y, colour index, light?) in world units (target independent)."""
        x0, x1 = self.x_left, self.x_right
        k = 1600
        xs = self.nrng.uniform(x0, x1, k)
        ys = self.nrng.uniform(self.top_y, FLOOR, k)
        keep = m.points_in_polygon(xs, ys, self.poly)
        xs, ys = xs[keep], ys[keep]
        idx = self.band_index(xs, ys, np.zeros_like(xs))
        light = self.nrng.random(len(xs)) < 0.5
        return np.column_stack([xs, ys, idx, light])

    # -- physics
    def step(self, k: int) -> None:
        t = (k + 1) * m.DT
        # tool contact sounds and cut completion
        for i in range(self.cut_done, len(self.cuts)):
            if t < self.cut_starts[i]:
                break
            depth = self._blade_bottom(t, i)
            top = self._top_at(self.cuts[i])
            pan = m.pan_of(self.cuts[i])
            if depth >= top and (i, 0) not in self.crunch_flags:
                self.crunch_flags.add((i, 0))
                self.sounds.add(t, CRUNCH, 0.55, pan)
            if depth >= (top + FLOOR) / 2 and (i, 1) not in self.crunch_flags:
                self.crunch_flags.add((i, 1))
                self.sounds.add(t, CRUNCH, 0.42, pan)
            if t >= self.cut_times[i]:
                self._complete_cut(i, t)
        # pieces crumble
        for piece in self.pieces:
            if not piece.crumbled and t >= piece.t_cut + (piece.tip_s if piece.mode != "cascade" else 0.0):
                self._crumble(piece, t)
        self.crumbs.step(m.DT, self.wall_x)
        if self.crumbs.total > MAX_CRUMBS and "crumb_cap_exceeded" not in self.glitches:
            self.glitches.append("crumb_cap_exceeded")

    def _complete_cut(self, i: int, t: float) -> None:
        left = self.cuts[i]
        right = self.cuts[i - 1] if i > 0 else self.x_right + 0.01
        piece_poly = m.clip_poly_x(self.poly, left, right)
        self.cut_done = i + 1
        self.wall_x = left
        self.last_change_t = t
        if len(piece_poly) >= 3:
            self.pieces.append(_Piece(piece_poly, left, right, t, self.tip_s, self.mode))
        pan = m.pan_of(left)
        self.sounds.note(t, 0.6, pan)
        if self.spec.learning.count_aloud:
            self.sounds.count(t + 0.05, i + 1)
        if i == len(self.cuts) - 1:
            self.sounds.add(t + 0.05, CHIME, 0.55, pan)
            self.sounds.add(t + 0.35, SPARKLE, 0.45, pan)
            if self.spec.learning.name_colors:
                self.sounds.say(self.voice_core_t, self.core_name.capitalize() + "!")

    def _crumble(self, piece: _Piece, t: float) -> None:
        piece.crumbled = True
        area = m.polygon_area(piece.poly)
        room = MAX_CRUMBS - self.crumbs.total
        n = int(min(room, max(12, area * 6500)))
        if n <= 0:
            return
        xs, ys = [], []
        bx0, bx1 = piece.poly[:, 0].min(), piece.poly[:, 0].max()
        by0, by1 = piece.poly[:, 1].min(), piece.poly[:, 1].max()
        while sum(len(a) for a in xs) < n:
            cx = self.nrng.uniform(bx0, bx1, n * 2)
            cy = self.nrng.uniform(by0, by1, n * 2)
            ok = m.points_in_polygon(cx, cy, piece.poly)
            xs.append(cx[ok])
            ys.append(cy[ok])
            if not ok.any():
                break
        mx = np.concatenate(xs)[:n]
        my = np.concatenate(ys)[:n]
        n = len(mx)
        if n == 0:
            return
        mz = self.nrng.uniform(0.02, DEPTH - 0.02, n)
        col = self.band_index(mx, my, mz)
        ang = piece.angle(t)
        world = m.rotate_about(np.column_stack([mx, my]), piece.pivot, ang)
        world[:, 0] += piece.shift(t)
        om = piece.omega(t) * 0.3  # the slice lands and breaks: most of its swing is lost
        vx = -om * (world[:, 1] - piece.pivot[1]) + self.nrng.normal(0.05, 0.07, n)
        vy = om * (world[:, 0] - piece.pivot[0]) + self.nrng.normal(0.0, 0.05, n)
        if piece.mode == "cascade":
            vx = self.nrng.normal(0.14, 0.08, n)
            vy = self.nrng.normal(0.0, 0.05, n)
        r = self.nrng.uniform(0.009, 0.014, n)
        self.crumbs.spawn(world[:, 0], world[:, 1], mz, vx, vy, r, col)
        vel = min(0.8, 0.35 + area * 4)
        self.sounds.add(t, SPLAT, vel, m.pan_of(piece.x_right))
        self.sounds.add(t + 0.12, THUD, vel * 0.6, m.pan_of(piece.x_right))

    # -- tool kinematics (world units; pure functions of time)
    def _top_at(self, x: float) -> float:
        seg = m.clip_poly_x(self.poly, x - 0.004, x + 0.004)
        return float(seg[:, 1].min()) if len(seg) else FLOOR

    def _raised(self) -> float:
        return self.top_y - 0.06

    def _blade_bottom(self, t: float, i: int) -> float:
        start = self.cut_starts[i]
        k = (t - start) / max(1e-6, self.cut_times[i] - start)
        return self._raised() + (FLOOR - self._raised()) * draw.ease_in_out(min(1.0, max(0.0, k)) ** 1.15)

    def tool_pose(self, t: float) -> tuple[float, float]:
        """(x of the cut plane, y of the blade bottom) at time t."""
        n = len(self.cuts)
        raised = self._raised()
        if t < self.cut_starts[0]:
            return self.cuts[0], raised
        for i in range(n):
            end = self.cut_times[i] + 0.45 * self.cut_period
            if t < end or i == n - 1:
                if t < self.cut_times[i]:
                    return self.cuts[i], self._blade_bottom(t, i)
                k = (t - self.cut_times[i]) / (0.3 * self.cut_period)
                if i == n - 1:  # after the final cut the tool rises and parks over the pile
                    lift = draw.ease_in_out(min(1.0, (t - self.cut_times[i]) / 0.7))
                    move = draw.ease_in_out(min(1.0, max(0.0, (t - self.cut_times[i] - 0.5) / 0.8)))
                    return self.cuts[i] + 0.42 * move, FLOOR + (raised - FLOOR) * lift
                if k < 1.0:
                    return self.cuts[i], FLOOR + (raised - FLOOR) * draw.ease_in_out(k)
                k2 = (t - self.cut_times[i] - 0.3 * self.cut_period) / (0.15 * self.cut_period)
                x = self.cuts[i] + (self.cuts[i + 1] - self.cuts[i]) * draw.ease_in_out(min(1.0, k2))
                return x, raised
        return self.cuts[-1], raised

    # -- drawing
    def _draw_tray(self, c: skia.Canvas) -> None:
        cam = self.cam
        tray = self.tray_hex
        x0, x1 = TRAY
        zb = TRAY_DEPTH
        dv = DV
        floor_poly = np.array([(x0, FLOOR), (x1, FLOOR), (x1 + zb * dv[0], FLOOR + zb * dv[1]),
                               (x0 + zb * dv[0], FLOOR + zb * dv[1])])
        c.save()
        c.translate(cam.ox, cam.oy)
        c.scale(cam.scale, cam.scale)
        # soft table shadow under the tray
        sh = np.array([(x0 - 0.02, FLOOR + 0.1), (x1 + 0.04, FLOOR + 0.1),
                       (x1 + zb * dv[0] + 0.05, FLOOR + zb * dv[1] + 0.06), (x0 + zb * dv[0], FLOOR + zb * dv[1])])
        bg = self.spec.palette.background[-1]
        c.drawPath(m.poly_path(sh), m.solid(draw.mix(bg, "#000000", 0.18)))
        rim = 0.045
        # back and right walls
        back = np.array([(x0 + zb * dv[0], FLOOR + zb * dv[1]), (x1 + zb * dv[0], FLOOR + zb * dv[1]),
                         (x1 + zb * dv[0], FLOOR + zb * dv[1] - rim), (x0 + zb * dv[0], FLOOR + zb * dv[1] - rim)])
        c.drawPath(m.poly_path(back), m.solid(draw.darken(tray, 0.10)))
        c.drawPath(m.poly_path(floor_poly), m.solid(tray))
        right = np.array([(x1, FLOOR), (x1 + zb * dv[0], FLOOR + zb * dv[1]),
                          (x1 + zb * dv[0], FLOOR + zb * dv[1] - rim), (x1, FLOOR - rim)])
        c.drawPath(m.poly_path(right), m.solid(draw.darken(tray, 0.16)))
        # subtle grain lines on the floor
        for k in range(1, 6):
            z = zb * k / 6
            c.drawLine(x0 + z * dv[0] + 0.02, FLOOR + z * dv[1], x1 + z * dv[0] - 0.02, FLOOR + z * dv[1],
                       m.stroke(draw.darken(tray, 0.04), 0.004))
        # front rim
        front = skia.Rect.MakeLTRB(x0 - 0.01, FLOOR - 0.01, x1 + 0.01, FLOOR + 0.075)
        c.drawRRect(skia.RRect.MakeRectXY(front, 0.025, 0.025), m.solid(draw.darken(tray, 0.2)))
        top = skia.Rect.MakeLTRB(x0 - 0.01, FLOOR - 0.012, x1 + 0.01, FLOOR + 0.012)
        c.drawRRect(skia.RRect.MakeRectXY(top, 0.012, 0.012), m.solid(draw.lighten(tray, 0.3)))
        c.restore()

    def _crumb_sprite(self, col: int, r_px: float) -> skia.Image:
        rq = max(1.0, round(r_px * 2) / 2)
        key = (col, rq)
        img = self.sprites.get(key)
        if img is None:
            hexc = self.colors[col]
            size = int(math.ceil(rq * 2 + 4))
            surf = skia.Surface(size, size)
            cc = surf.getCanvas()
            cc.clear(0)
            h = size / 2
            cc.drawCircle(h, h, rq, m.solid(draw.darken(hexc, 0.10)))
            cc.drawCircle(h - rq * 0.12, h - rq * 0.14, rq * 0.82, m.solid(hexc))
            cc.drawCircle(h - rq * 0.3, h - rq * 0.32, rq * 0.32, m.solid(draw.lighten(hexc, 0.12)))
            img = surf.makeImageSnapshot()
            self.sprites[key] = img
        return img

    def _draw_crumb(self, c: skia.Canvas, x: float, y: float, z: float, r: float, col: int) -> None:
        sx, sy = self.cam.px(x + z * DV[0], y + z * DV[1])
        img = self._crumb_sprite(col, self.cam.length(r))
        c.drawImage(img, sx - img.width() / 2, sy - img.height() / 2)

    def _bake_settled(self) -> None:
        if not self.crumbs.settled:
            return
        items = sorted(self.crumbs.settled, key=lambda s: -s[2])  # back crumbs first
        self.crumbs.settled = []

        def paint(c: skia.Canvas) -> None:
            for x, y, z, r, col in items:
                self._draw_crumb(c, x, y, z, r, col)
        self.backdrop.bake(paint)

    def draw_frame(self, c: skia.Canvas, t: float) -> None:
        self._bake_settled()
        self.overlay.begin(self.out, t)
        cam = self.cam
        cut_x = self.cuts[self.cut_done - 1] if self.cut_done else self.x_right + 0.01
        tool_x, tool_y = self.tool_pose(t)
        cutting = self.cut_done < len(self.cuts) and tool_y > self._raised() + 1e-6
        c.save()
        c.translate(cam.ox, cam.oy)
        c.scale(cam.scale, cam.scale)
        block_right = tool_x if cutting else cut_x
        block = m.clip_poly_x(self.poly, -5.0, block_right)
        self._shadow(c, block)
        self._draw_prism(c, block, DV, cut_faces={round(block_right, 6)})
        if cutting:
            self._draw_tool(c, tool_x, tool_y, back=True)
            attached = m.clip_poly_x(self.poly, tool_x, cut_x)
            if len(attached) >= 3:
                self._draw_prism(c, attached, DV, cut_faces={round(cut_x, 6)})
            self._draw_tool(c, tool_x, tool_y, back=False)
        for piece in self.pieces:
            if piece.crumbled:
                continue
            ang = piece.angle(t)
            c.save()
            c.translate(piece.shift(t), 0)
            c.translate(*piece.pivot)
            c.rotate(math.degrees(ang))
            c.translate(-piece.pivot[0], -piece.pivot[1])
            ca, sa = math.cos(ang), math.sin(ang)
            dv = np.array([ca * DV[0] + sa * DV[1], -sa * DV[0] + ca * DV[1]])
            self._draw_prism(c, piece.poly, dv, cut_faces={round(piece.x_left, 6), round(piece.x_right, 6)})
            c.restore()
        if not cutting:
            self._draw_tool(c, tool_x, tool_y, back=True)
            self._draw_tool(c, tool_x, tool_y, back=False)
        c.restore()
        cr = self.crumbs
        order = np.argsort(-cr.z) if len(cr.z) else []
        for i in order:
            self._draw_crumb(c, cr.x[i], cr.y[i], cr.z[i], cr.r[i], int(cr.col[i]))
        self.overlay.draw_hook(c, t)
        hk = m.hook_kind(self.spec)
        if self.countable_shown() and t < self.arc.reveal:
            self.overlay.draw_counter(c, t, "Slices:", self.cut_done, self.last_change_t)
        if t >= self.arc.reveal:
            if hk == "winner_color":
                self.overlay.draw_reveal(c, t, self.answer_text(), self.spec.palette.colors[self.core_idx],
                                         swatch=self.core_hex)
            else:
                self.overlay.draw_reveal(c, t, self.answer_text())

    def countable_shown(self) -> bool:
        return self.spec.learning.show_counter

    def _shadow(self, c: skia.Canvas, block: np.ndarray) -> None:
        if len(block) < 3:
            return
        foot = block[block[:, 1] >= FLOOR - 0.01]
        if len(foot) == 0:
            return
        x0, x1 = float(foot[:, 0].min()), float(foot[:, 0].max())
        sh = np.array([(x0 - 0.01, FLOOR + 0.004), (x1 + 0.03, FLOOR + 0.004),
                       (x1 + DEPTH * DV[0] + 0.06, FLOOR + DEPTH * DV[1] - 0.004),
                       (x0 + DEPTH * DV[0] + 0.02, FLOOR + DEPTH * DV[1] - 0.004)])
        c.drawPath(m.poly_path(sh), m.solid(draw.darken(self.tray_hex, 0.12)))

    def _draw_prism(self, c: skia.Canvas, poly: np.ndarray, dv: np.ndarray, cut_faces: set[float]) -> None:
        """Extruded sand shape in material coordinates (the canvas maps world units; ``dv`` = depth direction)."""
        if len(poly) < 3:
            return
        poly = _ccw(poly)
        normals = _outward_normals(poly)
        off = dv * DEPTH
        nxt = np.roll(poly, -1, axis=0)
        vis = np.nonzero(normals @ dv > 1e-9)[0]
        inward = (poly[vis] + nxt[vis]) / 2 - normals[vis] * 0.01
        cols = self.band_index(inward[:, 0], inward[:, 1], np.full(len(vis), DEPTH / 2))
        lit = normals[vis] @ np.array([-0.35, -0.94])
        runs: list[tuple[str, list[int]]] = []  # consecutive edges with the same shade -> one strip
        cut_edges = []
        for j, i in enumerate(vis):
            a, b = poly[i], nxt[i]
            if abs(a[0] - b[0]) < 1e-7 and round(float(a[0]), 6) in cut_faces:
                cut_edges.append((float(a[0]), min(a[1], b[1]), max(a[1], b[1])))
                continue
            col = self.colors[int(cols[j])]
            shade = draw.lighten(col, 0.18) if lit[j] > 0.55 else (
                draw.darken(col, 0.06) if lit[j] > 0.0 else draw.darken(col, 0.14))
            if runs and runs[-1][0] == shade and runs[-1][1][-1] == i - 1:
                runs[-1][1].append(i)
            else:
                runs.append((shade, [i]))
        for shade, idx in runs:
            chain = np.vstack([poly[idx], nxt[idx[-1]][None, :]])
            path = m.poly_path(np.vstack([chain, chain[::-1] + off]))
            c.drawPath(path, m.solid(shade))
            c.drawPath(path, m.stroke(shade, 0.003))
        for x, y0, y1 in cut_edges:
            self._cut_face(c, x, y0, y1, dv)
        # front face
        path = m.poly_path(poly)
        c.save()
        c.clipPath(path, doAntiAlias=True)
        x0, x1 = float(poly[:, 0].min()), float(poly[:, 0].max())
        self._paint_pattern(c, x0, x1, self.top_y, FLOOR + 0.02, fixed=0.0, axis="x")
        sp = self.speckles
        sel = sp[(sp[:, 0] >= x0) & (sp[:, 0] <= x1)]
        self._draw_speckles(c, sel[:, 0], sel[:, 1], sel[:, 2], sel[:, 3])
        c.restore()
        c.drawPath(path, m.stroke(draw.darken(self.band_hex[0], 0.25), 0.004))

    def _paint_pattern(self, c: skia.Canvas, a0: float, a1: float, v0: float, v1: float, *, fixed: float,
                       axis: str) -> None:
        """Fill bands in (a, v) coordinates; ``axis`` says whether a is x (front face) or z (cut face)."""
        h = self.band_h
        n = len(self.band_hex)
        kind = self.p.pattern
        if kind == "checker":
            ia0 = math.floor(((a0 - self.x_left) if axis == "x" else a0) / h)
            ia1 = math.floor(((a1 - self.x_left) if axis == "x" else a1) / h)
            iv0 = math.floor((v0 - self.top_y) / h)
            iv1 = math.floor((v1 - self.top_y) / h)
            extra = math.floor((fixed - self.x_left) / h) if axis == "z" else 0
            base = self.x_left if axis == "x" else 0.0
            for ia in range(ia0, ia1 + 1):
                for iv in range(iv0, iv1 + 1):
                    col = self.band_hex[(ia + iv + extra) % 2]
                    c.drawRect(skia.Rect.MakeLTRB(base + ia * h, self.top_y + iv * h, base + (ia + 1) * h + 0.001,
                                                  self.top_y + (iv + 1) * h + 0.001), m.solid(col))
            return
        k0 = math.floor((v0 - self.top_y) / h) - 1
        k1 = math.floor((v1 - self.top_y) / h) + 1
        if kind == "swirl":
            f, ph, amp = self.swirl
            a = np.linspace(a0, a1, 40)
            if axis == "x":
                off = amp * np.sin(f * a + ph) + 0.6 * amp * np.sin(ph * 0.5)
            else:
                off = amp * np.sin(f * fixed + ph) + 0.6 * amp * np.sin(f * 1.3 * a + ph * 0.5)
            for k in range(k0, k1 + 1):
                top = self.top_y + k * h - off
                bot = self.top_y + (k + 1) * h - off + 0.002
                pts = np.concatenate([np.column_stack([a, top]), np.column_stack([a[::-1], bot[::-1]])])
                c.drawPath(m.poly_path(pts), m.solid(self.band_hex[k % n]))
            return
        for k in range(k0, k1 + 1):
            c.drawRect(skia.Rect.MakeLTRB(a0, self.top_y + k * h, a1, self.top_y + (k + 1) * h + 0.002),
                       m.solid(self.band_hex[k % n]))

    def _draw_speckles(self, c: skia.Canvas, xs: np.ndarray, ys: np.ndarray, idx: np.ndarray,
                       light: np.ndarray) -> None:
        width = max(0.004, 2.2 / self.cam.scale)
        for ci in np.unique(idx).astype(int):
            for lt in (0.0, 1.0):
                sel = (idx == ci) & (light == lt)
                if not sel.any():
                    continue
                base = self.colors[ci]
                col = draw.lighten(base, 0.22) if lt else draw.darken(base, 0.1)
                paint = skia.Paint(Color=draw.argb(col), StrokeWidth=width, StrokeCap=skia.Paint.kSquare_Cap)
                c.drawPoints(skia.Canvas.kPoints_PointMode,
                             [skia.Point(float(x), float(y)) for x, y in zip(xs[sel], ys[sel], strict=True)], paint)

    def _cut_face(self, c: skia.Canvas, x: float, y0: float, y1: float, dv: np.ndarray) -> None:
        """The fresh cut face at plane x: layers in (z, y) plus the hidden core's cross-section."""
        c.save()
        c.concat(skia.Matrix.MakeAll(float(dv[0]), 0.0, x, float(dv[1]), 1.0, 0.0, 0.0, 0.0, 1.0))
        rect = skia.Rect.MakeLTRB(0.0, y0, DEPTH, y1)
        c.clipRect(rect, doAntiAlias=True)
        self._paint_pattern(c, 0.0, DEPTH, y0, y1, fixed=x, axis="z")
        cx, cy = self.core_c
        d2 = self.core_r ** 2 - (x - cx) ** 2
        if d2 > 0:
            rr = math.sqrt(d2)
            oval = skia.Rect.MakeLTRB(DEPTH / 2 - rr, cy - rr, DEPTH / 2 + rr, cy + rr)
            c.drawOval(oval, m.solid(draw.darken(self.core_hex, 0.12)))
            inner = oval.makeInset(rr * 0.08, rr * 0.08) if rr > 0.01 else oval
            c.drawOval(inner, m.solid(self.core_hex))
            c.drawOval(skia.Rect.MakeXYWH(DEPTH / 2 - rr * 0.55, cy - rr * 0.6, rr * 0.5, rr * 0.3),
                       m.solid(draw.lighten(self.core_hex, 0.35)))
        # fine grain on the cut face
        g = self._face_grain
        zs, vs = g[:, 0] * DEPTH, y0 + g[:, 1] * (y1 - y0)
        idx = self.band_index(np.full_like(zs, x), vs, zs)
        self._draw_speckles(c, zs, vs, idx, g[:, 2])
        c.restore()
        c.drawPath(m.poly_path(np.array([(x, y0), (x, y1), (x + DEPTH * dv[0], y1 + DEPTH * dv[1]),
                                         (x + DEPTH * dv[0], y0 + DEPTH * dv[1])])),
                   m.stroke(draw.darken(self.band_hex[0], 0.2), 0.003))


    def _draw_tool(self, c: skia.Canvas, x: float, y_bottom: float, *, back: bool) -> None:
        """The cutter in the cut plane x (world units). ``back`` = parts behind the front piece."""
        tool = self.p.tool
        dv = DV
        z0, z1 = -0.06, DEPTH + 0.06
        blade_h = FLOOR - self.top_y + 0.1
        handle = self.tool_hex
        top = y_bottom - blade_h

        def pt(z: float, y: float) -> tuple[float, float]:
            return x + z * dv[0], y + z * dv[1]

        if tool == "wire":
            if back:
                c.drawLine(*pt(z0, y_bottom), *pt(z1, y_bottom), m.stroke("#8892A6", 0.008))
                c.drawLine(*pt(z1, y_bottom), *pt(z1, top), m.stroke(draw.darken(handle, 0.15), 0.035))
                c.drawLine(*pt(z0, top), *pt(z1, top), m.stroke(handle, 0.05))
            else:
                c.drawLine(*pt(z0, y_bottom), *pt(z0, top), m.stroke(handle, 0.035))
                c.drawCircle(*pt(z0, y_bottom), 0.02, m.solid(draw.darken(handle, 0.2)))
            return
        if not back:
            return
        thick = 0.05 if tool == "scraper" else 0.0
        steel = "#DCE3EE" if tool != "scraper" else draw.lighten(handle, 0.35)
        quad = np.array([pt(z0, y_bottom), pt(z1, y_bottom), pt(z1, top), pt(z0, top)])
        if tool == "comb":  # a toy rake: rounded tines under a short plate
            plate_bottom = y_bottom - 0.12
            tine = m.stroke(draw.darken(steel, 0.08), 0.032)
            for z in np.linspace(z0 + 0.03, z1 - 0.03, 8):
                c.drawLine(*pt(z, plate_bottom), *pt(z, y_bottom - 0.016), tine)
            quad = np.array([pt(z0, plate_bottom), pt(z1, plate_bottom), pt(z1, top), pt(z0, top)])
            y_bottom = plate_bottom
        if thick:
            back_q = quad + np.array([thick, 0.0])
            c.drawPath(m.poly_path(back_q), m.solid(draw.darken(steel, 0.2)))
        path = m.poly_path(quad)
        c.drawPath(path, m.solid(steel))
        edge_col = "#F7F9FC" if tool != "scraper" else draw.lighten(steel, 0.4)
        c.drawLine(*pt(z0 + 0.01, y_bottom - 0.012), *pt(z1 - 0.01, y_bottom - 0.012), m.stroke(edge_col, 0.012))
        c.drawPath(path, m.stroke(draw.darken(steel, 0.3), 0.005))
        # chunky toy handle along the top edge
        c.drawLine(*pt(z0 - 0.02, top - 0.02), *pt(z1 + 0.02, top - 0.02), m.stroke(draw.darken(handle, 0.18),
                                                                                      0.085))
        c.drawLine(*pt(z0 - 0.02, top - 0.03), *pt(z1 + 0.02, top - 0.03), m.stroke(handle, 0.07))
        c.drawLine(*pt(z0 + 0.02, top - 0.045), *pt(z1 - 0.04, top - 0.045),
                   m.stroke(draw.lighten(handle, 0.45), 0.014))

    # -- run
    def answer_text(self) -> str:
        texts = {"winner_color": f"{self.core_name.capitalize()} inside!",
                 "final_count": f"{m.plural(len(self.cuts), 'slice')}!"}
        return m.outcome_answer(m.hook_kind(self.spec), texts, f"{self.core_name.capitalize()} inside!")

    def run(self) -> RenderResult:
        stats = m.run_scene(self.spec, self.target, self.out, self.step, self.draw_frame)
        if self.spec.hook and self.spec.hook.reveal_answer:
            self.sounds.say(self.arc.answer_voice_t, self.answer_text(), final=True)
        # a soft sparkle in the aftermath of the climax, so the lead-up to the reveal never goes quiet
        self.sounds.add(self.arc.climax + 0.55 * (self.arc.reveal - self.arc.climax), SPARKLE, 0.3, 0.0)
        self.sounds.add(self.arc.reveal + 0.1, SPARKLE, 0.5, 0.0)
        cr = self.crumbs
        if not m.all_finite(cr.x, cr.y, cr.vx, cr.vy):
            self.glitches.append("non_finite_crumb")
        if cr.escaped:
            self.glitches.append(f"crumbs_escaped_tray:{cr.escaped}")
        if cr.tunnelled:
            self.glitches.append(f"crumbs_through_floor:{cr.tunnelled}")
        if self.cut_done != len(self.cuts):
            self.glitches.append(f"cuts_incomplete:{self.cut_done}/{len(self.cuts)}")
        outcome = {
            "winner_color": self.core_name,
            "winner_color_hex": self.spec.palette.colors[self.core_idx],
            "final_count": self.cut_done,
            "answer_text": self.answer_text(),
            "pattern_colors": [self.spec.palette.color_names[self.spec.palette.colors.index(c)]
                               for c in self.spec.palette.colors if m.soften(c, 0.10) in self.band_hex],
        }
        stats.update({"max_objects": cr.total, "crumbs": cr.total})
        chapters = [(0.0, "Start"), (round(self.cut_times[-1], 3), "Final cut")]
        return RenderResult(frames=stats["frames"], duration_s=self.spec.duration_s,
                            events=self.sounds.sorted_events(), outcome=outcome, stats=stats,
                            glitches=self.glitches, chapters=chapters)


# ---------------------------------------------------------------- helpers
def _subdivide(poly: np.ndarray, top: float, band_h: float) -> np.ndarray:
    """Insert vertices where edges cross band boundaries, so each side face strip lies in one band."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        out.append(a)
        ya, yb = a[1], b[1]
        if abs(yb - ya) < 1e-9:
            continue
        k0 = math.ceil((min(ya, yb) - top) / band_h)
        k1 = math.floor((max(ya, yb) - top) / band_h)
        levels = [top + k * band_h for k in range(k0, k1 + 1)]
        levels = [lv for lv in levels if min(ya, yb) < lv < max(ya, yb)]
        levels.sort(reverse=yb < ya)
        for lv in levels:
            f = (lv - ya) / (yb - ya)
            out.append(a + f * (b - a))
    return np.array(out)


def _dist_to_poly(x: float, y: float, poly: np.ndarray) -> float:
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    ap = np.array([x, y]) - a
    t = np.clip((ap * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    proj = a + ab * t[:, None]
    return float(np.min(np.hypot(proj[:, 0] - x, proj[:, 1] - y)))


def _color_dist(a: str, b: str) -> float:
    ra, rb = draw.rgb(a), draw.rgb(b)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(ra, rb, strict=True)))


TEMPLATE = KineticSandTemplate()
