"""Squishy squeeze: cute foam squishies (bun, cloud, star, heart, peach, round face) are pressed by a clear plate,
a roller or a little stamp, then SLOW-RISE back - the satisfying part. Counts every squeeze.

Squishies are memory foam: each keeps a compression field over its width. A tool pressing into it sets the field
to the tool's depth; once the tool lets go, the field relaxes exponentially (the slow rise). The outline, the face
and the details are all deformed by the same field. Drawn cel-shaded with opaque fills.
"""

from __future__ import annotations

import math
import random
from typing import Any, ClassVar, Literal

import numpy as np
import skia
from pydantic import BaseModel, Field

from ytagent.production import draw
from ytagent.production.base import CHIME, SPARKLE, SQUISH, WHOOSH, RenderResult, validate_params
from ytagent.production.frames import FrameSink
from ytagent.production.spec import RenderTarget, SceneSpec
from ytagent.production.templates import _materials as m

Shape = Literal["bun", "cloud", "star", "heart", "peach", "face"]
FLOOR = 0.42  # where the squishies sit
BINS = 48
RISE_TAU = {"slow": 1.1, "medium": 0.65, "fast": 0.35}  # seconds (memory-foam relaxation time)
TOOL_COLORS = ("#FF9EBB", "#7FC8F8", "#9BE3A4", "#FFD36E", "#C9A7FF")
_KERNEL = np.array([1, 3, 6, 8, 6, 3, 1], dtype=float) / 28.0


class SquishyParams(BaseModel):
    shape: Shape = "bun"
    face: bool = True
    tool: Literal["plate", "roller", "stamp"] = "plate"
    count: int = Field(1, ge=1, le=3)  # squishies in a row
    squeezes: int = Field(8, ge=3, le=16)
    rise: Literal["slow", "medium", "fast"] = "slow"


class SquishyTemplate:
    key: ClassVar[str] = "squishy"
    title: ClassVar[str] = "Slow-rising squishy squeeze"
    description: ClassVar[str] = (
        "One to three cute foam squishies sit on a play mat. A clear press plate, a toy roller or a little stamp "
        "squeezes them flat, lets go, and they slowly puff back up (the satisfying part); the last squeeze "
        "(~2 s before the answer) is the deepest. Params: shape (bun / cloud / star / heart / peach / face = round mochi), "
        "face (simple kawaii eyes, blush and smile that squint happily when squeezed; never a brand character), "
        "tool (plate presses all at once, roller rolls across, stamp presses one squishy at a time), count "
        "(1-3 in a row, different colors), squeezes (3-16; at least this many: longer videos get more, about "
        "one every 2.5 s), rise (slow / medium / fast recovery). Answerable "
        "hooks: final_count 'How many squeezes?' (outcome final_count = squeezes). Counting aloud says each "
        "squeeze number; name_colors names the squishy colors at the start. Gentle and calm; good durations "
        "25-58 s (fewer squeezes with slow rise)."
    )
    params_model: ClassVar[type[BaseModel]] = SquishyParams
    kid_safe: ClassVar[bool] = True
    default_series: ClassVar[str] = "Squishy Squeeze"
    hook_kinds: ClassVar[tuple[str, ...]] = ("final_count", "none")
    countable: ClassVar[bool] = True
    min_duration_s: ClassVar[float] = 5.0  # finishes honestly at any Shorts length
    light_background_ok: ClassVar[bool] = True

    def sample_params(self, rng: random.Random, hints: dict[str, Any] | None = None) -> BaseModel:
        sampled = {
            "shape": rng.choice(["bun", "cloud", "star", "heart", "peach", "face"]),
            "face": rng.random() < 0.75,
            "tool": rng.choice(["plate", "roller", "stamp"]),
            "count": rng.choice([1, 1, 2, 3]),
            "squeezes": rng.randint(6, 11),
            "rise": rng.choice(["slow", "slow", "medium", "fast"]),
        }
        return m.build_params(SquishyParams, sampled, hints)

    def variation_key(self, params: BaseModel) -> tuple:
        p = SquishyParams.model_validate(params.model_dump())
        return (p.shape, p.face, p.tool, p.count, p.rise, m.count_bucket(p.squeezes, (6, 11)))

    def render(self, spec: SceneSpec, target: RenderTarget, out: FrameSink) -> RenderResult:
        p = validate_params(self, spec.params)
        return _SquishyScene(spec, p, target, out).run()


# ---------------------------------------------------------------- shapes (unit size: width 1, sits on y = 0)
def _outline(shape: str) -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, 160, endpoint=False)
    if shape == "bun":
        x = 0.5 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.75
        y = -0.27 - 0.34 * np.sign(np.sin(-t)) * np.abs(np.sin(t)) ** 0.9
        pts = np.column_stack([x, np.minimum(y, 0.0)])
    elif shape == "face":
        pts = np.column_stack([0.5 * np.cos(t), -0.36 - 0.4 * np.sin(-t)])
    elif shape == "cloud":
        circles = [(-0.27, -0.2, 0.2), (0.0, -0.34, 0.27), (0.27, -0.21, 0.2), (-0.1, -0.15, 0.17),
                   (0.12, -0.14, 0.18)]
        cy = -0.2
        r = np.zeros_like(t)
        for cx, ccy, cr in circles:
            ux, uy = np.cos(t), -np.sin(t)
            dx, dy = cx, ccy - cy
            b = dx * ux + dy * uy
            disc = b * b - (dx * dx + dy * dy - cr * cr)
            r = np.maximum(r, np.where(disc > 0, b + np.sqrt(np.maximum(disc, 0)), 0))
        pts = np.column_stack([r * np.cos(t), cy - r * np.sin(t)])
    elif shape == "star":
        k = np.arange(10)
        ang = -math.pi / 2 + k * math.pi / 5
        rad = np.where(k % 2 == 0, 0.5, 0.27)
        corners = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
        pts = _round_corners(corners, 0.1)
        pts[:, 1] -= pts[:, 1].max() * 0.985
    elif shape == "heart":
        hx = 16 * np.sin(t) ** 3
        hy = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        pts = np.column_stack([hx, hy]) / 34.0
        pts[:, 1] -= pts[:, 1].max() * 0.85
    else:  # peach
        r = 0.5 * (1 + 0.07 * np.clip(-np.sin(t), 0, None) ** 8)
        pts = np.column_stack([r * np.cos(t) * 0.98, -0.42 - 0.46 * np.sin(-t) * (r / 0.5)])
    pts[:, 1] = np.minimum(pts[:, 1], 0.0)
    return pts


def _round_corners(pts: np.ndarray, r: float, n: int = 8) -> np.ndarray:
    out = []
    k = len(pts)
    for i in range(k):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % k]
        p0 = b + (a - b) * min(0.45, r / np.linalg.norm(a - b))
        p2 = b + (c - b) * min(0.45, r / np.linalg.norm(c - b))
        for s in np.linspace(0, 1, n):
            out.append((1 - s) ** 2 * p0 + 2 * (1 - s) * s * b + s * s * p2)
    return np.array(out)


FACE = {  # eye dx, eye y (fraction of height), eye size (fraction of width)
    "bun": (0.17, 0.42, 0.05), "face": (0.17, 0.5, 0.055), "cloud": (0.13, 0.42, 0.045),
    "star": (0.09, 0.45, 0.04), "heart": (0.14, 0.55, 0.045), "peach": (0.16, 0.45, 0.05),
}


class _Squishy:
    def __init__(self, shape: str, cx: float, width: float, hex_color: str, name: str, tau: float):
        self.shape, self.cx, self.w, self.name, self.tau = shape, cx, width, name, tau
        self.hex = hex_color  # palette colour (for outcomes)
        self.color = m.soften(hex_color, 0.12)  # drawn colour
        self.local = _outline(shape)
        self.height = float(-self.local[:, 1].min())
        self.bins_x = np.linspace(-0.55, 0.55, BINS)  # local units
        self.top = self._top_profile()
        self.comp = np.zeros(BINS)
        edge_y = -self.height * 0.5
        upper = self.local[self.local[:, 1] < edge_y]
        upper = upper[np.argsort(-upper[:, 0])]  # right -> left over the top
        xs = np.linspace(upper[-1, 0], upper[0, 0], 40)
        wave = edge_y + 0.022 * np.sin(np.linspace(0, 7 * math.pi, 40)) + 0.03
        self.crust = np.vstack([upper, np.column_stack([xs, wave])])

    def _top_profile(self) -> np.ndarray:
        top = np.zeros(BINS)
        for i, bx in enumerate(self.bins_x):
            seg = m.clip_poly_x(self.local, bx - 0.012, bx + 0.012)
            top[i] = float(seg[:, 1].min()) if len(seg) else 0.0
        return top  # local y of the top surface (<= 0), 0 where there is no foam

    def top_world(self) -> np.ndarray:
        return FLOOR + self.top * self.w

    def world_x(self) -> np.ndarray:
        return self.cx + self.bins_x * self.w

    def relax(self, dt: float, target: np.ndarray) -> None:
        self.comp = np.maximum(target, self.comp * math.exp(-dt / self.tau))

    def deform(self, pts: np.ndarray) -> np.ndarray:
        """Local unit points -> deformed world points."""
        c = np.interp(pts[:, 0], self.bins_x, self.comp)
        hf = np.clip(-pts[:, 1] / max(self.height, 1e-6), 0.0, 1.0)
        x = pts[:, 0] * (1 + c * (0.3 + 0.22 * np.sin(math.pi * hf)))
        y = pts[:, 1] * (1 - c)
        return np.column_stack([self.cx + x * self.w, FLOOR + y * self.w])

    def squish_amount(self) -> float:
        return float(self.comp.max())


# ---------------------------------------------------------------- scene
class _SquishyScene:
    def __init__(self, spec: SceneSpec, p: SquishyParams, target: RenderTarget, out: FrameSink):
        self.spec, self.p, self.target, self.out = spec, p, target, out
        self.rng = random.Random(spec.seed)
        self.arc = m.Arc.for_duration(spec.duration_s)
        self.sounds = m.SoundLog(self.arc, spec=spec)
        self.layout = draw.Layout.for_target(target)
        self.cam = draw.Camera.fit((-0.82, -0.82, 0.82, 0.82), self.layout.stage)
        self.glitches: list[str] = []
        pal = spec.palette
        idx = list(range(len(pal.colors)))
        self.rng.shuffle(idx)
        n = p.count
        width = {1: 0.95, 2: 0.6, 3: 0.44}[n]
        xs = {1: [0.0], 2: [-0.35, 0.35], 3: [-0.52, 0.0, 0.52]}[n]
        n_sq = self.n_squeezes = m.paced_count(p.squeezes, spec.duration_s)
        span = self.arc.climax - self.arc.start
        approach = min(0.7, 0.32 * span / (n_sq - 0.4))
        # the tool comes down right away; while the hook is read aloud it descends slowly, so the count starts
        # at "one" on the first squeeze
        first = m.first_counted(spec, self.sounds, self.arc.start + approach + 0.05,
                                self.arc.start + 0.35 * span)
        self.period = (self.arc.climax - first) / max(1, n_sq - 1)
        self.approach = min(approach, 0.32 * self.period)
        self.approaches = [max(self.approach, first - self.arc.start - 0.05)] + [self.approach] * (n_sq - 1)
        tau = min(RISE_TAU[p.rise], 0.28 * self.period)
        self.items = [_Squishy(p.shape, x, width, pal.colors[idx[i % len(idx)]],
                               pal.color_names[idx[i % len(idx)]], tau) for i, x in enumerate(xs)]
        self.peaks = [first + i * self.period for i in range(n_sq - 1)] + [self.arc.climax]
        self.depths = [self.rng.uniform(0.42, 0.55) for _ in range(n_sq - 1)] + [0.66]
        self.hold = min(0.35, 0.14 * self.period)
        self.lift = min(0.5, 0.2 * self.period)
        self.tool_hex = self.rng.choice(TOOL_COLORS)
        self.count = 0
        self.last_change_t = -10.0
        self.contact: set[int] = set()
        self.peaked: set[int] = set()
        self.max_comp = 0.0
        self.backdrop = m.Backdrop(target, pal)
        self.backdrop.bake(lambda c: m.paint_mat(c, self.cam, pal, back=0.18, front=0.62, back_w=0.66,
                                                 front_w=0.8))
        self.overlay = m.Overlay(spec, target, self.layout, self.cam, self.arc, self.backdrop, self.rng)
        self.tallest = max(it.height * it.w for it in self.items)

    # -- tool kinematics (pure functions of time)
    def _press(self, t: float) -> tuple[int, float] | None:
        """(squeeze index, 0..1 press amount) of the active squeeze."""
        for i, tp in enumerate(self.peaks):
            t0, t1 = tp - self.approaches[i], tp + self.hold + self.lift
            if t0 <= t <= t1:
                if t < tp:
                    return i, draw.ease_in_out((t - t0) / self.approaches[i])
                if t < tp + self.hold:
                    return i, 1.0
                return i, 1.0 - draw.ease_in_out((t - tp - self.hold) / self.lift)
        return None

    def tool_state(self, t: float) -> dict[str, Any] | None:
        act = self._press(t)
        if act is None:
            return None
        i, amt = act
        depth = self.depths[i]
        kind = self.p.tool
        if kind == "plate":
            top = FLOOR - self.tallest
            return {"kind": kind, "i": i, "amt": amt,
                    "y": top - 0.12 * (1 - amt) + amt * depth * self.tallest, "x": 0.0}
        if kind == "stamp":
            it = self.items[i % len(self.items)]
            top = FLOOR - it.height * it.w
            return {"kind": kind, "i": i, "amt": amt, "x": it.cx, "item": i % len(self.items),
                    "y": top - 0.12 * (1 - amt) + amt * depth * it.height * it.w}
        tp = self.peaks[i]
        t0, t1 = tp - self.approaches[i], tp + self.hold + self.lift
        g = (t - t0) / (t1 - t0)
        x = -0.75 + 1.5 * draw.ease_in_out(g)
        r = 0.13
        bottom = FLOOR - self.tallest * (1 - depth * min(1.0, amt * 1.6))
        return {"kind": kind, "i": i, "amt": amt, "x": x, "y": bottom - r, "r": r}

    def _target(self, it: _Squishy, tool: dict[str, Any] | None) -> np.ndarray:
        if tool is None:
            return np.zeros(BINS)
        top = it.top_world()
        h = FLOOR - top
        wx = it.world_x()
        if tool["kind"] == "plate":
            bottom = np.full(BINS, tool["y"])
        elif tool["kind"] == "stamp":
            if tool["item"] != self.items.index(it):
                return np.zeros(BINS)
            half = 0.36 * it.w
            inside = np.abs(wx - tool["x"]) < half
            edge = np.clip(1 - (np.abs(wx - tool["x"]) - half * 0.8) / (half * 0.4), 0, 1)
            bottom = np.where(inside, tool["y"] + (1 - edge) * 0.04, -10.0)
        else:
            dx = wx - tool["x"]
            r = tool["r"]
            under = np.abs(dx) < r
            bottom = np.where(under, tool["y"] + np.sqrt(np.maximum(r * r - dx * dx, 0)), -10.0)
        pen = np.clip((bottom - top) / np.maximum(h, 1e-6), 0.0, 0.8)
        pen = np.convolve(np.pad(pen, 3, mode="edge"), _KERNEL, mode="valid")  # soft foam, no sharp creases
        return np.where(h > 0.01, pen, 0.0)

    # -- physics
    def step(self, k: int) -> None:
        t = (k + 1) * m.DT
        tool = self.tool_state(t)
        for it in self.items:
            it.relax(m.DT, self._target(it, tool))
            self.max_comp = max(self.max_comp, it.squish_amount())
            if not np.all(np.isfinite(it.comp)) and "squishy_not_finite" not in self.glitches:
                self.glitches.append("squishy_not_finite")
        if tool is not None:
            i = tool["i"]
            if i not in self.contact and any(it.squish_amount() > 0.03 for it in self.items):
                self.contact.add(i)
                self.sounds.add(t, SQUISH, 0.5 + 0.3 * self.depths[i], m.pan_of(tool["x"]))
            if i not in self.peaked and t >= self.peaks[i]:
                self.peaked.add(i)
                self._peak(i, t, tool["x"])
        if self.spec.learning.name_colors and k == 0:
            names = [it.name for it in self.items]
            line = names[0].capitalize() + "!" if len(names) == 1 else (
                ", ".join(n.capitalize() for n in names[:-1]) + " and " + names[-1] + "!")
            self.sounds.say(self.sounds.free_at(min(0.6, self.arc.start * 0.6)), line)  # after the hook

    def _peak(self, i: int, t: float, x: float) -> None:
        self.count += 1
        self.last_change_t = t
        self.sounds.note(t, 0.5 + 0.35 * self.depths[i], m.pan_of(x))
        if self.spec.learning.count_aloud:
            self.sounds.count(t + 0.05, self.count)
        self.sounds.add(t + self.hold + 0.6 * self.lift, WHOOSH, 0.25, m.pan_of(x))
        if i == len(self.peaks) - 1:
            self.sounds.add(t + 0.1, CHIME, 0.5, 0.0)
            self.sounds.add(t + 0.5, SPARKLE, 0.45, 0.0)

    # -- drawing
    def draw_frame(self, c: skia.Canvas, t: float) -> None:
        self.overlay.begin(self.out, t)
        cam = self.cam
        tool = self.tool_state(t)
        c.save()
        c.translate(cam.ox, cam.oy)
        c.scale(cam.scale, cam.scale)
        for it in self.items:
            self._draw_squishy(c, it, t)
        if tool is not None:
            self._draw_tool(c, tool)
        c.restore()
        self.overlay.draw_hook(c, t)
        if t < self.arc.reveal:
            self.overlay.draw_counter(c, t, "Squeezes:", self.count, self.last_change_t)
        else:
            self.overlay.draw_reveal(c, t, self.answer_text(), self.items[0].color)

    def _draw_squishy(self, c: skia.Canvas, it: _Squishy, t: float) -> None:
        pts = it.deform(it.local)
        path = m.smooth_path(pts)
        base = it.color
        x0, x1 = float(pts[:, 0].min()), float(pts[:, 0].max())
        y0 = float(pts[:, 1].min())
        w, h = x1 - x0, FLOOR - y0
        mat = m.mat_color(self.spec.palette)
        c.drawOval(skia.Rect.MakeLTRB(x0 - 0.02, FLOOR - 0.025, x1 + 0.03, FLOOR + 0.03),
                   m.solid(draw.darken(mat, 0.16)))
        c.drawPath(path, m.solid(draw.darken(base, 0.2)))
        c.save()
        c.clipPath(path, doAntiAlias=True)
        cxm = (x0 + x1) / 2
        c.save()
        c.translate(cxm - 0.012, FLOOR)
        c.scale(0.97, 0.955)
        c.translate(-cxm, -FLOOR - 0.014)
        c.drawPath(path, m.solid(base))
        c.restore()
        if it.shape == "bun":  # golden-baked top with a soft wavy edge
            c.drawPath(m.smooth_path(it.deform(it.crust)), m.solid(draw.darken(base, 0.08)))
        c.save()
        c.translate(x0 + 0.36 * w, y0 + 0.32 * h)
        c.scale(0.55, 0.42)
        c.translate(-(x0 + 0.36 * w), -(y0 + 0.32 * h))
        c.drawPath(path, m.solid(draw.lighten(base, 0.18)))
        c.restore()
        c.restore()
        if it.shape == "peach":
            self._peach_details(c, it)
        if self.p.face:
            self._face(c, it)
        centre = pts.mean(axis=0)
        far = pts[int(np.argmax((pts - centre) @ np.array([-0.55, -0.83])))]
        hx, hy = centre + 0.72 * (far - centre)
        c.drawOval(skia.Rect.MakeXYWH(hx - 0.05 * w, hy - 0.025 * h - 0.006, 0.1 * w, 0.05 * h + 0.012),
                   m.solid("#FFFFFF", 0.9))
        c.drawCircle(hx + 0.08 * w, hy - 0.01, 0.012, m.solid("#FFFFFF", 0.9))
        c.drawPath(path, m.stroke(draw.darken(base, 0.35), 0.007))

    def _peach_details(self, c: skia.Canvas, it: _Squishy) -> None:
        hgt = it.height
        crease = it.deform(np.column_stack([np.full(12, 0.06) + 0.05 * np.sin(np.linspace(0, 2.5, 12)),
                                            np.linspace(-hgt * 0.98, -hgt * 0.55, 12)]))
        c.drawPath(m.smooth_path(crease, closed=False), m.stroke(draw.darken(it.color, 0.18), 0.012))
        leaf_base = it.deform(np.array([[0.04, -hgt * 0.99]]))[0]
        c.save()
        c.translate(*leaf_base)
        c.rotate(-28)
        c.drawOval(skia.Rect.MakeXYWH(0.0, -0.035 * it.w / 0.6, 0.2 * it.w, 0.07 * it.w / 0.6 * 0.6),
                   m.solid("#5DBB63"))
        c.drawLine(0.01, 0.0, 0.17 * it.w, 0.0, m.stroke("#3E9A47", 0.006))
        c.restore()

    def _face(self, c: skia.Canvas, it: _Squishy) -> None:
        dx, fy, es = FACE[it.shape]
        hgt = it.height
        squish = float(np.interp(0.0, it.bins_x, it.comp))
        ink = "#3A2A3A"
        eyes = it.deform(np.array([[-dx, -hgt * fy], [dx, -hgt * fy]]))
        er = es * it.w
        for k, (ex, ey) in enumerate(eyes):
            if squish > 0.33:  # happy squint: > <
                s = er * 1.1
                sg = 1 if k == 0 else -1
                path = skia.Path()
                path.moveTo(ex - sg * s, ey - s * 0.8)
                path.lineTo(ex + sg * s * 0.6, ey)
                path.lineTo(ex - sg * s, ey + s * 0.8)
                c.drawPath(path, m.stroke(ink, er * 0.45))
            else:
                ry = er * (1.25 - 0.9 * squish)
                c.drawOval(skia.Rect.MakeLTRB(ex - er, ey - ry, ex + er, ey + ry), m.solid(ink))
                c.drawCircle(ex - er * 0.35, ey - ry * 0.4, er * 0.38, m.solid("#FFFFFF"))
                c.drawCircle(ex + er * 0.35, ey + ry * 0.35, er * 0.16, m.solid("#FFFFFF"))
        cheeks = it.deform(np.array([[-dx * 1.55, -hgt * (fy - 0.13)], [dx * 1.55, -hgt * (fy - 0.13)]]))
        blush = draw.mix(it.color, "#FF6F91", 0.55)
        for bx, by in cheeks:
            c.drawOval(skia.Rect.MakeLTRB(bx - er * 1.2, by - er * 0.55, bx + er * 1.2, by + er * 0.55),
                       m.solid(blush))
        mouth = it.deform(np.array([[0.0, -hgt * (fy - 0.1)]]))[0]
        mw = er * 0.9
        if squish > 0.33:
            c.drawOval(skia.Rect.MakeLTRB(mouth[0] - mw * 0.55, mouth[1] - mw * 0.35, mouth[0] + mw * 0.55,
                                          mouth[1] + mw * 0.65), m.solid(ink))
        else:
            path = skia.Path()
            path.moveTo(mouth[0] - mw, mouth[1] - mw * 0.25)
            path.quadTo(mouth[0] - mw * 0.5, mouth[1] + mw * 0.55, mouth[0], mouth[1] - mw * 0.05)
            path.quadTo(mouth[0] + mw * 0.5, mouth[1] + mw * 0.55, mouth[0] + mw, mouth[1] - mw * 0.25)
            c.drawPath(path, m.stroke(ink, er * 0.32))

    def _draw_tool(self, c: skia.Canvas, tool: dict[str, Any]) -> None:
        col = self.tool_hex
        kind = tool["kind"]
        if kind == "plate":
            y = tool["y"]
            half = min(0.8, max(it.cx + it.w * 0.6 for it in self.items))
            plate = skia.Rect.MakeLTRB(-half, y - 0.065, half, y)
            c.drawRRect(skia.RRect.MakeRectXY(plate, 0.03, 0.03), m.solid("#CFE6F7"))
            c.drawRRect(skia.RRect.MakeRectXY(plate.makeInset(0.012, 0.012), 0.022, 0.022), m.solid("#E8F5FF"))
            c.drawLine(-half + 0.06, y - 0.045, half - 0.3, y - 0.045, m.stroke("#FFFFFF", 0.012))
            self._knob(c, 0.0, y - 0.065, col)
        elif kind == "stamp":
            x, y = tool["x"], tool["y"]
            it = self.items[tool["item"]]
            half = 0.36 * it.w
            block = skia.Rect.MakeLTRB(x - half, y - 0.12, x + half, y)
            c.drawRRect(skia.RRect.MakeRectXY(block, 0.04, 0.04), m.solid(draw.darken(col, 0.12)))
            c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(x - half, y - 0.12, x + half, y - 0.025),
                                              0.04, 0.04), m.solid(col))
            c.drawLine(x - half + 0.04, y - 0.095, x + half * 0.3, y - 0.095, m.stroke("#FFFFFF", 0.012, 0.8))
            self._knob(c, x, y - 0.12, col)
        else:
            x, y, r = tool["x"], tool["y"], tool["r"]
            c.drawLine(x, y, x, y - 0.42, m.stroke(draw.darken(col, 0.15), 0.035))
            c.drawLine(x, y - 0.42, x - 0.08, y - 0.5, m.stroke(draw.darken(col, 0.15), 0.035))
            c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(x - 0.2, y - 0.56, x - 0.04, y - 0.47),
                                              0.045, 0.045), m.solid(col))
            c.drawCircle(x, y, r, m.solid("#D6E9F8"))
            c.drawCircle(x, y, r * 0.82, m.solid("#EAF5FF"))
            c.drawCircle(x, y, r * 0.22, m.solid(draw.darken(col, 0.1)))
            c.drawCircle(x - r * 0.45, y - r * 0.45, r * 0.12, m.solid("#FFFFFF"))
            c.drawCircle(x, y, r, m.stroke("#9DB7CC", 0.006))

    @staticmethod
    def _knob(c: skia.Canvas, x: float, y: float, col: str) -> None:
        c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(x - 0.035, y - 0.12, x + 0.035, y + 0.005),
                                          0.02, 0.02), m.solid(draw.darken(col, 0.1)))
        c.drawCircle(x, y - 0.14, 0.06, m.solid(draw.darken(col, 0.12)))
        c.drawCircle(x - 0.01, y - 0.15, 0.048, m.solid(col))
        c.drawCircle(x - 0.024, y - 0.165, 0.014, m.solid("#FFFFFF", 0.85))

    # -- run
    def answer_text(self) -> str:
        texts = {"final_count": f"{m.plural(self.count, 'squeeze')}!"}
        return m.outcome_answer(m.hook_kind(self.spec), texts, "So squishy!")

    def run(self) -> RenderResult:
        stats = m.run_scene(self.spec, self.target, self.out, self.step, self.draw_frame)
        if self.spec.hook and self.spec.hook.reveal_answer:
            self.sounds.say(self.arc.answer_voice_t, self.answer_text(), final=True)
        # a soft sparkle in the aftermath of the climax, so the lead-up to the reveal never goes quiet
        self.sounds.add(self.arc.climax + 0.55 * (self.arc.reveal - self.arc.climax), SPARKLE, 0.3, 0.0)
        self.sounds.add(self.arc.reveal + 0.1, SPARKLE, 0.5, 0.0)
        if self.count != self.n_squeezes:
            self.glitches.append(f"squeeze_count:{self.count}/{self.n_squeezes}")
        if self.max_comp > 0.85:
            self.glitches.append(f"over_compressed:{self.max_comp:.2f}")
        names = [it.name for it in self.items]
        outcome = {
            "final_count": self.count,
            "answer_text": self.answer_text(),
            "winner_color": names[0],
            "winner_color_hex": self.items[0].hex,
            "squishy_colors": names,
        }
        stats.update({"max_objects": len(self.items), "max_compression": round(self.max_comp, 3)})
        return RenderResult(frames=stats["frames"], duration_s=self.spec.duration_s,
                            events=self.sounds.sorted_events(), outcome=outcome, stats=stats,
                            glitches=self.glitches, chapters=[(0.0, "Start")])


TEMPLATE = SquishyTemplate()
