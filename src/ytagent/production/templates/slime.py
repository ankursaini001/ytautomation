"""Slime play: a glossy soft-body slime is poked, pressed and stretched (with optional glitter, beads or foam
balls), or - in color-mixing mode - two slimes are pushed together and folded until they become the mixed color.

The slime is a radial pressure soft body: N rim points on fixed rays from the centre, each a damped spring to its
rest radius, coupled to its neighbours (surface tension), with a uniform pressure that keeps the area constant.
Tools act as constraints (floor, press plate, poke tip, the other slime). Drawn cel-shaded with opaque fills.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
import skia
from pydantic import BaseModel, Field

from ytagent.production import draw
from ytagent.production.base import CHIME, SPARKLE, SPLAT, SQUISH, WHOOSH, RenderResult, validate_params
from ytagent.production.frames import FrameSink
from ytagent.production.spec import Palette, RenderTarget, SceneSpec
from ytagent.production.templates import _materials as m

CONTACT = 0.50  # y where the slime touches the mat
N_RIM = 72

# Kid color mixing (subtractive "paint" mixing as taught in school), explicit colors so the answer is honest.
MIXES: dict[str, tuple[tuple[str, str], tuple[str, str], tuple[str, str]]] = {
    "blue_yellow": (("blue", "#3D7DFF"), ("yellow", "#FFD93D"), ("green", "#43C463")),
    "red_yellow": (("red", "#FF4B4B"), ("yellow", "#FFD93D"), ("orange", "#FF9A2E")),
    "red_blue": (("red", "#FF4B4B"), ("blue", "#3D7DFF"), ("purple", "#9B5BE0")),
    "red_white": (("red", "#FF4B4B"), ("white", "#FFFFFF"), ("pink", "#FF9EBB")),
    "blue_white": (("blue", "#3D7DFF"), ("white", "#FFFFFF"), ("light blue", "#9CCBFF")),
    "green_white": (("green", "#2FBF5B"), ("white", "#FFFFFF"), ("mint green", "#A6EBC0")),
    "purple_white": (("purple", "#9B5BE0"), ("white", "#FFFFFF"), ("lilac", "#CDB2FF")),
}
MixKey = Literal["blue_yellow", "red_yellow", "red_blue", "red_white", "blue_white", "green_white", "purple_white"]
TOOL_COLORS = ("#FF9EBB", "#7FC8F8", "#9BE3A4", "#FFD36E", "#C9A7FF")
PRE_FOLD_S = 9.0  # mix mode: most time the pokes, slide and merge take before the folds
GLITTER = ("#FFFFFF", "#FFE58A", "#D9E4F5", "#FFD1F0")


class SlimeParams(BaseModel):
    mode: Literal["play", "mix"] = "play"
    action: Literal["poke", "press", "stretch", "mixed"] = "mixed"  # play mode
    mix: MixKey = "blue_yellow"  # mix mode
    finish: Literal["glossy", "clear", "pearl"] = "glossy"
    mixin: Literal["none", "glitter", "beads", "foam"] = "none"
    squishes: int = Field(8, ge=3, le=16)  # play mode: squishes incl. the final big press
    folds: int = Field(4, ge=2, le=6)  # mix mode: press-and-fold cycles until fully mixed


class SlimeTemplate:
    key: ClassVar[str] = "slime"
    title: ClassVar[str] = "Satisfying slime play and color mixing"
    description: ClassVar[str] = (
        "A glossy, wobbly cartoon slime sits on a play mat. mode='play': a toy poke stick, a clear press plate "
        "and two stretch pegs squish it again and again (action = poke / press / stretch / mixed) and it jiggles "
        "back each time; the final squish (~2 s before the answer) is a big press that flattens it wide. Params: finish "
        "(glossy / clear / pearl look), mixin (none / glitter / beads / foam balls inside), squishes (3-16, the "
        "count). mode='mix': two slimes of different colors (mix = blue_yellow, red_yellow, red_blue, red_white, "
        "blue_white, green_white, purple_white) are poked, pushed together, then pressed and folded (folds 2-6) "
        "into a marbled swirl that ends fully mixed ~2 s before the answer; the answer is the real kid color-mixing result "
        "(blue + yellow = green, red + yellow = orange, red + blue = purple, red + white = pink, blue + white = "
        "light blue ...). Answerable hooks: winner_color - mix mode 'What color will they make?' (outcome "
        "winner_color = the mixed color name); in play mode winner_color is just the slime's color; final_count "
        "'How many squishes?' (play: squishes; mix: folds). name_colors names both slime colors in mix mode. "
        "Calm, clean, never gross. Good durations 25-58 s."
    )
    params_model: ClassVar[type[BaseModel]] = SlimeParams
    kid_safe: ClassVar[bool] = True
    default_series: ClassVar[str] = "Slime Time"
    hook_kinds: ClassVar[tuple[str, ...]] = ("winner_color", "final_count", "none")
    countable: ClassVar[bool] = True
    min_duration_s: ClassVar[float] = 10.0  # the soft body needs time to settle between actions
    light_background_ok: ClassVar[bool] = False

    def sample_params(self, rng: random.Random, hints: dict[str, Any] | None = None) -> BaseModel:
        sampled = {
            "mode": rng.choice(["play", "mix"]),
            "action": rng.choice(["poke", "press", "stretch", "mixed"]),
            "mix": rng.choice(sorted(MIXES)),
            "finish": rng.choice(["glossy", "clear", "pearl"]),
            "mixin": rng.choice(["none", "glitter", "beads", "foam"]),
            "squishes": rng.randint(6, 12),
            "folds": rng.randint(3, 5),
        }
        return m.build_params(SlimeParams, sampled, hints)

    def supports_hook(self, params: BaseModel, kind: str, palette: Palette) -> bool:
        """Can these params answer ``kind`` truthfully? The mixed color needs mix mode; a count hook ("How many
        squishes?") needs play mode (mix mode counts folds, which a squish question would not tell viewers)."""
        if kind == "winner_color":
            return params.mode == "mix"
        return kind != "final_count" or params.mode == "play"

    def variation_key(self, params: BaseModel) -> tuple:
        p = SlimeParams.model_validate(params.model_dump())
        if p.mode == "mix":
            return ("mix", p.mix, p.finish, p.mixin, p.folds)
        return ("play", p.action, p.finish, p.mixin, m.count_bucket(p.squishes, (6, 11)))

    def render(self, spec: SceneSpec, target: RenderTarget, out: FrameSink) -> RenderResult:
        p = validate_params(self, spec.params)
        return _SlimeScene(spec, p, target, out).run()


# ---------------------------------------------------------------- soft body
class SoftBody:
    """Radial pressure soft body resting on the mat (world units, y down)."""

    K_SPRING = 110.0
    K_TENSION = 0.55
    K_PRESSURE = 260.0
    DAMP = 3.2

    def __init__(self, cx: float, radius: float, aspect: float = 0.68):
        """A dome ``2 * radius`` wide and ``radius * aspect`` tall (centre just above the mat)."""
        self.n = N_RIM
        self.th = np.linspace(0, 2 * math.pi, self.n, endpoint=False)
        self.ux, self.uy = np.cos(self.th), np.sin(self.th)
        self.cx = cx
        self.cy = CONTACT - 0.035
        self.radius = radius
        self.aspect = aspect
        self.base = 1.0 / np.sqrt((self.ux / radius) ** 2 + (self.uy / (radius * aspect)) ** 2)
        self.rest = self.base.copy()
        self.r = self.base.copy()
        self.v = np.zeros(self.n)
        self._floor()
        self.a0 = self.area()

    def area(self) -> float:
        return float(0.5 * np.sum(self.r * np.roll(self.r, -1)) * math.sin(2 * math.pi / self.n))

    def points(self) -> np.ndarray:
        return np.column_stack([self.cx + self.r * self.ux, self.cy + self.r * self.uy])

    def radius_at(self, angle: np.ndarray | float) -> np.ndarray:
        a = np.mod(np.asarray(angle, dtype=np.float64), 2 * math.pi) / (2 * math.pi) * self.n
        i0 = np.floor(a).astype(int) % self.n
        f = a - np.floor(a)
        return self.r[i0] * (1 - f) + self.r[(i0 + 1) % self.n] * f

    def top_y(self) -> float:
        return float(np.min(self.cy + self.r * self.uy))

    def _floor(self) -> None:
        down = self.uy > 1e-6
        lim = (CONTACT - self.cy) / np.where(down, self.uy, 1.0)
        over = down & (self.r > lim)
        self.r[over] = lim[over]
        self.v[over] = np.minimum(self.v[over], 0.0)

    def step(self, dt: float, plate_y: float | None = None, tip: tuple[float, float, float] | None = None,
             wall: tuple[float, int] | None = None) -> None:
        lap = np.roll(self.r, 1) + np.roll(self.r, -1) - 2 * self.r
        dth = 2 * math.pi / self.n
        press = self.K_PRESSURE * (self.a0 - self.area()) / self.a0
        acc = self.K_SPRING * (self.rest - self.r) + self.K_TENSION * lap / dth ** 2 + press - self.DAMP * self.v
        self.v += acc * dt
        self.r += self.v * dt
        self._floor()
        if plate_y is not None:  # press plate from above
            up = self.uy < -1e-6
            lim = (self.cy - plate_y) / np.where(up, -self.uy, 1.0)
            over = up & (self.r > lim)
            self.r[over] = np.maximum(0.02, lim[over])
            self.v[over] = np.minimum(self.v[over], 0.0)
        if tip is not None:  # round poke tip: push rim points out of the disc along their rays
            tx, ty, tr = tip
            dx, dy = tx - self.cx, ty - self.cy
            b = dx * self.ux + dy * self.uy
            disc = b * b - (dx * dx + dy * dy - tr * tr)
            hit = disc > 0
            near = b - np.sqrt(np.where(hit, disc, 0.0))
            inside = hit & (near > 0) & (self.r > near)
            self.r[inside] = np.maximum(0.02, near[inside])
            self.v[inside] = np.minimum(self.v[inside], 0.0)
        if wall is not None:  # the other slime: a vertical plane x = wx; side = +1 keeps x <= wx
            wx, side = wall
            toward = side * self.ux > 1e-6
            lim = side * (wx - self.cx) / np.where(toward, side * self.ux, 1.0)
            over = toward & (self.r > lim)
            self.r[over] = np.maximum(0.02, lim[over])
            self.v[over] = np.minimum(self.v[over], 0.0)

    def ok(self) -> bool:
        return bool(np.all(np.isfinite(self.r)) and np.all(np.isfinite(self.v)) and self.r.min() > 0.0)


def merge_bodies(a: SoftBody, b: SoftBody) -> SoftBody:
    """One body whose outline equals the union of two touching bodies (no visible jump), same total area."""
    cx = (a.cx + b.cx) / 2
    radius = math.sqrt(a.radius ** 2 + b.radius ** 2) * 1.05
    out = SoftBody(cx, radius, a.aspect * 0.9)
    pa, pb = a.points(), b.points()
    steps = np.linspace(0.0, 1.6, 260)
    cy = (a.cy + b.cy) / 2
    out.cy = cy
    r = np.empty(out.n)
    for i in range(out.n):
        xs = cx + steps * out.ux[i]
        ys = cy + steps * out.uy[i]
        inside = m.points_in_polygon(xs, ys, pa) | m.points_in_polygon(xs, ys, pb) | (steps < 0.03)
        first_out = int(np.argmin(inside)) if not inside.all() else len(steps) - 1
        r[i] = steps[max(1, first_out) - 1]
    out.r = r
    out.v = np.zeros(out.n)
    out._floor()
    out.a0 = a.a0 + b.a0
    out.rest = out.base.copy()
    return out


# ---------------------------------------------------------------- actions
@dataclass
class _Action:
    kind: str  # poke | press | stretch | big
    t_peak: float  # moment of maximum squish
    approach: float
    hold: float
    release: float
    x: float = 0.0  # poke position
    depth: float = 0.35  # fraction of the slime's height
    target: int = 0  # which slime (mix mode, before merging)

    @property
    def t0(self) -> float:
        return self.t_peak - self.approach

    @property
    def t1(self) -> float:
        return self.t_peak + self.hold + self.release

    def amount(self, t: float) -> float:
        """0 -> 1 (fully pressed) -> 0."""
        if t <= self.t0 or t >= self.t1:
            return 0.0
        if t < self.t_peak:
            return draw.ease_in_out((t - self.t0) / self.approach)
        if t < self.t_peak + self.hold:
            return 1.0
        return 1.0 - draw.ease_in_out((t - self.t_peak - self.hold) / self.release)


# ---------------------------------------------------------------- scene
class _SlimeScene:
    def __init__(self, spec: SceneSpec, p: SlimeParams, target: RenderTarget, out: FrameSink):
        self.spec, self.p, self.target, self.out = spec, p, target, out
        self.rng = random.Random(spec.seed)
        self.arc = m.Arc.for_duration(spec.duration_s)
        self.sounds = m.SoundLog(self.arc, spec=spec)
        self.layout = draw.Layout.for_target(target)
        self.cam = draw.Camera.fit((-0.78, -0.62, 0.78, 0.94), self.layout.stage)
        self.glitches: list[str] = []
        pal = spec.palette
        self.tool_hex = self.rng.choice(TOOL_COLORS)
        self.count = 0
        self.last_change_t = -10.0
        self.mixed = 0.0
        self.twist = 0.0
        self.merged_t: float | None = None
        span = self.arc.climax - self.arc.start
        # mix mode: the two pokes, the slide and the merge take the first 47% of a short video but at most
        # PRE_FOLD_S, then folds come about every 2.5 s, so a long video never waits on a still blob
        self.pre = min(0.47 * span, PRE_FOLD_S)
        self.n_folds = max(p.folds, round((span - self.pre) / 2.5))
        self.n_squishes = m.paced_count(p.squishes, spec.duration_s)
        if p.mode == "mix":
            (self.name_a, self.hex_a), (self.name_b, self.hex_b), (self.name_m, self.hex_m) = MIXES[p.mix]
            self.bodies = [SoftBody(-0.36, 0.25, 0.85), SoftBody(0.36, 0.25, 0.85)]
            u = self.pre / 0.47
            self.merge_at = self.arc.start + 0.40 * u
            self.slide = (self.arc.start + 0.26 * u, self.merge_at)
            self.actions = self._mix_actions()
            self.answer_name, self.answer_hex = self.name_m, self.hex_m
        else:
            ci = self.rng.randrange(len(pal.colors))
            self.color_hex, self.color_name = pal.colors[ci], pal.color_names[ci]
            self.bodies = [SoftBody(0.0, 0.40, 0.75)]
            self.actions = self._play_actions()
            self.answer_name, self.answer_hex = self.color_name, self.color_hex
            self.merge_at = None
        self.started: set[int] = set()
        self.peaked: set[int] = set()
        self.mixins = self._make_mixins()
        self.sprites = draw.SpriteCache()
        self.mat_hex = m.mat_color(pal)
        self.backdrop = m.Backdrop(target, pal)
        self.backdrop.bake(self._draw_mat)
        self.overlay = m.Overlay(spec, target, self.layout, self.cam, self.arc, self.backdrop, self.rng)
        self.max_area_err = 0.0

    # -- timeline
    def _play_actions(self) -> list[_Action]:
        n = self.n_squishes
        span = self.arc.climax - self.arc.start
        # the first squish starts at once; while the hook is read aloud it comes in slowly, so the count starts
        # at "one" on the first squish
        first = m.first_counted(self.spec, self.sounds, self.arc.start + min(0.55, 0.42 * span / (n - 0.3)) + 0.05,
                                self.arc.start + 0.35 * span)
        period = (self.arc.climax - first) / max(1, n - 1)
        kinds = {"poke": ["poke"], "press": ["press"], "stretch": ["stretch"],
                 "mixed": ["poke", "poke", "press", "stretch"]}[self.p.action]
        acts = []
        for i in range(n):
            t_peak = first + i * period if i < n - 1 else self.arc.climax
            kind = "big" if i == n - 1 else (kinds[i % len(kinds)] if self.p.action != "mixed"
                                             else self.rng.choice(kinds))
            ap = min(0.55, 0.42 * period) if i else max(min(0.55, 0.42 * period), first - self.arc.start - 0.05)
            hold = min(0.25, 0.12 * period) if kind != "big" else min(0.5, 0.2 * period + 0.1)
            rel = min(0.6, 0.38 * period)
            acts.append(_Action(kind, t_peak, ap, hold, rel, x=self.rng.uniform(-0.2, 0.2),
                                depth=self.rng.uniform(0.3, 0.45)))
        return acts

    def _mix_actions(self) -> list[_Action]:
        a = self.arc
        span = self.pre / 0.47  # the pre-fold part keeps its proportions, compressed in long videos
        period = max(0.2, span * 0.1)
        ap, hold, rel = min(0.5, period * 0.45), min(0.2, period * 0.15), min(0.5, period * 0.4)
        t_a = a.start + min(0.07 * span, ap + 0.05)  # the first poke starts at once
        t_b = min(max(a.start + 0.2 * span, t_a + 1.5), a.start + 0.24 * span - hold - rel)  # room to name both
        acts = [
            _Action("poke", t_a, ap, hold, rel, x=-0.36, depth=0.35, target=0),
            _Action("poke", max(t_b, t_a + ap + hold + rel), ap, hold, rel, x=0.36, depth=0.35, target=1),
        ]
        f = self.n_folds
        fold_start = a.start + self.pre
        fp = (a.climax - fold_start) / f
        for i in range(f):
            acts.append(_Action("fold", fold_start + (i + 1) * fp, min(0.7, fp * 0.45), min(0.25, fp * 0.12),
                                min(0.7, fp * 0.35), depth=0.32 + 0.08 * (i == f - 1)))
        return acts

    # -- physics
    def _active(self, t: float) -> _Action | None:
        for act in self.actions:
            if act.t0 < t < act.t1:
                return act
        return None

    def step(self, k: int) -> None:
        t = (k + 1) * m.DT
        # mix mode: slide together, then merge
        if self.merge_at is not None and len(self.bodies) == 2:
            s0, s1 = self.slide
            if t > s0:
                g = draw.ease_in_out(min(1.0, (t - s0) / (s1 - s0)))
                self.bodies[0].cx = -0.36 + 0.2 * g
                self.bodies[1].cx = 0.36 - 0.2 * g
            if t >= self.merge_at:
                self.bodies = [merge_bodies(*self.bodies)]
                self.merged_t = t
                self.sounds.add(t, SQUISH, 0.6, 0.0)
                self.sounds.add(t + 0.1, SPLAT, 0.45, 0.0)
        act = self._active(t)
        for i, a in enumerate(self.actions):
            if t >= a.t0 and i not in self.started:
                self.started.add(i)
                self.sounds.add(t + 0.6 * a.approach, SQUISH, 0.45 + 0.4 * a.depth, m.pan_of(a.x))
            if t >= a.t_peak and i not in self.peaked:
                self.peaked.add(i)
                self._peak(i, a, t)
        for bi, body in enumerate(self.bodies):
            plate = tip = wall = None
            amt = act.amount(t) if act else 0.0
            if act and amt > 0 and (len(self.bodies) == 1 or act.target == bi):
                h = CONTACT - (body.cy - body.base[self.n_up(body)])
                if act.kind == "poke":
                    tr = 0.07
                    tip = (act.x, CONTACT - h - tr + amt * (act.depth * h + tr), tr)
                elif act.kind in ("press", "big", "fold"):
                    depth = {"press": 0.36, "big": 0.5, "fold": act.depth}[act.kind]
                    plate = CONTACT - h - 0.02 + amt * (depth * h + 0.02)
                elif act.kind == "stretch":
                    body.rest = body.base * (1 + 0.45 * amt * body.ux ** 2 - 0.2 * amt * body.uy ** 2)
            if act is None or act.kind != "stretch":
                body.rest = body.base
            if len(self.bodies) == 2:
                wall = (-0.001, 1) if bi == 0 else (0.001, -1)
            body.step(m.DT, plate, tip, wall)
            if body.ok():
                self.max_area_err = max(self.max_area_err, abs(body.area() - body.a0) / body.a0)
            elif "slime_not_finite" not in self.glitches:
                self.glitches.append("slime_not_finite")
        if act and act.kind == "fold" and act.t0 < t <= act.t_peak:
            self.twist += 2.1 * m.DT / act.approach
        if act and act.kind == "fold":
            folds_done = sum(1 for a in self.actions if a.kind == "fold" and a.t_peak <= t)
            total = self.n_folds
            prog = min(1.0, (folds_done + act.amount(t) * (t < act.t_peak)) / total)
            self.mixed = max(self.mixed, prog ** 1.25)

    @staticmethod
    def n_up(body: SoftBody) -> int:
        return int(np.argmin(body.uy))

    def _peak(self, i: int, a: _Action, t: float) -> None:
        pan = m.pan_of(a.x)
        self.sounds.note(t, 0.55 + 0.3 * a.depth, pan)
        last = i == len(self.actions) - 1
        if a.kind == "poke" and self.p.mode == "mix":
            if self.spec.learning.name_colors:
                self.sounds.say(self.sounds.free_at(t), (self.name_a if a.target == 0 else self.name_b).capitalize()
                                + "!")
            return
        self.count += 1
        self.last_change_t = t
        if self.spec.learning.count_aloud:
            self.sounds.count(t + 0.05, self.count)
        if a.kind in ("big", "fold") and last:
            self.sounds.add(t + 0.05, SPLAT, 0.55, 0.0)
            self.sounds.add(t + 0.15, CHIME, 0.5, 0.0)
            self.sounds.add(t + 0.45, SPARKLE, 0.45, 0.0)
        elif a.kind == "stretch":
            self.sounds.add(t + a.hold + 0.5 * a.release, WHOOSH, 0.35, 0.0)

    # -- look
    def _make_mixins(self) -> list[tuple[float, float, float, str, float]]:
        """(angle, radius fraction, size, colour, phase) in body coordinates."""
        kind = self.p.mixin
        if kind == "none":
            return []
        n = {"glitter": 64, "beads": 18, "foam": 28}[kind]
        cols = {"glitter": GLITTER, "beads": tuple(self.spec.palette.colors),
                "foam": tuple(m.soften(c, 0.35) for c in self.spec.palette.colors)}[kind]
        size = {"glitter": 0.017, "beads": 0.024, "foam": 0.02}[kind]
        out = []
        for i in range(n):
            ang = self.rng.uniform(0, 2 * math.pi)
            rad = math.sqrt(self.rng.uniform(0.02, 0.62))
            out.append((ang, rad, size * self.rng.uniform(0.8, 1.2), cols[i % len(cols)],
                        self.rng.uniform(0, 6.28)))
        return out

    def _draw_mat(self, c: skia.Canvas) -> None:
        m.paint_mat(c, self.cam, self.spec.palette, back=0.30, front=0.68, back_w=0.62, front_w=0.76)

    def _palette_for_body(self) -> tuple[str, str | None]:
        if self.p.mode == "play":
            return self.color_hex, None
        mixed = self.mixed
        return draw.mix(self.hex_a, self.hex_m, mixed), draw.mix(self.hex_b, self.hex_m, mixed)

    def draw_frame(self, c: skia.Canvas, t: float) -> None:
        self.overlay.begin(self.out, t)
        cam = self.cam
        act = self._active(t)
        c.save()
        c.translate(cam.ox, cam.oy)
        c.scale(cam.scale, cam.scale)
        behind = act is not None and act.kind in ("poke", "stretch")
        if behind:  # the stick tip sits in the dent; pegs reach into the sides
            self._draw_tool(c, act, t)
        for bi, body in enumerate(self.bodies):
            if self.p.mode == "mix" and len(self.bodies) == 2:
                base, second = (self.hex_a if bi == 0 else self.hex_b), None
            else:
                base, second = self._palette_for_body()
            self._draw_body(c, body, base, second, t)
        if act is not None and not behind:
            self._draw_tool(c, act, t)
        c.restore()
        self.overlay.draw_hook(c, t)
        if t < self.arc.reveal:
            label = "Folds:" if self.p.mode == "mix" else "Squishes:"
            self.overlay.draw_counter(c, t, label, self.count, self.last_change_t)
        else:
            card = f"{self.answer_name.capitalize()}!"
            if m.hook_kind(self.spec) == "final_count":
                card = self.answer_text()
            self.overlay.draw_reveal(c, t, card, self.answer_hex, swatch=self.answer_hex)

    def _draw_body(self, c: skia.Canvas, body: SoftBody, base: str, second: str | None, t: float) -> None:
        pts = body.points()
        path = m.smooth_path(pts)
        finish = self.p.finish
        if finish == "clear":
            fill, rim = draw.mix(base, "#FFFFFF", 0.38), draw.mix(base, "#FFFFFF", 0.1)
        elif finish == "pearl":
            fill, rim = draw.mix(base, "#FFFFFF", 0.22), draw.darken(base, 0.06)
        else:
            fill, rim = base, draw.darken(base, 0.18)
        xs, ys = pts[:, 0], pts[:, 1]
        x0, x1, y0 = float(xs.min()), float(xs.max()), float(ys.min())
        w, h = x1 - x0, CONTACT - y0
        # contact shadow
        c.drawOval(skia.Rect.MakeLTRB(x0 - 0.02, CONTACT - 0.03, x1 + 0.03, CONTACT + 0.035),
                   m.solid(draw.darken(self.mat_hex, 0.16)))
        c.drawPath(path, m.solid(rim))
        c.save()
        c.clipPath(path, doAntiAlias=True)
        cxm = (x0 + x1) / 2
        c.save()
        c.translate(cxm, CONTACT)
        c.scale(0.965, 0.955)
        c.translate(-cxm, -CONTACT - 0.012 / 0.955)
        c.drawPath(path, m.solid(fill))
        c.restore()
        if second is not None:
            self._draw_swirl(c, body, fill, second, finish)
        # soft inner light
        c.save()
        c.translate(x0 + 0.38 * w, y0 + 0.36 * h)
        c.scale(0.62, 0.5)
        c.translate(-(x0 + 0.38 * w), -(y0 + 0.36 * h))
        light = draw.mix(fill if second is None else draw.mix(fill, second, 0.5), "#FFFFFF", 0.16)
        if second is None or self.mixed > 0.95:
            c.drawPath(path, m.solid(light))
        c.restore()
        self._draw_mixins(c, body, t)
        c.restore()
        # glossy highlights along the upper-left rim
        hl = "#FFFFFF"
        alpha = 0.95 if finish != "pearl" else 0.75
        # rim light: the upper-left part of the actual outline, nudged inwards (it follows dents too)
        ang = np.arctan2(pts[:, 1] - body.cy, pts[:, 0] - body.cx)
        sel = (ang > math.radians(-165)) & (ang < math.radians(-112))
        if sel.sum() >= 3:
            arc = pts[sel] + np.array([0.026, 0.03])
            c.drawPath(m.smooth_path(arc, closed=False), m.stroke(hl, 0.02, alpha))
        a2 = math.radians(-100)
        r2 = float(body.radius_at(a2)) - 0.05
        c.drawCircle(body.cx + r2 * math.cos(a2), body.cy + r2 * math.sin(a2), 0.014, m.solid(hl, alpha))
        a3 = math.radians(-30)
        r3 = float(body.radius_at(a3)) - 0.04
        c.drawCircle(body.cx + r3 * math.cos(a3), body.cy + r3 * math.sin(a3), 0.009, m.solid(hl, 0.8 * alpha))
        c.drawPath(path, m.stroke(draw.darken(rim, 0.22), 0.006))

    def _draw_swirl(self, c: skia.Canvas, body: SoftBody, fill: str, second: str, finish: str) -> None:
        """Marbled second colour: one spiral arm (half of each circle around the centre) that twists with
        every fold, warped by the body's shape."""
        if self.p.finish == "clear":
            second = draw.mix(second, "#FFFFFF", 0.38)
        elif finish == "pearl":
            second = draw.mix(second, "#FFFFFF", 0.22)
        s = np.linspace(0.0, 1.0, 48)
        tw = self.twist
        e1 = -math.pi / 2 + tw * s
        e2 = math.pi / 2 + tw * s
        arc_a = np.linspace(e1[-1], e2[-1], 24)

        def pos(scale: np.ndarray, ang: np.ndarray) -> np.ndarray:
            rr = body.radius_at(ang) * scale * 1.04
            return np.column_stack([body.cx + rr * np.cos(ang), body.cy + rr * np.sin(ang)])

        poly = np.vstack([pos(s, e1), pos(np.ones_like(arc_a), arc_a), pos(s[::-1], e2[::-1])])
        c.save()
        cxm = body.cx
        c.translate(cxm, CONTACT)
        c.scale(0.965, 0.955)
        c.translate(-cxm, -CONTACT - 0.012 / 0.955)
        c.drawPath(m.smooth_path(poly), m.solid(second))
        c.restore()

    def _draw_mixins(self, c: skia.Canvas, body: SoftBody, t: float) -> None:
        if not self.mixins:
            return
        kind = self.p.mixin
        sp = self.sprites
        cam_s = self.cam.scale
        for ang, rad, size, col, ph in self.mixins:
            a = ang + 0.08 * math.sin(0.6 * t + ph)
            rr = float(body.radius_at(a)) * rad
            x, y = body.cx + rr * math.cos(a), body.cy + rr * math.sin(a)
            if kind == "glitter":
                tw = 0.6 + 0.4 * math.sin(2.2 * t + ph)
                m.sparkle_star(c, x, y, size * (0.9 + 0.9 * tw), col)
            else:
                c.save()
                c.scale(1 / cam_s, 1 / cam_s)
                sp.draw(c, x * cam_s, y * cam_s, size * cam_s, col, "glossy" if kind == "beads" else "flat")
                c.restore()

    def _draw_tool(self, c: skia.Canvas, act: _Action, t: float) -> None:
        body = self.bodies[0] if len(self.bodies) == 1 else self.bodies[act.target]
        amt = act.amount(t)
        top = body.top_y()
        tool = self.tool_hex
        rest_top = CONTACT - (body.cy - body.base[self.n_up(body)])
        h = CONTACT - rest_top
        enter = min(1.0, (t - act.t0) / 0.25) if t < act.t_peak else min(1.0, (act.t1 - t) / 0.25)
        fade = draw.ease_in_out(max(0.0, enter))  # the tool fades in while it comes down from above (no pop-in)
        lift = (1 - fade) * 0.45
        if fade <= 0.0:
            return
        faded = fade < 0.999
        if act.kind == "poke":
            tr = 0.07
            ty = rest_top - tr + amt * (act.depth * h + tr) - lift
            stick = skia.Rect.MakeLTRB(act.x - 0.035, ty - 0.42, act.x + 0.035, ty)
            if faded:  # a layer only as big as the tool: blended pixels are expensive in this Skia build
                c.saveLayerAlpha(skia.Rect.MakeLTRB(act.x - 0.1, ty - 0.45, act.x + 0.1, ty + 0.1), round(255 * fade))
            c.drawRRect(skia.RRect.MakeRectXY(stick, 0.035, 0.035), m.solid(draw.mix(tool, "#FFFFFF", 0.35)))
            c.drawRect(skia.Rect.MakeLTRB(act.x + 0.012, ty - 0.39, act.x + 0.022, ty - 0.08),
                       m.solid(draw.mix(tool, "#FFFFFF", 0.65)))
            c.drawCircle(act.x, ty, tr, m.solid(draw.darken(tool, 0.12)))
            c.drawCircle(act.x - 0.012, ty - 0.012, tr * 0.8, m.solid(tool))
            c.drawCircle(act.x - 0.03, ty - 0.03, tr * 0.25, m.solid("#FFFFFF", 0.85))
        elif act.kind in ("press", "big", "fold"):
            depth = {"press": 0.36, "big": 0.5, "fold": act.depth}[act.kind]
            py = rest_top - 0.02 + amt * (depth * h + 0.02) - lift
            py = min(py, top + 0.004) if amt > 0 else py
            half = max(0.55, (float(body.points()[:, 0].max() - body.points()[:, 0].min()) / 2) + 0.12)
            half = min(half, 0.76)
            plate = skia.Rect.MakeLTRB(body.cx - half, py - 0.07, body.cx + half, py)
            if faded:
                c.saveLayerAlpha(skia.Rect.MakeLTRB(body.cx - half - 0.02, py - 0.3, body.cx + half + 0.02,
                                                    py + 0.02), round(255 * fade))
            c.drawRRect(skia.RRect.MakeRectXY(plate, 0.035, 0.035), m.solid("#CFE6F7"))
            c.drawRRect(skia.RRect.MakeRectXY(plate.makeInset(0.012, 0.012), 0.025, 0.025),
                        m.solid("#E8F5FF"))
            c.drawLine(body.cx - half + 0.06, py - 0.05, body.cx + half - 0.3, py - 0.05,
                       m.stroke("#FFFFFF", 0.012))
            c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(body.cx - 0.04, py - 0.19, body.cx + 0.04,
                                                                 py - 0.06), 0.02, 0.02),
                        m.solid(draw.darken(tool, 0.1)))
            c.drawCircle(body.cx, py - 0.21, 0.065, m.solid(draw.darken(tool, 0.12)))
            c.drawCircle(body.cx - 0.01, py - 0.22, 0.052, m.solid(tool))
            c.drawCircle(body.cx - 0.025, py - 0.235, 0.016, m.solid("#FFFFFF", 0.85))
        elif act.kind == "stretch":
            pts = body.points()
            i_l, i_r = int(np.argmin(pts[:, 0])), int(np.argmax(pts[:, 0]))
            if faded:
                c.saveLayerAlpha(skia.Rect.MakeLTRB(float(pts[i_l, 0]) - lift - 0.3, body.cy - 0.1,
                                                    float(pts[i_r, 0]) + lift + 0.3, body.cy + 0.14),
                                 round(255 * fade))
            for i, sgn in ((i_l, -1), (i_r, 1)):
                x, y = float(pts[i, 0]), float(body.cy + 0.02)
                x += sgn * lift
                end = x + sgn * 0.16
                c.drawLine(x + sgn * 0.02, y, end, y, m.stroke(draw.darken(tool, 0.12), 0.075))
                c.drawLine(x + sgn * 0.02, y - 0.006, end, y - 0.006, m.stroke(tool, 0.06))
                c.drawCircle(end, y, 0.06, m.solid(draw.darken(tool, 0.12)))
                c.drawCircle(end - 0.008, y - 0.01, 0.05, m.solid(tool))
                c.drawCircle(end - 0.022, y - 0.026, 0.014, m.solid("#FFFFFF", 0.85))
                c.drawCircle(x + sgn * 0.01, y, 0.045, m.solid(draw.darken(tool, 0.12)))
                c.drawCircle(x + sgn * 0.005, y - 0.006, 0.036, m.solid(tool))
        if faded:
            c.restore()

    # -- run
    def answer_text(self) -> str:
        if self.p.mode == "mix":
            mixed = f"{self.name_a.capitalize()} and {self.name_b} make {self.name_m}!"
            texts = {"winner_color": mixed, "final_count": f"{m.plural(self.count, 'fold')}!"}
            return m.outcome_answer(m.hook_kind(self.spec), texts, mixed)
        texts = {"winner_color": f"{self.color_name.capitalize()} slime!",
                 "final_count": f"{m.plural(self.count, 'squish')}!".replace("squishs", "squishes")}
        return m.outcome_answer(m.hook_kind(self.spec), texts, "So squishy!")

    def run(self) -> RenderResult:
        stats = m.run_scene(self.spec, self.target, self.out, self.step, self.draw_frame)
        if self.spec.hook and self.spec.hook.reveal_answer:
            self.sounds.say(self.arc.answer_voice_t, self.answer_text(), final=True)
        # a soft sparkle in the aftermath of the climax, so the lead-up to the reveal never goes quiet
        self.sounds.add(self.arc.climax + 0.55 * (self.arc.reveal - self.arc.climax), SPARKLE, 0.3, 0.0)
        self.sounds.add(self.arc.reveal + 0.1, SPARKLE, 0.5, 0.0)
        if self.p.mode == "mix" and self.mixed < 0.999:
            self.glitches.append(f"not_fully_mixed:{self.mixed:.2f}")
        if self.max_area_err > 0.35:
            self.glitches.append(f"slime_volume_drift:{self.max_area_err:.2f}")
        expected = self.n_folds if self.p.mode == "mix" else self.n_squishes
        if self.count != expected:
            self.glitches.append(f"squish_count:{self.count}/{expected}")
        outcome = {
            "winner_color": self.answer_name,
            "winner_color_hex": self.answer_hex,
            "final_count": self.count,
            "answer_text": self.answer_text(),
        }
        if self.p.mode == "mix":
            outcome["mixed_from"] = [self.name_a, self.name_b]
        stats.update({"max_objects": len(self.bodies) * N_RIM + len(self.mixins),
                      "area_error": round(self.max_area_err, 3)})
        chapters = [(0.0, "Start")]
        if self.merged_t is not None:
            chapters.append((round(self.merged_t, 3), "Mixing"))
        return RenderResult(frames=stats["frames"], duration_s=self.spec.duration_s,
                            events=self.sounds.sorted_events(),
                            outcome=outcome, stats=stats, glitches=self.glitches, chapters=chapters)


TEMPLATE = SlimeTemplate()
