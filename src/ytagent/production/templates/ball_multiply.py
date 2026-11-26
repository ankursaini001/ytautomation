"""Multiplying balls in a jar, then BLAST: every wall hit adds a ball until the jar is full, then it breaks open."""

from __future__ import annotations

import math
import random
import time
from typing import Any, ClassVar, Literal

import numpy as np
import skia
from pydantic import BaseModel, Field

from ytagent.production import draw
from ytagent.production.base import CHIME, CLICK, SPARKLE, WHOOSH, RenderResult, validate_params
from ytagent.production.frames import FrameSink
from ytagent.production.spec import Palette, RenderTarget, SceneSpec
from ytagent.production.templates._physics import (
    DT,
    TAU,
    Container,
    Fragments,
    Pacing,
    SimBase,
    Sparkles,
    Stage,
    Trails,
    bounce_in,
    build_outcome,
    color_title,
    join_names,
    pan_of,
    resample_closed,
    reveal_color,
    reveal_events,
    rotate,
    set_speed,
    show_reveal,
)
from ytagent.production.templates._physics import result as make_result

GAP_HALF = 0.62  # half-angle of the opening for the "gap" blast (radians, centred straight down)
# sizing="fixed": balls keep this radius (or the full-jar size if bigger) and only get smaller once the jar would
# otherwise be packed too tight, so a big cap never opens on a few tiny dots in an empty jar
FIXED_MIN_R = 0.06
PACKING = 0.62  # fraction of the jar area the balls cover when it is full


class BallMultiplyParams(BaseModel):
    jar: Literal["circle", "hexagon", "rounded_square", "octagon"] = "circle"
    spin: Literal["none", "slow"] = "none"  # polygon jars can turn slowly
    rule: Literal["split", "spawn_center", "spawn_wall"] = "split"
    start_colors: int = Field(2, ge=1, le=6)
    cap: int = Field(500, ge=200, le=900)
    sizing: Literal["fixed", "shrink"] = "shrink"
    speed: float = Field(1.0, ge=0.6, le=1.5)
    gravity: bool = False
    blast: Literal["shatter", "gap"] = "shatter"
    trails: bool = True


class BallMultiply:
    key: ClassVar[str] = "ball_multiply"
    title: ClassVar[str] = "Multiplying balls in a jar, then BLAST"
    description: ClassVar[str] = (
        "Glossy balls bounce inside a jar; every wall hit adds a ball (newborn balls rest a moment before they can "
        "multiply), the count climbs slowly then races up until the jar is full, the jar wobbles and cracks, and at "
        "about 2 s before the answer card it BLASTS: the wall shatters into flying pieces (blast='shatter') or a gap opens at "
        "the bottom and the balls pour out (blast='gap'), with a burst of sparkles and a soft whoosh, never a flash. "
        "Params: jar = circle | hexagon | rounded_square | octagon (spin='slow' turns polygon jars); rule = split "
        "(the ball that hits splits in two) | spawn_center (a new ball pops out of the middle) | spawn_wall (a new "
        "ball appears where the hit was); start_colors 1-6 balls of different colors race (every new ball copies "
        "its parent's color); cap 200-900 = balls when the jar is full; sizing = shrink (one big ball at the start, "
        "balls get smaller as the jar fills) | fixed; gravity on/off; speed 0.6-1.5; trails on/off. Answerable "
        "hooks: final_count = balls in the jar when it breaks (outcome final_count, usually the cap), e.g. 'How many "
        "balls before the jar breaks?'; winner_color = color with the most balls at the blast (outcome "
        "winner_color; needs start_colors >= 2), e.g. 'Which color fills the jar most?'. Counting aloud says the "
        "powers of two. Good durations: 25-60 s (Shorts 30-55 s)."
    )
    params_model: ClassVar[type[BaseModel]] = BallMultiplyParams
    kid_safe: ClassVar[bool] = True
    default_series: ClassVar[str] = "Ball Multiply"
    hook_kinds: ClassVar[tuple[str, ...]] = ("final_count", "winner_color")
    countable: ClassVar[bool] = True
    min_duration_s: ClassVar[float] = 5.0  # finishes honestly at any Shorts length
    light_background_ok: ClassVar[bool] = False

    def sample_params(self, rng: random.Random, hints: dict[str, Any] | None = None) -> BallMultiplyParams:
        jar = rng.choice(["circle", "circle", "hexagon", "rounded_square", "octagon"])
        vals: dict[str, Any] = {
            "jar": jar,
            "spin": "none" if jar == "circle" else rng.choice(["none", "slow"]),
            "rule": rng.choice(["split", "spawn_center", "spawn_wall"]),
            "start_colors": rng.choice([1, 2, 2, 3, 3, 4]),
            "cap": rng.choice([256, 300, 400, 512, 600, 700, 800]),
            "sizing": rng.choice(["shrink", "shrink", "fixed"]),
            "speed": round(rng.uniform(0.8, 1.3), 2),
            "gravity": rng.random() < 0.3,
            "blast": rng.choice(["shatter", "shatter", "gap"]),
            "trails": rng.random() < 0.7,
        }
        return _apply_hints(BallMultiplyParams, vals, hints)

    def supports_hook(self, params: BaseModel, kind: str, palette: Palette) -> bool:
        """Can these params answer ``kind`` truthfully (a color race needs two or more colors)?"""
        return kind != "winner_color" or params.start_colors >= 2

    def variation_key(self, params: BaseModel) -> tuple:
        p = BallMultiplyParams.model_validate(params.model_dump())
        spin = "none" if p.jar == "circle" else p.spin
        colors = "1" if p.start_colors == 1 else ("2-3" if p.start_colors <= 3 else "4+")
        cap = "s" if p.cap <= 350 else ("m" if p.cap <= 650 else "l")
        return (p.jar, spin, p.rule, colors, cap, p.sizing, p.gravity, p.blast)

    def render(self, spec: SceneSpec, target: RenderTarget, out: FrameSink) -> RenderResult:
        p = validate_params(self, spec.params)
        sim = _Sim(spec, BallMultiplyParams.model_validate(p.model_dump()))
        stage = Stage(spec, target, out, world_half=1.1, count_label="balls", glass=sim.jar)
        draw_s = 0.0
        for t in stage.frames():
            sim.advance_to(t)
            t0 = time.perf_counter()
            _draw(stage, sim, t)
            draw_s += time.perf_counter() - t0
        sim.finish()
        return make_result(sim, stage.n_frames, sim.outcome, sim.chapters, draw_s)


def _apply_hints(model: type[BaseModel], vals: dict[str, Any], hints: dict[str, Any] | None) -> Any:
    """Apply each valid planner hint over the sampled values (an invalid hint is ignored, never raises)."""
    for k, v in (hints or {}).items():
        if k not in model.model_fields:
            continue
        trial = dict(vals, **{k: v})
        try:
            model.model_validate(trial)
        except ValueError:
            continue
        vals = trial
    return model.model_validate(vals)


# ---------------------------------------------------------------- simulation
class _Sim(SimBase):
    def __init__(self, spec: SceneSpec, p: BallMultiplyParams):
        super().__init__(spec)
        self.p = p
        self.rng = np.random.default_rng(spec.seed)
        self.fx_rng = np.random.default_rng([spec.seed, 7])
        pal = spec.palette
        self.pace = Pacing.for_duration(spec.duration_s)
        omega = (0.35 if self.rng.random() < 0.5 else -0.35) if p.spin == "slow" else 0.0
        self.jar = Container(p.jar, 1.0, omega=omega)
        self.wall_width = 0.035
        n_col = max(1, min(p.start_colors, len(pal.colors)))
        order = list(self.rng.permutation(len(pal.colors))[:n_col])
        self.color_order = [int(c) for c in order]
        self.n0 = n_col
        self.cap = max(p.cap, n_col + 1)
        area = self._area()
        self.area = area
        self.r_full = math.sqrt(PACKING * area / (self.cap * math.pi))
        if p.sizing == "shrink":
            self.r_start = min(0.12, self.jar.inradius * 0.16)
        else:
            self.r_start = max(self.r_full, FIXED_MIN_R)
        self.speed = 1.0 * p.speed
        self.gravity = 2.2 if p.gravity else 0.0
        cap = self.cap
        self.x, self.y = np.zeros(cap), np.zeros(cap)
        self.vx, self.vy = np.zeros(cap), np.zeros(cap)
        self.born, self.ready = np.zeros(cap), np.zeros(cap)
        self.color = np.zeros(cap, int)
        self.alive = np.zeros(cap, bool)
        self.n = 0
        for k in range(n_col):
            ang = TAU * k / n_col + self.rng.uniform(-0.4, 0.4)
            rad = 0.35 * self.jar.inradius if n_col > 1 else 0.0
            va = self.rng.uniform(0, 2 * math.pi)
            self._add(rad * math.cos(ang), rad * math.sin(ang), self.speed * math.cos(va),
                      self.speed * math.sin(va), self.color_order[k], born=-1.0, ready=0.4)
        # pacing: the jar should be full a few seconds before the blast
        self.t_start = 0.4
        self.t_full = max(self.t_start + 0.3, self.pace.climax - min(4.0, 0.1 * spec.duration_s))
        self.t2 = (self.t_full - self.t_start) / max(1e-6, math.log2(self.cap / self.n0))
        self.full_at: float | None = None
        self.blasted = False
        self.t_blast = self.pace.climax
        self.radius = self.r_start
        self.sparkles = Sparkles(self.fx_rng)
        self.fragments = Fragments()
        self.trails = Trails()
        self.cracks: list[tuple[float, float, np.ndarray]] = []  # (time, outline position 0..1, zigzag)
        self._next_crack = math.inf
        self.next_power = 1
        while self.next_power <= self.n0:
            self.next_power *= 2
        self.bump_t = -10.0
        self.leader: int | None = None
        self._lead_said = -10.0
        self.outcome: dict = {}
        self.chapters: list[tuple[float, str]] = [(0.0, "Start")]
        self.first_to: dict[int, float] = {}
        if spec.learning.name_colors and n_col >= 1:
            names = [pal.color_names[c] for c in self.color_order]
            self.audio.voice(0.6, color_title(join_names(names)) + "!", force=True)  # after the spoken hook
        self.audio.voice_cutoff = self.pace.reveal - 1.0

    def _area(self) -> float:
        j = self.jar
        if j.n == 0:
            return math.pi * j.apothem ** 2
        return j.n * j.apothem ** 2 * math.tan(math.pi / j.n) - (j.n * math.tan(math.pi / j.n) - math.pi) * j.rho ** 2

    def _add(self, x: float, y: float, vx: float, vy: float, color: int, born: float, ready: float) -> None:
        i = self.n
        self.x[i], self.y[i], self.vx[i], self.vy[i] = x, y, vx, vy
        self.color[i], self.born[i], self.ready[i] = color, born, ready
        self.alive[i] = True
        self.n += 1

    def _cooldown(self) -> float:
        """Rest time before a ball can multiply again: keeps the count on a smooth exponential schedule."""
        u = min(1.0, max(0.0, (self.t - self.t_start) / (self.t_full - self.t_start)))
        sched = self.n0 * (self.cap / self.n0) ** u
        ratio = self.n / sched
        return float(np.clip(self.t2 * 0.9 * ratio ** 2 - 0.45 / self.speed, 0.05, 6 * self.t2))

    def _ball_radius(self) -> float:
        if self.p.sizing == "fixed":
            packed = math.sqrt(PACKING * self.area / (max(self.n, 1) * math.pi))
            return max(self.r_full, min(self.r_start, packed))
        return max(self.r_full, self.r_start * (self.n0 / max(self.n, 1)) ** 0.3)

    def step(self) -> None:
        t, n = self.t, self.n
        x, y, vx, vy = self.x[:n], self.y[:n], self.vx[:n], self.vy[:n]
        alive = self.alive[:n]
        if self.blasted:
            self._step_after_blast(x, y, vx, vy, alive)
            return
        if self.gravity:
            vy += self.gravity * DT
        x += vx * DT
        y += vy * DT
        r = self.radius
        idx, vn, deep = bounce_in(self.jar, t, x, y, vx, vy, r)
        if deep:
            self.glitch("tunnelling", f"{deep} ball(s) went deep into the wall")
        if idx.size:
            self._on_hits(idx, vn)
        d, _, _ = self.jar.sdf(x, y, t)
        if (d + r > 0.02).any():
            self.glitch("escape", "a ball left the jar before the blast")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            self.glitch("nan", "non-finite ball position")
        self.radius = self._ball_radius()
        self.trails.sample(self.i, x, y)
        self.stats["max_objects"] = max(self.stats["max_objects"], self.n)
        if self.n > self.cap:
            self.glitch("object_cap", f"{self.n} balls is more than the cap of {self.cap}")
        if self.full_at is not None and t >= self._next_crack:
            self._crack()
        if t >= self.t_blast:
            self._blast()

    def _on_hits(self, idx: np.ndarray, vn: np.ndarray) -> None:
        t = self.t
        for k, i in enumerate(idx):
            i = int(i)
            loud = 0.35 + 0.5 * min(1.0, float(vn[k]) / max(self.speed, 1e-6))
            self.audio.note(t, loud, pan_of(float(self.x[i])))
            if self.gravity:
                s = math.hypot(self.vx[i], self.vy[i])
                if s < 0.7 * self.speed or s > 2.6 * self.speed:
                    set_speed(self.vx, self.vy, np.array([i]), float(np.clip(s, 0.7 * self.speed, 2.6 * self.speed)))
            else:
                # a small scatter keeps paths from repeating and the jar evenly filled
                ang = self.rng.uniform(-0.12, 0.12)
                self.vx[i], self.vy[i] = rotate(float(self.vx[i]), float(self.vy[i]), ang)
                set_speed(self.vx, self.vy, np.array([i]), self.speed)
            if self.n < self.cap and t >= self.ready[i]:
                self._spawn(i)

    def _spawn(self, i: int) -> None:
        t, p = self.t, self.p
        vx, vy = float(self.vx[i]), float(self.vy[i])
        x, y = float(self.x[i]), float(self.y[i])
        ang = self.rng.uniform(0.35, 0.9) * (1 if self.rng.random() < 0.5 else -1)
        if p.rule == "split":
            self.vx[i], self.vy[i] = rotate(vx, vy, -ang / 2)
            nvx, nvy = rotate(vx, vy, ang / 2)
        elif p.rule == "spawn_center":
            va = self.rng.uniform(0, 2 * math.pi)
            x, y = self.rng.uniform(-0.03, 0.03), self.rng.uniform(-0.03, 0.03)
            nvx, nvy = self.speed * math.cos(va), self.speed * math.sin(va)
        else:  # spawn_wall: appears at the hit point, heading back inwards at a new angle
            nvx, nvy = rotate(vx, vy, ang)
        g = self._cooldown()
        self.ready[i] = t + g
        self._add(x, y, nvx, nvy, int(self.color[i]), born=t, ready=t + g)
        if self.n >= self.next_power:
            self._milestone(self.next_power)
            while self.next_power <= self.n:
                self.next_power *= 2
        counts = np.bincount(self.color[: self.n], minlength=len(self.spec.palette.colors))
        top = int(counts[self.color[i]])
        self.first_to.setdefault(top * 100 + int(self.color[i]), t)
        self._lead(counts)
        if self.n >= self.cap and self.full_at is None:
            self.full_at = t
            self.bump_t = t
            self.audio.sfx(t, CHIME, 0.6, 0.0, min_gap=0.0)
            if self.spec.learning.count_aloud:
                self.audio.voice(t + 0.1, "Full!")
            self.chapters.append((round(t, 2), "Full jar"))
            self._next_crack = t + 0.3

    def _milestone(self, value: int) -> None:
        t = self.t
        self.bump_t = t
        if value >= 8:
            self.audio.sfx(t, SPARKLE, 0.35 + 0.04 * math.log2(value), 0.0, min_gap=0.5)
        if self.spec.learning.count_aloud:
            self.audio.count(t, value)

    def _lead(self, counts: np.ndarray) -> None:
        if len(self.color_order) < 2:
            return
        lead = int(np.argmax(counts))
        if lead != self.leader:
            self.leader = lead
            t = self.t
            # while counting aloud the numbers have the voice; the colors are named at the start and the end
            if (self.spec.learning.name_colors and not self.spec.learning.count_aloud
                    and t - self._lead_said > 3.0 and self.audio.voice_free(t)):
                self.audio.voice(t, color_title(self.spec.palette.color_names[lead]) + "!")
                self._lead_said = t

    def _crack(self) -> None:
        span = max(0.2, self.t_blast - self.full_at)
        u = float(self.rng.random())
        # zigzag across the wall: (along the wall, inwards) offsets in world units
        zig = np.stack([np.cumsum(self.rng.uniform(-0.025, 0.025, 6)), np.linspace(-0.03, 0.16, 6)], 1)
        self.cracks.append((self.t, u, zig))
        self.audio.sfx(self.t, CLICK, 0.35, pan_of(math.cos(u * 2 * math.pi)), min_gap=0.1)
        self._next_crack = self.t + span / 7

    def _blast(self) -> None:
        t, n = self.t, self.n
        self.blasted = True
        pal = self.spec.palette
        counts = np.bincount(self.color[:n], minlength=len(pal.colors))
        best = counts.max()
        tied = [int(c) for c in np.flatnonzero(counts == best)]
        winner = min(tied, key=lambda c: self.first_to.get(int(best) * 100 + c, math.inf))
        self.outcome = build_outcome(self.spec, winner=winner if len(self.color_order) >= 2 else None,
                                     count=n, count_noun="balls")
        self.outcome["colors_counts"] = {pal.color_names[c]: int(counts[c]) for c in self.color_order}
        self.chapters.append((round(t, 2), "Blast!"))
        self.audio.sfx(t, WHOOSH, 0.7, 0.0, min_gap=0.0)
        self.audio.sfx(t + 0.05, SPARKLE, 0.7, 0.0, min_gap=0.0)
        cols = list(range(len(pal.colors)))
        self.jar = Container(self.p.jar, 1.0, angle0=self.jar.angle(t))  # a broken jar stops turning
        outline = self.jar.outline(t, self.wall_width / 2)
        if self.p.blast == "shatter":
            self.fragments.shatter(t, outline, 16, pal.accent, self.wall_width, self.fx_rng, speed=1.0, life=1.8)
            self.sparkles.ring(t, resample_closed(outline, 48)[:-1], cols, per_point=3, speed=(0.3, 1.4))
            dx, dy = self.x[:n], self.y[:n]
            dist = np.maximum(np.hypot(dx, dy), 1e-6)
            boost = 0.9 + 0.6 * self.rng.random(n)
            self.vx[:n] += boost * dx / dist
            self.vy[:n] += boost * dy / dist
        else:
            pts = resample_closed(outline, 240)[:-1]
            piece = _run(pts, _in_gap(pts))
            if len(piece) >= 4:
                self.sparkles.ring(t, piece[::4], cols, per_point=3, speed=(0.3, 1.2))
                self.fragments.polyline(t, piece, 5, pal.accent, self.wall_width, self.fx_rng, speed=0.6)
        self.sparkles.burst(t, 0.0, 0.0, 40, cols, speed=(0.4, 1.6), radius=0.3)
        reveal_events(self, self.pace, self.outcome, self.sparkles, len(self.spec.palette.colors))

    def _step_after_blast(self, x, y, vx, vy, alive) -> None:
        t = self.t
        g = 2.4
        vy += g * DT
        if self.p.blast == "shatter":
            vx *= 1 - 0.4 * DT
            vy *= 1 - 0.4 * DT
        else:
            in_gap = _in_gap(np.stack([x, y], 1), GAP_HALF - 0.05)
            d, _, _ = self.jar.sdf(x, y, t)
            inside = alive & (d < 0.0) & ~in_gap
            idx, vn, _ = bounce_in(self.jar, t, x, y, vx, vy, self.radius, inside)
            if idx.size:
                vx[idx] *= 0.55  # settle and roll towards the opening
                vy[idx] *= 0.55
                for k in range(min(3, idx.size)):
                    self.audio.note(t, 0.25 + 0.3 * min(1.0, float(vn[k])), pan_of(float(x[idx[k]])))
        x += vx * DT
        y += vy * DT
        alive &= (y < 3.5) & (np.abs(x) < 3.5)


# ---------------------------------------------------------------- drawing
def _draw(stage: Stage, sim: _Sim, t: float) -> None:
    spec, pal = sim.spec, sim.spec.palette
    n = sim.n
    if sim.blasted:
        stage.background = stage.plain_background
    wobble = 1.0
    if sim.full_at is not None and not sim.blasted:
        ramp = min(1.0, (t - sim.full_at) / max(0.3, sim.t_blast - sim.full_at))
        wobble = 1 + 0.010 * ramp * math.sin(2 * math.pi * 6 * t)
    if not sim.blasted:
        stage.jar(sim.jar, t, sim.wall_width, pal.accent, scale=wobble)
        _draw_cracks(stage, sim, t, wobble)
    elif sim.p.blast == "gap":
        _draw_open_jar(stage, sim, t, 1 - min(1.0, max(0.0, (t - sim.pace.reveal + 0.7) / 0.6)))
    # trails while there are only a few balls
    if sim.p.trails and sim.trails.hist and n <= 24 and not sim.blasted:
        fade = max(0.0, 1 - max(0, n - 8) / 16)
        hist = sim.trails.hist
        for j, snap in enumerate(hist[:-1]):
            k = min(len(snap), n)
            a = fade * 0.32 * (j + 1) / len(hist)
            rr = np.full(k, sim.radius * (0.55 + 0.4 * (j + 1) / len(hist)))
            stage.balls(snap[:k, 0], snap[:k, 1], rr, pal.colors, sim.color[:k], alpha=np.full(k, a))
    # balls
    alive = sim.alive[:n]
    idx = np.flatnonzero(alive)
    age = t - sim.born[idx]
    grow = _ease_out_back(age / 0.28)
    stage.balls(sim.x[idx], sim.y[idx], np.maximum(0.2, grow) * sim.radius, pal.colors, sim.color[idx])
    sim.fragments.draw(stage.canvas, stage.cam, t)
    stage.sparkles(sim.sparkles, t, pal.colors)
    # overlays
    stage.hook(t)
    if len(sim.color_order) >= 2 and spec.hook is not None and spec.hook.answer_kind == "winner_color":
        counts = np.bincount(sim.color[:n], minlength=len(pal.colors))
        stage.tally([int(counts[c]) for c in sim.color_order], sim.color_order, t)
    else:
        stage.counter(n, t, sim.bump_t)
    stage.footer()
    if sim.outcome and show_reveal(spec):
        stage.reveal(t, sim.pace.reveal, sim.outcome.get("answer_text", ""), reveal_color(spec, sim.outcome))


def _ease_out_back(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0) - 1
    return 1 + 2.70158 * u ** 3 + 1.70158 * u ** 2


def _draw_cracks(stage: Stage, sim: _Sim, t: float, scale: float) -> None:
    if not sim.cracks:
        return
    pts = resample_closed(sim.jar.outline(t, sim.wall_width / 2), 240)
    k = len(pts) - 1
    pal = sim.spec.palette
    color = draw.mix(pal.accent, pal.background[-1], 0.7)  # a darker line across the light wall
    for t0, u, zig in sim.cracks:
        if t0 > t:
            continue
        j = int(u * k) % k
        px, py = pts[j]
        tx, ty = pts[j + 1] - pts[j]
        tl = math.hypot(tx, ty) or 1.0
        tx, ty = tx / tl, ty / tl
        nx, ny = ty, -tx  # inward/outward normal (sign irrelevant for a crack)
        grow = min(1.0, (t - t0) / 0.25)
        # make the normal point inwards (towards the jar centre)
        if nx * px + ny * py > 0:
            nx, ny = -nx, -ny
        path_pts = [(px + (a * tx + b * nx) * grow, py + (a * ty + b * ny) * grow) for a, b in zig]
        path = skia.Path()
        for m, (wx, wy) in enumerate(path_pts):
            X, Y = stage.cam.px(wx * scale, wy * scale)
            (path.moveTo if m == 0 else path.lineTo)(X, Y)
        stage.canvas.drawPath(path, skia.Paint(
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=stage.cam.length(0.011),
            StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
            Color=draw.argb(color, 0.9)))


def _in_gap(pts: np.ndarray, half: float = GAP_HALF) -> np.ndarray:
    """Points whose angle from the centre is within ``half`` of straight down (where the gap opens)."""
    ang = np.arctan2(pts[:, 1], pts[:, 0])
    return np.abs((ang - math.pi / 2 + math.pi) % TAU - math.pi) < half


def _run(pts: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The masked points of a closed outline as one continuous run (the mask must be one arc)."""
    if mask.all() or not mask.any():
        return pts[mask]
    start = int(np.flatnonzero(~mask)[-1]) + 1
    order = np.roll(np.arange(len(pts)), -start)
    return pts[order][mask[order]]


def _draw_open_jar(stage: Stage, sim: _Sim, t: float, alpha: float) -> None:
    if alpha <= 0:
        return
    pal = sim.spec.palette
    pts = resample_closed(sim.jar.outline(t, sim.wall_width / 2), 240)[:-1]
    run = _run(pts, ~_in_gap(pts))
    if len(run) > 2:
        stage.canvas.drawPath(stage._path(run, close=False), skia.Paint(
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=stage.cam.length(sim.wall_width),
            StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
            Color=draw.argb(pal.accent, alpha)))


TEMPLATE = BallMultiply()
