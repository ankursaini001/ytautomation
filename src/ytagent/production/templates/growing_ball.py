"""Growing ball: one or a few balls grow a little with every bounce until one fills the container."""

from __future__ import annotations

import math
import random
import time
from typing import Any, ClassVar, Literal

import numpy as np
import skia
from pydantic import BaseModel, Field

from ytagent.production import draw
from ytagent.production.base import CHIME, POP, SPARKLE, RenderResult, validate_params
from ytagent.production.frames import FrameSink
from ytagent.production.spec import Palette, RenderTarget, SceneSpec
from ytagent.production.templates._physics import (
    DT,
    TAU,
    Container,
    Pacing,
    Ripples,
    SimBase,
    Sparkles,
    Stage,
    Trails,
    bounce_in,
    build_outcome,
    color_title,
    pan_of,
    reveal_color,
    reveal_events,
    rotate,
    show_reveal,
)
from ytagent.production.templates._physics import result as make_result
from ytagent.production.templates.ball_multiply import _apply_hints

WIN_FRAC = {1: 0.93, 2: 0.42, 3: 0.38, 4: 0.33}  # radius (of the inradius) that counts as "full" / winning
# Kid safety: a big bright ball crossing its container faster than this (trips per second across the free space)
# reads as flashing to QA (WCAG 2.3.1), so a growing ball is slowed down as its room shrinks.
MAX_TRIPS_PER_S = 1.0
# A big ball switching between a light and a dark color is a full flash, so grow_color changes color at most this
# often (bounces in between keep the color).
MIN_COLOR_GAP_S = 0.8
GROW_TWEEN_S = 0.18  # drawn size and position ease to each new size over this long (a soft "boing", never a snap)
MAX_TWEEN_S = 0.5  # ... longer for a big step (short videos grow in few, big steps), up to this


class GrowingBallParams(BaseModel):
    balls: int = Field(1, ge=1, le=4)
    container: Literal["circle", "hexagon", "rounded_square"] = "circle"
    spin: bool = False  # polygon containers turn slowly
    gravity: bool = False
    rule: Literal["grow", "grow_color"] = "grow"  # grow_color: a single ball also changes color on every bounce
    trail: Literal["none", "echo", "ripples"] = "echo"
    start_size: float = Field(0.08, ge=0.04, le=0.15)
    speed: float = Field(1.0, ge=0.6, le=1.5)


class GrowingBall:
    key: ClassVar[str] = "growing_ball"
    title: ClassVar[str] = "Growing ball that fills the circle"
    description: ClassVar[str] = (
        "A ball bounces inside a container and grows a little with every bounce; bounces come faster as it gets "
        "bigger (its speed is gently capped as its room shrinks, so it never flickers), and about 2 s before the answer card it fills the container with a "
        "chime and sparkles ('Full!'), then gently pops into sparkles. With 2-4 balls they race: each grows on its "
        "own bounces (walls and each other), the first to reach the winning size wins, the others pop softly and the "
        "winner fills the container. Params: balls 1-4; container = circle | hexagon | rounded_square (spin=true "
        "turns polygons slowly); gravity on/off (bouncing on the floor vs floating); rule = grow | grow_color (a "
        "single ball also changes to the next color on every bounce); trail = none | echo (ghost copies follow "
        "the ball) | ripples (rings spread where it bounces); start_size 0.04-0.15; speed 0.6-1.5. Answerable "
        "hooks: final_count = bounces the (winning) ball needed to fill it (outcome final_count), e.g. 'How many "
        "bounces to fill the circle?'; duration = seconds until full (outcome duration_s), e.g. 'How long until "
        "it's full?'; winner_color = the ball that fills it first (needs balls >= 2), e.g. 'Which ball fills the "
        "circle first?'. Good durations: 20-60 s (at least 15 s)."
    )
    params_model: ClassVar[type[BaseModel]] = GrowingBallParams
    kid_safe: ClassVar[bool] = True
    default_series: ClassVar[str] = "Growing Ball"
    hook_kinds: ClassVar[tuple[str, ...]] = ("final_count", "duration", "winner_color")
    countable: ClassVar[bool] = True
    min_duration_s: ClassVar[float] = 15.0  # the container must fill before the reveal
    light_background_ok: ClassVar[bool] = False

    def sample_params(self, rng: random.Random, hints: dict[str, Any] | None = None) -> GrowingBallParams:
        balls = rng.choice([1, 1, 1, 2, 2, 3, 4])
        container = rng.choice(["circle", "circle", "hexagon", "rounded_square"])
        vals: dict[str, Any] = {
            "balls": balls,
            "container": container,
            "spin": container != "circle" and rng.random() < 0.5,
            "gravity": rng.random() < 0.4,
            "rule": "grow_color" if balls == 1 and rng.random() < 0.35 else "grow",
            "trail": rng.choice(["none", "echo", "echo", "ripples"]),
            "start_size": round(rng.uniform(0.05, 0.11), 3),
            "speed": round(rng.uniform(0.85, 1.3), 2),
        }
        return _apply_hints(GrowingBallParams, vals, hints)

    def supports_hook(self, params: BaseModel, kind: str, palette: Palette) -> bool:
        """Can these params answer ``kind`` truthfully (a color race needs two or more colors)?"""
        return kind != "winner_color" or params.balls >= 2

    def variation_key(self, params: BaseModel) -> tuple:
        p = GrowingBallParams.model_validate(params.model_dump())
        spin = p.spin and p.container != "circle"
        rule = p.rule if p.balls == 1 else "grow"
        return ("race" if p.balls > 1 else "solo", p.balls, p.container, spin, p.gravity, rule, p.trail)

    def render(self, spec: SceneSpec, target: RenderTarget, out: FrameSink) -> RenderResult:
        p = GrowingBallParams.model_validate(validate_params(self, spec.params).model_dump())
        sim = _Sim(spec, p)
        stage = Stage(spec, target, out, world_half=1.1, count_label="bounces", glass=sim.cont)
        draw_s = 0.0
        for t in stage.frames():
            sim.advance_to(t)
            t0 = time.perf_counter()
            _draw(stage, sim, t)
            draw_s += time.perf_counter() - t0
        sim.finish()
        return make_result(sim, stage.n_frames, sim.outcome, sim.chapters, draw_s)


class _Sim(SimBase):
    def __init__(self, spec: SceneSpec, p: GrowingBallParams):
        super().__init__(spec)
        self.p = p
        rng = self.rng = np.random.default_rng(spec.seed)
        self.fx_rng = np.random.default_rng([spec.seed, 7])
        pal = spec.palette
        self.pace = Pacing.for_duration(spec.duration_s)
        omega = (0.4 if rng.random() < 0.5 else -0.4) if p.spin else 0.0
        self.cont = Container(p.container, 1.0, omega=omega)
        self.wall = 0.035
        n = max(1, min(p.balls, len(pal.colors)))
        self.n = n
        self.goal = WIN_FRAC[n] * self.cont.inradius
        self.r0 = min(p.start_size, 0.6 * self.goal)
        self.r = np.full(n, self.r0)
        # drawing only: each growth step eases in from the size and position the viewer saw (see display)
        self.r_from = self.r.copy()
        self.grew_t = np.full(n, -10.0)
        self.tween = np.full(n, GROW_TWEEN_S)
        self.off = np.zeros((n, 2))  # wall push-back still to be eased out, at grew_t
        self._grew: set[int] = set()
        self.colors = np.array([int(c) for c in rng.permutation(len(pal.colors))[:n]])
        self.x, self.y = np.zeros(n), np.zeros(n)
        for i in range(n):
            a = TAU * i / n + rng.uniform(-0.3, 0.3)
            rad = 0.0 if n == 1 else 0.45 * self.cont.inradius
            self.x[i], self.y[i] = rad * math.cos(a), rad * math.sin(a) - (0.3 if p.gravity and n == 1 else 0.0)
        va = rng.uniform(0, TAU, n)
        self.speed = 1.0 * p.speed
        self.vx, self.vy = self.speed * np.cos(va), self.speed * np.sin(va)
        self.gravity = 2.0 if p.gravity else 0.0
        self.bounces = np.zeros(n, int)
        self.t_grow = 0.5
        self.t_fill = self.pace.climax
        # biggest growth per bounce: small, unless the video is short and there are few bounces to grow on
        self.max_step = max(0.05, 3.0 * (self.goal - self.r0) / max(0.5, (self.t_fill - self.t_grow) * self.speed))
        self.full_at: float | None = None
        self.popped_at: float | None = None
        self.winner: int | None = None
        self.final_r = self.cont.inradius - 0.004
        self.bump_t = -10.0
        self.outcome: dict = {}
        self.chapters: list[tuple[float, str]] = [(0.0, "Start")]
        self.sparkles = Sparkles(self.fx_rng)
        self.droplets = Sparkles(self.fx_rng, drag=1.6, gravity=0.8)
        self.ripples = Ripples()
        self.trails = Trails(every=5, length=9, max_objects=4)
        self.audio.voice_cutoff = self.pace.reveal - 1.0
        self.count_step = 10
        self.color_t = -10.0

    def _sched(self, t: float) -> float:
        u = min(1.0, max(0.0, (t - self.t_grow) / max(0.1, self.t_fill - self.t_grow)))
        return self.r0 + (self.goal - self.r0) * u ** 1.5

    def step(self) -> None:
        t = self.t
        if self.full_at is not None:
            self._step_full()
            return
        x, y, vx, vy, r = self.x, self.y, self.vx, self.vy, self.r
        if self.gravity:
            vy += self.gravity * DT
        x += vx * DT
        y += vy * DT
        if self.n > 1:
            self._ball_collisions()
        idx, vn, deep = bounce_in(self.cont, t, x, y, vx, vy, r)
        if deep:
            self.glitch("tunnelling", "a ball went deep into the wall")
        for k, i in enumerate(idx.tolist()):
            self._wall_bounce(i, float(vn[k]))
        x_before, y_before = x.copy(), y.copy()
        for _ in range(3):  # a ball that just grew at a wall (or in a corner) is pushed back inside
            bounce_in(self.cont, t, x, y, vx, vy, r)
        for i in self._grew:  # the push-back is drawn eased, like the growth
            self.off[i] += (x_before[i] - x[i], y_before[i] - y[i])
        self._grew.clear()
        d, _, _ = self.cont.sdf(x, y, t)
        if (d + r > 0.03).any():
            self.glitch("escape", "a ball left the container")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            self.glitch("nan", "non-finite ball position")
        self.trails.sample(self.i, x, y)
        self.stats["max_objects"] = self.n
        lead = int(np.argmax(r))
        if r[lead] >= self.goal - 1e-9:
            self._full(lead)
        elif t >= self.pace.reveal - 0.4:
            self.glitch("not_full", "the container did not fill before the reveal")
            self._full(lead)

    def _wall_bounce(self, i: int, vn: float) -> None:
        t = self.t
        if self.gravity:
            s = math.hypot(self.vx[i], self.vy[i])
            lo, hi = 0.8 * self.speed, 2.6 * self.speed
            if s < lo or s > hi:
                f = min(max(s, lo), hi) / (s or 1.0)
                self.vx[i] *= f
                self.vy[i] *= f
        else:
            a = self.rng.uniform(-0.15, 0.15)
            vx, vy = rotate(float(self.vx[i]), float(self.vy[i]), a)
            s = math.hypot(vx, vy) or 1.0
            self.vx[i], self.vy[i] = vx * self.speed / s, vy * self.speed / s
        if self.p.trail == "ripples":
            _, nx, ny = self.cont.sdf(self.x[i:i + 1], self.y[i:i + 1], t)
            cx, cy = float(self.x[i] + nx[0] * self.r[i]), float(self.y[i] + ny[0] * self.r[i])
            self.ripples.add(t, cx, cy, 0.08 + 0.3 * float(self.r[i]), self.spec.palette.colors[int(self.colors[i])],
                             life=0.7)
        self._calm(i)
        self._grow(i, vn)

    def _calm(self, i: int) -> None:
        """Cap the speed so the ball crosses its free space at most MAX_TRIPS_PER_S times a second."""
        free = max(0.02, 2.0 * (self.cont.inradius - float(self.r[i])))
        s = math.hypot(self.vx[i], self.vy[i])
        cap = MAX_TRIPS_PER_S * free
        if s > cap:
            self.vx[i] *= cap / s
            self.vy[i] *= cap / s

    def _ease(self, i: int, t: float) -> float:
        """0..1 progress of ball ``i``'s latest growth tween at ``t``."""
        return min(1.0, max(0.0, (t - float(self.grew_t[i])) / float(self.tween[i])))

    def display(self, i: int, t: float) -> tuple[float, float, float]:
        """(x, y, radius) to draw: the simulated ball, with its latest growth and wall push-back eased in."""
        u = self._ease(i, t)
        r = float(self.r_from[i]) + (float(self.r[i]) - float(self.r_from[i])) * draw.ease_out_back(u)
        k = 1.0 - draw.ease_in_out(u)
        return float(self.x[i] + self.off[i, 0] * k), float(self.y[i] + self.off[i, 1] * k), r

    def _grow(self, i: int, vn: float) -> None:
        t = self.t
        self.bounces[i] += 1
        target = self._sched(t + 0.3)
        delta = float(np.clip(0.6 * (target - self.r[i]), 0.0008, self.max_step))
        u = self._ease(i, t)  # start from what is on screen now (a tween may still be running)
        self.r_from[i] = float(self.r_from[i]) + (float(self.r[i]) - float(self.r_from[i])) * draw.ease_out_back(u)
        self.off[i] *= 1.0 - draw.ease_in_out(u)
        self.grew_t[i] = t
        self._grew.add(i)
        self.r[i] = min(self.goal, self.r[i] + delta)
        rel = (float(self.r[i]) - float(self.r_from[i])) / max(float(self.r_from[i]), 1e-6)
        self.tween[i] = min(MAX_TWEEN_S, GROW_TWEEN_S * max(1.0, rel / 0.1))
        frac = float(self.r[i] / self.goal)
        hit = min(1.0, vn / max(self.speed, 1e-6))
        self.audio.note(t, 0.25 + 0.5 * frac + 0.2 * hit, pan_of(float(self.x[i])), size=round(frac, 3))
        if self.p.rule == "grow_color" and self.n == 1 and t - self.color_t >= MIN_COLOR_GAP_S:
            self.colors[i] = (self.colors[i] + 1) % len(self.spec.palette.colors)
            self.color_t = t
        b = int(self.bounces[i])
        if self.n == 1 and b % self.count_step == 0:
            self.bump_t = t
            if self.spec.learning.count_aloud:
                self.audio.count(t, b)

    def _ball_collisions(self) -> None:
        x, y, vx, vy, r = self.x, self.y, self.vx, self.vy, self.r
        for i in range(self.n):
            for j in range(i + 1, self.n):
                dx, dy = x[i] - x[j], y[i] - y[j]
                d = math.hypot(dx, dy) or 1e-9
                if d >= r[i] + r[j]:
                    continue
                nx, ny = dx / d, dy / d
                ov = r[i] + r[j] - d
                mi, mj = r[i] ** 2, r[j] ** 2  # heavier when bigger
                x[i] += nx * ov * mj / (mi + mj)
                y[i] += ny * ov * mj / (mi + mj)
                x[j] -= nx * ov * mi / (mi + mj)
                y[j] -= ny * ov * mi / (mi + mj)
                rel = (vx[i] - vx[j]) * nx + (vy[i] - vy[j]) * ny
                if rel < -0.05:  # a real hit, not two squeezed balls touching again
                    vx[i] -= rel * nx
                    vy[i] -= rel * ny
                    vx[j] += rel * nx
                    vy[j] += rel * ny
                    for m in (i, j):
                        s = math.hypot(vx[m], vy[m]) or 1.0
                        sp = self.speed if not self.gravity else min(max(s, 0.8 * self.speed), 2.6 * self.speed)
                        vx[m] *= sp / s
                        vy[m] *= sp / s
                    self._grow(i, -rel)
                    self._grow(j, -rel)

    def _full(self, i: int) -> None:
        t, pal = self.t, self.spec.palette
        self.full_at = t
        self.winner = i
        self.start_xy = self.display(i, t)  # glide on from exactly what is on screen
        self.others = [(j, *self.display(j, t)) for j in range(self.n) if j != i]
        self.chapters.append((round(t, 2), "Full!"))
        self.audio.sfx(t, CHIME, 0.6, 0.0, min_gap=0.0)
        self.audio.sfx(t + 0.05, SPARKLE, 0.55, 0.0, min_gap=0.0)
        for j, ox, oy, orr in self.others:
            self.audio.sfx(t + 0.1, POP, 0.45, pan_of(ox), min_gap=0.1)
            self.sparkles.burst(t + 0.1, ox, oy, 22, [int(self.colors[j])], speed=(0.2, 0.8), radius=orr * 0.8)
        win_color = int(self.colors[i])
        if self.n > 1 and self.spec.learning.name_colors:
            self.audio.voice(t + 0.1, color_title(pal.color_names[win_color]) + "!")
        elif self.spec.learning.count_aloud:
            self.audio.voice(t + 0.1, "Full!")
        self.outcome = build_outcome(self.spec, winner=win_color if self.n >= 2 else None,
                                     count=int(self.bounces[i]), count_noun="bounces", duration_s=t)
        if self.n == 1 and t + 1.4 < self.pace.reveal - 0.2:
            self.pop_t = t + 1.4
        else:
            self.pop_t = math.inf
        reveal_events(self, self.pace, self.outcome, self.sparkles, len(self.spec.palette.colors))

    def _step_full(self) -> None:
        """The winner glides to the centre and fills the container; a single ball then pops softly."""
        t = self.t
        u = draw.ease_in_out(min(1.0, (t - self.full_at) / 0.6))
        sx, sy, sr = self.start_xy
        i = self.winner
        self.x[i], self.y[i] = sx * (1 - u), sy * (1 - u)
        self.r[i] = sr + (self.final_r - sr) * u
        if self.popped_at is None and t >= self.pop_t:
            self.popped_at = t
            c = int(self.colors[i])
            self.audio.sfx(t, POP, 0.55, 0.0, min_gap=0.0)
            self.audio.sfx(t + 0.04, SPARKLE, 0.6, 0.0, min_gap=0.0)
            self.droplets.burst(t, 0.0, 0.0, 70, [c], speed=(0.2, 1.1), life=(0.9, 1.6), size=(0.018, 0.045),
                                radius=self.final_r * 0.85)
            self.sparkles.burst(t, 0.0, 0.0, 50, [c, (c + 1) % len(self.spec.palette.colors)],
                                speed=(0.3, 1.4), life=(0.6, 1.3), radius=self.final_r * 0.9)
            self.ripples.add(t, 0.0, 0.0, self.final_r * 0.6, self.spec.palette.colors[c], life=0.5)


# ---------------------------------------------------------------- drawing
def _draw(stage: Stage, sim: _Sim, t: float) -> None:
    spec, pal = sim.spec, sim.spec.palette
    c, cam = stage.canvas, stage.cam
    stage.jar(sim.cont, t, sim.wall, pal.accent)
    if sim.p.trail == "ripples":
        stage.clip_to(sim.cont, t)
        sim.ripples.draw(c, cam, t, grow=1.4, width=0.012)
        c.restore()
    elif sim.p.trail == "echo" and sim.full_at is None:
        hist = sim.trails.hist
        for j, snap in enumerate(hist[:-1]):
            a = 0.28 * (j + 1) / len(hist)
            for i in range(sim.n):
                X, Y = cam.px(float(snap[i, 0]), float(snap[i, 1]))
                c.drawCircle(X, Y, cam.length(sim.display(i, t)[2]), skia.Paint(
                    AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, stage.unit * 0.35),
                    Color=draw.argb(pal.colors[int(sim.colors[i])], a)))
    if sim.full_at is None:
        for i in range(sim.n):
            stage.big_ball(*sim.display(i, t), pal.colors[int(sim.colors[i])])
    else:
        u = min(1.0, (t - sim.full_at) / 0.35)
        for j, ox, oy, orr in sim.others:
            if u < 1:
                stage.big_ball(ox, oy, orr * (1 - 0.5 * u), pal.colors[int(sim.colors[j])], 1 - u)
        if sim.popped_at is None or t < sim.popped_at:
            i = sim.winner
            pulse = 1 + 0.012 * math.sin(TAU * 2 * (t - sim.full_at)) if t - sim.full_at > 0.6 else 1.0
            stage.big_ball(float(sim.x[i]), float(sim.y[i]), float(sim.r[i]) * pulse, pal.colors[int(sim.colors[i])])
    if sim.p.trail != "ripples":
        sim.ripples.draw(c, cam, t, grow=0.3, width=0.015)
    stage.sparkles(sim.droplets, t, pal.colors, "glossy")
    stage.sparkles(sim.sparkles, t, pal.colors)
    stage.hook(t)
    kind = spec.hook.answer_kind if spec.hook else "none"
    if sim.n >= 2 and kind == "winner_color":
        # % of the winning size (floored, so only a ball that really got there shows 100%)
        sizes = [100 if i == sim.winner else min(99, int(100 * float(r) / sim.goal)) for i, r in enumerate(sim.r)]
        stage.tally(sizes, [int(ci) for ci in sim.colors], t, suffix="%")
    elif kind == "duration":
        shown = sim.full_at if sim.full_at is not None else t
        stage.counter(int(shown), t, sim.bump_t, label="seconds")
    else:
        total = int(sim.bounces[sim.winner]) if sim.winner is not None else int(sim.bounces.max())
        stage.counter(total, t, sim.bump_t, label="bounce" if total == 1 else "bounces")
    stage.footer()
    if sim.outcome and show_reveal(spec):
        stage.reveal(t, sim.pace.reveal, sim.outcome.get("answer_text", ""), reveal_color(spec, sim.outcome))


TEMPLATE = GrowingBall()
