"""Bubble pop: soap bubbles multiply in a jar (each bounce blows a new one), pop gently, then all pop in a chain."""

from __future__ import annotations

import math
import random
import time
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, Field

from ytagent.production.base import POP, SPARKLE, RenderResult, validate_params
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
    bounce_in,
    build_outcome,
    color_title,
    join_names,
    pan_of,
    reveal_color,
    reveal_events,
    rotate,
    set_speed,
    show_reveal,
)
from ytagent.production.templates._physics import result as make_result
from ytagent.production.templates.ball_multiply import _apply_hints, _ease_out_back

BUBBLE_R = {"small": 0.05, "medium": 0.066, "large": 0.085}
SPEED = {"float": 0.38, "drift": 0.55, "bounce": 0.7}
START_BUBBLES = 3
SMALL_MIN_CAP = 150  # small bubbles only fill a jar that holds many
FIRST_POP_S = (2.6, 3.4)  # the starting bubbles pop at about this age, so the counter moves early


class BubblePopParams(BaseModel):
    jar: Literal["circle", "hexagon", "rounded_square"] = "circle"
    colors: int = Field(3, ge=1, le=5)
    motion: Literal["float", "drift", "bounce"] = "float"
    pop_rule: Literal["rim", "milestone"] = "rim"
    cap: int = Field(150, ge=60, le=300)
    finale: Literal["wave", "spiral", "bottom_up"] = "wave"
    bubble_size: Literal["small", "medium", "large"] = "medium"


class BubblePop:
    key: ClassVar[str] = "bubble_pop"
    title: ClassVar[str] = "Bubbles multiply and pop"
    description: ClassVar[str] = (
        "Translucent soap bubbles in a few colors float inside a jar; every time a bubble touches the wall it blows "
        "a new bubble of its own color, so the jar slowly fills up. Bubbles also pop gently along the way, and at "
        "about 2 s before the answer card every bubble left pops in one satisfying chain with soft pops and sparkles. The "
        "counter shows how many bubbles have popped. Params: jar = circle | hexagon | rounded_square; colors 1-5; "
        "motion = float (slow, wavy) | drift (straight lines) | bounce (gentle gravity); pop_rule = rim (older "
        "bubbles pop when they touch the wall) | milestone (each time the jar reaches a new level, the oldest "
        "bubbles pop in a chain); cap 60-300 = most bubbles in the jar at once; finale = wave (pops spread out "
        "from the middle) | spiral | bottom_up; bubble_size small | medium | large. Answerable hooks: final_count = "
        "total bubbles popped by the end (outcome final_count), e.g. 'How many bubbles will pop?'; winner_color = "
        "the color with the most pops (outcome winner_color; needs colors >= 2), e.g. 'Which color pops the "
        "most?'. Good durations: 20-60 s."
    )
    params_model: ClassVar[type[BaseModel]] = BubblePopParams
    kid_safe: ClassVar[bool] = True
    default_series: ClassVar[str] = "Bubble Pop"
    hook_kinds: ClassVar[tuple[str, ...]] = ("final_count", "winner_color")
    countable: ClassVar[bool] = True
    min_duration_s: ClassVar[float] = 5.0  # finishes honestly at any Shorts length
    light_background_ok: ClassVar[bool] = False

    def sample_params(self, rng: random.Random, hints: dict[str, Any] | None = None) -> BubblePopParams:
        vals: dict[str, Any] = {
            "jar": rng.choice(["circle", "circle", "hexagon", "rounded_square"]),
            "colors": rng.choice([1, 2, 3, 3, 4]),
            "motion": rng.choice(["float", "float", "drift", "bounce"]),
            "pop_rule": rng.choice(["rim", "milestone"]),
            "cap": rng.choice([80, 100, 120, 150, 180, 220]),
            "finale": rng.choice(["wave", "spiral", "bottom_up"]),
            "bubble_size": rng.choice(["small", "medium", "medium", "large"]),
        }
        if vals["bubble_size"] == "small" and vals["cap"] < SMALL_MIN_CAP:
            vals["bubble_size"] = "medium"  # a few small bubbles leave the jar looking empty
        return _apply_hints(BubblePopParams, vals, hints)

    def supports_hook(self, params: BaseModel, kind: str, palette: Palette) -> bool:
        """Can these params answer ``kind`` truthfully (a color race needs two or more colors)?"""
        return kind != "winner_color" or params.colors >= 2

    def variation_key(self, params: BaseModel) -> tuple:
        p = BubblePopParams.model_validate(params.model_dump())
        colors = "1" if p.colors == 1 else ("2-3" if p.colors <= 3 else "4+")
        cap = "s" if p.cap <= 110 else ("m" if p.cap <= 200 else "l")
        return (p.jar, colors, p.motion, p.pop_rule, cap, p.finale, p.bubble_size)

    def render(self, spec: SceneSpec, target: RenderTarget, out: FrameSink) -> RenderResult:
        p = BubblePopParams.model_validate(validate_params(self, spec.params).model_dump())
        sim = _Sim(spec, p)
        stage = Stage(spec, target, out, world_half=1.1, count_label="popped", glass=sim.jar)
        draw_s = 0.0
        for t in stage.frames():
            sim.advance_to(t)
            t0 = time.perf_counter()
            _draw(stage, sim, t)
            draw_s += time.perf_counter() - t0
        sim.finish()
        return make_result(sim, stage.n_frames, sim.outcome, sim.chapters, draw_s)


class _Sim(SimBase):
    def __init__(self, spec: SceneSpec, p: BubblePopParams):
        super().__init__(spec)
        self.p = p
        rng = self.rng = np.random.default_rng(spec.seed)
        self.fx_rng = np.random.default_rng([spec.seed, 7])
        pal = spec.palette
        D = spec.duration_s
        self.pace = Pacing.for_duration(D)
        self.jar = Container(p.jar, 1.0)
        self.wall = 0.03
        n_col = max(1, min(p.colors, len(pal.colors)))
        self.color_order = [int(c) for c in rng.permutation(len(pal.colors))[:n_col]]
        self.cap = max(p.cap, n_col + 1)
        area = math.pi * self.jar.inradius ** 2
        self.r_base = min(BUBBLE_R[p.bubble_size], math.sqrt(0.85 * area / (self.cap * math.pi)))
        self.speed = SPEED[p.motion]
        self.gravity = 0.9 if p.motion == "bounce" else 0.0
        size = self.cap * 3 + n_col
        self.x, self.y = np.zeros(size), np.zeros(size)
        self.vx, self.vy = np.zeros(size), np.zeros(size)
        self.r = np.zeros(size)
        self.born, self.ready, self.life = np.zeros(size), np.zeros(size), np.zeros(size)
        self.phase = np.zeros(size)
        self.color = np.zeros(size, int)
        self.alive = np.zeros(size, bool)
        self.n = 0
        self.n0 = max(START_BUBBLES, n_col)  # a few bubbles from the start: one slow bubble rarely touches the wall
        self.t_start = 0.4
        self.t_final = self.pace.climax
        self.t_full = max(self.t_start + 0.3, self.t_final - min(3.0, 0.08 * D))
        self.t2 = (self.t_full - self.t_start) / max(1e-6, math.log2(self.cap / self.n0))
        self.life_s = float(np.clip(0.12 * D, 2.5, 5.0))  # bubbles pop all along, so the counter keeps moving
        for k in range(self.n0):
            c = self.color_order[k % n_col]
            # start out towards the rim, heading for it, so the first wall touches (and new bubbles) come at once
            a = TAU * k / self.n0 + rng.uniform(-0.3, 0.3)
            rad = 0.55 * self.jar.inradius
            va = a + rng.uniform(-0.5, 0.5)
            self._add(rad * math.cos(a), rad * math.sin(a), self.speed * math.cos(va), self.speed * math.sin(va), c,
                      born=-1.0, ready=0.4)
            self.life[self.n - 1] = float(rng.uniform(*FIRST_POP_S))  # pops early: the counter moves from ~3 s
        self.chain_len = min(float(np.clip(0.05 * D, 1.2, 2.5)), max(0.1, self.pace.reveal - self.t_final - 0.15))
        self.levels = [int(self.cap * f) for f in (0.35, 0.6, 0.85)] if p.pop_rule == "milestone" else []
        self.queue: list[tuple[float, int]] = []  # scheduled pops (time, index)
        self.popped = 0
        self.popped_by = np.zeros(len(pal.colors), int)
        self.first_to: dict[tuple[int, int], float] = {}
        self.finale = False
        self.done_at: float | None = None
        self.count_step = 10 if self.cap <= 100 else (25 if self.cap <= 200 else 50)
        self.bump_t = -10.0
        self.outcome: dict = {}
        self.chapters: list[tuple[float, str]] = [(0.0, "Start")]
        self.sparkles = Sparkles(self.fx_rng, drag=3.0, gravity=0.2)
        self.ripples = Ripples()
        self.audio.voice_cutoff = self.pace.reveal - 1.0
        if spec.learning.name_colors:
            self.audio.voice(0.6, color_title(join_names([pal.color_names[c] for c in self.color_order])) + "!",
                             force=True)  # after the spoken hook

    def _add(self, x: float, y: float, vx: float, vy: float, color: int, born: float, ready: float) -> None:
        i = self.n
        if i >= len(self.x):
            self.glitch("object_cap", "no room for another bubble")
            return
        self.x[i], self.y[i], self.vx[i], self.vy[i] = x, y, vx, vy
        self.r[i] = self.r_base * self.rng.uniform(0.8, 1.2)
        self.color[i], self.born[i], self.ready[i] = color, born, ready
        self.life[i] = born + self.life_s * self.rng.uniform(0.8, 1.25)
        self.phase[i] = self.rng.uniform(0, TAU)
        self.alive[i] = True
        self.n += 1

    @property
    def live(self) -> int:
        return int(self.alive[: self.n].sum())

    def _sched(self) -> float:
        """Bubbles the jar should hold now: a smooth exponential climb to the cap, front-loaded a little so the
        first half of the video already has a lively jar (slow floating bubbles touch the wall rarely)."""
        u = min(1.0, max(0.0, (self.t - self.t_start) / (self.t_full - self.t_start)))
        return self.n0 * (self.cap / self.n0) ** (u ** 0.65)

    def _cooldown(self) -> float:
        ratio = max(self.live, 1) / self._sched()
        return float(np.clip(self.t2 * 0.9 * ratio ** 2 - 0.5 / self.speed, 0.05, 6 * self.t2))

    def step(self) -> None:
        t, n = self.t, self.n
        x, y, vx, vy, r = self.x[:n], self.y[:n], self.vx[:n], self.vy[:n], self.r[:n]
        alive = self.alive[:n]
        if self.p.motion == "float":  # gentle wavy paths
            w = 1.2 * np.sin(1.1 * t + self.phase[:n]) * DT
            c, s = np.cos(w), np.sin(w)
            vx[:], vy[:] = c * vx - s * vy, s * vx + c * vy
        if self.gravity:
            vy += self.gravity * DT
        x += vx * DT
        y += vy * DT
        idx, vn, deep = bounce_in(self.jar, t, x, y, vx, vy, r, alive)
        if deep:
            self.glitch("tunnelling", "a bubble went deep into the wall")
        for k, i in enumerate(idx.tolist()):
            self._hit(i, float(vn[k]))
        d, _, _ = self.jar.sdf(x, y, t)
        if ((d + r > 0.03) & alive).any():
            self.glitch("escape", "a bubble left the jar")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            self.glitch("nan", "non-finite bubble position")
        self._pop_due()
        live = self.live
        self.stats["max_objects"] = max(self.stats["max_objects"], live)
        if self.levels and live >= self.levels[0] and not self.finale:
            self.levels.pop(0)
            self._chain(self._oldest_cluster(), 0.04)
        if not self.finale and t >= self.t_final:
            self._start_finale()
        if self.finale and self.done_at is None and (not self.queue or t >= self.t_final + self.chain_len + 0.2):
            self._done()

    def _hit(self, i: int, vn: float) -> None:
        t = self.t
        if self.gravity:
            s = math.hypot(self.vx[i], self.vy[i])
            lo, hi = 0.7 * self.speed, 2.2 * self.speed
            if s < lo or s > hi:
                set_speed(self.vx, self.vy, np.array([i]), min(max(s, lo), hi))
        else:
            self.vx[i], self.vy[i] = rotate(float(self.vx[i]), float(self.vy[i]), self.rng.uniform(-0.2, 0.2))
            set_speed(self.vx, self.vy, np.array([i]), self.speed)
        self.audio.note(t, 0.28 + 0.3 * min(1.0, vn / self.speed), pan_of(float(self.x[i])))
        if self.finale:
            return
        # rim: old bubbles pop at the wall. milestone: the big chains come at the jar's levels, and old bubbles
        # pop at the wall only while the jar is well ahead of schedule (so something pops from the start)
        health = 0.6 if self.p.pop_rule == "rim" else 0.75
        if t >= self.life[i] and self.live >= max(2, health * self._sched()):
            self._pop(i)  # only while the jar is doing well, so the bubbles never all disappear
            return
        if t >= self.ready[i] and self.live < self.cap:
            g = self._cooldown()
            self.ready[i] = t + g
            turn = self.rng.uniform(0.4, 1.1) * (1 if self.rng.random() < 0.5 else -1)
            nvx, nvy = rotate(float(self.vx[i]), float(self.vy[i]), turn)
            # the new bubble starts just inside the wall where its parent touched it
            self._add(float(self.x[i]) * 0.97, float(self.y[i]) * 0.97, nvx, nvy, int(self.color[i]), born=t,
                      ready=t + g)

    def _pop(self, i: int) -> None:
        if not self.alive[i]:
            return
        t, pal = self.t, self.spec.palette
        self.alive[i] = False
        c = int(self.color[i])
        x, y, r = float(self.x[i]), float(self.y[i]), float(self.r[i])
        self.popped += 1
        self.popped_by[c] += 1
        self.first_to.setdefault((c, int(self.popped_by[c])), t)
        self.ripples.add(t, x, y, r, pal.colors[c], life=0.3)
        self.sparkles.burst(t, x, y, 5, [c], speed=(0.3, 0.8), life=(0.25, 0.5), size=(0.006, 0.013), radius=r)
        self.audio.sfx(t, POP, 0.35 + 3.0 * r, pan_of(x), min_gap=0.07)
        if self.popped % self.count_step == 0:
            self.bump_t = t
            if self.spec.learning.count_aloud:
                self.audio.count(t, self.popped)

    def _pop_due(self) -> None:
        t = self.t
        while self.queue and self.queue[0][0] <= t:
            _, i = self.queue.pop(0)
            self._pop(i)

    def _chain(self, order: list[int], gap: float) -> None:
        t = self.t
        self.queue = sorted(self.queue + [(t + k * gap, i) for k, i in enumerate(order)])

    def _oldest_cluster(self) -> list[int]:
        """The oldest ~40% of bubbles, ordered outwards from the oldest one (a chain you can follow)."""
        idx = np.flatnonzero(self.alive[: self.n])
        k = max(1, int(0.4 * len(idx)))
        old = idx[np.argsort(self.born[idx], kind="stable")[:k]]
        sx, sy = self.x[old[0]], self.y[old[0]]
        dist = np.hypot(self.x[old] - sx, self.y[old] - sy)
        return [int(i) for i in old[np.argsort(dist, kind="stable")]]

    def _start_finale(self) -> None:
        t = self.t
        self.finale = True
        self.chapters.append((round(t, 2), "Big pop!"))
        idx = np.flatnonzero(self.alive[: self.n])
        x, y = self.x[idx], self.y[idx]
        if self.p.finale == "wave":
            key = np.hypot(x, y)
        elif self.p.finale == "spiral":
            key = (np.arctan2(y, x) % TAU) / TAU + 2.0 * np.hypot(x, y)
        else:
            key = -y
        order = [int(i) for i in idx[np.argsort(key, kind="stable")]]
        self.queue = []
        if order:
            self._chain(order, self.chain_len / len(order))
        self.audio.sfx(t, SPARKLE, 0.5, 0.0, min_gap=0.0)

    def _done(self) -> None:
        t, pal = self.t, self.spec.palette
        for i in np.flatnonzero(self.alive[: self.n]).tolist():
            self._pop(i)
        self.queue = []
        self.done_at = t
        self.audio.sfx(t, SPARKLE, 0.65, 0.0, min_gap=0.0)
        self.sparkles.burst(t, 0.0, 0.0, 40, self.color_order, speed=(0.3, 1.2), life=(0.6, 1.3),
                            radius=0.6)
        counts = self.popped_by
        winner = None
        if len(self.color_order) >= 2:
            best = int(max(counts[c] for c in self.color_order))
            tied = [c for c in self.color_order if counts[c] == best]
            winner = min(tied, key=lambda c: self.first_to.get((c, best), math.inf))
        self.outcome = build_outcome(self.spec, winner=winner, count=self.popped, count_noun="bubbles")
        self.outcome["colors_counts"] = {pal.color_names[c]: int(counts[c]) for c in self.color_order}
        reveal_events(self, self.pace, self.outcome, self.sparkles, len(pal.colors))


def _draw(stage: Stage, sim: _Sim, t: float) -> None:
    spec, pal = sim.spec, sim.spec.palette
    stage.jar(sim.jar, t, sim.wall, pal.accent)
    n = sim.n
    idx = np.flatnonzero(sim.alive[:n])
    if len(idx):
        grow = np.maximum(0.15, _ease_out_back((t - sim.born[idx]) / 0.3))
        # a gentle wobble so the bubbles feel soft (drawing only)
        wob = 1 + 0.035 * np.sin(5.0 * t + sim.phase[idx])
        stage.balls(sim.x[idx], sim.y[idx], sim.r[idx] * grow * wob, pal.colors, sim.color[idx], style="bubble")
    sim.ripples.draw(stage.canvas, stage.cam, t, grow=0.7, width=0.007)
    stage.sparkles(sim.sparkles, t, pal.colors)
    stage.hook(t)
    if len(sim.color_order) >= 2 and spec.hook is not None and spec.hook.answer_kind == "winner_color":
        stage.tally([int(sim.popped_by[c]) for c in sim.color_order], sim.color_order, t)
    else:
        stage.counter(sim.popped, t, sim.bump_t)
    stage.footer()
    if sim.outcome and show_reveal(spec):
        stage.reveal(t, sim.pace.reveal, sim.outcome.get("answer_text", ""), reveal_color(spec, sim.outcome))


TEMPLATE = BubblePop()
