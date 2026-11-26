"""Ball escape / circle locks: colored balls bounce inside spinning rings and break them one at a time through gaps."""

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
    Fragments,
    Pacing,
    SimBase,
    Sparkles,
    Stage,
    Trails,
    build_outcome,
    color_title,
    pan_of,
    pick_variant,
    reveal_color,
    reveal_events,
    set_speed,
    show_reveal,
)
from ytagent.production.templates._physics import result as make_result
from ytagent.production.templates.ball_multiply import _apply_hints

R_INNER = 0.28
HERO_Y = -0.22  # where the winner rests during the reveal (the answer card sits below it)
BALL_R = {"small": 0.036, "medium": 0.046, "large": 0.058}


class CircleEscapeParams(BaseModel):
    rings: int = Field(6, ge=3, le=12)
    balls: int = Field(2, ge=1, le=6)
    gap_deg: float = Field(40.0, ge=25.0, le=70.0)
    spin: Literal["alternate", "same", "wave"] = "alternate"
    spin_speed: float = Field(1.0, ge=0.4, le=2.0)  # radians per second
    gravity: bool = False
    ball_size: Literal["small", "medium", "large"] = "medium"
    ring_style: Literal["rainbow", "accent", "two_tone"] = "rainbow"
    speed: float = Field(1.0, ge=0.7, le=1.4)


class CircleEscape:
    key: ClassVar[str] = "circle_escape"
    title: ClassVar[str] = "Ball escape through spinning rings"
    description: ClassVar[str] = (
        "Colored balls bounce inside 3-12 concentric spinning rings. Each ring has one gap; when a ball slips "
        "through the gap of the innermost ring, that ring breaks into pieces with a chime and sparkles and the balls "
        "move on to the next ring. When the last ring breaks, the ball that broke it wins: it glides to the middle "
        "and grows while the others float away. Like circle locks, each gap starts as a thin slit and opens in turn "
        "(inner rings first), so rings break one after another and the final escape lands about 2 s before the answer card. "
        "Params: rings 3-12; balls 1-6 (one per palette color); gap_deg 25-70 (gap size); spin = alternate (rings "
        "turn opposite ways) | same | wave (outer rings turn faster); spin_speed 0.4-2.0; gravity on/off; ball_size "
        "small | medium | large; ring_style = rainbow | accent | two_tone; speed 0.7-1.4. Answerable hooks: "
        "winner_color = color of the ball that breaks the last ring (outcome winner_color; needs balls >= 2), e.g. "
        "'Which color escapes first?'; final_count = rings broken (always equals rings), e.g. 'How many rings will "
        "break?'; duration = seconds until the final escape (outcome duration_s), e.g. 'How long to escape?'. "
        "Good durations: 20-60 s (at least 20 s)."
    )
    params_model: ClassVar[type[BaseModel]] = CircleEscapeParams
    kid_safe: ClassVar[bool] = True
    default_series: ClassVar[str] = "Ball Escape"
    hook_kinds: ClassVar[tuple[str, ...]] = ("winner_color", "final_count", "duration")
    countable: ClassVar[bool] = True
    min_duration_s: ClassVar[float] = 20.0  # shorter clips can end before every ring breaks (no_escape)
    light_background_ok: ClassVar[bool] = False

    def sample_params(self, rng: random.Random, hints: dict[str, Any] | None = None) -> CircleEscapeParams:
        vals: dict[str, Any] = {
            "rings": rng.choice([3, 4, 5, 6, 6, 7, 8, 10, 12]),
            "balls": rng.choice([1, 2, 2, 3, 3, 4, 5]),
            "gap_deg": round(rng.uniform(30, 60), 1),
            "spin": rng.choice(["alternate", "alternate", "same", "wave"]),
            "spin_speed": round(rng.uniform(0.6, 1.5), 2),
            "gravity": rng.random() < 0.35,
            "ball_size": rng.choice(["small", "medium", "medium", "large"]),
            "ring_style": rng.choice(["rainbow", "rainbow", "accent", "two_tone"]),
            "speed": round(rng.uniform(0.85, 1.25), 2),
        }
        return _apply_hints(CircleEscapeParams, vals, hints)

    def supports_hook(self, params: BaseModel, kind: str, palette: Palette) -> bool:
        """Can these params answer ``kind`` truthfully (a color race needs two or more colors)?"""
        return kind != "winner_color" or params.balls >= 2

    def variation_key(self, params: BaseModel) -> tuple:
        p = CircleEscapeParams.model_validate(params.model_dump())
        rings = "3-4" if p.rings <= 4 else ("5-7" if p.rings <= 7 else "8+")
        balls = "1" if p.balls == 1 else ("2-3" if p.balls <= 3 else "4+")
        gap = "narrow" if p.gap_deg < 40 else "wide"
        return (rings, balls, p.spin, p.gravity, p.ring_style, gap)

    def render(self, spec: SceneSpec, target: RenderTarget, out: FrameSink) -> RenderResult:
        p = CircleEscapeParams.model_validate(validate_params(self, spec.params).model_dump())
        variant = pick_variant(lambda v: _Sim(spec, p, v), lambda s: s.escaped_at, 0.85 * spec.duration_s,
                               0.03 * spec.duration_s)
        sim = _Sim(spec, p, variant)
        stage = Stage(spec, target, out, world_half=1.1, count_label="rings")
        draw_s = 0.0
        for t in stage.frames():
            sim.advance_to(t)
            t0 = time.perf_counter()
            _draw(stage, sim, t)
            draw_s += time.perf_counter() - t0
        sim.finish()
        return make_result(sim, stage.n_frames, sim.outcome, sim.chapters, draw_s)


def _wrap(a: np.ndarray | float) -> np.ndarray | float:
    """Angle difference into (-pi, pi]."""
    return (np.asarray(a) + math.pi) % TAU - math.pi


class _Sim(SimBase):
    def __init__(self, spec: SceneSpec, p: CircleEscapeParams, variant: int = 0):
        super().__init__(spec)
        self.p = p
        rng = self.rng = np.random.default_rng([spec.seed, variant])
        self.fx_rng = np.random.default_rng([spec.seed, 7])
        pal = spec.palette
        self.pace = Pacing.for_duration(spec.duration_s)
        K = p.rings
        self.K = K
        self.radii = np.array([R_INNER + k * (1 - R_INNER) / (K - 1) for k in range(K)])
        spacing = (1 - R_INNER) / (K - 1)
        self.th = min(0.032, spacing * 0.42)
        n = max(1, min(p.balls, len(pal.colors)))
        self.n = n
        self.r = BALL_R[p.ball_size]
        if n >= 4:
            self.r = min(self.r, 0.046)
        self.base_speed = self.speed = 1.0 * p.speed
        self.gravity = 1.6 if p.gravity else 0.0
        direction = 1.0 if rng.random() < 0.5 else -1.0
        om = []
        for k in range(K):
            s = p.spin_speed * direction
            if p.spin == "alternate":
                s *= (-1) ** k
            elif p.spin == "wave":
                s *= (0.55 + 0.9 * k / max(1, K - 1)) * (-1) ** k
            om.append(s * rng.uniform(0.85, 1.15))
        self.omega = np.array(om)
        self.theta0 = rng.uniform(0, TAU, K)
        self.alpha0 = np.maximum(math.radians(p.gap_deg), (2 * self.r + self.th) / self.radii * 1.3)
        self.active = 0
        self.broken_at = [math.nan] * K
        self.broken_by = [-1] * K
        self.t_start = 0.6
        self.budget = (self.pace.climax - self.t_start) / K
        self._update_gap(0.0)
        self.colors = [int(c) for c in rng.permutation(len(pal.colors))[:n]]
        # balls start near the middle, spread out
        self.x, self.y = np.zeros(n), np.zeros(n)
        for i in range(n):
            a = TAU * i / n + rng.uniform(-0.3, 0.3)
            rad = 0.0 if n == 1 else min(0.12, R_INNER - self.th - 2 * self.r)
            self.x[i], self.y[i] = rad * math.cos(a), rad * math.sin(a)
        va = rng.uniform(0, TAU, n)
        self.vx, self.vy = self.speed * np.cos(va), self.speed * np.sin(va)
        self.breaks = np.zeros(n, int)
        self.escaped_at: float | None = None
        self.winner: int | None = None
        self.bump_t = -10.0
        self.outcome: dict = {}
        self.chapters: list[tuple[float, str]] = [(0.0, "Start")]
        self.sparkles = Sparkles(self.fx_rng)
        self.fragments = Fragments(gravity=1.0)
        self.trails = Trails(length=12, max_objects=6)
        self.audio.voice_cutoff = self.pace.reveal - 1.0
        self.ring_colors = self._ring_colors()
        self._next_tick = math.inf  # soft ticks that quicken while the last ring is about to break

    def _ring_colors(self) -> list[str]:
        pal, K = self.spec.palette, self.K
        if self.p.ring_style == "accent":
            return [pal.accent] * K
        if self.p.ring_style == "two_tone":
            a, b = pal.accent, pal.colors[self.colors[0]] if self.n == 1 else pal.colors[-1]
            return [draw.mix(a, b, k / max(1, K - 1)) for k in range(K)]
        hues = [pal.colors[(k + 1) % len(pal.colors)] for k in range(K)]
        return [draw.lighten(c, 0.15) for c in hues]

    def gap_center(self, k: int, t: float) -> float:
        return float(self.theta0[k] + self.omega[k] * t)

    # -- physics
    def step(self) -> None:
        t = self.t
        x, y, vx, vy = self.x, self.y, self.vx, self.vy
        if self.escaped_at is not None:
            self._step_free()
            return
        if self.gravity:
            vy += self.gravity * DT
        x += vx * DT
        y += vy * DT
        if self.n > 1:
            self._ball_collisions()
        self._update_gap(t)
        self._ring_collision(t)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            self.glitch("nan", "non-finite ball position")
        self.trails.sample(self.i, x, y)
        self.stats["max_objects"] = max(self.stats["max_objects"], self.n + self.K - self.active)
        self._tick(t)
        if self.escaped_at is None and t >= self.pace.reveal - 0.3:
            self.glitch("no_escape", "the balls did not escape before the reveal")
            self._finish(int(np.argmax(self.breaks)) if self.breaks.any() else 0)

    def _tick(self, t: float) -> None:
        """Build tension towards the escape: once the last ring is the only one left, a soft tick (the ring's gap
        clicking round) comes faster and faster, from every 0.5 s to every 0.15 s at the climax."""
        if t < self._next_tick:
            return
        self.audio.sfx(t, CLICK, 0.22, 0.0, min_gap=0.1)
        left = max(0.0, self.pace.climax - t) / max(0.5, self.pace.climax - self._last_ring_t)
        self._next_tick = t + 0.15 + 0.35 * min(1.0, left)

    def _update_gap(self, t: float) -> None:
        """Gaps open in turn ("circle locks"): each starts as a slit too narrow to pass and widens towards its
        scheduled break time, and keeps widening if nobody gets through, so the escape lands near the climax."""
        b = max(0.4, self.budget)
        sched = self.t_start + (np.arange(self.K) + 1) * b
        opening = self.alpha0 * (1 + (t - sched) / (0.4 * b))  # passable only shortly before its time
        late = np.maximum(0.0, t - sched - 0.5 * b) + 3.0 * max(0.0, t - self.pace.climax)
        self.alpha = np.clip(opening + self.alpha0 * 2.0 * late, 0.12 * self.alpha0, math.radians(320))

    def _ball_collisions(self) -> None:
        x, y, vx, vy, r = self.x, self.y, self.vx, self.vy, self.r
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        d2 = dx * dx + dy * dy
        ii, jj = np.nonzero(np.triu(d2 < (2 * r) ** 2, 1))
        for i, j in zip(ii.tolist(), jj.tolist(), strict=True):
            d = math.sqrt(d2[i, j]) or 1e-9
            nx, ny = dx[i, j] / d, dy[i, j] / d
            rel = (vx[i] - vx[j]) * nx + (vy[i] - vy[j]) * ny
            ov = 2 * r - d
            x[i] += nx * ov / 2
            y[i] += ny * ov / 2
            x[j] -= nx * ov / 2
            y[j] -= ny * ov / 2
            if rel < 0:
                vx[i] -= rel * nx
                vy[i] -= rel * ny
                vx[j] += rel * nx
                vy[j] += rel * ny
                if not self.gravity:
                    for m in (i, j):
                        s = math.hypot(vx[m], vy[m]) or 1.0
                        vx[m] *= self.speed / s
                        vy[m] *= self.speed / s
                self.audio.sfx(self.t, CLICK, 0.25 + 0.3 * min(1.0, -rel), pan_of(float(x[i])), min_gap=0.15)

    def _ring_collision(self, t: float) -> None:
        k = self.active
        R, th, r = float(self.radii[k]), self.th, self.r
        x, y, vx, vy = self.x, self.y, self.vx, self.vy
        gc, half = self.gap_center(k, t), self.alpha[k] / 2
        d = np.hypot(x, y)
        ang = np.arctan2(y, x)
        in_gap = np.abs(_wrap(ang - gc)) < half
        inner = R - th / 2
        # breaking: a ball's centre crossed the ring line through the gap
        out = np.flatnonzero(d > R)
        if out.size:
            i = int(out[np.argmax(d[out])])
            if not (np.abs(_wrap(ang[i] - gc)) < half + (r + th) / R):
                self.glitch("tunnelling", f"ball {i} crossed ring {k} outside its gap")
            self._break(k, i)
            return
        # solid part of the ring
        hit = (~in_gap) & (d + r > inner)
        for i in np.flatnonzero(hit).tolist():
            nx, ny = x[i] / d[i], y[i] / d[i]
            pen = d[i] + r - inner
            if pen > 2.5 * r:
                self.glitch("tunnelling", f"ball {i} went {pen:.3f} into ring {k}")
            x[i] -= pen * nx
            y[i] -= pen * ny
            vn = vx[i] * nx + vy[i] * ny
            if vn > 0:
                vx[i] -= 2 * vn * nx
                vy[i] -= 2 * vn * ny
                self._bounced(i, vn)
        # the two rounded ends of the gap
        for side in (-1.0, 1.0):
            ea = gc + side * half
            ex, ey = R * math.cos(ea), R * math.sin(ea)
            wvx, wvy = -self.omega[k] * ey, self.omega[k] * ex
            cx, cy = x - ex, y - ey
            cd = np.hypot(cx, cy)
            for i in np.flatnonzero(cd < r + th / 2).tolist():
                dd = cd[i] or 1e-9
                nx, ny = cx[i] / dd, cy[i] / dd
                pen = r + th / 2 - dd
                x[i] += pen * nx
                y[i] += pen * ny
                rvx, rvy = vx[i] - wvx, vy[i] - wvy
                vn = rvx * nx + rvy * ny
                if vn < 0:
                    vx[i] = rvx - 2 * vn * nx + wvx
                    vy[i] = rvy - 2 * vn * ny + wvy
                    self._bounced(i, -vn)

    def _bounced(self, i: int, vn: float) -> None:
        if self.gravity:
            s = math.hypot(self.vx[i], self.vy[i])
            lo, hi = 0.75 * self.speed, 2.4 * self.speed
            if s < lo or s > hi:
                f = min(max(s, lo), hi) / (s or 1.0)
                self.vx[i] *= f
                self.vy[i] *= f
        else:
            a = self.rng.uniform(-0.08, 0.08)
            c, s = math.cos(a), math.sin(a)
            vx, vy = self.vx[i], self.vy[i]
            sp = math.hypot(vx, vy) or 1.0
            self.vx[i], self.vy[i] = (c * vx - s * vy) * self.speed / sp, (s * vx + c * vy) * self.speed / sp
        self.audio.note(self.t, 0.35 + 0.45 * min(1.0, vn / max(self.speed, 1e-6)), pan_of(float(self.x[i])))

    def _break(self, k: int, i: int) -> None:
        t, pal = self.t, self.spec.palette
        R = float(self.radii[k])
        gc, half = self.gap_center(k, t), self.alpha[k] / 2
        self.fragments.arc(t, R, gc + half, gc + TAU - half, max(5, int(10 * R)), self.ring_colors[k],
                           self.th, self.fx_rng, speed=0.55, life=1.2)
        self.sparkles.burst(t, float(self.x[i]), float(self.y[i]), 26, [self.colors[i]], speed=(0.2, 0.9),
                            life=(0.5, 1.0))
        self.broken_at[k], self.broken_by[k] = t, i
        self.breaks[i] += 1
        self.active += 1
        # rising energy: the balls speed up a little with every ring, so the outer (bigger, emptier) rings still
        # see frequent hits and the build-up grows towards the escape
        self.speed = self.base_speed * (1.0 + 0.45 * self.active / max(1, self.K - 1))
        set_speed(self.vx, self.vy, np.arange(self.n), self.speed)
        if self.active == self.K - 1:
            self._last_ring_t = t
            self._next_tick = t + 0.3
        self.bump_t = t
        self.chapters.append((round(t, 2), f"Ring {k + 1}"))
        pan = pan_of(float(self.x[i]))
        self.audio.sfx(t, CHIME, 0.55 + 0.25 * k / max(1, self.K - 1), pan, min_gap=0.0)
        self.audio.sfx(t + 0.03, SPARKLE, 0.4, pan, min_gap=0.1)
        learn = self.spec.learning
        if learn.name_colors and self.n > 1:
            self.audio.voice(t + 0.05, color_title(pal.color_names[self.colors[i]]) + "!")
        elif learn.count_aloud:
            self.audio.count(t + 0.05, self.active)
        if self.active >= self.K:
            self._finish(i)

    def _finish(self, i: int) -> None:
        t = self.t
        self.escaped_at = t
        self.winner = i
        self.active = self.K
        self.chapters.append((round(t, 2), "Escape!"))
        self.audio.sfx(t + 0.08, WHOOSH, 0.55, pan_of(float(self.x[i])), min_gap=0.0)
        self.audio.sfx(t + 0.12, SPARKLE, 0.7, 0.0, min_gap=0.0)
        self.sparkles.burst(t, float(self.x[i]), float(self.y[i]), 60, list(range(len(self.spec.palette.colors))),
                            speed=(0.4, 1.5), life=(0.8, 1.6))
        self.outcome = build_outcome(self.spec, winner=self.colors[i] if self.n >= 2 else None,
                                     count=int(sum(1 for b in self.broken_by if b >= 0)), count_noun="rings",
                                     duration_s=t)
        self.outcome["escape_ball"] = self.spec.palette.color_names[self.colors[i]]
        reveal_events(self, self.pace, self.outcome, self.sparkles, len(self.spec.palette.colors), cy=0.53)

    def _step_free(self) -> None:
        """After the escape: the winner glides to the middle, the others drift away and fade."""
        x, y, vx, vy = self.x, self.y, self.vx, self.vy
        w = self.winner
        for i in range(self.n):
            if i == w:
                ax, ay = -6.0 * x[i] - 3.5 * vx[i], -6.0 * (y[i] - HERO_Y) - 3.5 * vy[i]
                vx[i] += ax * DT
                vy[i] += ay * DT
            else:
                d = math.hypot(x[i], y[i]) or 1e-6
                vx[i] += 0.8 * x[i] / d * DT
                vy[i] += 0.8 * y[i] / d * DT
        x += vx * DT
        y += vy * DT


# ---------------------------------------------------------------- drawing
def _draw(stage: Stage, sim: _Sim, t: float) -> None:
    spec, pal = sim.spec, sim.spec.palette
    cam, c = stage.cam, stage.canvas
    for k in range(sim.active, sim.K):
        R = cam.length(float(sim.radii[k]))
        X, Y = cam.px(0, 0)
        gc = sim.gap_center(k, t)
        half = float(sim.alpha[k]) / 2
        start = math.degrees(gc + half)
        sweep = 360 - math.degrees(2 * half)
        width = cam.length(sim.th)
        oval = skia.Rect.MakeLTRB(X - R, Y - R, X + R, Y + R)
        if k == sim.active:  # the ring to beat is bright and gently "breathes"
            color = sim.ring_colors[k]
            width *= 1.15 + 0.12 * math.sin(t * 5)
        else:  # opaque dimmed colours: translucent strokes are slow to draw
            color = draw.mix(sim.ring_colors[k], pal.background[0], 0.22)
        c.drawArc(oval, start, sweep, False, skia.Paint(
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=width, StrokeCap=skia.Paint.kRound_Cap,
            Color=draw.argb(color)))
    sim.fragments.draw(c, cam, t)
    cols = [pal.colors[ci] for ci in sim.colors]
    # trails
    hist = sim.trails.hist
    if hist and sim.escaped_at is None:
        for j, snap in enumerate(hist[:-1]):
            a = 0.3 * (j + 1) / len(hist)
            rr = np.full(sim.n, sim.r * (0.45 + 0.5 * (j + 1) / len(hist)))
            stage.balls(snap[:, 0], snap[:, 1], rr, cols, np.arange(sim.n), alpha=np.full(sim.n, a))
    radius = np.full(sim.n, sim.r)
    alpha = np.ones(sim.n)
    if sim.escaped_at is not None:
        u = min(1.0, (t - sim.escaped_at) / 1.2)
        for i in range(sim.n):
            if i == sim.winner:
                radius[i] = sim.r + (0.15 - sim.r) * draw.ease_in_out(u)
            else:
                alpha[i] = max(0.0, 1 - u)
        wx, wy = float(sim.x[sim.winner]), float(sim.y[sim.winner])
        stage.halo(wx, wy, radius[sim.winner] * 2.2, cols[sim.winner], 0.7 * u)
    for i in range(sim.n):
        if alpha[i] > 0.01:
            stage.big_ball(float(sim.x[i]), float(sim.y[i]), float(radius[i]), cols[i], float(alpha[i]))
    stage.sparkles(sim.sparkles, t, pal.colors)
    stage.hook(t)
    if sim.n >= 2 and spec.hook is not None and spec.hook.answer_kind == "winner_color":
        stage.tally([int(b) for b in sim.breaks], sim.colors, t)
    elif spec.hook is not None and spec.hook.answer_kind == "duration":
        shown = sim.escaped_at if sim.escaped_at is not None else t
        stage.counter(int(shown), t, sim.bump_t, label="seconds")
    else:
        stage.counter(int(sim.active), t, sim.bump_t, label="ring" if sim.active == 1 else "rings")
    stage.footer()
    if sim.outcome and show_reveal(spec):
        stage.reveal(t, sim.pace.reveal, sim.outcome.get("answer_text", ""), reveal_color(spec, sim.outcome),
                     y_frac=0.74)


TEMPLATE = CircleEscape()
