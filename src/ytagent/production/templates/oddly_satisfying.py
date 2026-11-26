"""Oddly satisfying ball machines (pymunk physics):

* ``color_sort``   - balls drop through a peg board; a sorter hops each one into the tube of its colour. Which tube
  fills to the line first?
* ``perfect_fill`` - balls pour into a glass container in rainbow layers until it is full, then a scraper levels
  it off. How many balls fit?
* ``marble_run``   - marbles race down a zig-zag track with chimes on every drop; the camera follows the leader.
  Which marble wins?

Physics runs in pymunk at PHYSICS_HZ in world units x ``S`` (so pymunk's default tolerances suit the scale).
"""

from __future__ import annotations

import math
import random
from typing import Any, ClassVar, Literal

import numpy as np
import pymunk
import skia
from pydantic import BaseModel, Field

from ytagent.production import draw
from ytagent.production.base import CHIME, CLICK, SPARKLE, WHOOSH, RenderResult, validate_params
from ytagent.production.frames import FrameSink
from ytagent.production.spec import Palette, RenderTarget, SceneSpec
from ytagent.production.templates import _materials as m

S = 1000.0  # pymunk units per world unit
GRAVITY = 2.6  # world units / s^2 (calm, readable motion)
BALL = 1
STATIC = 2

Mode = Literal["color_sort", "perfect_fill", "marble_run"]


class OddlySatisfyingParams(BaseModel):
    mode: Mode = "color_sort"
    colors: int = Field(4, ge=2, le=5)  # tubes (color_sort), rainbow layers (perfect_fill), marbles (max 4)
    capacity: int = Field(7, ge=4, le=9)  # color_sort: balls that fill a tube to the line
    container: Literal["bowl", "cup", "vase", "jar"] = "cup"  # perfect_fill
    track: Literal["zigzag", "bumpy"] = "bumpy"  # marble_run


class OddlySatisfyingTemplate:
    key: ClassVar[str] = "oddly_satisfying"
    title: ClassVar[str] = "Oddly satisfying ball machines"
    description: ClassVar[str] = (
        "Clean, colorful ball machines with real physics. mode='color_sort': balls drop one by one through a "
        "peg board and a little sorter hops each ball into the glass tube of its own color; the first tube to "
        "fill up to the line (capacity 4-9 balls; colors 2-5 tubes) wins ~2 s before the answer - hook 'Which tube fills "
        "first?' (outcome winner_color); final_count = balls sorted. mode='perfect_fill': balls pour into a glass "
        "container (container = bowl / cup / vase / jar) in rainbow layers (colors 2-5) until it is full, then a "
        "scraper levels the top perfectly ~2 s before the answer - hook 'How many balls fit?' (outcome final_count = balls "
        "inside after leveling). mode='marble_run': 2-4 marbles (colors) race down a zig-zag track (track = "
        "zigzag or bumpy with little bumps that cause overtakes), chiming on every drop, the camera following the "
        "leader; the finish is ~2 s before the answer - hook 'Which marble wins?' (outcome winner_color). "
        "Each mode looks clearly different. Counting aloud follows the leading tube / every ten balls / the "
        "ramps; name_colors names the colors at the start. Good durations 25-58 s."
    )
    params_model: ClassVar[type[BaseModel]] = OddlySatisfyingParams
    kid_safe: ClassVar[bool] = True
    default_series: ClassVar[str] = "Oddly Satisfying"
    hook_kinds: ClassVar[tuple[str, ...]] = ("winner_color", "final_count", "none")
    countable: ClassVar[bool] = True
    min_duration_s: ClassVar[float] = 20.0  # color_sort balls need ~3 s to cross the peg board
    light_background_ok: ClassVar[bool] = True

    def sample_params(self, rng: random.Random, hints: dict[str, Any] | None = None) -> BaseModel:
        sampled = {
            "mode": rng.choice(["color_sort", "perfect_fill", "marble_run"]),
            "colors": rng.randint(3, 4),
            "capacity": rng.randint(6, 9),
            "container": rng.choice(["bowl", "cup", "vase", "jar"]),
            "track": rng.choice(["zigzag", "bumpy", "bumpy"]),
        }
        return m.build_params(OddlySatisfyingParams, sampled, hints)

    def supports_hook(self, params: BaseModel, kind: str, palette: Palette) -> bool:
        """Can these params answer ``kind`` truthfully? Races (color_sort, marble_run) answer a color; a count
        hook asks about balls (color_sort, perfect_fill), not marble_run's ramps."""
        if kind == "winner_color":
            return params.mode in ("color_sort", "marble_run")
        return kind != "final_count" or params.mode in ("color_sort", "perfect_fill")

    def variation_key(self, params: BaseModel) -> tuple:
        p = OddlySatisfyingParams.model_validate(params.model_dump())
        if p.mode == "color_sort":
            return (p.mode, p.colors, m.count_bucket(p.capacity, (5, 7)))
        if p.mode == "perfect_fill":
            return (p.mode, p.container, p.colors)
        return (p.mode, p.track, min(4, p.colors))

    def render(self, spec: SceneSpec, target: RenderTarget, out: FrameSink) -> RenderResult:
        p = validate_params(self, spec.params)
        scene = {"color_sort": _ColorSort, "perfect_fill": _PerfectFill, "marble_run": _MarbleRun}[p.mode]
        return scene(spec, p, target, out).run()


# ---------------------------------------------------------------- shared
def _space(gravity: float = GRAVITY) -> pymunk.Space:
    space = pymunk.Space()
    space.gravity = (0.0, gravity * S)
    space.iterations = 20
    return space


def _segment(space: pymunk.Space, a: tuple[float, float], b: tuple[float, float], radius: float = 0.01,
             friction: float = 0.6, elasticity: float = 0.35, body: pymunk.Body | None = None) -> pymunk.Segment:
    seg = pymunk.Segment(body or space.static_body, (a[0] * S, a[1] * S), (b[0] * S, b[1] * S), radius * S)
    seg.friction, seg.elasticity, seg.collision_type = friction, elasticity, STATIC
    space.add(seg)
    return seg


def _ball(space: pymunk.Space, x: float, y: float, r: float, friction: float = 0.5,
          elasticity: float = 0.4) -> pymunk.Body:
    mass = 1.0
    body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0, r * S))
    body.position = (x * S, y * S)
    shape = pymunk.Circle(body, r * S)
    shape.friction, shape.elasticity, shape.collision_type = friction, elasticity, BALL
    space.add(body, shape)
    return body


def _pos(body: pymunk.Body) -> tuple[float, float]:
    return body.position.x / S, body.position.y / S


class _Base:
    """Common scene plumbing: arc, sounds, layout, backdrop, overlay, pymunk space and first-contact hooks."""

    label = "Balls:"
    world = (-1.0, -1.0, 1.0, 1.0)
    G = GRAVITY

    def __init__(self, spec: SceneSpec, p: OddlySatisfyingParams, target: RenderTarget, out: FrameSink):
        self.spec, self.p, self.target, self.out = spec, p, target, out
        self.rng = random.Random(spec.seed)
        self.arc = m.Arc.for_duration(spec.duration_s)
        self.sounds = m.SoundLog(self.arc, spec=spec)
        self.layout = draw.Layout.for_target(target)
        self.cam = draw.Camera.fit(self.world, self.layout.stage)
        self.glitches: list[str] = []
        pal = spec.palette
        self.colors = [m.soften(c, 0.05) for c in pal.colors]
        self.t = 0.0
        self.count = 0
        self.last_change_t = -10.0
        self.space = _space(self.G)
        self.contacts: list[tuple[pymunk.Body, float, float]] = []  # (ball, impulse, x) this step
        self.space.on_collision(BALL, STATIC, post_solve=self._hit)
        self.space.on_collision(BALL, BALL, post_solve=self._hit)
        self.backdrop = m.Backdrop(target, pal)
        self.overlay = m.Overlay(spec, target, self.layout, self.cam, self.arc, self.backdrop, self.rng)
        self.max_objects = 0

    def _hit(self, arb: pymunk.Arbiter, space: pymunk.Space, data: Any) -> None:
        if arb.is_first_contact:
            body = arb.shapes[0].body
            self.contacts.append((body, arb.total_impulse.length / S, body.position.x / S))

    def step(self, k: int) -> None:
        self.t = (k + 1) * m.DT
        self.contacts.clear()
        self.before(self.t)
        self.space.step(m.DT)
        self.after(self.t)

    def before(self, t: float) -> None:
        raise NotImplementedError

    def after(self, t: float) -> None:
        raise NotImplementedError

    def bump_count(self, value: int, t: float) -> None:
        if value != self.count:
            self.count = value
            self.last_change_t = t

    def world_px(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.cam.ox + xs * self.cam.scale, self.cam.oy + ys * self.cam.scale

    def check_bodies(self, bodies: list[pymunk.Body], box: tuple[float, float, float, float]) -> None:
        x0, y0, x1, y1 = box
        for b in bodies:
            x, y = _pos(b)
            if not (math.isfinite(x) and math.isfinite(y)):
                self.glitch("non_finite_ball")
            elif not (x0 <= x <= x1 and y0 <= y <= y1):
                self.glitch("ball_escaped")

    def glitch(self, name: str) -> None:
        if name not in self.glitches:
            self.glitches.append(name)

    def name_colors_line(self, names: list[str]) -> str:
        if len(names) == 1:
            return names[0].capitalize() + "!"
        return ", ".join(n.capitalize() for n in names[:-1]) + " and " + names[-1] + "!"

    def draw_overlay(self, c: skia.Canvas, t: float, reveal_text: str, color: str | None) -> None:
        self.overlay.draw_hook(c, t)
        if t < self.arc.reveal:
            self.overlay.draw_counter(c, t, self.label, self.count, self.last_change_t)
        else:
            self.overlay.draw_reveal(c, t, reveal_text, color, swatch=color)

    def finish(self, stats: dict[str, Any], outcome: dict[str, Any], chapters: list[tuple[float, str]]
               ) -> RenderResult:
        if self.spec.hook and self.spec.hook.reveal_answer:
            self.sounds.say(self.arc.answer_voice_t, outcome["answer_text"], final=True)
        # a soft sparkle in the aftermath of the climax, so the lead-up to the reveal never goes quiet
        self.sounds.add(self.arc.climax + 0.55 * (self.arc.reveal - self.arc.climax), SPARKLE, 0.3, 0.0)
        self.sounds.add(self.arc.reveal + 0.1, SPARKLE, 0.5, 0.0)
        stats["max_objects"] = self.max_objects
        return RenderResult(frames=stats["frames"], duration_s=self.spec.duration_s,
                            events=self.sounds.sorted_events(), outcome=outcome, stats=stats,
                            glitches=self.glitches, chapters=chapters)


# ---------------------------------------------------------------- color sort
class _ColorSort(_Base):
    G = 3.4
    BALL_R = 0.026
    EXIT_Y = 0.2
    TUBE_TOP, TUBE_BOTTOM, TUBE_HALF = 0.36, 0.97, 0.042

    def __init__(self, spec, p, target, out):
        super().__init__(spec, p, target, out)
        n = p.colors
        pal = spec.palette
        self.n = n
        idx = list(range(len(pal.colors)))
        self.rng.shuffle(idx)
        self.tube_cols = sorted(idx[:n])
        self.tube_x = np.linspace(-0.66, 0.66, n) if n > 1 else np.array([0.0])
        self.cap = p.capacity
        self.sequence = [self.rng.randrange(n) for _ in range(400)]
        counts = [0] * n
        first_full = len(self.sequence)
        for i, ci in enumerate(self.sequence):
            counts[ci] += 1
            if counts[ci] == self.cap:
                first_full = i + 1
                break
        travel = 3.0  # drop -> peg board -> funnel -> hop into the tube (measured ~2.6-3.3 s)
        window = max(0.5, self.arc.climax - 0.3 - self.arc.start - travel)
        self.interval = max(0.12, window / first_full)
        self.count_step = m.count_step(self.interval)
        self.next_drop = 0
        self.balls: list[tuple[pymunk.Body, int]] = []
        self.spawned: dict[int, float] = {}
        self.hops: list[dict[str, Any]] = []
        self.stacks: list[list[float]] = [[] for _ in range(n)]  # landing times per tube
        self.winner: int | None = None
        self.winner_t: float | None = None
        self.last_click = -1.0
        self.pegs = self._build()
        self.backdrop.bake(self._paint_static)
        if spec.learning.name_colors:
            self.sounds.say(self.sounds.free_at(0.6 * self.arc.start), self.name_colors_line([pal.color_names[i] for i in self.tube_cols]))

    def _build(self) -> list[tuple[float, float]]:
        pegs = []
        for row in range(7):
            y = -0.66 + row * 0.08
            off = 0.07 if row % 2 else 0.0
            for x in np.arange(-0.56 + off, 0.57, 0.14):
                pegs.append((float(x), y))
                circle = pymunk.Circle(self.space.static_body, 0.016 * S, (x * S, y * S))
                circle.friction, circle.elasticity, circle.collision_type = 0.3, 0.55, STATIC
                self.space.add(circle)
        for sx in (-1, 1):
            _segment(self.space, (sx * 0.68, -0.86), (sx * 0.68, -0.06), 0.012)
            _segment(self.space, (sx * 0.68, -0.06), (sx * 0.05, 0.17), 0.012, friction=0.05, elasticity=0.2)
        return pegs

    def before(self, t: float) -> None:
        while self.winner is None and self.next_drop < len(self.sequence) and \
                t >= self.arc.start + self.next_drop * self.interval:
            ci = self.sequence[self.next_drop]
            x = self.rng.uniform(-0.05, 0.05)
            body = _ball(self.space, x, -0.8, self.BALL_R, friction=0.3, elasticity=0.45)
            body.velocity = (self.rng.uniform(-0.05, 0.05) * S, 0.0)
            self.balls.append((body, ci))
            self.spawned[id(body)] = t
            self.next_drop += 1
            self.sounds.add(t, WHOOSH, 0.15, m.pan_of(x))

    def after(self, t: float) -> None:
        for _body, imp, x in self.contacts:
            if t - self.last_click > 0.07 and imp > 0.02:
                self.last_click = t
                self.sounds.add(t, CLICK, min(0.6, 0.2 + imp * 2.0), m.pan_of(x))
        keep = []
        for body, ci in self.balls:
            x, y = _pos(body)
            if y > self.EXIT_Y:
                self.space.remove(body, *body.shapes)
                self.hops.append({"ci": ci, "t0": t, "x0": x, "slot": None})
            else:
                keep.append((body, ci))
                if t - self.spawned[id(body)] > 8.0:
                    self.glitch("ball_stuck")
        self.balls = keep
        for hop in self.hops:
            if hop["slot"] is None and t >= hop["t0"] + self._hop_time(hop):
                ci = hop["ci"]
                hop["slot"] = len(self.stacks[ci])
                self.stacks[ci].append(t)
                self.sounds.note(t, 0.6, m.pan_of(float(self.tube_x[ci])))
                total = sum(len(s) for s in self.stacks)
                self.bump_count(total, t)
                if self.spec.learning.count_aloud and total % self.count_step == 0:
                    self.sounds.count(t + 0.05, total)  # the same number as the "Balls:" counter
                if self.winner is None and len(self.stacks[ci]) >= self.cap:
                    self.winner, self.winner_t = ci, t
                    self.sounds.add(t + 0.05, CHIME, 0.55, m.pan_of(float(self.tube_x[ci])))
                    self.sounds.add(t + 0.35, SPARKLE, 0.45, m.pan_of(float(self.tube_x[ci])))
                if len(self.stacks[ci]) > self.cap + 3:
                    self.glitch("tube_overflow")
        self.max_objects = max(self.max_objects, len(self.balls) + sum(len(s) for s in self.stacks))
        if int(t * m.PHYSICS_HZ) % 24 == 0:
            self.check_bodies([b for b, _ in self.balls], (-0.75, -1.0, 0.75, 0.3))

    def _slot_y(self, k: int) -> float:
        return self.TUBE_BOTTOM - 0.035 - k * (2 * self.BALL_R + 0.003)

    def _hop_time(self, hop: dict[str, Any]) -> float:
        return 0.5 + 0.35 * abs(float(self.tube_x[hop["ci"]]) - hop["x0"]) / 0.7

    def _hop_pos(self, hop: dict[str, Any], t: float) -> tuple[float, float] | None:
        ci = hop["ci"]
        if hop["slot"] is not None:
            slot = hop["slot"]
            land = self.stacks[ci][slot]
            settle = min(1.0, (t - land) / 0.12)
            return float(self.tube_x[ci]), self._slot_y(slot) - 0.01 * (1 - settle)
        tau = (t - hop["t0"]) / self._hop_time(hop)
        if tau < 0:
            return None
        k = len(self.stacks[ci])
        tx = float(self.tube_x[ci])
        if tau < 0.55:  # hop up and over to the tube mouth
            g = tau / 0.55
            x = hop["x0"] + (tx - hop["x0"]) * draw.ease_in_out(g)
            y = self.EXIT_Y + (self.TUBE_TOP - 0.06 - self.EXIT_Y) * g - 0.22 * math.sin(math.pi * g)
            return x, y
        g = (tau - 0.55) / 0.45  # drop down the tube
        y0 = self.TUBE_TOP - 0.06
        return tx, y0 + (self._slot_y(k) - y0) * g * g

    # drawing
    def _paint_static(self, c: skia.Canvas) -> None:
        cam = self.cam
        pal = self.spec.palette
        accent = pal.accent
        c.save()
        c.translate(cam.ox, cam.oy)
        c.scale(cam.scale, cam.scale)
        board = draw.mix(pal.background[-1], "#FFFFFF", 0.08 if not m.is_light(pal.background[-1]) else 0.5)
        c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(-0.7, -0.9, 0.7, -0.03), 0.05, 0.05), m.solid(board))
        path = skia.Path()
        path.moveTo(-0.7, -0.06)
        path.lineTo(-0.05, 0.17)
        path.lineTo(0.05, 0.17)
        path.lineTo(0.7, -0.06)
        path.close()
        c.drawPath(path, m.solid(board))
        wall = m.stroke(draw.mix(accent, pal.background[-1], 0.25), 0.024)
        for sx in (-1, 1):
            c.drawLine(sx * 0.68, -0.86, sx * 0.68, -0.06, wall)
            c.drawLine(sx * 0.68, -0.06, sx * 0.05, 0.17, wall)
        hopper = skia.Path()
        hopper.moveTo(-0.22, -0.98)
        hopper.lineTo(0.22, -0.98)
        hopper.lineTo(0.07, -0.86)
        hopper.lineTo(-0.07, -0.86)
        hopper.close()
        c.drawPath(hopper, m.solid(draw.mix(accent, pal.background[-1], 0.35)))
        for x, y in self.pegs:
            c.drawCircle(x, y, 0.017, m.solid(draw.darken(accent, 0.25)))
            c.drawCircle(x - 0.003, y - 0.003, 0.013, m.solid(accent))
        glass = draw.mix(pal.background[-1], "#FFFFFF", 0.12 if not m.is_light(pal.background[-1]) else 0.55)
        for i, tx in enumerate(self.tube_x):
            rect = skia.Rect.MakeLTRB(tx - self.TUBE_HALF, self.TUBE_TOP, tx + self.TUBE_HALF, self.TUBE_BOTTOM)
            c.drawRRect(skia.RRect.MakeRectXY(rect, self.TUBE_HALF, self.TUBE_HALF), m.solid(glass))
            line_y = self._slot_y(self.cap - 1) - self.BALL_R - 0.006
            c.drawLine(tx - self.TUBE_HALF - 0.02, line_y, tx + self.TUBE_HALF + 0.02, line_y,
                       m.stroke(self.colors[self.tube_cols[i]], 0.008))
        c.restore()

    def draw_frame(self, c: skia.Canvas, t: float) -> None:
        self.overlay.begin(self.out, t)
        cam = self.cam
        xs, ys, cols = [], [], []
        for body, ci in self.balls:
            x, y = _pos(body)
            xs.append(x)
            ys.append(y)
            cols.append(self.tube_cols[ci])
        for hop in self.hops:
            pos = self._hop_pos(hop, t)
            if pos is not None:
                xs.append(pos[0])
                ys.append(pos[1])
                cols.append(self.tube_cols[hop["ci"]])
        px, py = self.world_px(np.array(xs), np.array(ys))
        m.draw_balls(c, px, py, cam.length(self.BALL_R), self.colors, np.array(cols, dtype=int))
        c.save()
        c.translate(cam.ox, cam.oy)
        c.scale(cam.scale, cam.scale)
        # sorter pad at the funnel exit
        c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(-0.09, 0.2, 0.09, 0.245), 0.02, 0.02),
                    m.solid(draw.mix(self.spec.palette.accent, self.spec.palette.background[-1], 0.3)))
        for i, tx in enumerate(self.tube_x):
            col = self.colors[self.tube_cols[i]]
            rect = skia.Rect.MakeLTRB(tx - self.TUBE_HALF, self.TUBE_TOP, tx + self.TUBE_HALF, self.TUBE_BOTTOM)
            win = self.winner == i and self.winner_t is not None and t >= self.winner_t
            c.drawRRect(skia.RRect.MakeRectXY(rect, self.TUBE_HALF, self.TUBE_HALF),
                        m.stroke("#FFE066" if win else "#FFFFFF", 0.014 if win else 0.008, 0.95 if win else 0.6))
            c.drawLine(tx - self.TUBE_HALF * 0.45, self.TUBE_TOP + 0.05, tx - self.TUBE_HALF * 0.45,
                       self.TUBE_BOTTOM - 0.06, m.stroke("#FFFFFF", 0.008, 0.55))
            c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(tx - self.TUBE_HALF - 0.012, self.TUBE_TOP - 0.02,
                                                                 tx + self.TUBE_HALF + 0.012, self.TUBE_TOP + 0.012),
                                              0.012, 0.012), m.solid(col))
            if win:
                tw = 0.5 + 0.5 * math.sin(6 * (t - self.winner_t))
                m.sparkle_star(c, tx + 0.07, self.TUBE_TOP - 0.06, 0.025 + 0.012 * tw, "#FFE066")
                m.sparkle_star(c, tx - 0.07, self.TUBE_TOP - 0.1, 0.018 + 0.01 * (1 - tw), "#FFFFFF")
        c.restore()
        win_col = self.colors[self.tube_cols[self.winner]] if self.winner is not None else None
        self.draw_overlay(c, t, self.reveal_text(), win_col)

    def winner_name(self) -> str:
        if self.winner is None:
            return ""
        return self.spec.palette.color_names[self.tube_cols[self.winner]]

    def reveal_text(self) -> str:
        if m.hook_kind(self.spec) == "final_count":
            return f"{self.count} balls!"
        return f"{self.winner_name().capitalize()} wins!" if self.winner is not None else "So satisfying!"

    def run(self) -> RenderResult:
        stats = m.run_scene(self.spec, self.target, self.out, self.step, self.draw_frame)
        if self.winner is None:
            self.glitch("no_tube_filled")
        elif self.winner_t > self.arc.reveal - 0.2:
            self.glitch("winner_after_reveal")
        pal = self.spec.palette
        win = f"{self.winner_name().capitalize()} wins!" if self.winner is not None else "So satisfying!"
        texts = {"winner_color": win, "final_count": f"{self.count} balls!"}
        outcome = {
            "winner_color": self.winner_name(),
            "winner_color_hex": pal.colors[self.tube_cols[self.winner]] if self.winner is not None else "",
            "final_count": self.count,
            "answer_text": m.outcome_answer(m.hook_kind(self.spec), texts, texts["winner_color"]),
            "tube_counts": {pal.color_names[self.tube_cols[i]]: len(s) for i, s in enumerate(self.stacks)},
        }
        chapters = [(0.0, "Start")] + ([(round(self.winner_t, 3), "Winner")] if self.winner_t else [])
        return self.finish(stats, outcome, chapters)


# ---------------------------------------------------------------- perfect fill
def _container(kind: str) -> tuple[np.ndarray, float]:
    """Open-top container outline (left rim -> bottom -> right rim) and its brim y."""
    if kind == "bowl":
        a = np.linspace(math.pi, 0, 40)
        pts = np.column_stack([0.62 * np.cos(a), 0.2 + 0.62 * np.sin(a) * 0.95])
        return pts, 0.2
    if kind == "vase":
        a = np.linspace(math.pi * 0.85, math.pi * 0.15, 30)
        tip = np.column_stack([0.12 * np.cos(a), 0.78 + 0.12 * np.sin(a)])
        return np.vstack([[(-0.6, -0.05)], tip, [(0.6, -0.05)]]), -0.05
    if kind == "jar":
        bottom = np.column_stack([np.linspace(-0.4, 0.4, 16), np.full(16, 0.84)])
        left = [(-0.24, -0.08), (-0.24, 0.04), (-0.5, 0.2), (-0.5, 0.74), (-0.42, 0.84)]
        right = [(0.42, 0.84), (0.5, 0.74), (0.5, 0.2), (0.24, 0.04), (0.24, -0.08)]
        return np.vstack([left, bottom[1:-1], right]), -0.08
    # cup
    a = np.linspace(math.pi, math.pi / 2, 8)
    bl = np.column_stack([-0.36 + 0.12 * np.cos(a), 0.72 + 0.12 * np.sin(a)])
    a2 = np.linspace(math.pi / 2, 0, 8)
    br = np.column_stack([0.36 + 0.12 * np.cos(a2), 0.72 + 0.12 * np.sin(a2)])
    return np.vstack([[(-0.48, -0.05)], bl, br, [(0.48, -0.05)]]), -0.05


TRICKLE = 0.3  # pour rate once the container is full (of the filling rate)
TRICKLE_MAX = 1.3  # most balls poured, as a share of what fits


class _PerfectFill(_Base):
    BALL_R = 0.031
    label = "Balls:"

    def __init__(self, spec, p, target, out):
        super().__init__(spec, p, target, out)
        pal = spec.palette
        self.outline, self.brim = _container(p.container)
        self.closed = self.outline  # as a polygon, the brim closes it
        area = m.polygon_area(self.closed)
        self.n_est = int(0.78 * area / (math.pi * self.BALL_R ** 2))
        idx = list(range(len(pal.colors)))
        self.rng.shuffle(idx)
        self.layer_cols = idx[:p.colors]
        self.pour_end = max(self.arc.start + 0.3, self.arc.climax - 2.2)
        # fill to the brim just before the pour ends, then keep a gentle trickle (the scraper levels the extra), so
        # the picture never stands still between "full" and the leveling
        self.rate = self.n_est * 1.05 / max(0.3, self.pour_end - self.arc.start)
        self.full_t: float | None = None
        self.poured = 0
        self.full = False
        self.balls: list[tuple[pymunk.Body, int]] = []
        self.noted: set[int] = set()
        for a, b in zip(self.outline[:-1], self.outline[1:], strict=True):
            _segment(self.space, tuple(a), tuple(b), 0.014, friction=0.4, elasticity=0.2)
        _segment(self.space, (-1.0, 0.93), (1.0, 0.93), 0.02, friction=0.8, elasticity=0.1)  # table
        _segment(self.space, (-0.98, -1.2), (-0.98, 0.93), 0.02)  # invisible side walls keep spills on screen
        _segment(self.space, (0.98, -1.2), (0.98, 0.93), 0.02)
        self.scraper_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.space.add(self.scraper_body)
        self.scraper = None
        self.level_t0 = self.arc.climax - min(1.5, 0.08 * spec.duration_s + 0.4)
        self.level_t1 = self.arc.climax
        self.inside_n = 0
        self.leveled = False
        self.milestone = 0
        self.backdrop.bake(self._paint_static)
        if spec.learning.name_colors:
            self.sounds.say(self.sounds.free_at(0.6 * self.arc.start), self.name_colors_line([pal.color_names[i]
                                                                          for i in self.layer_cols]))

    def _scraper_x(self, t: float) -> float:
        """Sweeps just past both rims, so excess balls fall onto the table beside the container."""
        g = (t - self.level_t0) / (self.level_t1 - self.level_t0)
        x0, x1 = float(self.outline[0, 0]) - 0.12, float(self.outline[-1, 0]) + 0.16
        return x0 + (x1 - x0) * draw.ease_in_out(min(1.0, max(0.0, g)))

    def before(self, t: float) -> None:
        if self.arc.start <= t < self.pour_end and self.poured < TRICKLE_MAX * self.n_est:
            if self.full and self.full_t is None:
                self.full_t = t
            due = int((t - self.arc.start) * self.rate)
            if self.full_t is not None:  # full: slow to a trickle
                due = int((self.full_t - self.arc.start) * self.rate + (t - self.full_t) * TRICKLE * self.rate)
            while self.poured < due:
                x = (0.22 * math.sin(1.7 * t + 0.3 * self.poured) + self.rng.uniform(-0.02, 0.02)) * (
                    0.6 if self.p.container == "jar" else 1.0)
                body = _ball(self.space, x, -0.82, self.BALL_R, friction=0.35, elasticity=0.25)
                body.velocity = (0.0, 0.25 * S)
                layer = min(len(self.layer_cols) - 1, self.poured * len(self.layer_cols) // max(1, self.n_est))
                self.balls.append((body, layer))
                self.poured += 1
        if self.level_t0 <= t <= self.level_t1 + 0.4:
            if self.scraper is None:
                y = self.brim - 0.012
                self.scraper = pymunk.Segment(self.scraper_body, (0, (y - 0.25) * S), (0, y * S), 0.012 * S)
                self.scraper.friction, self.scraper.elasticity, self.scraper.collision_type = 0.1, 0.1, STATIC
                self.space.add(self.scraper)
                self.sounds.add(t, WHOOSH, 0.4, -0.6)
            x_now, x_next = self._scraper_x(t), self._scraper_x(t + m.DT)
            self.scraper_body.position = (x_now * S, 0.0)
            self.scraper_body.velocity = ((x_next - x_now) / m.DT * S, 0.0)
        elif self.scraper is not None and t > self.level_t1 + 0.4:
            self.space.remove(self.scraper)
            self.scraper = None
            self.scraper_body.velocity = (0.0, 0.0)

    def after(self, t: float) -> None:
        for body, imp, x in self.contacts:
            bid = id(body)
            if bid not in self.noted and imp > 0.01:
                self.noted.add(bid)
                self.sounds.note(t, min(0.8, 0.35 + imp * 2), m.pan_of(x))
        step = int(round(t * m.PHYSICS_HZ))
        if step % 12 == 0:
            xs = np.array([b.position.x / S for b, _ in self.balls])
            ys = np.array([b.position.y / S for b, _ in self.balls])
            inside = self._inside(xs, ys) if len(xs) else np.zeros(0, bool)
            self.inside_n = int(inside.sum())
            self.bump_count(self.inside_n, t)
            if self.spec.learning.count_aloud and self.inside_n // 10 > self.milestone:
                self.milestone = self.inside_n // 10
                self.sounds.count(t, self.milestone * 10)
            if not self.full and self.poured > 0.5 * self.n_est and len(xs):
                speeds = np.array([b.velocity.length / S for b, _ in self.balls])
                settled = inside & (speeds < 0.15)
                if settled.any() and float(ys[settled].min()) - self.BALL_R <= self.brim + 0.004:
                    self.full = True
            self.check_bodies([b for b, _ in self.balls], (-1.05, -1.0, 1.05, 1.0))
        if not self.leveled and t >= self.level_t1:
            self.leveled = True
            self.sounds.add(t, CHIME, 0.55, 0.0)
            self.sounds.add(t + 0.3, SPARKLE, 0.45, 0.0)
        self.max_objects = max(self.max_objects, len(self.balls))

    def _inside(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        return m.points_in_polygon(xs, ys, self.closed) & (ys >= self.brim - self.BALL_R * 0.6)

    def _paint_static(self, c: skia.Canvas) -> None:
        cam = self.cam
        pal = self.spec.palette
        c.save()
        c.translate(cam.ox, cam.oy)
        c.scale(cam.scale, cam.scale)
        bg = pal.background[-1]
        table = m.mat_color(pal)
        c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(-1.0, 0.92, 1.0, 1.0), 0.02, 0.02),
                    m.solid(draw.darken(table, 0.08)))
        glass = draw.mix(bg, "#FFFFFF", 0.1 if not m.is_light(bg) else 0.5)
        c.drawPath(m.poly_path(self.closed), m.solid(glass))
        spout = draw.mix(pal.accent, bg, 0.3)
        c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(-0.3, -0.99, 0.3, -0.9), 0.04, 0.04), m.solid(spout))
        c.restore()

    def draw_frame(self, c: skia.Canvas, t: float) -> None:
        self.overlay.begin(self.out, t)
        cam = self.cam
        if self.balls:
            xs = np.array([b.position.x / S for b, _ in self.balls])
            ys = np.array([b.position.y / S for b, _ in self.balls])
            cols = np.array([self.layer_cols[layer] for _, layer in self.balls], dtype=int)
            px, py = self.world_px(xs, ys)
            m.draw_balls(c, px, py, cam.length(self.BALL_R), self.colors, cols)
        c.save()
        c.translate(cam.ox, cam.oy)
        c.scale(cam.scale, cam.scale)
        rim = "#FFFFFF" if not m.is_light(self.spec.palette.background[-1]) else draw.darken(
            self.spec.palette.accent, 0.1)
        c.drawPath(m.poly_path(self.outline, closed=False), m.stroke(rim, 0.022, 0.9))
        y_low = float(self.outline[:, 1].max())
        dense = np.vstack([np.linspace(a, b, 12, endpoint=False)
                           for a, b in zip(self.outline[:-1], self.outline[1:], strict=True)])
        wall = dense[(dense[:, 0] < -0.08) & (dense[:, 1] > self.brim + 0.05)
                     & (dense[:, 1] < self.brim + 0.6 * (y_low - self.brim))]
        if len(wall) >= 3:  # glass glint just inside the left wall, following its slope
            c.drawPath(m.poly_path(wall + np.array([0.04, 0.0]), closed=False), m.stroke("#FFFFFF", 0.012, 0.5))
        x0, x1 = float(self.outline[0, 0]), float(self.outline[-1, 0])
        dash = skia.Paint(AntiAlias=True, Color=draw.argb("#FFE066"), Style=skia.Paint.kStroke_Style,
                          StrokeWidth=0.008, PathEffect=skia.DashPathEffect.Make([0.04, 0.03], 0))
        c.drawLine(x0, self.brim, x1, self.brim, dash)
        if self.scraper is not None:
            sx = self._scraper_x(t)
            r = skia.Rect.MakeLTRB(sx - 0.025, self.brim - 0.27, sx + 0.025, self.brim - 0.004)
            c.drawRRect(skia.RRect.MakeRectXY(r, 0.02, 0.02), m.solid("#FFD36E"))
            c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(sx - 0.06, self.brim - 0.34, sx + 0.06,
                                                                 self.brim - 0.25), 0.03, 0.03),
                        m.solid(draw.darken("#FFD36E", 0.15)))
        layer = self.layer_cols[min(len(self.layer_cols) - 1,
                                    self.poured * len(self.layer_cols) // max(1, self.n_est))]
        c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeLTRB(-0.06, -0.92, 0.06, -0.84), 0.02, 0.02),
                    m.solid(self.colors[layer]))
        if self.leveled and t < self.arc.reveal:
            tw = 0.5 + 0.5 * math.sin(6 * (t - self.level_t1))
            m.sparkle_star(c, x1 + 0.08, self.brim - 0.06, 0.03 + 0.015 * tw, "#FFE066")
            m.sparkle_star(c, x0 - 0.08, self.brim - 0.1, 0.022 + 0.012 * (1 - tw), "#FFFFFF")
            for k in range(6):  # little stars drift up from the perfectly level top (keeps the picture alive)
                u = ((t - self.level_t1) / 1.6 + k / 6) % 1.0
                sx = x0 + (x1 - x0) * (k + 0.5) / 6 + 0.03 * math.sin(5 * u + k)
                m.sparkle_star(c, sx, self.brim - 0.04 - 0.42 * u, 0.026 * math.sin(math.pi * u),
                               self.colors[self.layer_cols[k % len(self.layer_cols)]])
        c.restore()
        self.draw_overlay(c, t, f"{self.count} balls!", None)

    def run(self) -> RenderResult:
        stats = m.run_scene(self.spec, self.target, self.out, self.step, self.draw_frame)
        xs = np.array([b.position.x / S for b, _ in self.balls])
        ys = np.array([b.position.y / S for b, _ in self.balls])
        final = int(self._inside(xs, ys).sum()) if len(xs) else 0
        if not self.full or self.level_t0 > self.arc.reveal:
            self.glitch("container_not_full")
        texts = {"final_count": f"{final} balls!"}
        top = self.layer_cols[-1]
        outcome = {
            "final_count": final,
            "answer_text": m.outcome_answer(m.hook_kind(self.spec), texts, "Perfect fill!"),
            "winner_color": self.spec.palette.color_names[top],
            "winner_color_hex": self.spec.palette.colors[top],
            "poured": self.poured,
        }
        return self.finish(stats, outcome, [(0.0, "Start"), (round(self.level_t1, 3), "Perfect fill")])


# ---------------------------------------------------------------- marble run
class _MarbleRun(_Base):
    R = 0.04
    LEVEL_DY = 0.44
    DROP = 0.22
    G = 4.2  # a little more pull, so marbles roll briskly
    label = "Ramp"

    def __init__(self, spec, p, target, out):
        super().__init__(spec, p, target, out)
        pal = spec.palette
        n = min(4, p.colors)
        idx = list(range(len(pal.colors)))
        self.rng.shuffle(idx)
        self.marble_cols = idx[:n]
        self.order = list(range(n))
        self.rng.shuffle(self.order)
        self.bumps_seed = self.rng.random()
        target_t = self.arc.climax - self.arc.start
        levels = self._choose_levels(target_t)
        self.levels = levels
        self.space = _space(self.G)
        self.space.on_collision(BALL, STATIC, post_solve=self._hit)
        self.space.on_collision(BALL, BALL, post_solve=self._hit)
        self.ramps, self.walls, self.bumps = self._build(self.space, levels)
        self.marbles = self._spawn(self.space)
        a, _ = self._ramp(0)
        self.gate_x = -0.72 + len(self.marbles) * (2 * self.R + 0.01) - self.R + 0.02
        self.gate = _segment(self.space, (self.gate_x, a[1] - 0.14), (self.gate_x, a[1] + 0.02), 0.012)
        self.gate_open = False
        self.finish_y = self._level_y(levels) - 0.05
        self.finished: list[int] = []
        self.finish_t: float | None = None
        self.cam_y = 0.0
        self.cam_track: list[float] = []
        self.level_reached = 0
        self.touched: set[tuple[int, int]] = set()
        if spec.learning.name_colors:
            self.sounds.say(self.sounds.free_at(0.6 * self.arc.start), self.name_colors_line([pal.color_names[i]
                                                                          for i in self.marble_cols]))

    # geometry
    def _level_y(self, k: int) -> float:
        return -0.62 + k * self.LEVEL_DY

    def _ramp(self, k: int) -> tuple[tuple[float, float], tuple[float, float]]:
        y = self._level_y(k)
        if k % 2 == 0:  # each ramp runs into the wall at its high end: no crevice for a marble to sit in
            return (-0.9, y), (0.6, y + self.DROP)
        return (0.9, y), (-0.6, y + self.DROP)

    def _build(self, space: pymunk.Space, levels: int):
        ramps, walls, bumps = [], [], []
        brng = random.Random(self.spec.seed * 7 + 3)
        a0, _ = self._ramp(0)
        first = ((-0.9, a0[1] - 0.3), (-0.9, a0[1] + 0.02))
        _segment(space, *first, 0.016, elasticity=0.4)
        walls.append(first)
        for k in range(levels):
            a, b = self._ramp(k)
            _segment(space, a, b, 0.014, friction=0.7, elasticity=0.3)
            ramps.append((a, b))
            side = 1 if k % 2 == 0 else -1
            wall = ((side * 0.9, a[1] + self.DROP - 0.3), (side * 0.9, a[1] + self.LEVEL_DY + 0.02))
            _segment(space, *wall, 0.016, elasticity=0.4)
            walls.append(wall)
            if self.p.track == "bumpy" and k > 0:
                for f in (brng.uniform(0.25, 0.45), brng.uniform(0.55, 0.8)):
                    x = a[0] + (b[0] - a[0]) * f
                    y = a[1] + (b[1] - a[1]) * f - 0.01
                    circ = pymunk.Circle(space.static_body, 0.022 * S, (x * S, y * S))
                    circ.friction, circ.elasticity, circ.collision_type = 0.5, 0.45, STATIC
                    space.add(circ)
                    bumps.append((x, y))
        return ramps, walls, bumps

    def _spawn(self, space: pymunk.Space) -> list[pymunk.Body]:
        a, b = self._ramp(0)
        marbles = []
        for slot in range(len(self.order)):
            x = -0.72 + slot * (2 * self.R + 0.01)
            y = a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]) - self.R - 0.02
            body = _ball(space, x, y, self.R, friction=0.8, elasticity=0.3)
            marbles.append(body)
        # stash in marble-index order
        out = [None] * len(self.order)
        for slot, mi in enumerate(self.order):
            out[mi] = marbles[slot]
        return out

    def _choose_levels(self, target_t: float) -> int:
        """Pre-simulate a long track to find how many ramps the leader covers in ~target_t seconds."""
        space = _space(self.G)
        self._build(space, 40)
        marbles = self._spawn(space)
        limit = max(target_t, self.arc.reveal - 0.8 - self.arc.start)  # the winner must finish before the reveal
        t = 0.0
        done: list[float] = []  # time the leader passes the finish height of 1, 2, ... ramps
        while t < limit and len(done) < 39:
            space.step(m.DT)
            t += m.DT
            lead_y = max(b.position.y / S for b in marbles)
            while len(done) < 39 and lead_y > self._level_y(len(done) + 1) - 0.05:
                done.append(t)
        if not done:
            return 2
        best = min(range(len(done)), key=lambda i: abs(done[i] - target_t))
        return max(2, best + 1)

    def before(self, t: float) -> None:
        if t >= self.arc.start and not self.gate_open:  # the start gate drops
            self.gate_open = True
            self.space.remove(self.gate)
            self.sounds.add(t, WHOOSH, 0.35, -0.6)

    def after(self, t: float) -> None:
        if t < self.arc.start:
            return
        for body, imp, x in self.contacts:
            if body not in self.marbles or imp < 0.03:
                continue
            mi = self.marbles.index(body)
            y = body.position.y / S
            lvl = int(round((y - self._level_y(0)) / self.LEVEL_DY))
            if (mi, lvl) not in self.touched:
                self.touched.add((mi, lvl))
                self.sounds.note(t, min(0.85, 0.4 + imp * 1.5), m.pan_of(x))
        lead_y = -10.0
        for mi, body in enumerate(self.marbles):
            x, y = _pos(body)
            if not (math.isfinite(x) and math.isfinite(y)):
                self.glitch("non_finite_marble")
                continue
            if abs(x) > 0.95:
                self.glitch("marble_left_track")
            if mi not in self.finished and y > self.finish_y:
                self.finished.append(mi)
                if len(self.finished) == 1:
                    self.finish_t = t
                    self.sounds.add(t, CHIME, 0.6, m.pan_of(x))
                    self.sounds.add(t + 0.3, SPARKLE, 0.5, m.pan_of(x))
            if mi not in self.finished:
                lead_y = max(lead_y, y)
        lvl = min(self.levels, max(0, int((max(_pos(b)[1] for b in self.marbles) - self._level_y(0))
                                           // self.LEVEL_DY)))
        if lvl > self.level_reached:
            self.level_reached = lvl
            self.bump_count(lvl, t)
            if self.spec.learning.count_aloud:
                self.sounds.count(t, lvl)
        target = max(_pos(b)[1] for b in self.marbles) if lead_y < -5 else lead_y
        goal = min(max(target, 0.0), self._level_y(self.levels) - 0.6)
        self.cam_y += (goal - self.cam_y) * (1 - math.exp(-m.DT / 0.6))
        self.max_objects = len(self.marbles)

    def draw_frame(self, c: skia.Canvas, t: float) -> None:
        self.overlay.begin(self.out, t)
        cam = self.cam
        pal = self.spec.palette
        bg = pal.background[-1]
        oy = self.cam_y
        c.save()
        c.clipRect(self.layout.stage.makeOutset(self.layout.unit * 3, self.layout.unit * 3))
        c.translate(cam.ox, cam.oy)
        c.scale(cam.scale, cam.scale)
        c.translate(0.0, -oy)
        under = draw.mix(pal.accent, bg, 0.6)
        for k, (a, b) in enumerate(self.ramps):
            if abs((a[1] + b[1]) / 2 - oy) > 1.4:
                continue
            rail = draw.mix(pal.colors[k % len(pal.colors)], "#FFFFFF", 0.45)
            c.drawLine(a[0], a[1] + 0.012, b[0], b[1] + 0.012, m.stroke(draw.darken(rail, 0.35), 0.04))
            c.drawLine(a[0], a[1], b[0], b[1], m.stroke(rail, 0.028))
            c.drawLine(a[0], a[1] - 0.006, b[0], b[1] - 0.006, m.stroke(draw.lighten(rail, 0.5), 0.006))
        for a, b in self.walls:
            if abs((a[1] + b[1]) / 2 - oy) > 1.4:
                continue
            c.drawLine(a[0], a[1], b[0], b[1], m.stroke(under, 0.032))
        rail = draw.mix(pal.accent, bg, 0.15)
        for x, y in self.bumps:
            if abs(y - oy) < 1.4:
                c.drawCircle(x, y, 0.023, m.solid(draw.darken(rail, 0.15)))
                c.drawCircle(x - 0.005, y - 0.006, 0.014, m.solid(draw.lighten(rail, 0.35)))
        fy = self.finish_y
        sq = 0.05
        for i in range(int(1.8 / sq)):
            for j in range(2):
                col = "#FFFFFF" if (i + j) % 2 == 0 else "#2A2238"
                c.drawRect(skia.Rect.MakeXYWH(-0.9 + i * sq, fy + 0.06 + j * sq * 0.5, sq, sq * 0.5),
                           m.solid(col))
        if not self.gate_open:
            a, _ = self._ramp(0)
            c.drawLine(self.gate_x, a[1] - 0.14, self.gate_x, a[1] + 0.02, m.stroke("#FFD36E", 0.024))
        c.restore()
        xs = np.array([_pos(b)[0] for b in self.marbles])
        ys = np.array([_pos(b)[1] for b in self.marbles]) - oy
        px, py = self.world_px(xs, ys)
        cols = np.array(self.marble_cols, dtype=int)
        m.draw_balls(c, px, py, cam.length(self.R), self.colors, cols)
        if self.finish_t is not None and t >= self.finish_t and self.finished:
            w = self.finished[0]
            tw = 0.5 + 0.5 * math.sin(6 * (t - self.finish_t))
            m.sparkle_star(c, float(px[w]) + cam.length(0.07), float(py[w]) - cam.length(0.07),
                           cam.length(0.03 + 0.012 * tw), "#FFE066")
        win_col = self.colors[self.marble_cols[self.finished[0]]] if self.finished else None
        self.draw_overlay(c, t, self.reveal_text(), win_col)

    def winner_name(self) -> str:
        return self.spec.palette.color_names[self.marble_cols[self.finished[0]]] if self.finished else ""

    def reveal_text(self) -> str:
        if m.hook_kind(self.spec) == "final_count":
            return f"{self.levels} ramps!"
        return f"{self.winner_name().capitalize()} wins!" if self.finished else "So satisfying!"

    def run(self) -> RenderResult:
        stats = m.run_scene(self.spec, self.target, self.out, self.step, self.draw_frame)
        if not self.finished:
            self.glitch("no_marble_finished")
        elif self.finish_t > self.arc.reveal - 0.2:
            self.glitch("winner_after_reveal")
        pal = self.spec.palette
        win = f"{self.winner_name().capitalize()} wins!" if self.finished else "So satisfying!"
        texts = {"winner_color": win, "final_count": f"{self.levels} ramps!"}
        outcome = {
            "winner_color": self.winner_name(),
            "winner_color_hex": pal.colors[self.marble_cols[self.finished[0]]] if self.finished else "",
            "final_count": self.levels,
            "answer_text": m.outcome_answer(m.hook_kind(self.spec), texts, texts["winner_color"]),
            "finish_order": [pal.color_names[self.marble_cols[i]] for i in self.finished],
        }
        chapters = [(0.0, "Start")] + ([(round(self.finish_t, 3), "Finish")] if self.finish_t else [])
        return self.finish(stats, outcome, chapters)


TEMPLATE = OddlySatisfyingTemplate()
