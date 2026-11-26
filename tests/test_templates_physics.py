"""Physics templates: ball_multiply, circle_escape, growing_ball, bubble_pop."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from ytagent.production.base import EVENT_KINDS, NOTE, VOICE, Template, validate_params
from ytagent.production.frames import FrameProbe, FrameSink
from ytagent.production.palettes import get_palette
from ytagent.production.spec import Aspect, HookSpec, LearningSpec, RenderTarget, SceneSpec, fingerprint
from ytagent.production.templates import all_templates, get_template
from ytagent.production.templates._physics import Container, Pacing, number_words

KEYS = ["ball_multiply", "circle_escape", "growing_ball", "bubble_pop"]
MULTI = {"ball_multiply": {"start_colors": 3}, "circle_escape": {"balls": 3, "rings": 3},
         "growing_ball": {"balls": 2}, "bubble_pop": {"colors": 3}}
QUESTION = {"winner_color": "Which color wins?", "final_count": "How many?", "duration": "How long?",
            "none": "Watch!"}
TINY = RenderTarget(36, 64, 10)
TINY_SLOW = RenderTarget(36, 64, 4)  # long headless runs: only the physics matters
PHYSICS = ("ball_multiply", "circle_escape", "growing_ball", "bubble_pop")  # drawing is cheap here; the physics is the same at any size


def _spec(key: str, *, seed: int = 1, duration: float = 3.0, hints: dict | None = None, kind: str | None = None,
          learning: LearningSpec | None = None, palette: str = "rainbow_night") -> SceneSpec:
    t = get_template(key)
    params = t.sample_params(random.Random(seed), {**MULTI[key], **(hints or {})}).model_dump()
    kind = kind or t.hook_kinds[0]
    return SceneSpec(template=key, seed=seed, duration_s=duration, params=params, palette=get_palette(palette),
                     hook=HookSpec(question=QUESTION[kind], answer_kind=kind),
                     learning=learning or LearningSpec(count_aloud=True, name_colors=True),
                     series=t.default_series, episode=3)


def _render(spec: SceneSpec, target: RenderTarget = TINY, probe: FrameProbe | None = None):
    sink = FrameSink(target, probe=probe)
    res = get_template(spec.template).render(spec, target, sink)
    return res, sink


def _events(res) -> list[tuple]:
    return [(round(e.t, 6), e.kind, round(e.velocity, 6), round(e.pan, 6), e.pitch, sorted(e.data.items()))
            for e in res.events]


# ---------------------------------------------------------------- protocol / params
@pytest.mark.parametrize("key", KEYS)
def test_protocol_conformance(key):
    t = all_templates()[key]
    assert isinstance(t, Template) and t.key == key
    assert t.kid_safe is True and t.countable is True and t.default_series
    assert set(t.hook_kinds) <= {"winner_color", "final_count", "duration", "none"} and t.hook_kinds
    assert len(t.description) > 300 and "color" in t.description and "colour" not in t.description.lower()


@pytest.mark.parametrize("key", KEYS)
def test_sample_params_always_valid(key):
    t = get_template(key)
    keys = set()
    for seed in range(200):
        p = t.sample_params(random.Random(seed))
        assert validate_params(t, p.model_dump()) == p
        keys.add(t.variation_key(p))
    assert len(keys) >= 12  # plenty of visibly different videos


@pytest.mark.parametrize("key", KEYS)
def test_hints_apply_and_bad_hints_are_ignored(key):
    t = get_template(key)
    field, value = next(iter(MULTI[key].items()))
    p = t.sample_params(random.Random(3), {field: value, "no_such_field": 1})
    assert getattr(p, field) == value
    bad = t.sample_params(random.Random(3), {field: 999})
    assert getattr(bad, field) != 999 and validate_params(t, bad.model_dump()) == bad


def test_variation_key_reflects_visible_options():
    cases = {
        "ball_multiply": [{"jar": "circle"}, {"jar": "hexagon"}, {"rule": "split"}, {"rule": "spawn_center"},
                          {"blast": "shatter"}, {"blast": "gap"}, {"gravity": True}, {"gravity": False}],
        "circle_escape": [{"rings": 3}, {"rings": 10}, {"spin": "same"}, {"spin": "wave"},
                          {"ring_style": "rainbow"}, {"ring_style": "accent"}],
        "growing_ball": [{"balls": 1}, {"balls": 3}, {"container": "circle"}, {"container": "hexagon"},
                         {"trail": "echo"}, {"trail": "ripples"}],
        "bubble_pop": [{"motion": "float"}, {"motion": "bounce"}, {"pop_rule": "rim"}, {"pop_rule": "milestone"},
                       {"finale": "wave"}, {"finale": "spiral"}],
    }
    for key, hints in cases.items():
        t = get_template(key)
        for a, b in zip(hints[::2], hints[1::2], strict=True):
            pa = t.sample_params(random.Random(5), a)
            pb = t.params_model.model_validate({**pa.model_dump(), **b})
            assert t.variation_key(pa) != t.variation_key(pb), (key, a, b)
        p = t.sample_params(random.Random(9))
        s1, s2 = _spec(key, seed=1), _spec(key, seed=2)
        s2 = s2.model_copy(update={"params": s1.params})
        assert fingerprint(s1, t.variation_key(p)) == fingerprint(s2, t.variation_key(p))  # seed alone is not new


# ---------------------------------------------------------------- rendering
@pytest.mark.parametrize("key", KEYS)
def test_frame_count_hook_outcome_and_events(key):
    t = get_template(key)
    for kind in t.hook_kinds:
        spec = _spec(key, duration=2.5, kind=kind)
        target = RenderTarget.preview(Aspect.PORTRAIT, fps=12, scale=0.1)
        res, sink = _render(spec, target)
        assert res.frames == target.frames_for(2.5) == sink.frames_written
        assert res.outcome["answer_kind"] == kind and res.outcome["answer_text"].endswith("!")
        field = {"winner_color": "winner_color", "final_count": "final_count", "duration": "duration_s"}[kind]
        assert field in res.outcome
        if kind == "winner_color":
            assert res.outcome["winner_color"] in spec.palette.color_names
            assert res.outcome["winner_color_hex"] == spec.palette.colors[
                spec.palette.color_names.index(res.outcome["winner_color"])]
        for e in res.events:
            assert e.kind in EVENT_KINDS and 0 <= e.t <= spec.duration_s
            if e.kind == NOTE:
                assert e.pitch is None  # the audio renderer walks the melody
            if e.kind == VOICE:
                assert e.data["say"].strip()


@pytest.mark.parametrize("key", KEYS)
def test_deterministic_and_identical_across_targets(key):
    spec = _spec(key, seed=4, duration=4.0)
    a, _ = _render(spec, RenderTarget(36, 64, 10))
    b, _ = _render(spec, RenderTarget(36, 64, 10))
    c, _ = _render(spec, RenderTarget(64, 36, 12))  # landscape, other frame rate
    assert _events(a) == _events(b) == _events(c)
    assert a.outcome == b.outcome == c.outcome
    assert a.glitches == b.glitches == c.glitches
    assert a.chapters == c.chapters and a.frames != c.frames


@pytest.mark.parametrize("key", KEYS)
def test_typical_videos_are_glitch_free_and_paced(key):
    hook = {"ball_multiply": "final_count", "circle_escape": "winner_color", "growing_ball": "final_count",
            "bubble_pop": "winner_color"}[key]
    for seed, duration in ((11, 16.0), (12, 24.0)):
        spec = _spec(key, seed=seed, duration=duration, kind=hook)
        res, _ = _render(spec)
        assert res.glitches == [], res.glitches
        climax = [t for t, name in res.chapters if name in ("Blast!", "Escape!", "Full!", "Big pop!")]
        assert climax and 0.7 * duration <= climax[0] <= 0.92 * duration, (res.chapters, duration)
        say = [e for e in res.events if e.kind == VOICE]
        assert say and say[-1].data["say"] == res.outcome["answer_say"]  # the answer is spoken at the reveal
        assert all(b.t - a.t >= 1.2 - 1e-9 for a, b in zip(say, say[1:], strict=False))
        notes = np.array([e.t for e in res.events if e.kind == NOTE])
        for t0 in np.arange(0, duration, 0.5):
            assert ((notes >= t0) & (notes < t0 + 1.0)).sum() <= 12  # musical, not a machine gun


def test_learning_layer_counts_and_names_colors():
    res, _ = _render(_spec("ball_multiply", seed=2, duration=20.0, hints={"cap": 256}, kind="final_count"))
    said = [e.data["say"] for e in res.events if e.kind == VOICE]
    assert any(w in said for w in ("four", "eight", "sixteen", "thirty-two"))
    assert said[0] == QUESTION["final_count"]  # the hook is read aloud first (many viewers cannot read yet)
    assert said[1].endswith("!") and " and " in said[1]  # "Red, blue and green!"
    quiet, _ = _render(_spec("ball_multiply", seed=2, duration=20.0, hints={"cap": 256}, kind="final_count",
                             learning=LearningSpec(count_aloud=False, name_colors=False)))
    assert [e.data["say"] for e in quiet.events if e.kind == VOICE] == [quiet.outcome["answer_say"]]


def test_no_flashes_at_the_blast():
    spec = _spec("ball_multiply", seed=6, duration=8.0, hints={"blast": "shatter", "cap": 300})
    probe = FrameProbe()
    _render(spec, RenderTarget.preview(Aspect.PORTRAIT, fps=30, scale=0.2), probe)
    grid = np.array(probe.luma_grid)
    assert np.abs(np.diff(grid, axis=0)).max() < 0.1  # no cell brightens or darkens suddenly
    assert max(probe.red_frac) < 0.25


def test_glitches_are_recorded():
    from ytagent.production.templates.ball_multiply import BallMultiplyParams, _Sim

    spec = _spec("ball_multiply", duration=5.0)
    sim = _Sim(spec, BallMultiplyParams.model_validate(spec.params))
    sim.advance_to(0.5)
    sim.x[0] = 1.6  # teleported far through the wall
    sim.advance_to(0.6)
    sim.y[1] = math.nan
    sim.advance_to(0.7)
    kinds = {g.split(" ")[0] for g in sim.glitches}
    assert {"tunnelling", "nan"} <= kinds


def test_light_palette_and_landscape_render():
    spec = _spec("bubble_pop", duration=2.0, palette="ice_cream")
    res, sink = _render(spec, RenderTarget.preview(Aspect.LANDSCAPE, fps=10, scale=0.2))
    assert res.frames == sink.frames_written and sink.array[..., 3].min() == 255  # opaque frames


# ---------------------------------------------------------------- helpers
def test_number_words_american():
    assert [number_words(n) for n in (0, 7, 15, 42, 100, 128, 512, 1024)] == [
        "zero", "seven", "fifteen", "forty-two", "one hundred", "one hundred twenty-eight",
        "five hundred twelve", "one thousand twenty-four"]


@pytest.mark.parametrize("shape", ["circle", "hexagon", "rounded_square", "octagon"])
def test_container_sdf(shape):
    c = Container(shape, 1.0, omega=0.3)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1.3, 1.3, (500, 2))
    d, nx, ny = c.sdf(pts[:, 0], pts[:, 1], 0.7)
    assert np.allclose(np.hypot(nx, ny), 1.0)
    assert (d[np.hypot(pts[:, 0], pts[:, 1]) < c.inradius * 0.99] < 0).all()
    assert (d[np.hypot(pts[:, 0], pts[:, 1]) > c.extent * 1.01] > 0).all()
    outline = c.outline(0.7)
    od, _, _ = c.sdf(outline[:, 0], outline[:, 1], 0.7)
    assert np.abs(od).max() < 1e-6


def test_pacing_scales_with_duration():
    for d in (1.0, 8.0, 20.0, 30.0, 45.0, 58.0, 60.0):
        p = Pacing.for_duration(d)
        assert 0 < p.climax < p.reveal < d
        assert d - p.reveal <= 3.0
        assert p.reveal - p.climax <= 2.5  # anchored to the reveal: no dead stretch before the payoff
    for d in (30.0, 45.0, 58.0):  # every Short gets a full 3 s answer card
        assert Pacing.for_duration(d).reveal == pytest.approx(d - 3.0)


def _longest_sound_gap(res, duration: float) -> float:
    reveal = Pacing.for_duration(duration).reveal
    times = sorted(e.t for e in res.events if e.kind != VOICE and e.t < reveal)
    return max(b - a for a, b in zip([0.0, *times], [*times, reveal], strict=True))


@pytest.mark.parametrize(("key", "duration"), [
    ("ball_multiply", 58.0), ("circle_escape", 30.0), ("growing_ball", 58.0), ("bubble_pop", 58.0),
])
def test_production_length_shorts_never_go_quiet(key, duration):
    """A sound within 0.2 s (the hook sparkle), and no long silent stretch before the reveal (it used to be
    4-12 s just before the payoff at Shorts lengths)."""
    res, _ = _render(_spec(key, seed=3, duration=duration, kind="final_count"), TINY_SLOW)
    assert res.glitches == [], res.glitches
    first = min(e.t for e in res.events if e.kind != VOICE)
    assert first <= 0.2
    assert _longest_sound_gap(res, duration) <= 3.0, key


def _spoken_numbers(res) -> list[int]:
    words = {number_words(n): n for n in range(1, 1001)}
    return [words[e.data["say"]] for e in res.events if e.kind == VOICE and e.data["say"] in words]


@pytest.mark.parametrize(("key", "duration", "doubling"), [
    ("ball_multiply", 15.0, True), ("ball_multiply", 40.0, True), ("growing_ball", 30.0, False),
    ("bubble_pop", 40.0, False), ("circle_escape", 30.0, False),
])
def test_counting_aloud_never_skips_a_step(key, duration, doubling):
    hints = {"cap": 512} if key == "ball_multiply" else ({"balls": 1} if key == "growing_ball" else None)
    res, _ = _render(_spec(key, seed=11, duration=duration, hints=hints, kind="final_count",
                           learning=LearningSpec(count_aloud=True, name_colors=False)), TINY_SLOW)
    nums = _spoken_numbers(res)
    if key == "circle_escape":
        nums = nums[:-1] if nums and res.outcome.get("answer_say", "").startswith(number_words(nums[-1])) else nums
    steps = [b / a if doubling else b - a for a, b in zip(nums, nums[1:], strict=False)]
    assert len(nums) >= 2 and len(set(steps)) == 1, nums  # "two, four, eight ..." or "ten, twenty ...", no gap


def test_audio_log_count_stops_rather_than_skipping():
    from ytagent.production.templates._physics import AudioLog

    log = AudioLog()
    log.voice(0.0, "Which color will fill the jar first?")  # the hook holds the voice for ~2.8 s
    assert not log.count(0.5, 10)  # not started yet: skipped quietly
    assert log.count(3.0, 20)
    assert not log.count(3.2, 30)  # too soon: counting stops for good ...
    assert not log.count(9.0, 40)  # ... so "twenty, forty" can never be heard
    assert [e.data["say"] for e in log.events][1:] == ["twenty"]


def test_hook_pops_in_with_a_soft_sparkle():
    from ytagent.production.base import SPARKLE

    res, _ = _render(_spec("ball_multiply", seed=2, duration=6.0, kind="final_count"))
    assert any(e.kind == SPARKLE and e.t <= 0.15 and e.velocity <= 0.4 for e in res.events)


def test_growing_ball_grows_smoothly_on_screen():
    """The simulation radius steps up on a bounce, but the drawn radius eases in (no one-frame snap)."""
    from ytagent.production.templates.growing_ball import GROW_TWEEN_S, GrowingBallParams, _Sim

    spec = _spec("growing_ball", seed=8, duration=15.0, hints={"balls": 1}, kind="final_count")
    sim = _Sim(spec, GrowingBallParams.model_validate(spec.params))
    worst = 0.0
    prev = sim.display(0, 0.0)[2]
    for k in range(1, 60 * 12):  # 60 fps for 12 s
        t = k / 60
        sim.advance_to(t)
        if sim.full_at is not None:
            break
        r = sim.display(0, t)[2]
        worst = max(worst, abs(r - prev) / max(prev, 1e-6))
        prev = r
    assert worst < 0.06, worst  # under 6 % of the radius per frame (it was up to 14 % in one frame)
    assert GROW_TWEEN_S >= 0.15
