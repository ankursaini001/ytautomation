"""Material templates (kinetic sand, slime, squishy, oddly satisfying): protocol, params, determinism,
target independence, honest outcomes, sound rules and kid-safe frames."""

from __future__ import annotations

import random

import numpy as np
import pytest

from ytagent.production.base import EVENT_KINDS, NOTE, VOICE, Template
from ytagent.production.frames import FrameProbe, FrameSink, NullWriter
from ytagent.production.palettes import get_palette
from ytagent.production.spec import Aspect, HookSpec, LearningSpec, RenderTarget, SceneSpec, fingerprint
from ytagent.production.templates import _materials as m
from ytagent.production.templates import get_template

KEYS = ("kinetic_sand", "slime", "squishy", "oddly_satisfying")
TINY = RenderTarget(90, 160, 10)  # physics is target independent, so a tiny target checks the sim cheaply


def _spec(key: str, params: dict, *, kind: str = "none", seed: int = 3, duration: float = 8.0,
          palette: str = "candy_pastel", learning: LearningSpec | None = None) -> SceneSpec:
    hook = None if kind == "none" else HookSpec(question="Can you guess?", answer_kind=kind)
    return SceneSpec(template=key, seed=seed, duration_s=duration, params=params, palette=get_palette(palette),
                     hook=hook, learning=learning or LearningSpec(count_aloud=True, name_colors=True),
                     series="Test Series", episode=4)


def _render(spec: SceneSpec, target: RenderTarget, probe: FrameProbe | None = None):
    sink = FrameSink(target, NullWriter(), probe)
    res = get_template(spec.template).render(spec, target, sink)
    return res, sink


def _sig(res) -> tuple:
    return ([(round(e.t, 4), e.kind, round(e.velocity, 4), round(e.pan, 4), e.pitch, tuple(sorted(e.data.items())))
             for e in res.events], res.outcome, res.glitches, res.chapters)


# ---------------------------------------------------------------- protocol / params
@pytest.mark.parametrize("key", KEYS)
def test_protocol(key):
    t = get_template(key)
    assert isinstance(t, Template)
    assert t.key == key and t.kid_safe is True and t.countable is True
    assert set(t.hook_kinds) <= {"winner_color", "final_count", "duration", "none"}
    assert len(t.description) > 300 and t.title and t.default_series
    text = (t.title + " " + t.description).lower()
    assert "colour" not in text and "favourite" not in text  # American English for a US audience


@pytest.mark.parametrize("key", KEYS)
def test_sample_params_valid_and_hints(key):
    t = get_template(key)
    rng = random.Random(7)
    seen = set()
    for _ in range(150):
        p = t.sample_params(rng)
        t.params_model.model_validate(p.model_dump())
        seen.add(t.variation_key(p))
    assert len(seen) >= 12  # many viewer-visible variations
    good = {"kinetic_sand": {"shape": "heart", "slices": 9}, "slime": {"mode": "mix", "mix": "red_blue"},
            "squishy": {"shape": "peach", "count": 3}, "oddly_satisfying": {"mode": "marble_run"}}[key]
    p = t.sample_params(random.Random(1), {**good, "not_a_field": 1})
    assert all(getattr(p, k) == v for k, v in good.items())
    bad = {"kinetic_sand": {"slices": 999}, "slime": {"mix": "green_purple"}, "squishy": {"tool": "hammer"},
           "oddly_satisfying": {"mode": "explode"}}[key]
    p = t.sample_params(random.Random(1), bad)  # invalid hints are ignored, params stay valid
    t.params_model.model_validate(p.model_dump())


@pytest.mark.parametrize(("key", "a", "b"), [
    ("kinetic_sand", {"shape": "block"}, {"shape": "heart"}),
    ("kinetic_sand", {"tool": "blade"}, {"tool": "comb"}),
    ("slime", {"mode": "play"}, {"mode": "mix"}),
    ("slime", {"mode": "mix", "mix": "blue_yellow"}, {"mode": "mix", "mix": "red_white"}),
    ("squishy", {"shape": "bun"}, {"shape": "cloud"}),
    ("squishy", {"tool": "plate"}, {"tool": "roller"}),
    ("oddly_satisfying", {"mode": "color_sort"}, {"mode": "perfect_fill"}),
    ("oddly_satisfying", {"mode": "perfect_fill", "container": "cup"}, {"mode": "perfect_fill", "container": "vase"}),
])
def test_variation_key_differs(key, a, b):
    t = get_template(key)
    pa = t.params_model.model_validate(a)
    pb = t.params_model.model_validate(b)
    assert t.variation_key(pa) != t.variation_key(pb)
    sa, sb = _spec(key, pa.model_dump()), _spec(key, pb.model_dump())
    assert fingerprint(sa, t.variation_key(pa)) != fingerprint(sb, t.variation_key(pb))


def test_number_words_and_arc():
    assert [m.number_word(n) for n in (1, 7, 12, 20, 21, 100, 512)] == [
        "one", "seven", "twelve", "twenty", "twenty-one", "one hundred", "five hundred twelve"]
    for d in (1.0, 3.0, 20.0, 45.0, 58.0):
        arc = m.Arc.for_duration(d)
        assert 0 < arc.start < arc.climax < arc.reveal < d
        assert d - arc.reveal <= 3.0 + 1e-9


# ---------------------------------------------------------------- rendering
CASES = [
    ("kinetic_sand", {"shape": "block", "pattern": "stripes", "tool": "blade", "slices": 6}, "winner_color"),
    ("kinetic_sand", {"shape": "heart", "pattern": "swirl", "tool": "comb", "slices": 8}, "final_count"),
    ("slime", {"mode": "play", "action": "mixed", "mixin": "glitter", "squishes": 5}, "final_count"),
    ("slime", {"mode": "mix", "mix": "blue_yellow", "folds": 3}, "winner_color"),
    ("squishy", {"shape": "face", "tool": "roller", "count": 2, "squeezes": 4}, "final_count"),
    ("oddly_satisfying", {"mode": "color_sort", "colors": 3, "capacity": 5}, "winner_color"),
    ("oddly_satisfying", {"mode": "perfect_fill", "colors": 3, "container": "bowl"}, "final_count"),
    ("oddly_satisfying", {"mode": "marble_run", "colors": 3, "track": "bumpy"}, "winner_color"),
]


@pytest.mark.parametrize(("key", "params", "kind"), CASES)
def test_portrait_and_landscape_agree(key, params, kind):
    """Same spec at two different targets (aspect AND frame rate): identical sim, events, outcome and glitches."""
    spec = _spec(key, params, kind=kind, duration=12.0)
    portrait = RenderTarget.preview(Aspect.PORTRAIT, fps=12, scale=0.1)
    landscape = RenderTarget.preview(Aspect.LANDSCAPE, fps=10, scale=0.1)
    a, sink_a = _render(spec, portrait)
    b, sink_b = _render(spec, landscape)
    assert _sig(a) == _sig(b)
    assert a.frames == sink_a.frames_written == portrait.frames_for(spec.duration_s)
    assert b.frames == sink_b.frames_written == landscape.frames_for(spec.duration_s)
    assert a.glitches == [], a.glitches
    _check_outcome_and_sound(get_template(key), spec, a)


def _check_outcome_and_sound(t: Template, spec: SceneSpec, res) -> None:
    out = res.outcome
    assert out["answer_text"]
    for kind in t.hook_kinds:
        if kind == "winner_color":
            assert out["winner_color"] and out["winner_color_hex"].startswith("#")
        if kind == "final_count":
            assert isinstance(out["final_count"], int) and out["final_count"] > 0
    assert all(e.kind in EVENT_KINDS and 0.0 <= e.t <= spec.duration_s for e in res.events)
    notes = sorted(e.t for e in res.events if e.kind == NOTE)
    assert all(b - a >= 0 for a, b in zip(notes, notes[1:], strict=False))
    assert max((sum(1 for x in notes if s <= x < s + 1.0) for s in notes), default=0) <= 12
    voices = sorted((e.t, e.data["say"]) for e in res.events if e.kind == VOICE)
    assert all(b[0] - a[0] >= 1.2 - 1e-6 for a, b in zip(voices, voices[1:], strict=False))
    if spec.hook:
        assert voices and voices[-1][1] == out["answer_text"]  # the spoken answer comes from the sim
    assert any(e.kind == NOTE for e in res.events)


def test_deterministic_rerender():
    spec = _spec("squishy", {"shape": "star", "tool": "stamp", "count": 3, "squeezes": 5}, kind="final_count")
    a, _ = _render(spec, TINY)
    b, _ = _render(spec, TINY)
    assert _sig(a) == _sig(b)
    assert a.outcome["final_count"] == 5 and a.outcome["answer_text"] == "5 squeezes!"


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("seed", [11, 12])
def test_glitch_free_on_sampled_params(key, seed):
    t = get_template(key)
    p = t.sample_params(random.Random(seed))
    kind = t.hook_kinds[seed % len(t.hook_kinds)]
    if key == "slime" and kind == "winner_color":
        p = t.sample_params(random.Random(seed), {"mode": "mix"})
    if key == "oddly_satisfying":  # keep the suite fast: the heavy pour runs in the agreement test
        p = t.sample_params(random.Random(seed), {"mode": "color_sort" if seed % 2 else "marble_run"})
    spec = _spec(key, p.model_dump(), kind=kind, seed=seed, duration=20.0, palette="kinetic_sand")
    res, _ = _render(spec, TINY)
    assert res.glitches == [], (p, res.glitches)
    _check_outcome_and_sound(t, spec, res)


def test_answers_are_honest():
    sand = _spec("kinetic_sand", {"shape": "dome", "pattern": "rainbow", "tool": "wire", "slices": 7},
                 kind="final_count")
    res, _ = _render(sand, TINY)
    assert res.outcome["final_count"] == 7 and res.outcome["answer_text"] == "7 slices!"
    assert res.outcome["winner_color"] not in res.outcome["pattern_colors"]  # the core really is hidden
    mix = _spec("slime", {"mode": "mix", "mix": "red_yellow", "folds": 3}, kind="winner_color")
    res, _ = _render(mix, TINY)
    assert res.outcome["winner_color"] == "orange" and res.outcome["mixed_from"] == ["red", "yellow"]
    assert res.outcome["answer_text"] == "Red and yellow make orange!"
    race = _spec("oddly_satisfying", {"mode": "color_sort", "colors": 3, "capacity": 5}, kind="winner_color",
                 duration=16.0)
    res, _ = _render(race, TINY)
    counts = res.outcome["tube_counts"]
    assert counts[res.outcome["winner_color"]] >= 5 and res.outcome["final_count"] == sum(counts.values())


def test_frames_are_calm_and_flash_free():
    """No flashes: mean luminance never jumps much between frames, nor does any 3x3 cell (WCAG 2.3.1 spirit)."""
    spec = _spec("slime", {"mode": "play", "action": "press", "squishes": 4}, kind="final_count", duration=8.0,
                 palette="neon")
    target = RenderTarget.preview(Aspect.PORTRAIT, fps=15, scale=0.1)
    probe = FrameProbe(stride=2)
    res, _ = _render(spec, target, probe)
    luma = np.array(probe.luma)
    grid = np.array(probe.luma_grid)
    assert np.abs(np.diff(luma)).max() < 0.08
    assert np.abs(np.diff(grid, axis=0)).max() < 0.25
    assert max(probe.red_frac) < 0.25
    assert max(probe.motion) > 0.5  # it is not frozen


# ---------------------------------------------------------------- pacing at Shorts lengths (reviewer findings)
SLOW = RenderTarget(45, 80, 4)  # long headless runs: only the physics and the sounds matter


def test_arc_starts_at_once_and_leads_straight_into_the_reveal():
    for d in (8.0, 30.0, 45.0, 58.0):
        a = m.Arc.for_duration(d)
        assert a.start <= 0.3 and 0 < a.climax < a.reveal < d and a.reveal - a.climax <= 2.5
    assert m.paced_count(7, 8.0) == 7 and m.paced_count(7, 58.0) == 20 and m.paced_count(18, 58.0) == 20
    assert [m.count_step(x) for x in (2.0, 0.5, 0.12)] == [1, 5, 25]


def _numbers(res) -> list[int]:
    words = {m.number_word(n): n for n in range(1, 400)}
    return [words[e.data["say"]] for e in res.events if e.kind == VOICE and e.data["say"] in words]


@pytest.mark.parametrize(("key", "params", "noun"), [
    ("squishy", {"shape": "bun", "tool": "plate", "count": 1, "squeezes": 6, "rise": "slow"}, "squeezes"),
    ("slime", {"mode": "play", "action": "press", "squishes": 6}, "squishes"),
    ("kinetic_sand", {"shape": "block", "pattern": "stripes", "tool": "blade", "slices": 7}, "slices"),
])
def test_long_shorts_keep_an_action_every_few_seconds_and_count_from_one(key, params, noun):
    """A 45 s Short gets more actions than the sampled minimum (one every ~2.5 s), the hook is read aloud and
    the count still starts at "one" and never skips."""
    spec = SceneSpec(template=key, seed=5, duration_s=45.0, params=params, palette=get_palette("candy_pastel"),
                     hook=HookSpec(question=f"How many {noun} will there be?", answer_kind="final_count"),
                     learning=LearningSpec(count_aloud=True, name_colors=False))
    res, _ = _render(spec, SLOW)
    assert res.glitches == [], res.glitches
    n = res.outcome["final_count"]
    assert n == m.paced_count(params.get("squeezes") or params.get("squishes") or params["slices"], 45.0) == 16
    said = [e.data["say"] for e in res.events if e.kind == VOICE]
    assert said[0] == spec.hook.question
    assert _numbers(res) == list(range(1, len(_numbers(res)) + 1)) and len(_numbers(res)) >= 10
    first = min(e.t for e in res.events if e.kind != VOICE)
    assert first <= 0.2  # the hook pops in with a sparkle
    arc = m.Arc.for_duration(45.0)
    times = sorted(e.t for e in res.events if e.kind != VOICE and e.t < arc.reveal)
    assert max(b - a for a, b in zip([0.0, *times], [*times, arc.reveal], strict=True)) <= 3.0


def test_color_sort_counts_aloud_what_the_counter_shows():
    spec = _spec("oddly_satisfying", {"mode": "color_sort", "colors": 3, "capacity": 6}, kind="final_count",
                 seed=2, duration=24.0, learning=LearningSpec(count_aloud=True, name_colors=False))
    res, _ = _render(spec, SLOW)
    nums = _numbers(res)
    assert len(nums) >= 2 and len({b - a for a, b in zip(nums, nums[1:], strict=False)}) == 1, nums
    assert nums[0] == nums[1] - nums[0]  # starts at the first step: these are totals, not one tube's height
    assert nums[-1] <= res.outcome["final_count"]
