"""Planner: template rotation, episode numbering, rule-based and LLM creative choices, uniqueness re-sampling.

Also holds the fake templates / config helpers the other planning tests import (test_packaging, test_bandit).
"""

from __future__ import annotations

import json
import random
import sys
from datetime import date, timedelta
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from ytagent.config import ChannelConfig, ProductionConfig, ResearchSources, UploadCaps
from ytagent.db.models import ProductionItem, ProductionStatus, VideoFormat
from ytagent.llm import ScriptedLLM
from ytagent.production import planner
from ytagent.production import templates as registry
from ytagent.production.palettes import PALETTES, light_background
from ytagent.production.types import TrendSignals

DAY = date(2026, 12, 1)


class BallParams(BaseModel):
    balls: int = Field(4, ge=1, le=12, description="number of balls at the start")
    style: Literal["solid", "rings"] = "solid"


class FakeTemplate:
    """Satisfies the Template protocol's attributes; never rendered in these tests."""

    params_model = BallParams

    def __init__(
        self,
        key: str,
        *,
        kid_safe: bool = True,
        hook_kinds=("winner_color", "final_count", "none"),
        countable: bool = True,
        series: str | None = None,
    ):
        self.key = key
        self.title = key.replace("_", " ").title()
        self.description = f"Balls bounce in a circle ({key})."
        self.kid_safe = kid_safe
        self.default_series = series or self.title
        self.hook_kinds = tuple(hook_kinds)
        self.countable = countable

    def sample_params(self, rng: random.Random, hints=None) -> BallParams:
        data = {"balls": rng.randint(1, 12), "style": rng.choice(["solid", "rings"])}
        data.update(hints or {})
        return BallParams.model_validate(data)

    def variation_key(self, params: BallParams) -> tuple:
        return (params.balls // 4, params.style)

    def render(self, spec, target, out):
        raise NotImplementedError


def fake_templates() -> dict[str, FakeTemplate]:
    return {
        "circle_escape": FakeTemplate("circle_escape", series="Ball Escape"),
        "ball_multiply": FakeTemplate("ball_multiply", hook_kinds=("final_count", "none")),
        "kinetic_sand": FakeTemplate("kinetic_sand", hook_kinds=("winner_color", "none"), countable=False),
        "slime": FakeTemplate("slime", hook_kinds=("winner_color",), countable=False),
        "scary_saw": FakeTemplate("scary_saw", kid_safe=False),
    }


def kids_cfg(**prod) -> ChannelConfig:
    production = dict(shorts_per_day=5, series={"circle_escape": "Ball Escape", "slime": "Slime Time"})
    production.update(prod)
    return ChannelConfig(
        key="sensory_kids",
        name="Satisfying Sensory Play",
        niche="satisfying_sensory_kids",
        made_for_kids=True,
        persona="Calm, cheerful and curious.",
        timezone="America/New_York",
        youtube_category_id="24",
        caps=UploadCaps(shorts_per_day=5, long_per_day=1),
        production=ProductionConfig(**production),
        research=ResearchSources(
            youtube_regions=["US"],
            youtube_category_ids=["24"],
            seed_keywords=["kinetic sand cutting", "slime asmr"],
        ),
    )


AUDIO = planner.AudioOptions(
    ["marimba", "xylophone", "music_box"],
    ["twinkle", "mary_lamb", "row_boat", "ode"],
    ["calm_pad", "soft_strings"],
    "instruments: marimba ...",
    ["major_pentatonic", "lydian", "major"],
    True,
)


@pytest.fixture
def fakes(monkeypatch):
    temps = fake_templates()
    monkeypatch.setattr(registry, "all_templates", lambda: dict(temps))

    def get(key):
        if key not in temps:
            raise registry.TemplateError(key)
        return temps[key]

    monkeypatch.setattr(registry, "get_template", get)
    monkeypatch.setattr(planner, "_audio_options", lambda: AUDIO)
    return temps


def add_item(
    session,
    channel,
    day,
    slot,
    template,
    *,
    series="",
    episode=None,
    status=ProductionStatus.READY,
    fingerprint="",
    palette="ocean",
    melody=None,
):
    it = ProductionItem(
        channel=channel,
        format=VideoFormat.SHORT,
        template=template,
        series=series,
        episode=episode,
        plan_date=day,
        slot_index=slot,
        status=status,
        fingerprint=fingerprint,
        scene_spec={
            "palette": {"name": palette},
            "audio": {"melody": melody, "instrument": "marimba"},
            "hook": {"question": "Which color will win?"},
        },
    )
    session.add(it)
    session.flush()
    return it


# ---------------------------------------------------------------- rule-based plans
def test_rule_based_day_is_valid_varied_and_deterministic(session, channel, fakes):
    cfg = kids_cfg()
    plans = planner.plan_day(session, channel, cfg, DAY, 5, llm=None, rng_seed=7)
    again = planner.plan_day(session, channel, cfg, DAY, 5, llm=None, rng_seed=7)
    assert [p.spec for p in plans] == [p.spec for p in again]
    assert [p.slot_index for p in plans] == [0, 1, 2, 3, 4]
    keys = [p.spec.template for p in plans]
    assert "scary_saw" not in keys  # Made for Kids: kid-safe templates only
    assert all(a != b for a, b in zip(keys, keys[1:], strict=False))
    assert max(keys.count(k) for k in keys) <= 2
    melodies = [p.spec.audio.melody for p in plans if p.spec.audio.melody]
    assert len(melodies) == len(set(melodies))
    assert len({p.spec.palette.name for p in plans}) == 5
    for p in plans:
        t = fakes[p.spec.template]
        assert 30.0 <= p.spec.duration_s <= 58.0
        assert p.spec.hook and p.spec.hook.answer_kind in t.hook_kinds and len(p.spec.hook.question) <= 60
        if p.spec.hook.answer_kind != "none":
            assert p.spec.hook.question.endswith("?") and p.spec.hook.reveal_answer
        assert p.spec.learning.count_aloud == t.countable
        assert p.spec.learning.name_colors == (p.spec.hook.answer_kind == "winner_color")
        assert p.spec.audio.instrument in AUDIO.instruments and p.spec.audio.sfx_set == "soft"
        assert p.spec.audio.music_bed in AUDIO.beds
        assert t.params_model.model_validate(p.spec.params)
        assert p.hints["source"] == "rules" and p.hints["fingerprint"] and p.rationale
        assert json.loads(json.dumps(p.hints))["palette"] == p.spec.palette.name  # stored as JSON plan_notes
        assert p.spec.audio.root_midi in planner.ROOT_NOTES and p.spec.audio.scale in AUDIO.scales
        if p.spec.audio.melody:
            assert p.spec.audio.scale == planner.DEFAULT_SCALE
        if light_background(PALETTES[p.spec.palette.name]):
            assert p.spec.template in planner.LIGHT_OK_TEMPLATES
    ser = {p.spec.template: p.spec.series for p in plans}
    assert ser.get("circle_escape", "Ball Escape") == "Ball Escape"  # channels.yaml series name wins


def test_seed_defaults_to_channel_and_day(session, channel, fakes):
    cfg = kids_cfg()
    a = planner.plan_day(session, channel, cfg, DAY, 3, llm=None)
    b = planner.plan_day(session, channel, cfg, DAY, 3, llm=None)
    c = planner.plan_day(session, channel, cfg, DAY + timedelta(days=1), 3, llm=None)
    assert [p.spec for p in a] == [p.spec for p in b]
    assert [p.spec.seed for p in a] != [p.spec.seed for p in c]


def test_light_palettes_only_for_suitable_templates(session, channel, fakes):
    cfg = kids_cfg(templates={"circle_escape": 1.0, "kinetic_sand": 1.0})
    for seed in range(12):
        for p in planner.plan_day(session, channel, cfg, DAY, 4, llm=None, rng_seed=seed):
            if p.spec.template == "circle_escape":
                assert not light_background(PALETTES[p.spec.palette.name])


def test_config_weights_unknown_and_unsafe_templates(session, channel, fakes):
    cfg = kids_cfg(templates={"slime": 1.0, "ball_multiply": 0.0, "nope": 1.0, "scary_saw": 5.0})
    plans = planner.plan_day(session, channel, cfg, DAY, 3, llm=None, rng_seed=1)
    assert {p.spec.template for p in plans} == {"slime"}  # only one usable: rotation relaxes
    assert [p.spec.episode for p in plans] == [1, 2, 3] and plans[0].spec.series == "Slime Time"
    general = kids_cfg(templates={"scary_saw": 1.0}).model_copy(update={"made_for_kids": False})
    gp = planner.plan_day(session, channel, general, DAY, 1, llm=None, rng_seed=1)
    assert gp[0].spec.template == "scary_saw" and not gp[0].spec.learning.count_aloud
    with pytest.raises(ValueError, match="no usable production templates"):
        planner.plan_day(session, channel, kids_cfg(templates={"scary_saw": 1.0}), DAY, 1, llm=None)
    assert planner.plan_day(session, channel, cfg, DAY, 0, llm=None) == []


def test_rotation_respects_history_and_episode_numbers(session, channel, fakes):
    yesterday = DAY - timedelta(days=1)
    add_item(session, channel, yesterday, 3, "slime", series="Slime Time", episode=4)
    add_item(session, channel, yesterday, 4, "circle_escape", series="Ball Escape", episode=11)
    add_item(
        session,
        channel,
        yesterday,
        2,
        "circle_escape",
        series="Ball Escape",
        episode=30,
        status=ProductionStatus.QA_FAILED,
    )  # failed items never take an episode number
    cfg = kids_cfg()
    for seed in range(6):
        plans = planner.plan_day(session, channel, cfg, DAY, 5, llm=None, rng_seed=seed)
        assert plans[0].spec.template != "circle_escape"  # yesterday's last Short
        eps: dict[str, list[int]] = {}
        for p in plans:
            eps.setdefault(p.spec.series, []).append(p.spec.episode)
        for series, numbers in eps.items():
            start = {"Ball Escape": 12, "Slime Time": 5}.get(series, 1)
            assert numbers == list(range(start, start + len(numbers)))


def test_start_slot_counts_earlier_slots_today(session, channel, fakes):
    add_item(session, channel, DAY, 0, "slime")
    add_item(session, channel, DAY, 1, "circle_escape")
    add_item(session, channel, DAY, 2, "slime", melody="twinkle", palette="galaxy")
    cfg = kids_cfg()
    for seed in range(8):
        plans = planner.plan_day(session, channel, cfg, DAY, 2, llm=None, rng_seed=seed, start_slot=3)
        assert [p.slot_index for p in plans] == [3, 4]
        assert all(p.spec.template != "slime" for p in plans)  # already twice today, and the previous slot
        assert all(p.spec.audio.melody != "twinkle" for p in plans)
        assert all(p.spec.palette.name != "galaxy" for p in plans)


# ---------------------------------------------------------------- uniqueness
def test_resamples_when_fingerprint_was_used(session, channel, fakes):
    cfg = kids_cfg()
    first = planner.plan_day(session, channel, cfg, DAY, 2, llm=None, rng_seed=3)
    fp0 = first[0].hints["fingerprint"]
    again = planner.plan_day(session, channel, cfg, DAY, 2, llm=None, rng_seed=3, exclude_fingerprints={fp0})
    assert again[0].hints["fingerprint"] != fp0 and again[0].hints["attempts"] >= 2
    assert again[0].spec.palette.name != first[0].spec.palette.name
    # the same through the channel's history (last 60 days)
    add_item(session, channel, DAY - timedelta(days=30), 0, "slime", fingerprint=fp0)
    hist = planner.plan_day(session, channel, cfg, DAY, 2, llm=None, rng_seed=3)
    assert hist[0].hints["fingerprint"] != fp0


def test_gives_up_after_max_tries_and_flags_duplicate(session, channel, fakes, monkeypatch):
    monkeypatch.setattr(planner, "fingerprint", lambda spec, key: "same")
    plans = planner.plan_day(
        session, channel, kids_cfg(), DAY, 1, llm=None, rng_seed=1, exclude_fingerprints={"same"}
    )
    assert plans[0].hints["duplicate_risk"] and plans[0].hints["attempts"] == planner.MAX_TRIES + 1


# ---------------------------------------------------------------- LLM choices
def _llm_slots(plans, **override):
    pals = ["ocean", "sunset", "galaxy", "candy_pastel", "rainbow_night"]
    out = []
    for i, p in enumerate(plans):
        kind = (
            "winner_color"
            if "winner_color" in p.hints["answer_kind"] + str(fake_templates()[p.spec.template].hook_kinds)
            else "final_count"
        )
        out.append(
            {
                "slot": p.slot_index,
                "answer_kind": kind,
                "hook_question": "Which color reaches the top?"
                if kind == "winner_color"
                else "How many balls can you count?",
                "palette": pals[i],
                "instrument": "xylophone",
                "melody": ["twinkle", "mary_lamb", "row_boat", "ode", ""][i],
                "music_bed": "soft_strings",
                "param_hints": [{"name": "balls", "value": "7"}],
                "rationale": "Blue ocean colors feel calm after yesterday's bright palette.",
            }
            | override
        )
    return {"slots": out}


def test_llm_choices_are_used_when_valid(session, channel, fakes):
    cfg = kids_cfg()
    rules = planner.plan_day(session, channel, cfg, DAY, 5, llm=None, rng_seed=5)
    llm = ScriptedLLM({"production_plan": _llm_slots(rules)})
    plans = planner.plan_day(
        session,
        channel,
        cfg,
        DAY,
        5,
        llm=llm,
        rng_seed=5,
        trends=TrendSignals(template_scores={"slime": 0.8}, top_words=["slime"]),
    )
    assert [p.spec.template for p in plans] == [p.spec.template for p in rules]  # LLM never picks templates
    call = llm.calls[0]
    assert call["purpose"] == "production_plan" and "Made for Kids" in call["system"]
    assert "Balls bounce in a circle" in call["prompt"] and "slime" in call["prompt"]
    for i, p in enumerate(plans):
        assert p.hints["source"] == "llm" and p.hints["llm_rejected"] == []
        assert p.spec.palette.name == ["ocean", "sunset", "galaxy", "candy_pastel", "rainbow_night"][i]
        assert p.spec.audio.instrument == "xylophone" and p.spec.audio.music_bed == "soft_strings"
        assert p.spec.audio.melody == ["twinkle", "mary_lamb", "row_boat", "ode", None][i]
        assert p.spec.params["balls"] == 7 and p.hints["param_hints"] == {"balls": 7}
        assert p.spec.hook.question in ("Which color reaches the top?", "How many balls can you count?")
        assert p.rationale.startswith("Blue ocean colors")
    assert plans[0].hints["trend_boost"]["slime"] == pytest.approx(0.25)


def test_invalid_llm_choices_fall_back_per_field(session, channel, fakes):
    cfg = kids_cfg()
    rules = planner.plan_day(session, channel, cfg, DAY, 3, llm=None, rng_seed=9)
    bad = _llm_slots(
        rules,
        palette="kinetic_sand",
        instrument="kazoo",
        melody="happy_birthday",
        music_bed="dubstep",
        hook_question="INSANE <b>color</b> race you won't believe?!",
        param_hints=[{"name": "balls", "value": "99"}, {"name": "lasers", "value": "1"}],
        rationale="",
    )
    bad["slots"][1]["answer_kind"] = "duration"  # no fake template answers duration
    bad["slots"][2]["hook_question"] = "Will brown win?"  # brown is in none of the rule palettes' names below
    plans = planner.plan_day(
        session, channel, cfg, DAY, 3, llm=ScriptedLLM({"production_plan": bad}), rng_seed=9
    )
    for p, r in zip(plans, rules, strict=True):
        rejected = " | ".join(p.hints["llm_rejected"])
        assert "instrument 'kazoo'" in rejected and "melody 'happy_birthday'" in rejected
        assert (
            "music_bed 'dubstep'" in rejected and "param 'balls'" in rejected and "param 'lasers'" in rejected
        )
        assert (
            p.spec.audio.instrument == r.spec.audio.instrument and p.spec.audio.melody == r.spec.audio.melody
        )
        assert p.spec.hook.question == r.spec.hook.question  # rule hook kept
        assert p.spec.params == r.spec.params and p.rationale == r.rationale
        if p.spec.template != "kinetic_sand":
            assert "light background" in rejected and not light_background(PALETTES[p.spec.palette.name])
    assert "banned wording" in " ".join(plans[0].hints["llm_rejected"])
    assert "not answerable" in " ".join(plans[1].hints["llm_rejected"])


def test_llm_error_and_missing_slots_fall_back(session, channel, fakes):
    cfg = kids_cfg()
    rules = planner.plan_day(session, channel, cfg, DAY, 3, llm=None, rng_seed=2)
    failed = planner.plan_day(session, channel, cfg, DAY, 3, llm=ScriptedLLM({}), rng_seed=2)
    assert [p.spec for p in failed] == [p.spec for p in rules]
    assert all(p.hints["llm_error"].startswith("LLMError") for p in failed)
    partial = _llm_slots(rules)
    partial["slots"] = partial["slots"][:1]
    plans = planner.plan_day(
        session, channel, cfg, DAY, 3, llm=ScriptedLLM({"production_plan": partial}), rng_seed=2
    )
    assert plans[0].hints["source"] == "llm"
    assert plans[1].hints["llm_rejected"] == ["LLM returned no choice for this slot"]
    garbage = planner.plan_day(
        session, channel, cfg, DAY, 3, llm=ScriptedLLM({"production_plan": {"slots": 3}}), rng_seed=2
    )
    assert [p.spec for p in garbage] == [p.spec for p in rules]


# ---------------------------------------------------------------- helpers
def test_hook_problems():
    names = ["red", "sky blue", "yellow"]
    assert planner.hook_problems("Which color escapes first?", "winner_color", names) == []
    assert planner.hook_problems("Will sky blue win?", "winner_color", names) == []
    assert any("brown" in p for p in planner.hook_problems("Will brown win?", "winner_color", names))
    assert planner.hook_problems("How many balls at the end?", "winner_color", names)  # wrong kind
    assert planner.hook_problems("Which color wins", "winner_color", names)  # not a question
    assert planner.hook_problems("Can you count to 500?", "final_count", names)  # unverifiable number
    assert planner.hook_problems("Which color " + "wins " * 12 + "?", "winner_color", names)
    assert planner.hook_problems("Let's watch together!", "none", names) == []
    banks = [*planner.TEMPLATE_HOOKS.items(), *(((None, k), qs) for k, qs in planner.GENERIC_HOOKS.items())]
    for (_, kind), questions in banks:
        for q in questions:
            assert planner.hook_problems(q, kind, names) == [], q


def test_valid_param_hints(fakes):
    t = fakes["slime"]
    rejected: list[str] = []
    kept = planner.valid_param_hints(t, {"balls": 5, "style": "zigzag", "x": 1}, rejected)
    assert kept == {"balls": 5} and len(rejected) == 2


class RaceParams(BaseModel):
    start_colors: int = Field(1, ge=1, le=6)
    cap: int = 300


class ColorRace(FakeTemplate):
    """Like ball_multiply: a color race needs start_colors >= 2, but the sampler likes a single color."""

    params_model = RaceParams

    def sample_params(self, rng: random.Random, hints=None) -> RaceParams:
        data = {"start_colors": 1, "cap": rng.choice([200, 300, 400, 500])}
        data.update(hints or {})
        return RaceParams.model_validate(data)

    def variation_key(self, params: RaceParams) -> tuple:
        return (params.start_colors, params.cap)


class NoRace(ColorRace):
    def supports_hook(self, params, kind, palette) -> bool:
        return kind != "winner_color"


def test_hook_kind_matches_what_the_params_can_answer(session, channel, monkeypatch):
    monkeypatch.setattr(planner, "_audio_options", lambda: AUDIO)
    temps = {"race": ColorRace("race", hook_kinds=("winner_color", "final_count"))}
    monkeypatch.setattr(registry, "all_templates", lambda: dict(temps))
    kinds = set()
    for seed in range(10):
        for p in planner.plan_day(session, channel, kids_cfg(), DAY, 3, llm=None, rng_seed=seed):
            kinds.add(p.spec.hook.answer_kind)
            if p.spec.hook.answer_kind == "winner_color":
                assert p.spec.params["start_colors"] >= 2
    assert kinds == {"winner_color", "final_count"}
    # an LLM asking for a color race with one color gets its param hint overridden
    rules = planner.plan_day(session, channel, kids_cfg(), DAY, 1, llm=None, rng_seed=1)
    llm = ScriptedLLM(
        {
            "production_plan": {
                "slots": [
                    {
                        "slot": 0,
                        "answer_kind": "winner_color",
                        "hook_question": "Which color fills the jar most?",
                        "palette": "ocean",
                        "instrument": "marimba",
                        "melody": "",
                        "music_bed": "",
                        "param_hints": [{"name": "start_colors", "value": "1"}],
                        "rationale": "A color race.",
                    }
                ]
            }
        }
    )
    p = planner.plan_day(session, channel, kids_cfg(), DAY, 1, llm=llm, rng_seed=1)[0]
    assert (
        rules
        and p.spec.hook.question == "Which color fills the jar most?"
        and p.spec.params["start_colors"] >= 2
    )
    temps["race"] = NoRace("race", hook_kinds=("winner_color", "final_count"))
    for seed in range(5):
        for p in planner.plan_day(session, channel, kids_cfg(), DAY, 2, llm=None, rng_seed=seed):
            assert p.spec.hook.answer_kind == "final_count" and not p.spec.learning.name_colors


def test_audio_options_fallback_when_audio_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "ytagent.production.audio", None)  # import raises ImportError
    opts = planner._audio_options()
    assert not opts.available and "marimba" in opts.instruments and opts.melodies
