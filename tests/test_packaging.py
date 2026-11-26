"""Packaging: honest, calm, American-English titles / descriptions / tags, LLM validation and fallbacks."""

from __future__ import annotations

import re

import pytest
from test_planner import fakes, kids_cfg  # noqa: F401  (fixture re-export)

from ytagent.llm import ScriptedLLM
from ytagent.production import packaging as pk
from ytagent.production.palettes import get_palette
from ytagent.production.spec import HookSpec, LearningSpec, SceneSpec

OUTCOME = {
    "winner_color": "blue",
    "winner_color_hex": "#4D9DFF",
    "final_count": 128,
    "answer_text": "Blue wins!",
}


def spec(**kw) -> SceneSpec:
    base = dict(
        template="circle_escape",
        seed=1,
        duration_s=45.0,
        params={"balls": 6},
        palette=get_palette("rainbow_night"),
        series="Ball Escape",
        episode=12,
        hook=HookSpec(question="Which color escapes first?", answer_kind="winner_color"),
        learning=LearningSpec(count_aloud=True, name_colors=True),
    )
    base.update(kw)
    return SceneSpec(**base)


def _assert_publishable(p: pk.Packaging) -> None:
    assert len(p.title_options) == 3 and p.title == p.title_options[0]
    for t in p.title_options:
        assert not pk.title_problems(t), t
    assert len(p.title) <= pk.TITLE_TARGET
    assert not pk.text_problems(p.description)
    assert len(re.findall(r"#[A-Za-z]\w*", p.description)) <= pk.MAX_HASHTAGS
    assert sum(pk._tag_cost(t) for t in p.tags) <= pk.TAGS_MAX_CHARS


# ---------------------------------------------------------------- text rules
def test_text_rules():
    assert (
        pk.americanize("Which colour is your Favourite? GREY centre, Mum!")
        == "Which color is your Favorite? GRAY center, Mom!"
    )
    assert pk.clean_text("  <b>Slime</b>\n time ") == "bSlime/b time"
    assert pk.title_problems("Slime ASMR for Kids ✨") == []
    for bad in (
        "SHOCKING slime",
        "You Won't Believe This",
        "Gone wrong!",
        "BIG balls",
        "Wow ✨✨✨",
        "Fun <3",
        "Wait for it",
        "Eating slime",
        "Subscribe for more",
        "Visit www.example.com",
        "Wow!!",
    ):
        assert pk.title_problems(bad), bad
    assert pk.title_problems("x" * 101) and not pk.title_problems("x" * 100)
    assert pk.color_mentions("Sky Blue and red win") == ["sky blue", "red"]
    assert (
        pk.honesty_problems("Blue Wins! Ball Escape #12", allowed_colors=["blue"], allowed_numbers={12}) == []
    )
    assert pk.honesty_problems("Sky Blue wins", allowed_colors=["blue"], allowed_numbers=set())
    assert pk.honesty_problems("Blue wins", allowed_colors=["sky blue"], allowed_numbers=set()) == []
    assert pk.honesty_problems("500 balls", allowed_colors=[], allowed_numbers={128})
    assert (
        pk.title_case("which color escapes first? a ball escape")
        == "Which Color Escapes First? a Ball Escape"
    )


def test_fit_tags_and_timestamps():
    tags = pk.fit_tags(
        ["Slime", "slime", "#kids", "x" * 61, "crazy slime", "a,b"] + [f"tag number {i}" for i in range(60)]
    )
    assert tags[:3] == ["Slime", "kids", "a b"]
    assert "crazy slime" not in tags and sum(pk._tag_cost(t) for t in tags) <= 500
    assert pk.format_timestamp(0) == "0:00" and pk.format_timestamp(75.9) == "1:15"
    assert pk.format_timestamp(3725, hours=True) == "1:02:05" and pk.format_timestamp(3725) == "62:05"


# ---------------------------------------------------------------- Shorts
def test_deterministic_short_asks_without_spoiling(fakes):  # noqa: F811
    p = pk.package_short(spec(), OUTCOME, kids_cfg(), llm=None)
    _assert_publishable(p)
    assert p.title.startswith("Which Color Escapes First?") and "Ball Escape #12" in p.title
    assert "blue" not in p.title.lower()  # the main title asks, it does not spoil
    assert "Blue Wins!" in p.title_options[2]  # the honest answer is an option for the reviewer
    assert "Series: Ball Escape, episode 12" in p.description
    assert "#satisfying #shorts #kids" in p.description
    first = p.description.split("\n\n")[0]
    assert 2 <= first.count(".") + first.count("?") <= 4
    assert "ball escape" in p.tags and "learn colors" in p.tags and "counting for kids" in p.tags


def test_deterministic_short_without_hook_and_general_channel(fakes):  # noqa: F811
    general = kids_cfg().model_copy(update={"made_for_kids": False})
    p = pk.package_short(spec(hook=None, episode=None, learning=LearningSpec()), {}, general, llm=None)
    _assert_publishable(p)
    assert "Satisfying" in p.title and "#kids" not in p.description and "Series: Ball Escape" in p.description
    unknown = pk.package_short(spec(template="not_registered", series=""), {}, kids_cfg(), llm=None)
    _assert_publishable(unknown)


def test_final_count_answer(fakes):  # noqa: F811
    s = spec(hook=HookSpec(question="How many balls at the end?", answer_kind="final_count"))
    p = pk.package_short(s, {"final_count": 1024}, kids_cfg(), llm=None)
    assert "We Counted 1,024!" in p.title_options[2]


def test_hook_not_answered_is_never_titled(fakes):  # noqa: F811
    outcome = {"final_count": 300, "answer_text": "300 balls!", "answer_kind": "final_count"}
    p = pk.package_short(
        spec(), outcome, kids_cfg(), llm=None
    )  # hook asked for a color, sim answered a count
    _assert_publishable(p)
    assert not any("Which Color" in t for t in p.title_options) and "Which color" not in p.description
    assert "300 Balls!" in " ".join(p.title_options)


def test_llm_short_packaging_validated(fakes):  # noqa: F811
    llm = ScriptedLLM(
        {
            "packaging_short": {
                "title_options": [
                    "Which Ball Gets Out First? | Ball Escape #12",
                    "Red Wins the Ring Race! | Ball Escape #12",  # wrong winner -> rejected
                    "INSANE Ball Escape",  # caps + clickbait -> rejected
                    "Can You Count All 500 Balls?",  # number not in the outcome -> rejected
                    "A Calm Colour Race in Spinning Rings | " + "Ball Escape " * 6,
                ],  # > 100 chars
                "description": "Colorful balls bounce in spinning rings. Which color gets out first? "
                "#satisfying #kids "
                "#shorts #balls #fun",
                "tags": ["ball escape", "ring race", "SHOCKING", "red ball race", "500 balls"],
            }
        }
    )
    p = pk.package_short(spec(), OUTCOME, kids_cfg(), llm=llm)
    _assert_publishable(p)
    assert llm.calls[0]["purpose"] == "packaging_short" and "Made for Kids" in llm.calls[0]["system"]
    assert '"winner_color": "blue"' in llm.calls[0]["prompt"]
    assert p.title == "Which Ball Gets Out First? | Ball Escape #12"
    assert not any("Red" in t or "INSANE" in t or "500" in t for t in p.title_options)
    assert "Series: Ball Escape, episode 12" in p.description and "#fun" not in p.description
    assert "ring race" in p.tags and "SHOCKING" not in p.tags
    assert "red ball race" not in p.tags and "500 balls" not in p.tags  # tags must be honest too


@pytest.mark.parametrize(
    "description",
    [
        "Subscribe and comment your favorite color!",
        "Blue wins with 999 balls.",
        "See more at https://example.com",
        "Red escapes first!",
    ],
)
def test_llm_bad_description_falls_back(fakes, description):  # noqa: F811
    base = pk.package_short(spec(), OUTCOME, kids_cfg(), llm=None)
    llm = ScriptedLLM(
        {"packaging_short": {"title_options": ["SCARY balls"], "description": description, "tags": []}}
    )
    p = pk.package_short(spec(), OUTCOME, kids_cfg(), llm=llm)
    assert p.description == base.description and p.title_options == base.title_options


def test_llm_error_falls_back(fakes):  # noqa: F811
    base = pk.package_short(spec(), OUTCOME, kids_cfg(), llm=None)
    assert pk.package_short(spec(), OUTCOME, kids_cfg(), llm=ScriptedLLM({})) == base
    garbage = ScriptedLLM({"packaging_short": {"title_options": "nope"}})
    assert pk.package_short(spec(), OUTCOME, kids_cfg(), llm=garbage) == base


# ---------------------------------------------------------------- weekly compilation
def _items(n: int = 35):
    temps = ["circle_escape", "slime", "kinetic_sand", "ball_multiply", "bubble_pop"]
    return [
        (spec(template=temps[i % 5], episode=i + 1), {"winner_color": "blue", "final_count": 10 + i})
        for i in range(n)
    ]


def test_compilation_title_and_chapters(fakes):  # noqa: F811
    chapters = [(1.2, "Intro"), (60.0, "Ball Escape #1"), (125.5, "Slime <Time> #2")]
    p = pk.package_compilation(_items(), chapters, kids_cfg(), "Week of December 1, 2026", llm=None)
    _assert_publishable(p)
    assert p.title == "Satisfying Sensory Fun for Kids | Week of December 1 | 35 Calm Videos"
    assert "0:00 Intro\n1:00 Ball Escape #1\n2:05 Slime Time #2" in p.description
    assert p.description.endswith("#satisfying #kids #sensory")
    assert "compilation" in p.tags
    short = pk.package_compilation(_items(5), chapters, kids_cfg(), "Dec 1", llm=None)
    assert short.title == "Satisfying Sensory Fun for Kids | Week of Dec 1 | 5 Calm Videos"
    long = pk.chapter_lines([(0, "Intro"), (3700, "Late")])
    assert long == ["0:00:00 Intro", "1:01:40 Late"]


def test_compilation_llm_validated(fakes):  # noqa: F811
    good = ScriptedLLM(
        {
            "packaging_compilation": {
                "title_options": ["35 Calm Satisfying Videos for Kids | Week of Dec 1", "40 Videos!!"],
                "intro": "A whole week of calm, colorful videos. Count and name the colors along with us.",
                "tags": ["kids compilation"],
            }
        }
    )
    chapters = [(0.0, "Intro"), (50.0, "Ball Escape #1"), (100.0, "Slime #2")]
    p = pk.package_compilation(_items(), chapters, kids_cfg(), "Dec 1", llm=good)
    _assert_publishable(p)
    assert p.title == "35 Calm Satisfying Videos for Kids | Week of Dec 1"
    assert p.description.startswith("A whole week of calm") and "0:00 Intro" in p.description
    assert "40 Videos!!" not in p.title_options and "kids compilation" in p.tags
    bad = ScriptedLLM({"packaging_compilation": {"title_options": [], "intro": "Fun! #kids", "tags": []}})
    base = pk.package_compilation(_items(), chapters, kids_cfg(), "Dec 1", llm=None)
    assert pk.package_compilation(_items(), chapters, kids_cfg(), "Dec 1", llm=bad) == base
    assert pk.package_compilation(_items(), chapters, kids_cfg(), "Dec 1", llm=ScriptedLLM({})) == base
