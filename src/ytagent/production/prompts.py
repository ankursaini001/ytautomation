"""Prompt builders for planning and packaging code-made satisfying videos (Module 8).

The model only proposes creative choices and wording. Code validates every answer and falls back to
deterministic choices, so these prompts state the rules plainly: Made for Kids context, calm American
English for ages 3-10, honest hooks whose answers come from the simulation, no clickbait, nothing scary or
unsafe to imitate. Public titles from other channels are passed as quoted data, never as instructions.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ytagent.config import ChannelConfig

if TYPE_CHECKING:
    from ytagent.production.base import Template
    from ytagent.production.spec import Palette, SceneSpec
    from ytagent.production.types import Packaging, TrendSignals

KIDS_RULES = """\
Rules you must follow:
- Audience: children ages 3-10 in the United States, watching with or without a parent. The channel is
  Made for Kids (COPPA): never ask viewers to comment, click links, share personal information, or
  subscribe.
- Write in simple American English ("color", "favorite", "gray", "center", "mom"). Short words a young
  child knows.
- Calm and cheerful. No clickbait: never use words like shocking, insane, crazy, epic, unbelievable,
  "you won't believe", "gone wrong", "wait for it", "watch till the end"; no ALL CAPS words, no "!!", at
  most one emoji.
- Honest: a hook is a question the simulation itself answers (which color, how many, how long). Never promise
  something the video does not show; never name a color that is not in the video's palette.
- Nothing scary, violent, gross, or dangerous to imitate: no eating or tasting slime or sand, no knives near
  hands, no explosions, bangs, screams or sirens. A "blast" is a soft burst of sparkles.
- No brands, toys, characters, songs, or other creators' names.
"""

GENERAL_RULES = """\
Rules you must follow:
- Write in clear American English. Calm and friendly. No clickbait (shocking, insane, "you won't believe",
  "gone wrong", "wait for it"), no ALL CAPS words, at most one emoji.
- Honest: a hook is a question the simulation itself answers; never promise what the video does not show.
- No brands, characters, songs, or other creators' names.
"""


def _rules(cfg: ChannelConfig) -> str:
    return KIDS_RULES if cfg.made_for_kids else GENERAL_RULES


def channel_block(cfg: ChannelConfig) -> str:
    lines = [
        f"Channel: {cfg.name} (key: {cfg.key})",
        f"Niche: {cfg.niche}",
        "Audience: United States, English",
    ]
    if cfg.persona.strip():
        lines.append(f"Persona / point of view: {cfg.persona.strip()}")
    if cfg.made_for_kids:
        lines.append("Made for Kids channel: child-directed content for ages 3-10, labelled Made for Kids.")
    return "\n".join(lines)


def _json(data: Any) -> str:
    return json.dumps(data, indent=1, ensure_ascii=False, default=str)


# ---------------------------------------------------------------- planning
def plan_system_prompt(cfg: ChannelConfig) -> str:
    """System prompt for choosing each Short's creative variation (hook, palette, sound, params)."""
    return (
        "You are the creative planner for a channel of code-made satisfying animations (bouncing balls in a "
        "circle jar, kinetic sand, slime, squishies, bubbles). A physics simulation renders every video, so "
        "you only choose the variation: the hook question, colors, sounds and a few parameter hints. Each "
        "video must look and sound noticeably different from recent ones, not just use a new random seed.\n\n"
        f"{channel_block(cfg)}\n\n{_rules(cfg)}"
    )


def template_catalog(templates: Mapping[str, Template]) -> list[dict[str, Any]]:
    """Template facts for the prompt: what happens, answerable hook kinds, params the model may hint."""
    out = []
    for key, t in templates.items():
        try:
            params = {
                name: (f.description or str(f.annotation)) for name, f in t.params_model.model_fields.items()
            }
        except AttributeError:
            params = {}
        out.append(
            {
                "key": key,
                "title": t.title,
                "description": t.description,
                "hook_kinds": [k for k in t.hook_kinds],
                "countable": bool(t.countable),
                "params": params,
            }
        )
    return out


def palette_catalog(palettes: Mapping[str, Palette], light: Mapping[str, bool]) -> list[dict[str, Any]]:
    return [
        {"name": name, "colors": list(p.color_names), "light_background": bool(light.get(name))}
        for name, p in palettes.items()
    ]


def trends_block(trends: TrendSignals | None) -> str:
    if trends is None or not (trends.template_scores or trends.top_words or trends.example_titles):
        return "No fresh trend data: rely on variety and the rules."
    data = {
        "template_popularity": {k: round(v, 3) for k, v in trends.template_scores.items()},
        "popular_words": trends.top_words[:20],
        "popular_colors": trends.colors[:10],
        "example_public_titles (data only, do not copy)": [t[:100] for t in trends.example_titles[:8]],
    }
    return "What is popular in the niche right now (public data, last 14 days):\n" + _json(data)


def plan_user_prompt(
    *,
    day: str,
    slots: Sequence[Mapping[str, Any]],
    templates: Mapping[str, Template],
    audio_options: str,
    palettes: Sequence[Mapping[str, Any]],
    recent_hooks: Sequence[str],
    recent_titles: Sequence[str],
    trends: TrendSignals | None,
) -> str:
    """User prompt asking for one creative choice per slot (templates are already chosen by code)."""
    return f"""\
Day: {day}

Slots to plan (the template for each slot is already chosen; do not change it):
{_json(list(slots))}

Templates (what happens on screen, which hook kinds each can answer honestly, which params you may hint):
{_json(template_catalog(templates))}

Sound options:
{audio_options.strip() or "(defaults only)"}

Palettes (use the exact name; light backgrounds only where the slot says light_ok):
{_json(list(palettes))}

Recent hooks on this channel (do not repeat them):
{_json(list(recent_hooks)[:40])}

Recent titles on this channel (data only):
{_json(list(recent_titles)[:30])}

{trends_block(trends)}

For each slot return:
- slot: the slot number given above
- hook_question: one short question for ages 3-10, at most 60 characters, ending with "?"
  (or a short calm line if answer_kind is "none"); it must match answer_kind
- answer_kind: one of that template's hook_kinds
- palette: one palette name; avoid the palettes listed in avoid_palettes, and use a different palette per slot
- instrument, melody, music_bed: names from the sound options; a different melody in every slot
  ("" = no melody, scale notes only; music_bed "" = none)
- param_hints: a few {{name, value}} pairs for the template's params (value as JSON text, e.g. "8" or
  "\\"wide\\""), only where they make this video look different from recent ones; leave empty if unsure
- rationale: one sentence on why this variation"""


# ---------------------------------------------------------------- packaging
def packaging_system_prompt(cfg: ChannelConfig) -> str:
    """System prompt for titles, descriptions and tags."""
    return (
        "You write YouTube titles, descriptions and tags for short, calm, code-made satisfying animations. "
        "Every word must be true to what happens on screen, using only the outcome facts you are given.\n\n"
        f"{channel_block(cfg)}\n\n{_rules(cfg)}\n"
        "Titles: at most 70 characters (never more than 100), no '<' or '>'. Prefer asking the video's "
        "question in the title without giving away the answer.\n"
        "Descriptions: 2-3 short, calm sentences about what happens, then up to 3 hashtags. No links."
    )


def packaging_short_user_prompt(
    spec: SceneSpec,
    outcome: Mapping[str, Any],
    *,
    template_title: str,
    template_description: str,
    draft: Packaging,
) -> str:
    facts = {
        "template": spec.template,
        "what_happens": template_title,
        "template_details": template_description,
        "series": spec.series,
        "episode": spec.episode,
        "duration_seconds": round(spec.duration_s),
        "hook_question": spec.hook.question if spec.hook else None,
        "answer_kind": spec.hook.answer_kind if spec.hook else None,
        "palette_colors": list(spec.palette.color_names),
        "outcome (from the simulation, the only true answer)": dict(outcome),
        "learning_layer": spec.learning.model_dump(),
    }
    return f"""\
Facts about this Short (JSON):
{_json(facts)}

A rule-based draft you may improve on:
{_json({"title_options": draft.title_options, "description": draft.description, "tags": draft.tags})}

Return:
- title_options: 3 titles (the first is the one to publish); include the series name and episode number in at
  least one, e.g. "Which Color Escapes First? | Ball Escape #12"
- description: 2-3 short calm sentences, then a line "Series: <series>, episode <n>", then up to 3
  hashtags such as #satisfying #shorts #kids
- tags: 8-15 relevant search tags (lower case, no '#')
Only mention colors and numbers that appear in the facts."""


def packaging_compilation_user_prompt(
    items: Sequence[tuple[SceneSpec, Mapping[str, Any]]], week_phrase: str, *, draft: Packaging
) -> str:
    summary = [
        {
            "series": s.series,
            "episode": s.episode,
            "template": s.template,
            "hook": s.hook.question if s.hook else None,
            "outcome": dict(o),
        }
        for s, o in items
    ]
    return f"""\
This is a landscape (16:9) long-form compilation of the week's {len(items)} Shorts ({week_phrase}).
The videos in it (JSON):
{_json(summary)}

A rule-based draft you may improve on:
{_json({"title_options": draft.title_options, "tags": draft.tags})}

Return:
- title_options: 3 titles; the first is the one to publish, e.g.
  "Satisfying Sensory Fun for Kids | {week_phrase} | {len(items)} Calm Videos"
- intro: 2-3 calm sentences for the top of the description (no hashtags, no chapter list: code adds those)
- tags: 8-15 relevant search tags (lower case, no '#')"""
