"""Plan a day of Shorts: which template in which slot, and each video's noticeable variation.

Templates are chosen by code (base weight from channels.yaml x Thompson-sampling bandit x a small trend
boost) with rotation rules: never the same template twice in a row (including yesterday's last Short), at
most two per day unless the channel has too few templates. Each slot then gets its creative choices (hook
question, palette, instrument / melody / music bed, parameter hints) from the LLM when one is given, or from
deterministic rules. Every LLM choice is validated and replaced by the rule-based choice when invalid, so
planning never fails because of the model. Specs whose viewer-noticeable fingerprint was used recently are
re-sampled.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any

from pydantic import BaseModel, ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ytagent.config import ChannelConfig, ProductionConfig
from ytagent.db.models import Channel, ProductionItem, ProductionStatus, Video, VideoFormat
from ytagent.llm import LLM, LLMError
from ytagent.production import prompts
from ytagent.production import templates as _registry
from ytagent.production.bandit import template_weights
from ytagent.production.base import Template
from ytagent.production.packaging import clean_text, color_mentions, numbers_in, text_problems
from ytagent.production.palettes import PALETTES, get_palette, light_background
from ytagent.production.spec import AudioSpec, HookSpec, LearningSpec, Palette, SceneSpec, fingerprint
from ytagent.production.types import PlannedShort, TrendSignals

log = logging.getLogger(__name__)

MAX_TRIES = 8  # re-samples when a spec's fingerprint was used recently
FINGERPRINT_LOOKBACK_DAYS = 60
PALETTE_LOOKBACK_DAYS = 7
TREND_BOOST = 0.25  # the most popular template in the niche gets at most +25 % weight
HOOK_MAX = 60
MELODY_SHARE = 0.75  # share of Shorts that play a melody (the rest play scale notes)
_FAILED = (ProductionStatus.FAILED, ProductionStatus.QA_FAILED, ProductionStatus.DUPLICATE)
_ANSWER_KINDS = ("winner_color", "final_count", "duration", "none")

# Fallbacks when the audio package is not importable (it is built separately);
# the audio renderer owns the real names.
FALLBACK_INSTRUMENTS = ("marimba", "xylophone", "music_box", "kalimba", "glockenspiel")
FALLBACK_MELODIES = ("twinkle_twinkle", "mary_had_a_little_lamb", "row_your_boat", "frere_jacques")
FALLBACK_BEDS: tuple[str, ...] = ()
DEFAULT_SCALE = "major_pentatonic"
ROOT_NOTES = (60, 62, 64, 65, 67)  # C D E F G: comfortable for every instrument

# Light (cream / pastel) backgrounds suit tactile materials;
# the ball and bubble formats glow on dark backgrounds.
LIGHT_OK_TEMPLATES = frozenset({"kinetic_sand", "squishy", "oddly_satisfying"})
PALETTE_AFFINITY: dict[str, tuple[str, ...]] = {
    "kinetic_sand": ("kinetic_sand", "ice_cream"),
    "slime": ("slime_lab", "candy_pastel", "galaxy"),
    "squishy": ("candy_pastel", "ice_cream", "sunset"),
    "bubble_pop": ("ocean", "candy_pastel", "galaxy"),
    "oddly_satisfying": ("rainbow_night", "primary", "kinetic_sand"),
}

GENERIC_HOOKS: dict[str, tuple[str, ...]] = {
    "winner_color": (
        "Which color will win?",
        "Can you guess the winning color?",
        "Which color do you think wins?",
    ),
    "final_count": (
        "How many will there be?",
        "Can you count them all?",
        "How many do you think there will be?",
    ),
    "duration": (
        "How long will it take?",
        "Can you guess how long it takes?",
        "How many seconds will it take?",
    ),
    "none": ("What will happen next?", "Ready to relax and watch?", "Let's watch together!"),
}
TEMPLATE_HOOKS: dict[tuple[str, str], tuple[str, ...]] = {
    ("circle_escape", "winner_color"): ("Which color escapes first?", "Which ball gets out first?"),
    ("circle_escape", "final_count"): ("How many rings will break?",),
    ("circle_escape", "duration"): ("How long to escape?", "How long until the last ring breaks?"),
    ("kinetic_sand", "winner_color"): ("What color is inside?", "What color is hiding inside?"),
    ("kinetic_sand", "final_count"): ("How many slices will there be?", "Can you count the slices?"),
    ("ball_multiply", "final_count"): (
        "How many balls at the end?",
        "How many balls will fill the jar?",
        "How many balls before the jar breaks?",
    ),
    ("ball_multiply", "winner_color"): (
        "Which color fills the jar most?",
        "Which color will have the most balls?",
    ),
    ("bubble_pop", "final_count"): ("How many bubbles will pop?", "Can you count the bubbles?"),
    # growing_ball containers can be circles, hexagons or rounded squares: keep the wording shape-neutral
    ("growing_ball", "duration"): ("How long until it's full?", "How long until the ball fills it?"),
    ("growing_ball", "final_count"): ("How many bounces until it's full?", "Can you count the bounces?"),
    ("growing_ball", "winner_color"): ("Which ball will fill it first?", "Which color grows the fastest?"),
    ("slime", "winner_color"): ("What color will the slime make?",),
    ("slime", "final_count"): ("How many squishes will there be?", "Can you count the squishes?"),
    ("squishy", "final_count"): ("How many squeezes will there be?", "Can you count the squeezes?"),
    ("bubble_pop", "winner_color"): ("Which color will pop the most?", "Which color pops the most bubbles?"),
    # oddly_satisfying: final_count is balls (color_sort / perfect_fill); winner_color is a race to the line
    # (color_sort tubes) or to the finish (marble_run)
    ("oddly_satisfying", "final_count"): ("How many balls will there be?", "Can you count all the balls?"),
    ("oddly_satisfying", "winner_color"): ("Which color gets there first?", "Which color will win the race?"),
}
_KIND_WORDS: dict[str, tuple[str, ...]] = {
    "winner_color": ("color", "which", "who", "win"),
    "final_count": ("how many", "count", "number"),
    "duration": ("how long", "seconds", "when", "how fast", "time"),
}


# ---------------------------------------------------------------- small helpers
def _derive(*parts: Any) -> int:
    """Deterministic 31-bit seed from any parts (no Python hash randomisation)."""
    digest = hashlib.sha256(json.dumps(parts, default=str).encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def _weighted_choice(rng: random.Random, keys: list[str], weights: dict[str, float]) -> str:
    total = sum(max(0.0, weights.get(k, 0.0)) for k in keys)
    if total <= 0:
        return keys[rng.randrange(len(keys))]
    r = rng.random() * total
    for k in keys:
        r -= max(0.0, weights.get(k, 0.0))
        if r <= 0:
            return k
    return keys[-1]


@dataclass
class AudioOptions:
    instruments: list[str]
    melodies: list[str]
    beds: list[str]
    describe: str
    scales: list[str]
    available: bool  # False = the audio package was not importable and these are fallbacks


def _audio_options() -> AudioOptions:
    """Registries from ytagent.production.audio, or fallback lists if it cannot be imported."""
    try:
        audio = importlib.import_module("ytagent.production.audio")  # honours a sys.modules entry of None
        return AudioOptions(
            list(audio.INSTRUMENTS),
            [m for m in audio.MELODIES if m not in getattr(audio, "CONTENT_ID_RISK", ())],
            list(audio.MUSIC_BEDS),
            str(audio.describe_audio_options()),
            list(getattr(audio, "SCALES", [DEFAULT_SCALE])),
            True,
        )
    except Exception as e:  # audio is optional for planning; any import problem falls back
        log.info("audio registries unavailable (%s); using fallback lists", e)
        desc = (
            f"instruments: {', '.join(FALLBACK_INSTRUMENTS)}\n"
            f"melodies (public domain): {', '.join(FALLBACK_MELODIES)}\nmusic beds: none"
        )
        return AudioOptions(
            list(FALLBACK_INSTRUMENTS),
            list(FALLBACK_MELODIES),
            list(FALLBACK_BEDS),
            desc,
            [DEFAULT_SCALE],
            False,
        )


_LIGHT: dict[str, bool] = {}


def _is_light(name: str) -> bool:
    if name not in _LIGHT:
        _LIGHT[name] = light_background(PALETTES[name])
    return _LIGHT[name]


def _light_ok(template: Template) -> bool:
    return bool(getattr(template, "light_background_ok", template.key in LIGHT_OK_TEMPLATES))


def min_duration(template: Template) -> float:
    """Shortest video the template can finish honestly (optional ``min_duration_s`` ClassVar, default 0)."""
    return float(getattr(template, "min_duration_s", 0.0) or 0.0)


def allowed_templates(cfg: ChannelConfig) -> dict[str, Template]:
    """Templates this channel may use: channels.yaml list (weight > 0) or all.

    Only kid-safe templates on a Made for Kids channel, and only templates that can finish within the channel's
    longest Short (``min_duration_s``).
    """
    registered = _registry.all_templates()
    prod = cfg.production or ProductionConfig()
    keys = [k for k, w in prod.templates.items() if w > 0] if prod.templates else sorted(registered)
    out = {}
    for k in keys:
        t = registered.get(k)
        if t is None:
            log.warning("channels.yaml template %r is not registered; skipped", k)
        elif cfg.made_for_kids and not t.kid_safe:
            log.info("template %r is not kid-safe; skipped on Made for Kids channel %s", k, cfg.key)
        elif min_duration(t) > prod.short_duration_s[1]:
            log.info("template %r needs %.0f s or more; skipped (short_duration_s max %.0f s on %s)",
                     k, min_duration(t), prod.short_duration_s[1], cfg.key)
        else:
            out[k] = t
    return out


# ---------------------------------------------------------------- channel history
@dataclass
class _History:
    prev_template: str | None = None
    today_counts: Counter = field(default_factory=Counter)
    today_palettes: set[str] = field(default_factory=set)
    today_melodies: set[str] = field(default_factory=set)
    today_instruments: list[str] = field(default_factory=list)
    recent_palettes: Counter = field(default_factory=Counter)  # last 7 days
    recent_hooks: list[str] = field(default_factory=list)  # newest first
    fingerprints: set[str] = field(default_factory=set)
    episodes: dict[str, int] = field(default_factory=dict)  # series -> highest episode so far
    recent_titles: list[str] = field(default_factory=list)


def _load_history(session: Session, channel_id: int, day: date, start_slot: int) -> _History:
    h = _History()
    items = session.scalars(
        select(ProductionItem).where(
            ProductionItem.channel_id == channel_id,
            ProductionItem.format == VideoFormat.SHORT,
            ProductionItem.plan_date >= day - timedelta(days=FINGERPRINT_LOOKBACK_DAYS),
            ProductionItem.status.not_in(_FAILED),
        )
    ).all()
    items.sort(key=lambda i: (i.plan_date, i.slot_index if i.slot_index is not None else -1, i.id))
    before = [
        i for i in items if i.plan_date < day or (i.plan_date == day and (i.slot_index or 0) < start_slot)
    ]
    before_ids = {i.id for i in before}
    if before:
        h.prev_template = before[-1].template
    for it in items:
        spec = it.scene_spec or {}
        palette = (spec.get("palette") or {}).get("name")
        audio = spec.get("audio") or {}
        hook = (spec.get("hook") or {}).get("question")
        if it.fingerprint:
            h.fingerprints.add(it.fingerprint)
        if hook:
            h.recent_hooks.insert(0, hook)
        if it.id in before_ids and it.plan_date == day:
            h.today_counts[it.template] += 1
            if palette:
                h.today_palettes.add(palette)
            if audio.get("melody"):
                h.today_melodies.add(audio["melody"])
            if audio.get("instrument"):
                h.today_instruments.append(audio["instrument"])
        if palette and day - timedelta(days=PALETTE_LOOKBACK_DAYS) <= it.plan_date <= day:
            h.recent_palettes[palette] += 1
    for series, ep in session.execute(
        select(ProductionItem.series, func.max(ProductionItem.episode))
        .where(
            ProductionItem.channel_id == channel_id,
            ProductionItem.episode.is_not(None),
            ProductionItem.status.not_in(_FAILED),
        )
        .group_by(ProductionItem.series)
    ).all():
        h.episodes[series] = int(ep or 0)
    h.recent_titles = [
        t
        for t in session.scalars(
            select(Video.title)
            .where(Video.channel_id == channel_id)
            .order_by(Video.created_at.desc())
            .limit(30)
        ).all()
        if t
    ]
    return h


# ---------------------------------------------------------------- template sequence
def _choose_templates(
    keys: list[str],
    weights: dict[str, float],
    count: int,
    history: _History,
    rng: random.Random,
    day_total: int,
) -> list[str]:
    max_per_day = max(2, math.ceil(day_total / len(keys)))
    counts = Counter(history.today_counts)
    prev = history.prev_template
    out = []
    for _ in range(count):
        cands = [k for k in keys if k != prev and counts[k] < max_per_day]
        if not cands:
            cands = [k for k in keys if k != prev] or list(keys)
        k = _weighted_choice(rng, cands, weights)
        out.append(k)
        counts[k] += 1
        prev = k
    return out


# ---------------------------------------------------------------- per-slot choices
class ParamHint(BaseModel):
    name: str
    value: str  # JSON text, e.g. "8" or "\"wide\""


class SlotChoice(BaseModel):
    slot: int
    hook_question: str
    answer_kind: str
    palette: str
    instrument: str
    melody: str  # "" = no melody (scale notes)
    music_bed: str  # "" = none
    param_hints: list[ParamHint]
    rationale: str


class DayPlanOut(BaseModel):
    slots: list[SlotChoice]


@dataclass
class _Choice:
    """Validated creative choices for one slot (any field may come from the LLM or the rules)."""

    answer_kind: str
    hook: str
    palette: str
    instrument: str
    melody: str | None
    bed: str | None
    param_hints: dict[str, Any]
    rationale: str
    source: str  # "llm" if any LLM field was accepted
    scale: str = DEFAULT_SCALE
    root: int = 60
    rejected: list[str] = field(default_factory=list)


def hook_problems(text: str, kind: str, palette_colors: list[str]) -> list[str]:
    """Why a hook question is not acceptable (empty = fine)."""
    problems = text_problems(text)
    if not text:
        problems.append("empty")
    if len(text) > HOOK_MAX:
        problems.append(f"longer than {HOOK_MAX} characters")
    if kind != "none" and not text.endswith("?"):
        problems.append("not a question")
    words = _KIND_WORDS.get(kind)
    if words and not any(w in text.lower() for w in words):
        problems.append(f"does not ask about {kind}")
    allowed = [c.lower() for c in palette_colors]
    bad = [c for c in color_mentions(text, allowed) if c not in allowed]
    if bad:
        problems.append(f"color {bad[0]!r} is not in the palette")
    if numbers_in(text):
        problems.append("numbers in a hook cannot be checked against the simulation")
    return problems


def _hook_banks(template: Template, kind: str) -> tuple[list[str], list[str]]:
    """(template-specific hooks, generic hooks) for a kind; specific ones are preferred."""
    own = getattr(template, "hook_examples", None) or {}
    specific = list(
        dict.fromkeys(list(own.get(kind, ())) + list(TEMPLATE_HOOKS.get((template.key, kind), ())))
    )
    return specific, [q for q in GENERIC_HOOKS.get(kind, ()) if q not in specific]


def _rule_hook(
    template: Template,
    rng: random.Random,
    avoid: set[str],
    palette_colors: list[str],
    kind: str | None = None,
) -> tuple[str, str]:
    kinds = [k for k in template.hook_kinds if k in _ANSWER_KINDS] or ["none"]
    if kind is None:
        real = [k for k in kinds if k != "none"]
        kind = rng.choice(real or kinds)
    specific, generic = (
        [q for q in bank if not hook_problems(clean_text(q), kind, palette_colors)]
        for bank in _hook_banks(template, kind)
    )
    fresh = (
        [q for q in specific if q.lower() not in avoid]
        or [q for q in generic if q.lower() not in avoid]
        or specific
        or generic
        or ["What will happen next?"]
    )
    return kind, clean_text(rng.choice(fresh))


def _race_field(name: str, value: Any) -> bool:
    return ("color" in name or "balls" in name) and isinstance(value, int) and not isinstance(value, bool)


def hook_supported(template: Template, params: BaseModel, kind: str, palette: Palette) -> bool:
    """Can these params answer this hook kind truthfully?

    Uses the template's optional ``supports_hook(params, kind, palette)``; otherwise a color race needs at
    least two starting colors or balls (any int param whose name contains "color" or "balls", e.g.
    ball_multiply's ``start_colors`` or circle_escape's ``balls``).
    """
    check = getattr(template, "supports_hook", None)
    if callable(check):
        try:
            return bool(check(params, kind, palette))
        except Exception:  # a broken check must not break planning; treat as unsupported
            return False
    if kind == "winner_color":
        for name, value in params.model_dump().items():
            if _race_field(name, value) and value < 2:
                return False
    return True


def _params_for_hook(
    template: Template,
    rng: random.Random,
    hints: dict[str, Any],
    params: BaseModel,
    kind: str,
    palette: Palette,
) -> BaseModel | None:
    """Re-sample with a color-count hint that makes ``kind`` answerable, or None if that does not help."""
    names = [n for n, v in params.model_dump().items() if _race_field(n, v)]
    for name in names:
        for value in (min(3, len(palette.colors)), 2):
            try:
                candidate = template.sample_params(rng, {**hints, name: value})
            except (ValidationError, ValueError, TypeError):
                continue
            if hook_supported(template, candidate, kind, palette):
                return candidate
    return None


def _rule_palette(
    template: Template,
    rng: random.Random,
    history: _History,
    used: set[str],
    exclude: set[str],
    trends: TrendSignals | None,
) -> str:
    light_ok = _light_ok(template)
    names = [n for n in PALETTES if (light_ok or not _is_light(n)) and n not in exclude]
    fresh = [n for n in names if n not in used]
    names = fresh or names or [n for n in PALETTES if not _is_light(n)]
    trend_colors = set(trends.colors) if trends else set()
    weights = {}
    for n in names:
        w = 3.0 if n in PALETTE_AFFINITY.get(template.key, ()) else 1.0
        w *= 0.25 ** min(2, history.recent_palettes.get(n, 0))
        w *= 1.0 + 0.1 * len(trend_colors & {c.lower() for c in PALETTES[n].color_names})
        weights[n] = w
    return _weighted_choice(rng, names, weights)


def _rule_audio(
    rng: random.Random,
    audio: AudioOptions,
    prod: ProductionConfig,
    used_melodies: set[str],
    used_instruments: list[str],
    prev_bed: str | None,
) -> tuple[str, str | None, str | None]:
    instruments = audio.instruments or ["marimba"]
    fresh = [i for i in instruments if i not in used_instruments]
    if not fresh:
        last = used_instruments[-1] if used_instruments else None
        fresh = [i for i in instruments if i != last] or instruments
    instrument = fresh[rng.randrange(len(fresh))]
    free = [m for m in audio.melodies if m not in used_melodies]
    melody = free[rng.randrange(len(free))] if free and rng.random() < MELODY_SHARE else None
    bed = None
    if prod.music_bed and audio.beds:
        beds = [b for b in audio.beds if b != prev_bed] or audio.beds
        bed = beds[rng.randrange(len(beds))]
    return instrument, melody, bed


def _rule_tuning(rng: random.Random, audio: AudioOptions, melody: str | None) -> tuple[str, int]:
    """Scale (only heard without a melody) and root note, so scale-note videos do not all sound alike."""
    scales = audio.scales or [DEFAULT_SCALE]
    scale = (
        DEFAULT_SCALE if melody or DEFAULT_SCALE not in scales or rng.random() < 0.4 else rng.choice(scales)
    )
    return scale, ROOT_NOTES[rng.randrange(len(ROOT_NOTES))]


def _parse_hint_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw


def valid_param_hints(template: Template, hints: dict[str, Any], rejected: list[str]) -> dict[str, Any]:
    """Keep only hints the template's params model accepts (each checked on its own)."""
    model = template.params_model
    fields = getattr(model, "model_fields", {})
    try:
        base = template.sample_params(random.Random(0)).model_dump()
    except Exception as e:  # a broken template must not break planning; hints are optional
        rejected.append(f"params: cannot sample defaults ({type(e).__name__})")
        return {}
    kept = {}
    for name, value in hints.items():
        if name not in fields:
            rejected.append(f"param {name!r}: unknown")
            continue
        try:
            model.model_validate({**base, name: value})
            template.sample_params(random.Random(0), {name: value})
        except (ValidationError, ValueError, TypeError) as e:
            rejected.append(f"param {name!r}: invalid ({type(e).__name__})")
            continue
        kept[name] = value
    return kept


def _validate_llm_choice(
    c: SlotChoice,
    template: Template,
    audio: AudioOptions,
    prod: ProductionConfig,
    used_palettes: set[str],
    used_melodies: set[str],
    fallback: _Choice,
) -> _Choice:
    rejected: list[str] = []
    out = _Choice(**{**fallback.__dict__, "rejected": rejected, "source": "rules", "param_hints": {}})
    accepted = 0

    pal = c.palette.strip()
    if pal not in PALETTES:
        rejected.append(f"palette {pal!r}: unknown")
    elif _is_light(pal) and not _light_ok(template):
        rejected.append(f"palette {pal!r}: light background does not suit {template.key}")
    elif pal in used_palettes:
        rejected.append(f"palette {pal!r}: already used today")
    else:
        out.palette, accepted = pal, accepted + 1

    kind = c.answer_kind.strip()
    hook = clean_text(c.hook_question)
    if kind not in template.hook_kinds or kind not in _ANSWER_KINDS:
        rejected.append(f"answer_kind {kind!r}: not answerable by {template.key}")
    else:
        problems = hook_problems(hook, kind, list(PALETTES[out.palette].color_names))
        if problems:
            rejected.append(f"hook {hook[:70]!r}: {problems[0]}")
        else:
            out.answer_kind, out.hook, accepted = kind, hook, accepted + 1

    if c.instrument in audio.instruments:
        out.instrument, accepted = c.instrument, accepted + 1
    else:
        rejected.append(f"instrument {c.instrument!r}: unknown")
    melody = c.melody.strip()
    if melody.lower() in ("", "none"):
        out.melody, accepted = None, accepted + 1
    elif melody not in audio.melodies:
        rejected.append(f"melody {melody!r}: unknown")
    elif melody in used_melodies:
        rejected.append(f"melody {melody!r}: already used today")
    else:
        out.melody, accepted = melody, accepted + 1
    bed = c.music_bed.strip()
    if not prod.music_bed or bed.lower() in ("", "none"):
        out.bed = None
    elif bed in audio.beds:
        out.bed, accepted = bed, accepted + 1
    else:
        rejected.append(f"music_bed {bed!r}: unknown")

    hints = {h.name.strip(): _parse_hint_value(h.value) for h in c.param_hints if h.name.strip()}
    out.param_hints = valid_param_hints(template, hints, rejected)
    rationale = clean_text(c.rationale)[:200]
    if rationale and not text_problems(rationale):
        out.rationale = rationale
    if accepted or out.param_hints:
        out.source = "llm"
    return out


def _llm_choices(
    llm: LLM,
    cfg: ChannelConfig,
    day: date,
    slots: list[dict[str, Any]],
    templates: dict[str, Template],
    audio: AudioOptions,
    history: _History,
    trends: TrendSignals | None,
) -> dict[int, SlotChoice]:
    used = {s["template"] for s in slots}
    palettes = prompts.palette_catalog(PALETTES, {n: _is_light(n) for n in PALETTES})
    out = llm.structured(
        prompts.plan_system_prompt(cfg),
        prompts.plan_user_prompt(
            day=day.isoformat(),
            slots=slots,
            templates={k: t for k, t in templates.items() if k in used},
            audio_options=audio.describe,
            palettes=palettes,
            recent_hooks=history.recent_hooks,
            recent_titles=history.recent_titles,
            trends=trends,
        ),
        DayPlanOut,
        purpose="production_plan",
    )
    return {c.slot: c for c in out.slots}


# ---------------------------------------------------------------- main entry
def plan_day(
    session: Session,
    channel: Channel,
    cfg: ChannelConfig,
    day: date,
    count: int,
    *,
    llm: LLM | None,
    rng_seed: int | None = None,
    exclude_fingerprints: set[str] | None = None,
    trends: TrendSignals | None = None,
    start_slot: int = 0,
) -> list[PlannedShort]:
    """Plan ``count`` Shorts for ``day`` (slots ``start_slot ..``).

    Deterministic for a given seed and channel history.

    Raises ValueError when the channel has no usable template (none registered, or none kid-safe on a Made
    for Kids channel). LLM failures never raise: the affected slots use rule-based choices.
    """
    if count <= 0:
        return []
    prod = cfg.production or ProductionConfig()
    templates = allowed_templates(cfg)
    if not templates:
        raise ValueError(
            f"channel {cfg.key}: no usable production templates "
            f"({'kid-safe ' if cfg.made_for_kids else ''}templates registered: "
            f"{sorted(_registry.all_templates())})"
        )
    keys = list(templates)
    base_seed = rng_seed if rng_seed is not None else _derive("channel", channel.id, day.isoformat())
    rng = random.Random(_derive(base_seed, "plan", start_slot))
    history = _load_history(session, channel.id, day, start_slot)

    base_w = {k: float(prod.templates.get(k, 1.0)) if prod.templates else 1.0 for k in keys}
    bandit_w = template_weights(
        session,
        channel.id,
        keys,
        now=datetime.combine(day, time()),
        rng=random.Random(_derive(base_seed, "bandit", start_slot)),
    )
    scores = (trends.template_scores if trends else {}) or {}
    top = max((scores.get(k, 0.0) for k in keys), default=0.0)
    boost = {k: (TREND_BOOST * scores.get(k, 0.0) / top) if top > 0 else 0.0 for k in keys}
    weights = {k: base_w[k] * bandit_w.get(k, 1.0 / len(keys)) * (1.0 + boost[k]) for k in keys}
    total_w = sum(weights.values()) or 1.0
    shares = {k: round(w / total_w, 4) for k, w in weights.items()}
    sequence = _choose_templates(keys, weights, count, history, rng, start_slot + count)

    # series / episode per slot (needed by the LLM prompt too)
    episodes = dict(history.episodes)
    slot_meta = []
    for i, key in enumerate(sequence):
        series = prod.series.get(key) or templates[key].default_series
        episodes[series] = episodes.get(series, 0) + 1
        slot_meta.append(
            {
                "slot": start_slot + i,
                "template": key,
                "series": series,
                "episode": episodes[series],
                "hook_kinds": list(templates[key].hook_kinds),
                "light_ok": _light_ok(templates[key]),
                "avoid_palettes": sorted(set(history.recent_palettes) | history.today_palettes),
            }
        )

    audio = _audio_options()
    llm_choices: dict[int, SlotChoice] = {}
    llm_error: str | None = None
    if llm is not None:
        try:
            llm_choices = _llm_choices(llm, cfg, day, slot_meta, templates, audio, history, trends)
        except (LLMError, ValidationError, ValueError) as e:
            llm_error = f"{type(e).__name__}: {e}"[:300]
            log.warning("production_plan LLM failed for %s %s; using rule-based choices: %s", cfg.key, day, e)

    exclude = set(exclude_fingerprints or ()) | history.fingerprints
    used_palettes = set(history.today_palettes)
    used_melodies = set(history.today_melodies)
    used_instruments = list(history.today_instruments)
    used_hooks = {h.lower() for h in history.recent_hooks[:40]}
    lo, hi = prod.short_duration_s
    prev_bed: str | None = None
    plans: list[PlannedShort] = []
    for meta in slot_meta:
        key, slot = meta["template"], meta["slot"]
        template = templates[key]
        srng = random.Random(_derive(base_seed, "slot", slot))
        duration = round(srng.uniform(max(lo, min_duration(template)), hi), 1)
        palette = _rule_palette(template, srng, history, used_palettes, set(), trends)
        kind, hook = _rule_hook(template, srng, used_hooks, list(PALETTES[palette].color_names))
        instrument, melody, bed = _rule_audio(srng, audio, prod, used_melodies, used_instruments, prev_bed)
        scale, root = _rule_tuning(srng, audio, melody)
        choice = _Choice(
            kind,
            hook,
            palette,
            instrument,
            melody,
            bed,
            {},
            f"{template.title}: template share {shares[key]:.0%}",
            "rules",
            scale=scale,
            root=root,
        )
        if slot in llm_choices:
            choice = _validate_llm_choice(
                llm_choices[slot], template, audio, prod, used_palettes, used_melodies, choice
            )
        elif llm is not None and llm_error is None:
            choice.rejected.append("LLM returned no choice for this slot")

        spec, fp, attempts = _build_spec(
            template,
            meta,
            choice,
            duration,
            base_seed,
            exclude,
            used_palettes,
            used_hooks,
            history,
            trends,
            cfg.made_for_kids,
        )
        exclude.add(fp)
        used_palettes.add(spec.palette.name)
        if spec.audio.melody:
            used_melodies.add(spec.audio.melody)
        used_instruments.append(spec.audio.instrument)
        prev_bed = spec.audio.music_bed
        if spec.hook:
            used_hooks.add(spec.hook.question.lower())

        hints = {
            "source": choice.source,
            "template_share": shares[key],
            "template_weights": shares,
            "base_weights": base_w,
            "bandit_weights": {k: round(v, 4) for k, v in bandit_w.items()},
            "trend_boost": {k: round(v, 4) for k, v in boost.items()},
            "palette": spec.palette.name,
            "instrument": spec.audio.instrument,
            "melody": spec.audio.melody,
            "music_bed": spec.audio.music_bed,
            "scale": spec.audio.scale,
            "root_midi": spec.audio.root_midi,
            "answer_kind": spec.hook.answer_kind if spec.hook else "none",
            "hook": spec.hook.question if spec.hook else "",
            "param_hints": choice.param_hints,
            "llm_rejected": choice.rejected,
            "llm_error": llm_error,
            "attempts": attempts,
            "fingerprint": fp,
            "duplicate_risk": attempts > MAX_TRIES,
            "audio_registry": audio.available,
        }
        plans.append(PlannedShort(spec=spec, slot_index=slot, rationale=choice.rationale, hints=hints))
    return plans


def _build_spec(
    template: Template,
    meta: dict[str, Any],
    choice: _Choice,
    duration: float,
    base_seed: int,
    exclude: set[str],
    used_palettes: set[str],
    used_hooks: set[str],
    history: _History,
    trends: TrendSignals | None,
    kids: bool,
) -> tuple[SceneSpec, str, int]:
    """Assemble the spec, re-sampling palette / params / hook until its fingerprint is new (up to MAX_TRIES).

    Returns (spec, fingerprint, attempts); attempts > MAX_TRIES means it is still a likely duplicate.
    """
    slot = meta["slot"]
    palette, kind, hook, hints = choice.palette, choice.answer_kind, choice.hook, dict(choice.param_hints)
    tried: set[str] = set()
    spec: SceneSpec | None = None
    fp = ""
    for attempt in range(MAX_TRIES):
        arng = random.Random(_derive(base_seed, "attempt", slot, attempt))
        if attempt:  # new palette every retry; after two, fresh params and another hook too
            tried.add(palette)
            palette = _rule_palette(template, arng, history, used_palettes, tried, trends)
            if attempt >= 2:
                hints = {}
                kind, hook = _rule_hook(
                    template, arng, used_hooks | {hook.lower()}, list(PALETTES[palette].color_names), kind
                )
        colors = list(PALETTES[palette].color_names)
        if hook_problems(hook, kind, colors):  # e.g. an LLM hook naming a color the new palette lacks
            kind, hook = _rule_hook(template, arng, used_hooks, colors, kind)
        try:
            params = template.sample_params(arng, hints or None)
        except (ValidationError, ValueError, TypeError) as e:
            log.info("sample_params rejected hints %s for %s: %s", hints, template.key, e)
            hints = {}
            params = template.sample_params(arng, None)
        pal = PALETTES[palette]
        if not hook_supported(template, params, kind, pal):  # e.g. "Which color wins?" with a single color
            fixed = _params_for_hook(template, arng, hints, params, kind, pal)
            if fixed is not None:
                params = fixed
            else:
                other = [
                    k
                    for k in template.hook_kinds
                    if k in _ANSWER_KINDS and k != kind and hook_supported(template, params, k, pal)
                ]
                kind, hook = _rule_hook(template, arng, used_hooks, colors, (other or ["none"])[0])
        spec = SceneSpec(
            template=template.key,
            seed=_derive(base_seed, "seed", slot, attempt),
            duration_s=duration,
            params=params.model_dump(mode="json"),
            palette=get_palette(palette),
            audio=AudioSpec(
                instrument=choice.instrument,
                melody=choice.melody,
                music_bed=choice.bed,
                sfx_set="soft",
                scale=choice.scale if not choice.melody else DEFAULT_SCALE,
                root_midi=choice.root,
            ),
            hook=HookSpec(question=hook, answer_kind=kind, reveal_answer=kind != "none"),
            learning=_learning(template, kind, kids),
            series=meta["series"],
            episode=meta["episode"],
        )
        fp = fingerprint(spec, template.variation_key(params))
        if fp not in exclude:
            return spec, fp, attempt + 1
    log.warning("%s slot %s: still matches a recent video after %d tries", template.key, slot, MAX_TRIES)
    assert spec is not None
    return spec, fp, MAX_TRIES + 1


def _learning(template: Template, kind: str, kids: bool) -> LearningSpec:
    return LearningSpec(
        count_aloud=kids and bool(template.countable),
        name_colors=kids and kind == "winner_color",
        show_counter=bool(template.countable),
    )
