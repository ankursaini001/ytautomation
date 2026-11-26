"""Titles, descriptions and tags for code-made Shorts and the weekly landscape compilation.

Everything is written from the simulation's real outcome, in calm American English for ages 3-10. An LLM may
propose wording, but every proposal is validated (length, banned clickbait words, ALL CAPS, emojis,
characters, links and calls to action, and that every color or number it mentions matches what happened on
screen). Anything that fails falls back to the deterministic version, so packaging never blocks production.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from ytagent.config import ChannelConfig
from ytagent.llm import LLM, LLMError
from ytagent.production import prompts
from ytagent.production import templates as _registry
from ytagent.production.palettes import PALETTES
from ytagent.production.spec import SceneSpec
from ytagent.production.types import Packaging

log = logging.getLogger(__name__)

TITLE_TARGET = 70  # preferred maximum (fits the Shorts feed and search results)
TITLE_MAX = 100  # YouTube's hard limit
TAGS_MAX_CHARS = 500  # YouTube's limit for all tags together
DESCRIPTION_MAX = 1500  # far below YouTube's 5000; kids descriptions stay short
MAX_EMOJIS = 2
MAX_HASHTAGS = 3

# ---------------------------------------------------------------- text rules
_BANNED = [
    r"shock",
    r"insane",
    r"you won'?t believe",
    r"gone wrong",
    r"\bcrazy\b",
    r"\bomg\b",
    r"unbelievable",
    r"mind[- ]?blow",
    r"\bepic\b",
    r"must[- ]?watch",
    r"don'?t miss",
    r"wait for it",
    r"watch (?:till|til|until|to) the end",
    r"\bimpossible\b",
    r"\bsecret",
    r"exposed",
    r"\bscar(?:y|ed|ing)\b",
    r"creepy",
    r"terrif",
    r"horror",
    r"\bkill",
    r"\bdie[sd]?\b",
    r"\bdeath\b",
    r"\bdead",
    r"\bblood",
    r"explo(?:de|sion|sive)",
    r"\bbomb",
    r"\bguns?\b",
    r"\bfail\b",
    r"\bprank",
    r"\d+ ?%",
    r"\bviral\b",
    r"\bgiveaway\b",
    r"\bbuy\b",
    r"\bdiscount",
    r"\bsmash",
    r"\bdestroy",
    r"\bsubscribe",
    r"\bcomments?\b",
    r"\blink in\b",
    r"\bclick (?:here|below|on|the|this|a)\b",
    r"\beat(?:s|ing)?\b",
    r"\bedible\b",
    r"\btast(?:e|y|ing)\b",
    r"\blick",
    r"\byour (?:name|address|age|school|phone)\b",
    r"\bemail\b",
    r"\bdm\b",
    r"\bmessage me\b",
    r"https?://",
    r"\bwww\.",
    r"\.(?:com|net|org|ly|io)\b",
    # licensed characters / kids brands: never on an original-content kids channel (YouTube kids quality principles)
    r"\bpeppa\b",
    r"paw ?patrol",
    r"baby ?shark",
    r"pinkfong",
    r"cocomelon",
    r"\bbluey\b",
    r"\bdisney",
    r"\bpok[eé]mon",
    r"\bminecraft",
    r"\broblox",
    r"\bmarvel\b",
    r"spider-?man",
    r"\bmario\b",
    r"\bsonic\b",
    r"\belsa\b",
    r"\bbarbie\b",
    r"\blego\b",
    r"play-?doh",
    r"\bsquishmallow",
    # 'deceptively educational' / sensational claims about the viewer
    r"\bgenius\b",
    r"\biq\b",
    r"\bsmartest\b",
]
_BANNED_RE = re.compile("|".join(f"(?:{p})" for p in _BANNED), re.IGNORECASE)
ALLOWED_CAPS = frozenset({"ASMR", "ABC", "ABCS", "DIY", "OK", "TV", "US", "USA", "3D"})
_EMOJI_RE = re.compile("[\U0001f000-\U0001faff☀-➿⬀-⯿]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0B-\x1F\x7F]")
_NUMBER_RE = re.compile(r"\d[\d,]*")
_HASHTAG_RE = re.compile(r"#[A-Za-z]\w*")  # "#12" (an episode number) is not a hashtag

COMMON_COLORS = (
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "white",
    "black",
    "brown",
    "gray",
    "grey",
    "gold",
    "silver",
    "cyan",
    "teal",
    "turquoise",
    "aqua",
    "lilac",
    "lime",
    "mint",
    "coral",
    "cream",
    "violet",
    "indigo",
    "magenta",
    "navy",
    "peach",
    "beige",
    "tan",
)

_AMERICAN = [
    (r"\b(col|flav|behavi|neighb|hum|hon|harb|lab|rum|od|vap|savi)our", r"\1or"),
    (r"\bfavour", "favor"),
    (r"\b(real|organ|recogn|apolog|memor|categor|summar|colon)is(e|ed|es|ing|ation)\b", r"\1iz\2"),
    (r"\b(cent|met|lit|theat|fib)re(s?)\b", r"\1er\2"),
    (r"\bgrey", "gray"),
    (r"\bmum(s?)\b", r"mom\1"),
    (r"\bmaths\b", "math"),
    (r"\baeroplane", "airplane"),
    (r"\bjewellery\b", "jewelry"),
    (r"\bpractise", "practice"),
]


def _match_case(src: str, repl: str) -> str:
    if src.isupper() and len(src) > 1:
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def americanize(text: str) -> str:
    """British -> American spelling for common kids-channel words (colour, favourite, grey, centre)."""
    for pattern, repl in _AMERICAN:
        rx = re.compile(pattern, re.IGNORECASE)
        text = rx.sub(lambda m, r=repl, rx=rx: _match_case(m.group(0), m.expand(r) if "\\" in r else r), text)
    return text


def clean_text(text: str, *, multiline: bool = False) -> str:
    """Strip control characters and '<' '>' (YouTube rejects them), collapse whitespace, Americanize."""
    text = _CONTROL_RE.sub(" ", str(text or "")).replace("<", "").replace(">", "")
    if multiline:
        lines = [" ".join(line.split()) for line in text.replace("\r", "").split("\n")]
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    else:
        text = " ".join(text.split())
    return americanize(text)


def emoji_count(text: str) -> int:
    return len(_EMOJI_RE.findall(text))


def text_problems(text: str) -> list[str]:
    """Rule violations shared by titles, hooks and descriptions (empty list = fine)."""
    problems = []
    if "<" in text or ">" in text:
        problems.append("contains '<' or '>'")
    m = _BANNED_RE.search(text)
    if m:
        problems.append(f"banned wording {m.group(0)!r}")
    caps = [w for w in re.findall(r"[A-Za-z]{2,}", text) if w.isupper() and w.upper() not in ALLOWED_CAPS]
    if caps:
        problems.append(f"ALL CAPS word {caps[0]!r}")
    if emoji_count(text) > MAX_EMOJIS:
        problems.append(f"more than {MAX_EMOJIS} emojis")
    if "!!" in text or "??" in text:
        problems.append("repeated punctuation")
    return problems


def title_problems(title: str, *, max_len: int = TITLE_MAX) -> list[str]:
    problems = text_problems(title)
    if not title.strip():
        problems.append("empty")
    if len(title) > max_len:
        problems.append(f"longer than {max_len} characters")
    if "\n" in title:
        problems.append("line break")
    return problems


def _color_vocab(extra: list[str] | None = None) -> list[str]:
    names = {n.lower() for p in PALETTES.values() for n in p.color_names} | set(COMMON_COLORS)
    names |= {n.lower() for n in extra or []}
    return sorted(names, key=lambda n: (-len(n), n))  # longest first: "sky blue" before "blue"


def color_mentions(text: str, extra: list[str] | None = None) -> list[str]:
    """Color names mentioned in ``text`` (multi-word names win over their last word)."""
    low = f" {text.lower()} "
    found = []
    for name in _color_vocab(extra):
        rx = re.compile(rf"(?<![a-z]){re.escape(name)}(?![a-z])")
        if rx.search(low):
            found.append(name)
            low = rx.sub(" ", low)
    return found


def numbers_in(text: str) -> set[int]:
    out = set()
    for m in _NUMBER_RE.findall(text):
        digits = m.replace(",", "")
        if digits.isdigit():
            out.add(int(digits))
    return out


def honesty_problems(text: str, *, allowed_colors: list[str], allowed_numbers: set[int]) -> list[str]:
    """Colors and numbers in ``text`` must be ones the video really shows (from the outcome / spec)."""
    problems = []
    allowed = [c.lower() for c in allowed_colors]
    for c in color_mentions(text, allowed):
        if not any(c == a or a.endswith(" " + c) for a in allowed):
            problems.append(f"mentions color {c!r} that does not match the video")
    for n in numbers_in(text) - allowed_numbers:
        problems.append(f"mentions number {n} that does not match the video")
    return problems


_SMALL_WORDS = frozenset(
    {"a", "an", "the", "and", "or", "of", "in", "on", "to", "for", "at", "by", "with", "vs"}
)


def title_case(text: str) -> str:
    """'which color escapes first?' -> 'Which Color Escapes First?' (small words stay lower case)."""
    words = text.split(" ")
    out = []
    for i, w in enumerate(words):
        if not w or any(ch.isupper() for ch in w[1:]) or w[:1] in "#@":
            out.append(w)
        elif i and w.lower() in _SMALL_WORDS:
            out.append(w.lower())
        else:
            out.append(w[:1].upper() + w[1:])
    return " ".join(out)


def _tag_cost(tag: str) -> int:
    return len(tag) + (2 if " " in tag else 0) + 1  # YouTube counts quotes around multi-word tags and a comma


def fit_tags(tags: list[str], limit: int = TAGS_MAX_CHARS) -> list[str]:
    """Clean, de-duplicate (case-insensitive) and trim tags to YouTube's total length limit, keeping order."""
    out, seen, total = [], set(), 0
    for raw in tags:
        tag = clean_text(raw).strip(" ,#").replace(",", " ")
        tag = " ".join(tag.split())
        if not tag or len(tag) > 60 or tag.lower() in seen or text_problems(tag):
            continue
        if total + _tag_cost(tag) > limit:
            continue
        out.append(tag)
        seen.add(tag.lower())
        total += _tag_cost(tag)
    return out


def format_timestamp(seconds: float, *, hours: bool = False) -> str:
    """YouTube chapter timestamp: M:SS, or H:MM:SS when the video is an hour or longer."""
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if hours else f"{m + 60 * h}:{sec:02d}"


# ---------------------------------------------------------------- per-template wording
TEMPLATE_BLURBS: dict[str, str] = {
    "ball_multiply": (
        "Bouncy balls multiply inside a jar until it is full, then they burst out in a shower of sparkles."
    ),
    "circle_escape": "Colorful balls bounce inside spinning rings and look for the gaps to get out.",
    "growing_ball": "A bouncy ball grows a little bigger with every bounce until it fills the space.",
    "bubble_pop": "Shiny bubbles float, bump and pop with soft, gentle sounds.",
    "kinetic_sand": (
        "A toy cutter slices layered kinetic sand, and the last cut shows the color hidden inside."
    ),
    "slime": "Stretchy slime gets poked, pressed and mixed into new colors.",
    "squishy": "Soft squishies get pressed and slowly puff back up.",
    "oddly_satisfying": "Marbles and shapes roll, sort and line up just right.",
}
TEMPLATE_TAGS: dict[str, list[str]] = {
    "ball_multiply": ["multiplying balls", "bouncing balls", "ball simulation"],
    "circle_escape": ["ball escape", "bouncing balls in circle", "spinning rings", "circle escape"],
    "growing_ball": ["growing ball", "bouncing ball", "ball simulation"],
    "bubble_pop": ["bubbles", "bubble pop", "popping bubbles"],
    "kinetic_sand": ["kinetic sand", "sand cutting", "kinetic sand asmr"],
    "slime": ["slime", "slime video", "color mixing"],
    "squishy": ["squishy", "squishy toys", "squeeze"],
    "oddly_satisfying": ["oddly satisfying", "marble run", "sorting"],
}
_TEMPLATE_NOUNS: dict[str, str] = {
    "ball_multiply": "Bouncing Balls",
    "circle_escape": "Ball Escape",
    "growing_ball": "Growing Ball",
    "bubble_pop": "Bubbles",
    "kinetic_sand": "Kinetic Sand",
    "slime": "Slime",
    "squishy": "Squishies",
    "oddly_satisfying": "Marbles",
}
KIDS_TAGS = [
    "satisfying",
    "satisfying video",
    "oddly satisfying",
    "sensory video",
    "videos for kids",
    "calm videos for kids",
    "relaxing",
    "kids",
]
GENERAL_TAGS = ["satisfying", "satisfying video", "oddly satisfying", "relaxing", "asmr", "simulation"]


def _template_info(key: str) -> tuple[str, str]:
    """(title, description) of a registered template, or a generic pair when it is not importable."""
    try:
        t = _registry.get_template(key)
        return t.title, t.description
    except Exception:  # registry may be mid-build or the template removed; packaging must still work
        return key.replace("_", " ").title(), ""


def _series_label(spec: SceneSpec) -> str:
    series = spec.series or _template_info(spec.template)[0]
    return f"{series} #{spec.episode}" if spec.episode else series


def _hook_answered(spec: SceneSpec, outcome: dict[str, Any]) -> bool:
    """False when the template answered a different question than the hook asked (never title it)."""
    if spec.hook is None or spec.hook.answer_kind == "none":
        return spec.hook is not None
    answered = outcome.get("answer_kind")
    return answered is None or answered == spec.hook.answer_kind


def _answer_text(spec: SceneSpec, outcome: dict[str, Any]) -> str | None:
    """Short honest answer from the outcome ("Blue wins!", "512 balls!"), or None."""
    raw = outcome.get("answer_text")
    if isinstance(raw, str) and raw.strip():
        return clean_text(raw)[:40]
    kind = spec.hook.answer_kind if spec.hook else "none"
    if kind == "winner_color" and outcome.get("winner_color"):
        return f"{str(outcome['winner_color']).strip().title()} wins!"
    if kind == "final_count" and isinstance(outcome.get("final_count"), int):
        return f"We counted {outcome['final_count']:,}!"
    return None


def _allowed_colors(spec: SceneSpec, outcome: dict[str, Any]) -> list[str]:
    if outcome.get("winner_color"):
        return [str(outcome["winner_color"])]
    return list(spec.palette.color_names)


def _allowed_numbers(spec: SceneSpec, outcome: dict[str, Any]) -> set[int]:
    nums = {3, 10}  # "ages 3-10"
    for key in ("final_count", "duration_s"):
        v = outcome.get(key)
        if isinstance(v, int | float) and not isinstance(v, bool):
            nums.add(int(round(v)))
    if spec.episode:
        nums.add(spec.episode)
    for text in (spec.series, spec.hook.question if spec.hook else "", str(outcome.get("answer_text") or "")):
        nums |= numbers_in(text)
    return nums


def _shorten(parts: list[str], limit: int = TITLE_TARGET) -> str:
    """Join title parts with ' | ', dropping trailing parts until it fits."""
    while len(parts) > 1 and len(" | ".join(parts)) > limit:
        parts = parts[:-1]
    return " | ".join(parts)[:TITLE_MAX].rstrip()


def deterministic_short(spec: SceneSpec, outcome: dict[str, Any], cfg: ChannelConfig) -> Packaging:
    """Rule-based packaging: always valid, never spoils the answer in the main title."""
    label = _series_label(spec)
    noun = _TEMPLATE_NOUNS.get(spec.template, spec.series or _template_info(spec.template)[0])
    kids = cfg.made_for_kids
    asked = _hook_answered(spec, outcome)
    hook = title_case(clean_text(spec.hook.question)) if asked and spec.hook else ""
    audience = "for Kids" if kids else "to Relax"
    answer = _answer_text(spec, outcome)
    if hook:
        options = [
            _shorten([f"{hook} ✨", label]),
            _shorten([hook, f"Satisfying {noun} {audience}"]),
            _shorten([title_case(answer), label, f"Satisfying {noun}"])
            if answer
            else _shorten([f"Satisfying {noun} {audience}", label]),
        ]
    else:
        what = (
            "Sensory Video" if noun.lower() in label.lower() else noun
        )  # no "Ball Escape | Ball Escape #12"
        options = [
            _shorten([f"{label} ✨", f"Satisfying {what} {audience}"]),
            _shorten([title_case(answer), label]) if answer else _shorten([f"Calm {what} {audience}", label]),
            _shorten([f"Relaxing {what} Sounds", label]),
        ]
    options = [o for o in dict.fromkeys(options) if not title_problems(o)]
    if not options:  # e.g. a series name that breaks the rules: fall back to the plainest title
        options = [f"Satisfying {noun}"]

    sentences = [TEMPLATE_BLURBS.get(spec.template) or f"{_template_info(spec.template)[0]}."]
    if asked and spec.hook and spec.hook.answer_kind != "none":
        sentences.append(f"{clean_text(spec.hook.question)} Watch and find out.")
    if spec.learning.count_aloud and kids:
        sentences.append("Count along as the numbers go up.")
    elif spec.learning.name_colors and kids:
        sentences.append("Say each color out loud as you watch.")
    else:
        sentences.append("Every bounce makes a soft, calm sound.")
    series = spec.series or _template_info(spec.template)[0]
    series_line = f"Series: {series}, episode {spec.episode}" if spec.episode else f"Series: {series}"
    hashtags = "#satisfying #shorts #kids" if kids else "#satisfying #shorts #oddlysatisfying"
    description = "\n\n".join([" ".join(sentences[:3]), series_line, hashtags])
    return Packaging(
        title=options[0],
        title_options=options[:3],
        description=clean_text(description, multiline=True),
        tags=_short_tags(spec, kids),
    )


def _short_tags(spec: SceneSpec, kids: bool) -> list[str]:
    tags = list(TEMPLATE_TAGS.get(spec.template, [spec.template.replace("_", " ")]))
    if spec.series:
        tags.insert(0, spec.series.lower())
    tags += KIDS_TAGS if kids else GENERAL_TAGS
    if spec.learning.name_colors:
        tags += ["learn colors", "colors for kids"]
    if spec.learning.count_aloud:
        tags += ["counting for kids", "learn to count"]
    tags += ["shorts"]
    return fit_tags(tags)


# ---------------------------------------------------------------- LLM proposals
class ShortPackagingOut(BaseModel):
    title_options: list[str]
    description: str
    tags: list[str]


class CompilationPackagingOut(BaseModel):
    title_options: list[str]
    intro: str  # 2-3 calm sentences; the chapter list is added by code
    tags: list[str]


def _valid_titles(
    candidates: list[str], allowed_colors: list[str], allowed_numbers: set[int], rejected: list[str]
) -> list[str]:
    good = []
    for raw in candidates:
        t = clean_text(raw)
        problems = title_problems(t) + honesty_problems(
            t, allowed_colors=allowed_colors, allowed_numbers=allowed_numbers
        )
        if problems:
            rejected.append(f"title {t[:80]!r}: {problems[0]}")
        elif t not in good:
            good.append(t)
    return sorted(good, key=lambda t: len(t) > TITLE_TARGET)  # stable: preferred-length titles first


def _valid_body(
    raw: str, allowed_colors: list[str], allowed_numbers: set[int], rejected: list[str]
) -> str | None:
    text = clean_text(raw, multiline=True)
    words = [w for w in text.split() if not w.startswith("#")]
    problems = text_problems(text) + honesty_problems(
        text, allowed_colors=allowed_colors, allowed_numbers=allowed_numbers
    )
    if not words:
        problems.append("empty")
    if len(text) > DESCRIPTION_MAX:
        problems.append("too long")
    if problems:
        rejected.append(f"description: {problems[0]}")
        return None
    return text


def _honest_tags(
    tags: list[str], allowed_colors: list[str], allowed_numbers: set[int], rejected: list[str]
) -> list[str]:
    """LLM tags that name only colors and numbers the video really shows (tags are uploaded too)."""
    good = []
    for tag in tags:
        problems = honesty_problems(tag, allowed_colors=allowed_colors, allowed_numbers=allowed_numbers)
        if problems:
            rejected.append(f"tag {tag[:60]!r}: {problems[0]}")
        else:
            good.append(tag)
    return good


def _limit_hashtags(text: str) -> str:
    seen = 0

    def keep(m: re.Match) -> str:
        nonlocal seen
        seen += 1
        return m.group(0) if seen <= MAX_HASHTAGS else ""

    return clean_text(_HASHTAG_RE.sub(keep, text), multiline=True)


def _merge_titles(llm_titles: list[str], fallback: list[str]) -> list[str]:
    return list(dict.fromkeys(llm_titles + fallback))[:3]


def package_short(spec: SceneSpec, outcome: dict, cfg: ChannelConfig, *, llm: LLM | None) -> Packaging:
    """Title, title options, description and tags for one Short, from its real outcome."""
    base = deterministic_short(spec, outcome, cfg)
    if llm is None:
        return base
    title, description = _template_info(spec.template)
    try:
        out = llm.structured(
            prompts.packaging_system_prompt(cfg),
            prompts.packaging_short_user_prompt(
                spec, outcome, template_title=title, template_description=description, draft=base
            ),
            ShortPackagingOut,
            purpose="packaging_short",
        )
    except (LLMError, ValidationError, ValueError) as e:
        log.warning("packaging_short LLM failed, using deterministic packaging: %s", e)
        return base
    colors, numbers = _allowed_colors(spec, outcome), _allowed_numbers(spec, outcome)
    rejected: list[str] = []
    titles = _valid_titles(out.title_options, colors, numbers, rejected)
    body = _valid_body(out.description, colors, numbers, rejected)
    llm_tags = _honest_tags(list(out.tags), colors, numbers, rejected)
    if body is not None:
        series = spec.series or title
        if series.lower() not in body.lower():
            line = f"Series: {series}, episode {spec.episode}" if spec.episode else f"Series: {series}"
            body = f"{body}\n\n{line}"
        body = _limit_hashtags(body)
    if rejected:
        log.info("packaging_short rejected LLM proposals: %s", "; ".join(rejected[:5]))
    options = _merge_titles(titles, base.title_options)
    return Packaging(
        title=options[0],
        title_options=options,
        description=body or base.description,
        tags=fit_tags(llm_tags + base.tags),
    )


# ---------------------------------------------------------------- weekly compilation
def _week_phrase(week_label: str) -> str:
    label = clean_text(week_label)
    return label if label.lower().startswith("week of") else f"Week of {label}"


def chapter_lines(chapters: list[tuple[float, str]]) -> list[str]:
    """YouTube chapter list ("0:00 Intro"): sorted, first at 0:00, labels cleaned, H:MM:SS for long videos."""
    chs = sorted(
        ((max(0.0, float(t)), clean_text(label)[:80] or "Chapter") for t, label in chapters),
        key=lambda c: c[0],
    )
    if not chs:
        return []
    chs[0] = (0.0, chs[0][1])
    hours = chs[-1][0] >= 3600
    return [f"{format_timestamp(t, hours=hours)} {label}" for t, label in chs]


def deterministic_compilation(
    items: list[tuple[SceneSpec, dict]],
    chapters: list[tuple[float, str]],
    cfg: ChannelConfig,
    week_label: str,
) -> Packaging:
    n = len(items)
    week = _week_phrase(week_label)
    if len(f"Satisfying Sensory Fun for Kids | {week} | {n} Calm Videos") > TITLE_TARGET:
        week = re.sub(r",? \d{4}$", "", week)  # "Week of December 1, 2026" -> "Week of December 1"
    kids = cfg.made_for_kids
    keys = list(dict.fromkeys(spec.template for spec, _ in items))
    nouns = [_TEMPLATE_NOUNS.get(k, k.replace("_", " ").title()) for k in keys]
    if kids:
        options = [
            f"Satisfying Sensory Fun for Kids | {week} | {n} Calm Videos",
            f"{n} Calm Satisfying Videos for Kids | " + ", ".join(nouns[:3]),
            f"Relaxing Sensory Play for Kids | {week} Compilation",
        ]
    else:
        options = [
            f"Oddly Satisfying Compilation | {week} | {n} Relaxing Videos",
            f"{n} Relaxing Satisfying Videos | " + ", ".join(nouns[:3]),
            f"Calm Satisfying Sounds | {week} Compilation",
        ]
    options = [o if len(o) <= TITLE_MAX else o[:TITLE_MAX].rsplit(" ", 1)[0] for o in options]
    options = [o for o in dict.fromkeys(options) if not title_problems(o)] or [
        f"Satisfying Compilation | {week}"
    ]
    intro = f"All {n} of this week's satisfying videos in one calm, relaxing watch. " + (
        "Bouncing balls, soft sounds and bright colors for kids to count and name along."
        if kids
        else "Bouncing balls, soft sounds and bright colors, back to back."
    )
    return Packaging(
        title=options[0],
        title_options=options[:3],
        description=_compilation_description(intro, chapters, kids),
        tags=_compilation_tags(items, kids),
    )


def _compilation_description(intro: str, chapters: list[tuple[float, str]], kids: bool) -> str:
    parts = [intro]
    lines = chapter_lines(chapters)
    if lines:
        parts.append("\n".join(lines))
    parts.append("#satisfying #kids #sensory" if kids else "#satisfying #oddlysatisfying #relaxing")
    return clean_text("\n\n".join(parts), multiline=True)


def _compilation_tags(items: list[tuple[SceneSpec, dict]], kids: bool) -> list[str]:
    tags = ["satisfying compilation", "compilation"]
    for spec, _ in items:
        tags += TEMPLATE_TAGS.get(spec.template, [])[:2]
    tags += (KIDS_TAGS + ["kids videos", "learn colors"]) if kids else GENERAL_TAGS
    return fit_tags(tags)


def package_compilation(
    items: list[tuple[SceneSpec, dict]],
    chapters: list[tuple[float, str]],
    cfg: ChannelConfig,
    week_label: str,
    *,
    llm: LLM | None,
) -> Packaging:
    """Landscape weekly compilation packaging. ``week_label`` is e.g. "Dec 1" or "Week of Dec 1".

    The chapter list is always written by code, from ``chapters`` (start seconds, label).
    """
    base = deterministic_compilation(items, chapters, cfg, week_label)
    if llm is None:
        return base
    try:
        out = llm.structured(
            prompts.packaging_system_prompt(cfg),
            prompts.packaging_compilation_user_prompt(items, _week_phrase(week_label), draft=base),
            CompilationPackagingOut,
            purpose="packaging_compilation",
        )
    except (LLMError, ValidationError, ValueError) as e:
        log.warning("packaging_compilation LLM failed, using deterministic packaging: %s", e)
        return base
    colors = sorted({n for spec, _ in items for n in spec.palette.color_names})
    numbers = {len(items), 3, 10} | numbers_in(week_label)
    for spec, outcome in items:
        numbers |= _allowed_numbers(spec, outcome)
    rejected: list[str] = []
    titles = _valid_titles(out.title_options, colors, numbers, rejected)
    intro = _valid_body(out.intro, colors, numbers, rejected)
    llm_tags = _honest_tags(list(out.tags), colors, numbers, rejected)
    if intro is not None and _HASHTAG_RE.search(intro):
        intro = None  # hashtags are added by code
        rejected.append("intro: hashtags")
    if rejected:
        log.info("packaging_compilation rejected LLM proposals: %s", "; ".join(rejected[:5]))
    options = _merge_titles(titles, base.title_options)
    description = _compilation_description(intro, chapters, cfg.made_for_kids) if intro else base.description
    return Packaging(
        title=options[0],
        title_options=options,
        description=description,
        tags=fit_tags(llm_tags + base.tags),
    )
