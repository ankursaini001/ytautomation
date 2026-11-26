"""Template interface, audio events and render results.

A *template* is one parameterised format (scope Module 8: "one parameterised script per format"), e.g. multiplying
balls in a circle jar. It simulates in **world units** that do not depend on the render target, draws each frame
through a :class:`~ytagent.production.frames.FrameSink`, and returns timed :class:`AudioEvent` s so the sound is
generated from the physics and stays perfectly in sync.

Rules every template follows (QA and the landscape compilation depend on them):

1. **Deterministic.** All randomness comes from ``random.Random(spec.seed)`` / ``numpy.random.default_rng(spec.seed)``.
   No wall clock, no global RNG, no dict-order or set-order dependence in the simulation.
2. **Target-independent simulation.** The physics runs at a fixed step (``PHYSICS_HZ``) in world coordinates; the
   frame rate only decides which states are drawn. The same spec at 1080x1920@60 and 1920x1080@30 has the same
   outcome, the same event times and the same chapter markers. Only the camera/layout differ.
3. **Honest outcome.** Whatever the hook asks ("Which colour escapes first?") is answered by ``RenderResult.outcome``
   from the simulation itself. Titles and the spoken answer are written from it, never guessed.
4. **Kid-safe by construction.** No full-screen flashes (at most 3 flashes per second anywhere, never saturated red
   flashes), no startling sounds, calm pacing. A "blast" is a burst of particles and a soft whoosh/sparkle, not a
   white flash or a bang.
5. **Glitch accounting.** Objects that leave the arena when they should not, tunnelling, NaN positions and similar
   are counted in ``RenderResult.glitches``. QA rejects the render if any occur.

Outcome conventions (``RenderResult.outcome``; packaging, the spoken answer and QA read these keys):
``answer_text`` (on-screen answer, "Blue wins!"), ``answer_say`` (spoken words, numbers spelled out in US English),
``answer_kind`` (the hook kind actually answered), ``winner_color`` (palette color *name* that answers the
question) with ``winner_color_hex``, ``final_count`` (int) and ``duration_s`` (float, for the duration hook).
Templates include whichever their ``hook_kinds`` can answer, plus template-specific extras.

Optional members the planner uses when present (not part of the protocol check):
``min_duration_s: ClassVar[float]`` (shortest video the template finishes honestly; the planner skips the
template on channels whose longest Short is shorter), ``light_background_ok: ClassVar[bool]`` (may use light palettes),
``supports_hook(params, kind, palette) -> bool`` (can these params answer that hook kind truthfully) and
``hook_examples: ClassVar[dict[str, tuple[str, ...]]]`` (honest example questions per answer kind).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

from pydantic import BaseModel

if TYPE_CHECKING:
    from ytagent.production.frames import FrameSink
    from ytagent.production.spec import RenderTarget, SceneSpec

PHYSICS_HZ = 240  # fixed simulation step; frame rate independent

# ---------------------------------------------------------------- audio events
# Kinds the audio renderer understands. Templates may only emit these.
NOTE = "note"  # melodic hit: pitch None = next note of the melody/scale (assigned by the audio renderer)
POP = "pop"  # bubble pop
BOING = "boing"  # soft bounce
CLICK = "click"  # tiny tick (ring gap, counter)
CRUNCH = "crunch"  # kinetic sand cut / crumble (soft ASMR texture, not harsh)
SQUISH = "squish"  # slime / squishy press
SPLAT = "splat"  # soft landing of slime / sand
WHOOSH = "whoosh"  # movement, release, the "blast"
SPARKLE = "sparkle"  # celebration, reveal, milestone
CHIME = "chime"  # ring break, level complete
THUD = "thud"  # soft low impact (never loud)
VOICE = "voice"  # spoken line: data={"say": "eight"}; skipped silently when no voice is installed

EVENT_KINDS = frozenset({NOTE, POP, BOING, CLICK, CRUNCH, SQUISH, SPLAT, WHOOSH, SPARKLE, CHIME, THUD, VOICE})


@dataclass
class AudioEvent:
    t: float  # seconds from the start of the video
    kind: str  # one of EVENT_KINDS
    velocity: float = 0.7  # 0..1 loudness/intensity
    pan: float = 0.0  # -1 (left) .. 1 (right), e.g. from the x position
    pitch: int | None = None  # MIDI note; None lets the renderer pick (melody / scale / kind default)
    data: dict[str, Any] = field(default_factory=dict)  # VOICE: {"say": text}; anything else template-specific

    def __post_init__(self) -> None:
        if self.kind not in EVENT_KINDS:
            raise ValueError(f"unknown audio event kind {self.kind!r}")
        self.velocity = min(1.0, max(0.0, float(self.velocity)))
        self.pan = min(1.0, max(-1.0, float(self.pan)))


# ---------------------------------------------------------------- render result
@dataclass
class RenderResult:
    frames: int
    duration_s: float
    events: list[AudioEvent] = field(default_factory=list)
    # What happened, for honest titles / the spoken answer, e.g. {"winner_color": "blue", "final_count": 512}.
    outcome: dict[str, Any] = field(default_factory=dict)
    # Numbers for QA and the log: max_objects, physics_steps, sim_seconds, draw_seconds ...
    stats: dict[str, Any] = field(default_factory=dict)
    glitches: list[str] = field(default_factory=list)  # any entry fails QA
    chapters: list[tuple[float, str]] = field(default_factory=list)  # optional in-video markers


# ---------------------------------------------------------------- template protocol
@runtime_checkable
class Template(Protocol):
    key: ClassVar[str]  # "ball_multiply"
    title: ClassVar[str]  # "Multiplying balls in a circle jar"
    # One paragraph for the planner LLM: what happens on screen, which params change what a viewer sees,
    # and which hook questions this template can answer truthfully.
    description: ClassVar[str]
    params_model: ClassVar[type[BaseModel]]
    kid_safe: ClassVar[bool]  # allowed on a Made for Kids channel
    default_series: ClassVar[str]  # "Ball Multiply"
    hook_kinds: ClassVar[tuple[str, ...]]  # subset of HookSpec.answer_kind values this template can answer
    countable: ClassVar[bool]  # has something to count (on-screen counter / counting aloud)

    def sample_params(self, rng: random.Random, hints: dict[str, Any] | None = None) -> BaseModel:
        """Valid random params. ``hints`` (from the planner) override sampled values where valid."""

    def variation_key(self, params: BaseModel) -> tuple:
        """Coarse, viewer-noticeable variation (e.g. (ring_count, gap_style, ball_count_bucket)).

        Used for the near-duplicate fingerprint: two videos with the same key, palette and hook look the same to a
        viewer even if their seeds differ.
        """

    def render(self, spec: SceneSpec, target: RenderTarget, out: FrameSink) -> RenderResult:
        """Simulate ``spec.duration_s`` seconds, draw ``target.frames_for(duration)`` frames into ``out``."""


class TemplateError(RuntimeError):
    pass


def validate_params(template: Template, params: dict[str, Any]) -> BaseModel:
    """Parse a spec's params with the template's model (raises pydantic.ValidationError)."""
    return template.params_model.model_validate(params)
