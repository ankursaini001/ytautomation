"""What a video *is*: a fully specified, deterministic scene.

A :class:`SceneSpec` plus a :class:`RenderTarget` is everything needed to render a video. The same spec renders
the same scene (same physics, same outcome, same sounds) at any resolution, aspect ratio or frame rate, which is
how the weekly landscape compilation re-renders the week's vertical Shorts at 16:9.
"""

from __future__ import annotations

import enum
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class Aspect(enum.StrEnum):
    PORTRAIT = "portrait"  # 9:16 Shorts
    LANDSCAPE = "landscape"  # 16:9 long-form


@dataclass(frozen=True)
class RenderTarget:
    width: int
    height: int
    fps: int = 60

    @property
    def aspect(self) -> Aspect:
        return Aspect.PORTRAIT if self.height >= self.width else Aspect.LANDSCAPE

    @property
    def dt(self) -> float:
        return 1.0 / self.fps

    def frames_for(self, duration_s: float) -> int:
        return max(1, round(duration_s * self.fps))

    @classmethod
    def short(cls, fps: int = 60) -> RenderTarget:
        return cls(1080, 1920, fps)

    @classmethod
    def landscape(cls, fps: int = 60) -> RenderTarget:
        return cls(1920, 1080, fps)

    @classmethod
    def preview(cls, aspect: Aspect = Aspect.PORTRAIT, fps: int = 30, scale: float = 0.25) -> RenderTarget:
        """Small, fast target for tests and quick looks (270x480 at the default scale)."""
        w, h = (1080, 1920) if aspect == Aspect.PORTRAIT else (1920, 1080)
        # even dimensions: yuv420p needs them
        return cls(max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2), fps)


_HEX = r"^#[0-9A-Fa-f]{6}$"


class Palette(BaseModel):
    """Colours for one video. ``color_names`` are spoken / written for kids ("red", "sky blue")."""

    name: str
    background: list[str] = Field(min_length=1, max_length=3)  # top -> bottom gradient stops
    colors: list[str] = Field(min_length=2)  # object colours
    color_names: list[str] = Field(min_length=2)  # same length as colors
    accent: str = "#FFFFFF"  # rings, walls, outlines
    text: str = "#FFFFFF"

    @field_validator("background", "colors")
    @classmethod
    def _hex_list(cls, v: list[str]) -> list[str]:
        import re

        for c in v:
            if not re.match(_HEX, c):
                raise ValueError(f"colour {c!r} must be #RRGGBB")
        return v

    @field_validator("color_names")
    @classmethod
    def _names_match(cls, v: list[str], info) -> list[str]:
        colors = info.data.get("colors")
        if colors is not None and len(colors) != len(v):
            raise ValueError("color_names must have one name per colour")
        return v


class AudioSpec(BaseModel):
    """How the physics sounds. Templates emit timed events; the audio renderer turns them into sound."""

    instrument: str = "marimba"  # see ytagent.production.audio.INSTRUMENTS
    scale: str = "major_pentatonic"  # used when no melody: every note stays consonant
    root_midi: int = Field(60, ge=36, le=84)
    melody: str | None = None  # public-domain melody key (ytagent.production.audio.MELODIES); notes advance per hit
    music_bed: str | None = None  # background music style key; None = physics sounds only
    bed_gain_db: float = Field(-20.0, le=-6.0)  # music bed level relative to the physics sounds
    sfx_set: str = "soft"  # "soft" for kids: no harsh or startling sounds


class HookSpec(BaseModel):
    """On-screen question shown from the first second. The answer must come from the simulation itself."""

    question: str = Field(max_length=70)  # e.g. "Which colour escapes first?"
    answer_kind: Literal["winner_color", "final_count", "duration", "none"] = "none"
    reveal_answer: bool = True  # show/say the answer at the end ("Blue wins!")


class LearningSpec(BaseModel):
    """Kids learning layer (scope Module 8): counting and colour/shape names, on screen and spoken if a voice exists."""

    count_aloud: bool = False  # say the count at milestones ("one, two, four, eight ...")
    name_colors: bool = False  # say / show colour names when they matter ("Red!")
    show_counter: bool = True  # on-screen counter where the template has something to count


class SceneSpec(BaseModel):
    template: str
    seed: int = Field(ge=0)
    duration_s: float = Field(ge=0.5, le=1800.0)
    params: dict[str, Any] = Field(default_factory=dict)  # validated by the template's params_model
    palette: Palette
    audio: AudioSpec = Field(default_factory=AudioSpec)
    hook: HookSpec | None = None
    learning: LearningSpec = Field(default_factory=LearningSpec)
    series: str = ""  # "Ball Escape"
    episode: int | None = None  # "Ball Escape #12"

    def stable_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


def fingerprint(spec: SceneSpec, variation_key: tuple) -> str:
    """Hash of what a *viewer* would notice: template, palette, the template's coarse variation key, the hook.

    Two specs that differ only in seed share a fingerprint on purpose: the scope requires every video to differ
    in a way a viewer would notice, not only in a new random seed.
    """
    hook = (spec.hook.question.strip().lower() if spec.hook else "")
    payload = json.dumps(
        [spec.template, spec.palette.name, sorted(spec.palette.colors), list(variation_key), hook],
        sort_keys=True, default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:32]
