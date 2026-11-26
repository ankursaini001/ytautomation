"""Result types passed between production modules (audio, assembly, QA, planning, packaging, pipeline).

Defined here, ahead of the modules that produce them, so each module can be built and tested on its own.
"""

from __future__ import annotations

import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ytagent.production.base import RenderResult
    from ytagent.production.frames import FrameProbe
    from ytagent.production.spec import RenderTarget, SceneSpec


# ---------------------------------------------------------------- audio
@dataclass
class AudioTrack:
    samples: np.ndarray  # float32, shape (n, 2), range -1..1
    sample_rate: int = 48_000

    def __post_init__(self) -> None:
        s = np.asarray(self.samples, dtype=np.float32)
        if s.ndim == 1:
            s = np.stack([s, s], axis=1)
        if s.ndim != 2 or s.shape[1] != 2:
            raise ValueError(f"AudioTrack samples must be (n, 2); got {s.shape}")
        self.samples = s

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate

    @classmethod
    def silence(cls, duration_s: float, sample_rate: int = 48_000) -> AudioTrack:
        return cls(np.zeros((max(0, round(duration_s * sample_rate)), 2), np.float32), sample_rate)

    def write_wav(self, path: str | Path) -> Path:
        """16-bit PCM stereo WAV (clipped to -1..1)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pcm = (np.clip(self.samples, -1.0, 1.0) * 32767.0).round().astype("<i2")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(pcm.tobytes())
        return path

    @classmethod
    def read_wav(cls, path: str | Path) -> AudioTrack:
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2:
                raise ValueError("only 16-bit PCM WAV is supported")
            ch, sr, n = w.getnchannels(), w.getframerate(), w.getnframes()
            data = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32767.0
        data = data.reshape(-1, ch)
        if ch == 1:
            data = np.repeat(data, 2, axis=1)
        return cls(data[:, :2], sr)


# ---------------------------------------------------------------- media / render
@dataclass
class MediaInfo:
    duration_s: float
    width: int
    height: int
    fps: float
    has_audio: bool
    video_codec: str = ""
    audio_codec: str = ""
    audio_sample_rate: int | None = None


@dataclass
class Loudness:
    integrated_lufs: float
    true_peak_dbtp: float
    lra: float | None = None
    max_momentary_lufs: float | None = None
    max_short_term_lufs: float | None = None


@dataclass
class RenderedScene:
    """A finished render of one SceneSpec at one RenderTarget."""

    spec: SceneSpec
    target: RenderTarget
    video_path: Path  # final MP4 with audio (loudness-normalised)
    silent_video_path: Path | None
    audio_path: Path | None  # the mixed WAV before normalisation
    result: RenderResult
    probe: FrameProbe
    audio: AudioTrack | None
    render_seconds: float
    keyframe_paths: list[Path] = field(default_factory=list)  # full-resolution PNGs (review, thumbnails)
    media: MediaInfo | None = None
    loudness: Loudness | None = None


@dataclass
class QAFinding:
    code: str  # e.g. "flashing", "frozen_frames", "silence", "loudness", "glitch", "duration"
    severity: str  # "error" fails QA, "warning" is shown to the reviewer
    message: str
    t: float | None = None  # where in the video, seconds


@dataclass
class QAReport:
    passed: bool
    findings: list[QAFinding] = field(default_factory=list)
    measures: dict[str, Any] = field(default_factory=dict)  # loudness, max flashes/s, longest frozen stretch ...

    @property
    def errors(self) -> list[QAFinding]:
        return [f for f in self.findings if f.severity == "error"]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "findings": [asdict(f) for f in self.findings], "measures": self.measures}


@dataclass
class CompilationResult:
    video_path: Path
    duration_s: float
    chapters: list[tuple[float, str]]  # (start seconds, label); first at 0.0
    segments: list[Path]  # per-scene segment files (only kept with build_compilation(keep_segments=True))
    keyframe_paths: list[Path]
    probe: FrameProbe | None
    render_seconds: float
    media: MediaInfo | None = None
    loudness: Loudness | None = None
    # per scene, in order: the re-render's glitches and outcome (empty / None for a pillarboxed original Short,
    # which already passed QA as it is)
    scene_glitches: list[list[str]] = field(default_factory=list)
    scene_outcomes: list[dict[str, Any] | None] = field(default_factory=list)


# ---------------------------------------------------------------- planning / packaging
@dataclass
class PlannedShort:
    spec: SceneSpec
    slot_index: int
    rationale: str = ""
    hints: dict[str, Any] = field(default_factory=dict)  # planner/LLM choices, bandit weights (stored on the item)


@dataclass
class Packaging:
    title: str
    title_options: list[str]
    description: str
    tags: list[str]


@dataclass
class TrendSignals:
    """What is working in the niche right now (public data only; videos are never downloaded)."""

    template_scores: dict[str, float] = field(default_factory=dict)  # template key -> relative popularity
    top_words: list[str] = field(default_factory=list)
    colors: list[str] = field(default_factory=list)  # colour words that appear in top titles
    example_titles: list[str] = field(default_factory=list)
    median_views: float | None = None
    fetched_at: str | None = None
    errors: list[str] = field(default_factory=list)


@dataclass
class ProductionOutcome:
    item_id: int | None
    video_id: int | None
    status: str  # ProductionStatus value or "skipped"
    message: str = ""
    path: Path | None = None
