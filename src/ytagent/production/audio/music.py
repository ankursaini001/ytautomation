"""Original, generative background music beds.

Each bed is a seeded 8-bar loop in the scene's key (chords chosen to fit the melody/scale mode), rendered with note
tails wrapped around the loop end so it repeats seamlessly, then tiled to the video length with gentle fades.
Everything here is composed by code at render time (common chord progressions are not copyrightable), so there is
nothing to license. Beds are quiet: the mixer sets their level from ``AudioSpec.bed_gain_db``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ytagent.production.audio.dsp import block_rms, db_to_amp, pan_gains, stable_seed, truncate
from ytagent.production.audio.synth import pad_note, render_note

# (semitones above the key root, chord quality)
_MAJOR_PROGS = (
    ((0, "maj"), (7, "maj"), (9, "min"), (5, "maj")),  # I V vi IV
    ((0, "maj"), (5, "maj"), (7, "maj"), (5, "maj")),  # I IV V IV
    ((0, "maj"), (9, "min"), (5, "maj"), (7, "maj")),  # I vi IV V
    ((0, "maj"), (5, "maj"), (0, "maj"), (7, "maj")),  # I IV I V
)
_MINOR_PROGS = (
    ((0, "min"), (8, "maj"), (3, "maj"), (10, "maj")),  # i VI III VII
    ((0, "min"), (5, "min"), (8, "maj"), (10, "maj")),  # i iv VI VII
)
_HARMONIC_MINOR_PROGS = (
    ((0, "min"), (5, "min"), (7, "maj"), (0, "min")),  # i iv V i
    ((0, "min"), (8, "maj"), (5, "min"), (7, "maj")),  # i VI iv V
)
_QUALITY = {"maj": (0, 4, 7), "min": (0, 3, 7)}
_PENTA = {"major": (0, 2, 4, 7, 9), "minor": (0, 3, 5, 7, 10), "harmonic_minor": (0, 3, 5, 7, 10)}

BARS = 8  # loop length; each chord lasts two bars


class _Loop:
    """A stereo loop buffer whose notes wrap around the end (seamless when tiled)."""

    def __init__(self, seconds: float, sr: int) -> None:
        self.sr = sr
        self.buf = np.zeros((max(1, int(round(seconds * sr))), 2), np.float64)

    def add(self, t: float, mono: np.ndarray, gain: float, pan: float = 0.0) -> None:
        n = len(self.buf)
        gl, gr = pan_gains(pan)
        start = int(round(t * self.sr)) % n
        pos = 0
        while pos < len(mono):  # wrap the tail around to the loop start
            m = min(len(mono) - pos, n - start)
            seg = mono[pos:pos + m] * gain
            self.buf[start:start + m, 0] += seg * gl
            self.buf[start:start + m, 1] += seg * gr
            pos += m
            start = 0


@dataclass(frozen=True)
class Groove:
    """Everything a bed generator needs to know about the scene."""

    root: int  # key root placed around C3-B3 for chords
    chords: tuple[tuple[int, str], ...]  # four chords, two bars each
    mode: str
    bpm: float
    beats_per_bar: int
    rng: np.random.Generator

    @property
    def beat_s(self) -> float:
        return 60.0 / self.bpm

    def chord_notes(self, i: int, octave: int = 0) -> list[int]:
        off, q = self.chords[i]
        return [self.root + off + iv + 12 * octave for iv in _QUALITY[q]]

    def bar_chord(self, bar: int) -> int:
        return (bar // 2) % len(self.chords)


def _music_box_lullaby(g: Groove, loop: _Loop) -> None:
    patterns = ((0, 2, 1, 2, 3, 2), (0, 1, 2, 3, 2, 1), (0, 2, 3, 1, 2, 3))
    pat = patterns[int(g.rng.integers(len(patterns)))]
    eighth = g.beat_s / 2
    for bar in range(BARS):
        c = g.chord_notes(g.bar_chord(bar), 1)
        tones = [c[0], c[1], c[2], c[0] + 12]
        t0 = bar * g.beats_per_bar * g.beat_s
        for j, idx in enumerate(pat):
            loop.add(t0 + j * eighth, render_note("music_box", tones[idx] + 12, 0.35, loop.sr), 0.5 - 0.08 * (j % 2),
                     pan=0.3 * np.sin(j))
    _pads(g, loop, gain=0.25)


def _happy_ukulele(g: Groove, loop: _Loop) -> None:
    rhythms = ((0, 1, 1.5, 2.5, 3, 3.5), (0, 1, 2, 2.5, 3.5), (0, 0.5, 1.5, 2, 3))
    rhythm = rhythms[int(g.rng.integers(len(rhythms)))]
    for bar in range(BARS):
        c = g.chord_notes(g.bar_chord(bar), 1)
        strings = [c[2], c[0], c[1], c[0] + 12]  # re-entrant G-C-E-A style voicing
        t0 = bar * g.beats_per_bar * g.beat_s
        for j, beat in enumerate(rhythm):
            down = beat == int(beat)
            order = strings if down else strings[::-1]
            vel = 0.55 if down else 0.4
            for s, note in enumerate(order):
                loop.add(t0 + beat * g.beat_s + s * 0.012, render_note("ukulele", note, vel, loop.sr),
                         0.32 * (0.85 if j % 2 else 1.0), pan=-0.25 + 0.15 * s)
        bass = g.chord_notes(g.bar_chord(bar), -1)
        for beat, note in ((0, bass[0]), (2, bass[2] - 12)):
            loop.add(t0 + beat * g.beat_s, render_note("pluck", note, 0.5, loop.sr), 0.45)


def _pads(g: Groove, loop: _Loop, gain: float = 0.6) -> None:
    chord_s = 2 * g.beats_per_bar * g.beat_s
    n = int((chord_s + 0.9) * loop.sr)
    for i in range(len(g.chords)):
        for j, note in enumerate(g.chord_notes(i)):
            loop.add(i * chord_s, pad_note(note, n, loop.sr, j), gain / 3, pan=(j - 1) * 0.4)


def _soft_pads(g: Groove, loop: _Loop) -> None:
    _pads(g, loop)
    scale = _PENTA[g.mode]
    for b in range(BARS * g.beats_per_bar // 2):
        if g.rng.random() < 0.3:
            note = g.root + 24 + scale[int(g.rng.integers(len(scale)))]
            loop.add(b * 2 * g.beat_s, render_note("celesta", note, 0.3, loop.sr), 0.3,
                     pan=float(g.rng.uniform(-0.5, 0.5)))


def _playful_pizzicato(g: Groove, loop: _Loop) -> None:
    for bar in range(BARS):
        c = g.chord_notes(g.bar_chord(bar))
        t0 = bar * g.beats_per_bar * g.beat_s
        for beat in range(g.beats_per_bar):
            bass = c[0] - 12 if beat % 2 == 0 else c[2] - 12
            loop.add(t0 + beat * g.beat_s, truncate(render_note("pluck", bass, 0.5, loop.sr), 0.45, loop.sr), 0.5)
            up = c[(beat + bar) % 3] + 12
            loop.add(t0 + (beat + 0.5) * g.beat_s, truncate(render_note("pluck", up, 0.4, loop.sr), 0.32, loop.sr),
                     0.33, pan=0.35 if beat % 2 else -0.35)
    _pads(g, loop, gain=0.18)


def _dreamy_bells(g: Groove, loop: _Loop) -> None:
    _pads(g, loop, gain=0.35)
    scale = _PENTA[g.mode]
    for e in range(BARS * g.beats_per_bar * 2):
        if g.rng.random() < 0.3:
            note = g.root + 24 + scale[int(g.rng.integers(len(scale)))] + 12 * int(g.rng.random() < 0.3)
            inst = "glockenspiel" if g.rng.random() < 0.5 else "celesta"
            loop.add(e * g.beat_s / 2, render_note(inst, note, 0.3, loop.sr), 0.28, pan=float(g.rng.uniform(-0.6, 0.6)))


def _marimba_bounce(g: Groove, loop: _Loop) -> None:
    figures = ((0, 2, 1, 2), (0, 1, 2, 1), (0, 2, 0, 1))
    fig = figures[int(g.rng.integers(len(figures)))]
    for bar in range(BARS):
        c = g.chord_notes(g.bar_chord(bar))
        t0 = bar * g.beats_per_bar * g.beat_s
        for e in range(g.beats_per_bar * 2):
            note = c[fig[e % 4]] + (12 if e % 4 == 3 else 0)
            loop.add(t0 + e * g.beat_s / 2, render_note("marimba", note, 0.45, loop.sr), 0.4 if e % 2 == 0 else 0.3,
                     pan=-0.2 if e % 2 else 0.2)
        loop.add(t0, render_note("marimba", c[0] - 12, 0.5, loop.sr), 0.45)


@dataclass(frozen=True)
class MusicBed:
    key: str
    mood: str
    bpm: tuple[float, float]  # seeded tempo range
    beats_per_bar: int
    generator: Callable[[Groove, _Loop], None]


MUSIC_BEDS: dict[str, MusicBed] = {
    b.key: b
    for b in (
        MusicBed("music_box_lullaby", "sleepy music-box arpeggios over soft pads", (90.0, 96.0), 3,
                 _music_box_lullaby),
        MusicBed("happy_ukulele", "sunny strummed ukulele with a bouncy bass", (104.0, 115.0), 4, _happy_ukulele),
        MusicBed("soft_pads", "warm floating chords with the odd celesta twinkle (calmest)", (90.0, 96.0), 4,
                 _soft_pads),
        MusicBed("playful_pizzicato", "tiptoeing plucked strings, playful and light", (106.0, 115.0), 4,
                 _playful_pizzicato),
        MusicBed("dreamy_bells", "sparse glockenspiel and celesta over a soft pad", (92.0, 100.0), 4, _dreamy_bells),
        MusicBed("marimba_bounce", "gentle bouncing marimba pattern, cheerful", (98.0, 108.0), 4, _marimba_bounce),
    )
}

BED_FADE_IN_S = 1.5
BED_FADE_OUT_S = 2.0


def get_music_bed(key: str) -> MusicBed:
    try:
        return MUSIC_BEDS[key]
    except KeyError:
        raise ValueError(f"unknown music_bed {key!r}; choose one of {sorted(MUSIC_BEDS)}") from None


def render_music_bed(key: str, root_midi: int, duration_s: float, *, seed: int = 0, mode: str = "major",
                     sample_rate: int = 48_000, rms_db: float = -20.0) -> np.ndarray:
    """Stereo float32 ``(n, 2)`` bed of exactly ``round(duration_s * sample_rate)`` samples at ``rms_db`` RMS."""
    bed = get_music_bed(key)
    n = int(round(duration_s * sample_rate))
    if n <= 0:
        return np.zeros((0, 2), np.float32)
    rng = np.random.default_rng(stable_seed(key, seed, root_midi, mode))
    progs = {"major": _MAJOR_PROGS, "minor": _MINOR_PROGS, "harmonic_minor": _HARMONIC_MINOR_PROGS}[mode]
    bpm = float(rng.uniform(*bed.bpm))
    root = 48 + (root_midi - 48) % 12  # chords around C3-B3, whatever register the hits use
    groove = Groove(root, progs[int(rng.integers(len(progs)))], mode, bpm, bed.beats_per_bar, rng)
    loop = _Loop(BARS * bed.beats_per_bar * groove.beat_s, sample_rate)
    bed.generator(groove, loop)
    reps = -(-n // len(loop.buf))
    out = np.tile(loop.buf, (reps, 1))[:n]
    rms = block_rms(loop.buf, 4800)
    level = float(np.sqrt(np.mean(rms ** 2))) if len(rms) else 0.0
    if level > 1e-9:
        out *= db_to_amp(rms_db) / level
    fi = min(n, int(BED_FADE_IN_S * sample_rate))
    fo = min(n - fi, int(BED_FADE_OUT_S * sample_rate))
    out[:fi] *= (np.sin(np.linspace(0, np.pi / 2, fi)) ** 2)[:, None]
    if fo > 0:
        out[n - fo:] *= (np.cos(np.linspace(0, np.pi / 2, fo)) ** 2)[:, None]
    return out.astype(np.float32)
