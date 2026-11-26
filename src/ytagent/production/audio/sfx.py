"""Gentle sound effects for 3-10 year olds: bubbly pops, soft boings, ASMR crunches and squishes.

Every effect is synthesised (no samples, no licences) and pre-rendered in a few seeded variations with small
pitch/time differences so repeats do not sound robotic. Each prototype is normalised to the same onset loudness; the set's per-kind gain
keeps everything well below the melodic notes. Nothing is sharp, loud or startling: highs are rolled off, attacks
are a few milliseconds long and low thuds are short and soft.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ytagent.production.audio.dsp import (
    attack_ramp,
    band,
    fade_tail,
    fft_filter,
    midi_hz,
    normalize_onset,
    normalize_peak,
    pitch_shift,
    shaped_noise,
    soft_highs,
    stable_seed,
    times,
    truncate,
)
from ytagent.production.audio.synth import render_note
from ytagent.production.base import (
    BOING,
    CHIME,
    CLICK,
    CRUNCH,
    POP,
    SPARKLE,
    SPLAT,
    SQUISH,
    THUD,
    WHOOSH,
)

Generator = Callable[[np.random.Generator, int, int | None], np.ndarray]  # (rng, sr, pitch) -> mono


def _sine_sweep(f: np.ndarray, sr: int) -> np.ndarray:
    return np.sin(2 * np.pi * np.cumsum(f) / sr)


def _pop(rng: np.random.Generator, sr: int, pitch: int | None) -> np.ndarray:
    """Bubble pop: a short sine whose pitch rises as the bubble closes, plus a tiny soft tick."""
    dur = rng.uniform(0.07, 0.1)
    n = int(dur * sr)
    t = times(n, sr)
    f0 = midi_hz(pitch) if pitch is not None else rng.uniform(520.0, 820.0)
    f = f0 * (1.0 + rng.uniform(0.9, 1.4) * t / dur)
    body = _sine_sweep(f, sr) * np.exp(-t / rng.uniform(0.018, 0.026))
    k = int(0.004 * sr)
    tick = rng.standard_normal(k) * np.exp(-times(k, sr) / 0.0008)
    body[:k] += 0.12 * normalize_peak(fft_filter(tick, sr, lambda fr: band(fr, 2500.0, 0.8)))
    return fade_tail(body * attack_ramp(n, sr, 0.0015), 0.3)


def _boing(rng: np.random.Generator, sr: int, pitch: int | None) -> np.ndarray:
    """Soft cartoon spring: settles from slightly above pitch with a fading wobble."""
    n = int(rng.uniform(0.3, 0.4) * sr)
    t = times(n, sr)
    f0 = midi_hz(pitch) if pitch is not None else rng.uniform(190.0, 260.0)
    wobble = 0.07 * np.sin(2 * np.pi * rng.uniform(10.0, 13.0) * t) * np.exp(-t / 0.14)
    f = f0 * (1.0 + 0.5 * np.exp(-t / 0.035) + wobble)
    x = _sine_sweep(f, sr) + 0.2 * _sine_sweep(2 * f, sr)
    return x * np.exp(-t / 0.11) * attack_ramp(n, sr, 0.004)


def _click(rng: np.random.Generator, sr: int, pitch: int | None) -> np.ndarray:
    """Tiny wooden tick."""
    n = int(0.03 * sr)
    t = times(n, sr)
    f0 = midi_hz(pitch) if pitch is not None else rng.uniform(1500.0, 1900.0)
    tone = np.sin(2 * np.pi * f0 * t) * np.exp(-t / 0.004)
    noise = fft_filter(rng.standard_normal(n), sr, lambda fr: band(fr, 2200.0, 0.6)) * np.exp(-t / 0.0025)
    return (0.7 * tone + 0.3 * normalize_peak(noise)) * attack_ramp(n, sr, 0.0005)


def _crunch(rng: np.random.Generator, sr: int, pitch: int | None) -> np.ndarray:
    """Kinetic-sand cut: many tiny soft grains of filtered noise (ASMR texture, never harsh)."""
    dur = rng.uniform(0.22, 0.34)
    n = int(dur * sr)
    out = np.zeros(n + int(0.01 * sr))
    grains = int(rng.integers(70, 110))
    starts = np.sort(rng.beta(1.2, 2.0, grains) * dur)
    for s in starts:
        g = int(rng.uniform(0.003, 0.008) * sr)
        i = int(s * sr)
        amp = rng.uniform(0.4, 1.0) * (1.0 - 0.6 * s / dur)
        out[i:i + g] += amp * rng.standard_normal(g) * np.hanning(g)
    center = rng.uniform(1300.0, 2200.0) * (2 ** ((pitch - 72) / 12) if pitch is not None else 1.0)
    out = fft_filter(out, sr, lambda fr: band(fr, center, 1.1) * soft_highs(fr, 4500.0))
    return out[:n] * attack_ramp(n, sr, 0.002)


def _squish(rng: np.random.Generator, sr: int, pitch: int | None) -> np.ndarray:
    """Slime / squishy press: a soft resonance sliding down through warm noise, with a few little bubbles."""
    dur = rng.uniform(0.32, 0.45)
    n = int(dur * sr)
    hi, lo = rng.uniform(800.0, 1100.0), rng.uniform(260.0, 360.0)

    def shape(t, f):
        c = lo + (hi - lo) * np.exp(-np.maximum(t, 0) / (dur * 0.35))
        return band(f, c, 0.45) * soft_highs(f, 2500.0)

    x = normalize_peak(shaped_noise(rng, n, sr, shape))
    t = times(n, sr)
    x *= np.sin(np.pi * np.minimum(1.0, t / dur)) ** 0.7
    for _ in range(int(rng.integers(2, 4))):
        b = _pop(rng, sr, int(rng.integers(55, 63)))
        i = int(rng.uniform(0.1, 0.7) * (n - len(b)))
        x[i:i + len(b)] += 0.35 * b
    if pitch is not None:
        x = pitch_shift(x, 2 ** ((pitch - 60) / 12))
    return x


def _splat(rng: np.random.Generator, sr: int, pitch: int | None) -> np.ndarray:
    """Soft landing of slime or sand: a cushioned low thump, a puff of dark noise and two tiny droplets."""
    n = int(rng.uniform(0.22, 0.3) * sr)
    t = times(n, sr)
    f0 = rng.uniform(110.0, 140.0)
    thump = _sine_sweep(f0 * (1.0 + 0.5 * np.exp(-t / 0.02)), sr) * np.exp(-t / 0.05)
    puff = fft_filter(rng.standard_normal(n), sr, lambda fr: soft_highs(fr, 1200.0, 2)) * np.exp(-t / 0.04)
    x = thump + 0.5 * normalize_peak(puff)
    for _ in range(2):
        d = _pop(rng, sr, int(rng.integers(74, 82)))
        i = int(rng.uniform(0.04, 0.12) * sr)
        x[i:i + len(d)] += 0.18 * d[:max(0, n - i)]
    if pitch is not None:
        x = pitch_shift(x, 2 ** ((pitch - 48) / 12))
    return x * attack_ramp(len(x), sr, 0.003)


def _whoosh(rng: np.random.Generator, sr: int, pitch: int | None) -> np.ndarray:
    """Airy sweep: band-passed noise gliding up then settling, swelling in and out (used for the 'blast')."""
    dur = rng.uniform(0.6, 0.9)
    n = int(dur * sr)
    peak_at = rng.uniform(0.45, 0.6)
    lo, hi = rng.uniform(280.0, 380.0), rng.uniform(1500.0, 2100.0)

    def shape(t, f):
        u = np.clip(t / dur, 0.0, 1.0)
        c = lo + (hi - lo) * np.sin(np.pi * np.minimum(1.0, u / (2 * peak_at))) ** 2
        return band(f, c, 0.7) * soft_highs(f, 4000.0)

    x = normalize_peak(shaped_noise(rng, n, sr, shape))
    u = times(n, sr) / dur
    env = np.where(u < peak_at, np.sin(np.pi / 2 * u / peak_at) ** 2,
                   np.cos(np.pi / 2 * np.minimum(1.0, (u - peak_at) / (1 - peak_at))) ** 2)
    if pitch is not None:
        x = pitch_shift(x, 2 ** ((pitch - 60) / 12))
        env = pitch_shift(env, 2 ** ((pitch - 60) / 12))
    return x * env


def _sparkle(rng: np.random.Generator, sr: int, pitch: int | None) -> np.ndarray:
    """Rising twinkles on the key's pentatonic notes (celebration, reveal, milestone)."""
    root = pitch if pitch is not None else 84
    steps = (0, 2, 4, 7, 9, 12, 14, 16, 19)
    count = int(rng.integers(5, 8))
    gaps = rng.uniform(0.045, 0.07, count)
    starts = np.concatenate([[0.0], np.cumsum(gaps[:-1])])
    first = int(rng.integers(0, 3))
    n = int((starts[-1] + 0.6) * sr)
    out = np.zeros(n)
    for j, s in enumerate(starts):
        note = truncate(render_note("glockenspiel", root + steps[min(len(steps) - 1, first + j)], 0.4, sr), 0.6, sr,
                        0.2)
        i = int(s * sr)
        out[i:i + len(note)] += (0.9 - 0.06 * j) * note[: n - i]
    return fade_tail(out, 0.3)


def _chime(rng: np.random.Generator, sr: int, pitch: int | None) -> np.ndarray:
    """Soft bell chord, gently arpeggiated (ring break, level complete)."""
    root = pitch if pitch is not None else 79
    n = int(1.8 * sr)
    out = np.zeros(n)
    for j, iv in enumerate((0, 4, 7, 12)):
        note = render_note("soft_bell", root + iv, 0.5, sr)
        i = int((j * rng.uniform(0.025, 0.04)) * sr)
        m = min(len(note), n - i)
        out[i:i + m] += (1.0 - 0.15 * j) * note[:m]
    return fade_tail(out, 0.25)


def _thud(rng: np.random.Generator, sr: int, pitch: int | None) -> np.ndarray:
    """Soft low bump, never loud: a short sine that drops in pitch, with a hint of 2nd harmonic for small speakers."""
    n = int(rng.uniform(0.18, 0.24) * sr)
    t = times(n, sr)
    f0 = midi_hz(pitch) if pitch is not None else rng.uniform(75.0, 95.0)
    f = f0 * (1.0 + 0.35 * np.exp(-t / 0.03))
    x = (_sine_sweep(f, sr) + 0.35 * _sine_sweep(2 * f, sr)) * np.exp(-t / 0.06)
    k = int(0.02 * sr)
    x[:k] += 0.15 * normalize_peak(fft_filter(rng.standard_normal(k), sr, lambda fr: soft_highs(fr, 400.0, 2)))
    return x * attack_ramp(n, sr, 0.004)


@dataclass(frozen=True)
class SfxKind:
    generator: Generator
    gain_db: float  # level relative to a melodic NOTE at the same velocity
    variations: int = 6
    tonal: bool = False  # pitch=None plays in the scene's key (chime, sparkle)


@dataclass(frozen=True)
class SfxSet:
    key: str
    description: str
    kinds: dict[str, SfxKind]


SFX_SETS: dict[str, SfxSet] = {
    "soft": SfxSet(
        "soft",
        "gentle, rounded effects for young kids: bubbly pops, soft boings, ASMR sand crunches and slime squishes",
        {
            POP: SfxKind(_pop, -5.0),
            BOING: SfxKind(_boing, -8.0),
            CLICK: SfxKind(_click, -16.0),
            CRUNCH: SfxKind(_crunch, -5.0),
            SQUISH: SfxKind(_squish, -7.0),
            SPLAT: SfxKind(_splat, -9.0),
            WHOOSH: SfxKind(_whoosh, -10.0, 4),
            SPARKLE: SfxKind(_sparkle, -6.0, 4, tonal=True),
            CHIME: SfxKind(_chime, -5.0, 3, tonal=True),
            THUD: SfxKind(_thud, -9.0),
        },
    ),
}


def get_sfx_set(key: str) -> SfxSet:
    try:
        return SFX_SETS[key]
    except KeyError:
        raise ValueError(f"unknown sfx_set {key!r}; choose one of {sorted(SFX_SETS)}") from None


@lru_cache(maxsize=512)
def render_sfx(set_key: str, kind: str, variant: int, pitch: int | None, sr: int = 48_000) -> np.ndarray:
    """One prototype (mono, onset RMS -12 dBFS), cached and read-only. ``variant`` picks a seeded variation."""
    spec = get_sfx_set(set_key).kinds[kind]
    rng = np.random.default_rng(stable_seed(set_key, kind, variant % spec.variations))
    x = spec.generator(rng, sr, pitch)
    x = fade_tail(normalize_onset(np.nan_to_num(x), sr), 0.1).astype(np.float32)
    x.flags.writeable = False
    return x
