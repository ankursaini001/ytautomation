"""Warm, kid-friendly synthesised instruments.

Mallet and bell instruments are modal: a few sine partials, each with its own exponential decay, a short raised-cosine
attack and a gentle high-frequency roll-off. Plucked strings use Karplus-Strong (exactly tuned by running the loop at
an internal rate and resampling). One note per (instrument, pitch, velocity layer, sample rate) is rendered once and
cached, so a video with thousands of hits costs only array additions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ytagent.production.audio.dsp import (
    attack_ramp,
    fade_tail,
    fft_filter,
    midi_hz,
    normalize_onset,
    normalize_peak,
    soft_highs,
    stable_seed,
    times,
)

VELOCITY_LAYERS = 4  # brightness layers; loudness is a continuous gain on top


@dataclass(frozen=True)
class Partial:
    ratio: float  # frequency / fundamental
    amp: float
    decay_s: float  # e-folding time at middle C; higher notes decay a little faster
    bright: bool = False  # upper partial: scaled by the velocity layer


@dataclass(frozen=True)
class Instrument:
    key: str
    label: str
    mood: str
    lo: int  # comfortable MIDI range; notes outside are moved by octaves into it
    hi: int
    kind: str = "modal"  # "modal" | "pluck"
    partials: tuple[Partial, ...] = ()
    attack_s: float = 0.003
    max_len_s: float = 1.6
    mallet: float = 0.0  # level of a soft, low-passed mallet thump
    corner_hz: float = 6000.0  # roll-off corner (warmth)
    pluck_decay_s: float = 1.2
    pluck_brightness: float = 0.5  # 0 dark .. 1 bright excitation
    pick_pos: float = 0.25
    shimmer_hz: float = 0.0  # slow beating of a detuned twin of the fundamental (bells)

    def octave_shift(self, pitches: list[int]) -> int:
        """Whole-octave shift that fits a melody into this range best (keeps its contour intact)."""
        if not pitches:
            return 0
        return min(range(-36, 37, 12),
                   key=lambda k: (sum(not self.lo <= p + k <= self.hi for p in pitches), abs(k)))

    def fold(self, midi: int) -> int:
        """Move a pitch by whole octaves into this instrument's range."""
        while midi < self.lo:
            midi += 12
        while midi > self.hi:
            midi -= 12
        return midi


def _p(*rows: tuple) -> tuple[Partial, ...]:
    return tuple(Partial(*r) for r in rows)


INSTRUMENTS: dict[str, Instrument] = {
    i.key: i
    for i in (
        Instrument("marimba", "Marimba", "warm, woody, round", 45, 86,
                   partials=_p((1.0, 1.0, 0.55), (3.99, 0.22, 0.09, True), (9.9, 0.05, 0.03, True)),
                   attack_s=0.002, max_len_s=1.3, mallet=0.08, corner_hz=5000.0),
        Instrument("xylophone", "Xylophone", "bright, short, playful", 60, 91,
                   partials=_p((1.0, 1.0, 0.28), (3.0, 0.3, 0.1, True), (6.1, 0.08, 0.04, True)),
                   attack_s=0.0015, max_len_s=0.9, mallet=0.1, corner_hz=6000.0),
        Instrument("kalimba", "Kalimba", "soft thumb-piano plink", 55, 88,
                   partials=_p((1.0, 1.0, 0.9), (2.0, 0.06, 0.3), (5.95, 0.16, 0.06, True),
                               (13.0, 0.04, 0.02, True)),
                   attack_s=0.003, max_len_s=1.8, mallet=0.04, corner_hz=5000.0),
        Instrument("music_box", "Music box", "tiny, twinkly, lullaby-like", 67, 96,
                   partials=_p((1.0, 1.0, 1.1), (2.0, 0.12, 0.5), (5.93, 0.14, 0.15, True),
                               (9.6, 0.04, 0.07, True)),
                   attack_s=0.0015, max_len_s=2.0, mallet=0.03, corner_hz=7000.0),
        Instrument("glockenspiel", "Glockenspiel", "sparkly, clear, ringing", 69, 96,
                   partials=_p((1.0, 1.0, 1.2), (2.76, 0.3, 0.4, True), (5.40, 0.12, 0.18, True),
                               (8.93, 0.04, 0.08, True)),
                   attack_s=0.0015, max_len_s=2.2, mallet=0.03, corner_hz=7000.0),
        Instrument("soft_bell", "Soft bell", "gentle wind-chime bell", 60, 91,
                   partials=_p((1.0, 1.0, 1.6), (2.0, 0.28, 0.9), (3.0, 0.1, 0.5, True), (4.2, 0.07, 0.3, True),
                               (5.4, 0.03, 0.15, True)),
                   attack_s=0.004, max_len_s=2.6, corner_hz=6000.0, shimmer_hz=1.6),
        Instrument("celesta", "Celesta", "dreamy, sweet, music-box piano", 60, 93,
                   partials=_p((1.0, 1.0, 0.9), (2.0, 0.22, 0.4), (3.0, 0.08, 0.2, True), (4.07, 0.05, 0.1, True)),
                   attack_s=0.003, max_len_s=1.8, mallet=0.02, corner_hz=6000.0),
        Instrument("pluck", "Harp pluck", "soft, warm plucked string", 43, 88, kind="pluck",
                   max_len_s=1.8, pluck_decay_s=1.3, pluck_brightness=0.35, pick_pos=0.3, corner_hz=4500.0),
        Instrument("ukulele", "Ukulele pluck", "sunny, bouncy little guitar", 55, 86, kind="pluck",
                   max_len_s=1.2, pluck_decay_s=0.75, pluck_brightness=0.6, pick_pos=0.18, corner_hz=5500.0),
    )
}


def get_instrument(key: str) -> Instrument:
    try:
        return INSTRUMENTS[key]
    except KeyError:
        raise ValueError(f"unknown instrument {key!r}; choose one of {sorted(INSTRUMENTS)}") from None


def _modal(inst: Instrument, midi: int, sr: int, layer: int) -> np.ndarray:
    f0 = midi_hz(midi)
    pitch_scale = (261.63 / f0) ** 0.35  # higher notes ring a little shorter, like real bars
    longest = max(p.decay_s for p in inst.partials) * pitch_scale
    n = int(min(inst.max_len_s, longest * 5.8 + inst.attack_s) * sr)
    t = times(n, sr)
    bright = 0.35 + 0.65 * layer / (VELOCITY_LAYERS - 1)
    out = np.zeros(n)
    for p in inst.partials:
        f = f0 * p.ratio
        if f > min(0.45 * sr, 14_000.0):
            continue
        amp = p.amp * (bright if p.bright else 1.0) * float(soft_highs(np.array(f), inst.corner_hz))
        out += amp * np.sin(2 * np.pi * f * t) * np.exp(-t / (p.decay_s * pitch_scale))
    if inst.shimmer_hz:
        out += 0.25 * np.sin(2 * np.pi * (f0 + inst.shimmer_hz) * t) * np.exp(-t / (inst.partials[0].decay_s * pitch_scale))
    if inst.mallet:
        rng = np.random.default_rng(stable_seed(inst.key, midi, "mallet"))
        k = int(0.012 * sr)
        thump = rng.standard_normal(k) * np.exp(-times(k, sr) / 0.003)
        thump = fft_filter(thump, sr, lambda fr: soft_highs(fr, 900.0 + 1400.0 * bright, 2))
        out[:k] += inst.mallet * bright * normalize_peak(thump)
    return out * attack_ramp(n, sr, inst.attack_s)


def _karplus_strong(inst: Instrument, midi: int, sr: int, layer: int) -> np.ndarray:
    f0 = midi_hz(midi)
    period = max(4, int(round(sr / f0 - 0.5)))
    sr_k = f0 * (period + 0.5)  # the two-point average adds half a sample of delay: tune exactly
    dur = inst.max_len_s
    total = int(dur * sr_k) + period + 2
    rng = np.random.default_rng(stable_seed(inst.key, midi, "pluck"))
    brightness = inst.pluck_brightness * (0.6 + 0.4 * layer / (VELOCITY_LAYERS - 1))
    exc = rng.uniform(-1.0, 1.0, period)
    exc = fft_filter(exc, int(sr_k), lambda fr: soft_highs(fr, f0 * (2.0 + 14.0 * brightness), 2))
    pick = max(1, int(inst.pick_pos * period))
    exc = exc - 0.6 * np.roll(exc, pick)  # gentle plucking-position comb: rounder tone, strong fundamental
    exc -= exc.mean()
    g = float(np.exp(-1.0 / (f0 * inst.pluck_decay_s)))
    y = np.zeros(total + 1)  # y[0] is a leading zero so y[k-P-1] exists for the first block
    y[1:period + 1] = exc
    for k in range(period + 1, total + 1, period):
        e = min(k + period, total + 1)
        m = e - k
        y[k:e] = g * 0.5 * (y[k - period:k - period + m] + y[k - period - 1:k - period - 1 + m])
    y = y[1:]
    n = int(dur * sr)
    out = np.interp(np.arange(n) * (sr_k / sr), np.arange(len(y)), y)
    out = fft_filter(out, sr, lambda fr: soft_highs(fr, inst.corner_hz, 4))
    return out * attack_ramp(n, sr, 0.001)


@lru_cache(maxsize=512)
def _note(key: str, midi: int, sr: int, layer: int) -> np.ndarray:
    inst = INSTRUMENTS[key]
    x = _karplus_strong(inst, midi, sr, layer) if inst.kind == "pluck" else _modal(inst, midi, sr, layer)
    x = fade_tail(normalize_onset(x, sr))
    # trim inaudible tail (about -60 dB below the peak) to keep mixing cheap
    loud = np.nonzero(np.abs(x) > 1e-3 * float(np.max(np.abs(x))))[0]
    end = int(loud[-1]) + 1 if len(loud) else 1
    x = fade_tail(x[:max(end, int(0.05 * sr))].copy(), 0.1)
    x = x.astype(np.float32)
    x.flags.writeable = False
    return x


def render_note(key: str, midi: int, velocity: float = 0.7, sr: int = 48_000) -> np.ndarray:
    """One mono note (onset RMS -12 dBFS before the caller's velocity gain), cached and read-only."""
    inst = get_instrument(key)
    layer = min(VELOCITY_LAYERS - 1, int(max(0.0, min(1.0, velocity)) * VELOCITY_LAYERS))
    return _note(inst.key, inst.fold(int(midi)), sr, layer)


@lru_cache(maxsize=64)
def pad_note(midi: int, n: int, sr: int, seed: int = 0) -> np.ndarray:
    """Soft sustained pad tone of exactly ``n`` samples: three slightly detuned sines, slow attack and release."""
    f0 = midi_hz(midi)
    t = times(n, sr)
    rng = np.random.default_rng(stable_seed("pad", midi, n, seed))
    out = np.zeros(n)
    for cents, amp in ((-6.0, 0.5), (0.0, 1.0), (5.0, 0.5)):
        f = f0 * 2 ** (cents / 1200.0)
        out += amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    out += 0.18 * np.sin(2 * np.pi * 2 * f0 * t)
    out *= 1.0 + 0.08 * np.sin(2 * np.pi * 0.23 * t + rng.uniform(0, 2 * np.pi))  # slow breathing
    att = min(n // 2, int(0.6 * sr))
    rel = min(n // 2, int(0.9 * sr))
    env = np.ones(n)
    env[:att] = np.sin(np.linspace(0, np.pi / 2, att)) ** 2
    env[n - rel:] = np.cos(np.linspace(0, np.pi / 2, rel)) ** 2
    x = (normalize_peak(out * env) * 1.0).astype(np.float32)
    x.flags.writeable = False
    return x
