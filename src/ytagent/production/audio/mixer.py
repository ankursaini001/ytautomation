"""Turns a template's timed audio events into the finished, kid-safe soundtrack.

Signal flow::

    events --sort--> per-kind rate limits --> pitches (melody/scale) --> voices (cached notes/SFX, pan, velocity,
    density gain) --> polyphony cap with voice stealing --> physics bus
    VOICE events --> TTS lines placed one after another --> voice bus --> ducking envelope
    music bed (same key, quiet) --(ducked)--+
    physics bus (lightly ducked) -----------+--> level --> soft compressor --> level --> look-ahead limiter
    voice bus ------------------------------+        (peak <= -1.5 dBFS) --> 0.3 s fade-out --> AudioTrack

Everything is deterministic: the only randomness (which SFX variation, a little gain jitter) comes from generators
seeded with ``spec.seed``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from ytagent.production.audio.dsp import SR, block_rms, db_to_amp, pan_gains, resample, stable_seed, true_peak
from ytagent.production.audio.melodies import assign_note_pitches, harmony_mode
from ytagent.production.audio.music import get_music_bed, render_music_bed
from ytagent.production.audio.sfx import get_sfx_set, render_sfx
from ytagent.production.audio.synth import INSTRUMENTS, get_instrument, render_note
from ytagent.production.base import CHIME, NOTE, SPARKLE, VOICE, AudioEvent
from ytagent.production.spec import SceneSpec
from ytagent.production.types import AudioTrack

log = logging.getLogger(__name__)

MAX_VOICES = 24  # concurrent physics sounds; the oldest is faded out when a new one needs a slot
STEAL_FADE_S = 0.008
NOTE_GAIN_DB = -6.0
VELOCITY_RANGE_DB = 20.0  # velocity 0 is this much quieter than velocity 1
DENSITY_WINDOW_S = 0.5  # events closer than this share loudness ...
DENSITY_REF = 5  # ... once more than this many overlap
PHYSICS_REF_DB = -24.0  # typical RMS of the physics bus; the bed sits bed_gain_db below it
VOICE_GAIN_DB = 0.0  # voice lines are levelled to -20 dBFS RMS by the voice module: clearly on top
VOICE_GAP_S = 0.06  # minimum pause between consecutive spoken lines
VOICE_MAX_DELAY_S = 0.75  # a line that would start later than this after its event is dropped (stale count)
DUCK_BED_DB = -9.0
DUCK_PHYSICS_DB = -4.0
TARGET_RMS_DB = -18.0
CEILING_DB = -1.5  # sample peak; leaves headroom for inter-sample peaks under the -1 dBTP rule
TRUE_PEAK_DB = -1.2  # final 4x-oversampled check
FADE_IN_S = 0.005
FADE_OUT_S = 0.3

# (events per second, burst): thousands of collisions must never turn into noise
RATE_LIMITS: dict[str, tuple[float, int]] = {
    "note": (14.0, 6), "pop": (12.0, 5), "boing": (9.0, 4), "click": (12.0, 4), "crunch": (8.0, 3),
    "squish": (5.0, 2), "splat": (6.0, 3), "whoosh": (2.0, 2), "sparkle": (2.0, 2), "chime": (3.0, 2),
    "thud": (5.0, 2),
}


@dataclass
class _Voice:
    start: int
    buf: np.ndarray  # mono, read-only cache entry
    gain: float
    pan: float
    end: int = 0  # exclusive sample index (after stealing)
    stolen: bool = False


def limit_density(events: Sequence[AudioEvent]) -> list[AudioEvent]:
    """Token-bucket rate limit per kind over time-sorted events (VOICE is never limited here)."""
    buckets: dict[str, list[float]] = {}  # kind -> [tokens, last_t]
    kept: list[AudioEvent] = []
    for e in events:
        if e.kind == VOICE or e.kind not in RATE_LIMITS:
            kept.append(e)
            continue
        rate, burst = RATE_LIMITS[e.kind]
        tokens, last = buckets.get(e.kind, [float(burst), e.t])
        tokens = min(float(burst), tokens + (e.t - last) * rate)
        if tokens >= 1.0:
            tokens -= 1.0
            kept.append(e)
        buckets[e.kind] = [tokens, e.t]
    return kept


def _velocity_gain(v: float) -> float:
    return db_to_amp(-VELOCITY_RANGE_DB * (1.0 - v))


def _key_pitch(root: int, lo: int) -> int:
    """The scene's key root in the octave starting at ``lo`` (tonal SFX play in key)."""
    return lo + (root - lo) % 12


def _physics_voices(events: list[AudioEvent], spec: SceneSpec, sr: int) -> list[_Voice]:
    audio = spec.audio
    sfx_set = get_sfx_set(audio.sfx_set)
    assigned = assign_note_pitches(events, audio)
    # move the melody / scale walk by whole octaves into the instrument's range so its contour survives
    shift = INSTRUMENTS[audio.instrument].octave_shift([p for e, p in assigned if e.pitch is None])
    pitches = {id(e): p + (shift if e.pitch is None else 0) for e, p in assigned}
    rng = np.random.default_rng(stable_seed("sfx", spec.seed))
    times_ = np.array([e.t for e in events])
    counts = (np.searchsorted(times_, times_ + DENSITY_WINDOW_S / 2, side="right")
              - np.searchsorted(times_, times_ - DENSITY_WINDOW_S / 2, side="left"))
    voices: list[_Voice] = []
    for e, count in zip(events, counts, strict=True):
        density = min(1.0, float(np.sqrt(DENSITY_REF / max(1, count))))
        if e.kind == NOTE:
            inst = e.data.get("instrument", audio.instrument)
            inst = inst if isinstance(inst, str) and inst in INSTRUMENTS else audio.instrument
            buf = render_note(inst, pitches[id(e)], e.velocity, sr)
            gain = db_to_amp(NOTE_GAIN_DB)
        else:
            kind = sfx_set.kinds[e.kind]
            variant = int(rng.integers(kind.variations))
            pitch = e.pitch
            if pitch is None and e.kind == CHIME:
                pitch = _key_pitch(audio.root_midi, 72)
            elif pitch is None and e.kind == SPARKLE:
                pitch = _key_pitch(audio.root_midi, 84)
            buf = render_sfx(sfx_set.key, e.kind, variant, pitch, sr)
            gain = db_to_amp(NOTE_GAIN_DB + kind.gain_db + float(rng.uniform(-1.5, 1.5)))
        start = int(round(e.t * sr))
        voices.append(_Voice(start, buf, gain * _velocity_gain(e.velocity) * density, e.pan, start + len(buf)))
    return voices


def _apply_polyphony(voices: list[_Voice], fade: int) -> None:
    active: list[_Voice] = []
    for v in voices:
        active = [a for a in active if a.end > v.start]
        if len(active) >= MAX_VOICES:
            oldest = min(active, key=lambda a: a.start)
            oldest.end = min(oldest.end, v.start + fade)
            oldest.stolen = True
            active.remove(oldest)
        active.append(v)


def _mix_voices(voices: list[_Voice], n: int, fade: int) -> np.ndarray:
    out = np.zeros((n, 2), np.float32)
    ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)
    for v in voices:
        end = min(v.end, n)
        length = end - v.start
        if length <= 0 or v.start >= n:
            continue
        seg = v.buf[:length] * np.float32(v.gain)
        if v.stolen:
            k = min(fade, length)
            seg[length - k:] *= ramp[fade - k:]
        gl, gr = pan_gains(v.pan)
        out[v.start:end, 0] += seg * np.float32(gl)
        out[v.start:end, 1] += seg * np.float32(gr)
    return out


def _voice_bus(lines: list[AudioEvent], voice, n: int, sr: int) -> np.ndarray | None:
    if voice is None or not lines:
        return None
    out = np.zeros((n, 2), np.float32)
    free_at = 0.0
    spoke = False
    for e in lines:
        text = str(e.data.get("say", "")).strip()
        if not text:
            continue
        track = voice.say(text)
        if track is None or len(track.samples) == 0:
            continue
        mono = track.samples.mean(axis=1)
        if track.sample_rate != sr:
            mono = resample(mono, track.sample_rate, sr)
        start_t = max(e.t, free_at)
        if start_t - e.t > VOICE_MAX_DELAY_S:
            log.debug("voice line %r dropped: previous line still speaking", text)
            continue
        start = int(round(start_t * sr))
        m = min(len(mono), n - start)
        if m <= 0:
            continue
        gl, gr = pan_gains(e.pan * 0.3)
        seg = (mono[:m] * db_to_amp(VOICE_GAIN_DB)).astype(np.float32)
        out[start:start + m, 0] += seg * np.float32(gl)
        out[start:start + m, 1] += seg * np.float32(gr)
        free_at = (start + m) / sr + VOICE_GAP_S
        spoke = True
    return out if spoke else None


def duck_envelope(voice_bus: np.ndarray, sr: int) -> np.ndarray:
    """0..1 per sample: 1 while someone speaks (with ~150 ms lead-in and release), smooth in between."""
    block = sr // 100
    n = len(voice_bus)
    rms = block_rms(voice_bus, block)
    if len(rms) == 0:
        return np.zeros(n, np.float32)
    active = (rms > 1e-3).astype(np.float64)
    hold = np.convolve(active, np.ones(31), mode="same") > 0  # +-150 ms
    win = np.hanning(17)
    env = np.convolve(hold.astype(np.float64), win / win.sum(), mode="same")
    centers = (np.arange(len(env)) + 0.5) * block
    return np.interp(np.arange(n), centers, env).astype(np.float32)


def _gated_rms_db(x: np.ndarray, sr: int) -> float | None:
    rms = block_rms(x, max(1, sr // 10))
    rms = rms[rms > 1e-4]  # absolute gate (-80 dBFS)
    if len(rms) == 0:
        return None
    power = rms ** 2
    rel = power[power > power.mean() * 0.01]  # relative gate (-20 dB), like EBU R128
    return float(10 * np.log10(np.mean(rel if len(rel) else power)))


def _level(x: np.ndarray, sr: int, target_db: float, max_gain_db: float = 18.0) -> np.ndarray:
    lvl = _gated_rms_db(x, sr)
    if lvl is None:
        return x
    gain_db = float(np.clip(target_db - lvl, -max_gain_db, max_gain_db))
    return x * np.float32(db_to_amp(gain_db))


def compress(x: np.ndarray, sr: int, *, threshold_db: float = -28.0, ratio: float = 3.0, knee_db: float = 8.0,
             attack_s: float = 0.01, release_s: float = 0.6) -> np.ndarray:
    """Soft-knee RMS compressor (10 ms blocks, smoothed gain): evens out bursts without pumping."""
    block = sr // 100
    rms = block_rms(x, block)
    if len(rms) == 0:
        return x
    level = 20 * np.log10(rms + 1e-9)
    over = level - threshold_db
    slope = 1.0 - 1.0 / ratio
    gr = np.where(over <= -knee_db / 2, 0.0,
                  np.where(over >= knee_db / 2, slope * over, slope * (over + knee_db / 2) ** 2 / (2 * knee_db)))
    a = float(np.exp(-(block / sr) / attack_s))
    r = float(np.exp(-(block / sr) / release_s))
    smooth = np.empty_like(gr)
    g = 0.0
    for i, target in enumerate(gr):  # ~100 iterations per second of audio
        c = a if target > g else r
        g = c * g + (1.0 - c) * target
        smooth[i] = g
    centers = (np.arange(len(smooth)) + 0.5) * block
    gain_db = np.interp(np.arange(len(x)), centers, -smooth)
    return x * (10 ** (gain_db / 20)).astype(np.float32)[:, None]


def limit(x: np.ndarray, sr: int, ceiling_db: float = CEILING_DB, *, block: int = 64, attack_blocks: int = 4,
          release_s: float = 0.15) -> np.ndarray:
    """Look-ahead peak limiter: the gain ramps down before a peak and recovers slowly; never exceeds the ceiling."""
    n = len(x)
    if n == 0:
        return x
    ceiling = db_to_amp(ceiling_db)
    nb = -(-n // block)
    peak = np.zeros(nb * block)
    peak[:n] = np.max(np.abs(x), axis=1)
    bpeak = peak.reshape(nb, block).max(axis=1)
    req = np.minimum(1.0, ceiling / np.maximum(bpeak, 1e-12))
    if req.min() >= 1.0:
        return np.clip(x, -ceiling, ceiling)
    rel_step = (block / sr) / release_s
    g = np.empty(nb)
    cur = 1.0
    for i in range(nb):  # release: recover linearly, never above what this block needs
        cur = min(req[i], cur + rel_step)
        g[i] = cur
    att_step = 1.0 / attack_blocks
    for i in range(nb - 2, -1, -1):  # attack: start turning down a few blocks before the peak
        g[i] = min(g[i], g[i + 1] + att_step * (1.0 - g[i + 1]) + 1e-9)
    edges = np.empty(nb + 1)  # gain at block boundaries: the smaller neighbour, so every block stays safe
    edges[0] = g[0]
    edges[-1] = g[-1]
    edges[1:-1] = np.minimum(g[:-1], g[1:])
    gain = np.interp(np.arange(nb * block), np.arange(nb + 1) * block, edges)[:n]
    return np.clip(x * gain.astype(np.float32)[:, None], -ceiling, ceiling)


def master(mix: np.ndarray, sr: int) -> np.ndarray:
    """Level, compress, level, limit, fade. Output peak <= CEILING_DB."""
    mix = _level(mix, sr, TARGET_RMS_DB)
    mix = compress(mix, sr)
    mix = _level(mix, sr, TARGET_RMS_DB, max_gain_db=6.0)
    mix = limit(np.nan_to_num(mix), sr)
    tp = true_peak(mix, threshold=0.5 * db_to_amp(CEILING_DB))
    if tp > db_to_amp(TRUE_PEAK_DB):  # rare: inter-sample overshoot of bright plucks
        mix *= np.float32(db_to_amp(TRUE_PEAK_DB) / tp)
    n = len(mix)
    fi = min(n, int(FADE_IN_S * sr))
    if fi:
        mix[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    fo = min(n, int(FADE_OUT_S * sr))
    if fo:
        mix[n - fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fo))).astype(np.float32)[:, None]
    return mix


def validate_audio_spec(spec: SceneSpec) -> None:
    """Raise ``ValueError`` naming the bad key if the spec's instrument/melody/scale/bed/sfx_set is unknown."""
    get_instrument(spec.audio.instrument)
    get_sfx_set(spec.audio.sfx_set)
    assign_note_pitches([], spec.audio)  # melody / scale
    if spec.audio.music_bed:
        get_music_bed(spec.audio.music_bed)


def render_audio(events: Sequence[AudioEvent], spec: SceneSpec, duration_s: float, *, sample_rate: int = SR,
                 voice=None) -> AudioTrack:
    """The soundtrack for one scene: exactly ``round(duration_s * sample_rate)`` stereo samples, deterministic.

    NOTE events with ``pitch=None`` get the next melody note (``spec.audio.melody``) or the next step of the scale
    walk (the whole sequence moved by octaves into the instrument's range); ``data={"instrument": key}`` plays one
    NOTE on another instrument. VOICE events (``data={"say": ...}``) are spoken by ``voice`` and skipped silently
    when it is ``None``. Per-kind rate limits drop excess events first, so the melody follows the hits you hear.
    Unknown instrument / melody / bed / scale / sfx_set keys raise ``ValueError``.
    """
    sr = int(sample_rate)
    n = max(0, int(round(duration_s * sr)))
    if n == 0:
        return AudioTrack(np.zeros((0, 2), np.float32), sr)
    validate_audio_spec(spec)
    # events slightly before 0 (rounding) start at 0; sorted() is stable, so equal times keep their order
    timed = sorted((e if e.t >= 0 else replace(e, t=0.0) for e in events if -0.05 <= e.t < duration_s),
                   key=lambda e: e.t)
    physics = limit_density([e for e in timed if e.kind != VOICE])
    lines = [e for e in timed if e.kind == VOICE]

    fade = max(1, int(STEAL_FADE_S * sr))
    voices = _physics_voices(physics, spec, sr)
    _apply_polyphony(voices, fade)
    mix = _mix_voices(voices, n, fade)

    speech = _voice_bus(lines, voice, n, sr)
    duck = duck_envelope(speech, sr) if speech is not None else None
    if duck is not None:
        mix *= (1.0 - (1.0 - db_to_amp(DUCK_PHYSICS_DB)) * duck)[:, None]

    if spec.audio.music_bed:
        bed = render_music_bed(spec.audio.music_bed, spec.audio.root_midi, n / sr, seed=spec.seed,
                               mode=harmony_mode(spec.audio), sample_rate=sr,
                               rms_db=PHYSICS_REF_DB + spec.audio.bed_gain_db)
        if duck is not None:
            bed *= (1.0 - (1.0 - db_to_amp(DUCK_BED_DB)) * duck)[:, None]
        mix += bed

    if speech is not None:
        mix += speech
    return AudioTrack(master(mix, sr), sr)
