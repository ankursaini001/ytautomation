"""render_audio: length, determinism, safety limits (peak, NaN), density control, pitch, beds and speed."""

from __future__ import annotations

import time

import numpy as np
import pytest

from ytagent.production.audio import INSTRUMENTS, MUSIC_BEDS, SFX_SETS, render_audio, render_music_bed
from ytagent.production.audio.dsp import block_rms, midi_hz, true_peak
from ytagent.production.audio.mixer import MAX_VOICES, RATE_LIMITS, _apply_polyphony, _Voice, limit_density
from ytagent.production.audio.sfx import render_sfx
from ytagent.production.audio.synth import render_note
from ytagent.production.base import EVENT_KINDS, NOTE, POP, VOICE, AudioEvent
from ytagent.production.palettes import get_palette
from ytagent.production.spec import AudioSpec, SceneSpec

SR = 48_000
MINUS_1_DB = 10 ** (-1 / 20)


def _spec(seed: int = 7, **audio) -> SceneSpec:
    return SceneSpec(template="demo", seed=seed, duration_s=3.0, palette=get_palette("rainbow_night"),
                     audio=AudioSpec(**audio))


def _events(n: int = 40, dur: float = 2.8, seed: int = 0) -> list[AudioEvent]:
    rng = np.random.default_rng(seed)
    kinds = sorted(EVENT_KINDS - {VOICE})
    return [AudioEvent(float(rng.uniform(0, dur)), kinds[i % len(kinds)], float(rng.uniform(0.3, 1.0)),
                       float(rng.uniform(-1, 1))) for i in range(n)]


def _assert_safe(samples: np.ndarray, n: int) -> None:
    assert samples.shape == (n, 2) and samples.dtype == np.float32
    assert np.isfinite(samples).all()
    assert np.abs(samples).max() <= MINUS_1_DB
    assert true_peak(samples, threshold=0.3) <= MINUS_1_DB


@pytest.mark.parametrize("duration", [1.0, 1.2345, 2.0])
def test_length_matches_duration_and_is_safe(duration):
    track = render_audio(_events(dur=duration), _spec(melody="twinkle_twinkle", music_bed="soft_pads"), duration)
    assert track.sample_rate == SR
    _assert_safe(track.samples, round(duration * SR))
    assert np.abs(track.samples).max() > 0.05  # not silent
    # gentle fade-out: the last 10 ms is far quieter than the body
    assert np.abs(track.samples[-480:]).max() < 0.2 * np.abs(track.samples).max()


def test_other_sample_rate():
    track = render_audio(_events(), _spec(), 1.5, sample_rate=44_100)
    assert track.sample_rate == 44_100 and len(track.samples) == round(1.5 * 44_100)


def test_deterministic_and_seed_sensitive():
    ev = _events()
    spec = _spec(seed=3, instrument="kalimba", music_bed="dreamy_bells")
    a = render_audio(ev, spec, 3.0).samples
    b = render_audio(list(ev), spec, 3.0).samples
    assert np.array_equal(a, b)
    c = render_audio(ev, _spec(seed=4, instrument="kalimba", music_bed="dreamy_bells"), 3.0).samples
    assert not np.array_equal(a, c)


def test_events_are_not_mutated_and_out_of_range_ignored():
    ev = [AudioEvent(-0.01, NOTE), AudioEvent(0.5, POP), AudioEvent(5.0, NOTE), AudioEvent(-3.0, NOTE)]
    track = render_audio(ev, _spec(), 1.0)
    assert ev[0].t == -0.01  # caller's list untouched
    _assert_safe(track.samples, SR)


def test_silence_without_events_or_bed():
    track = render_audio([], _spec(), 1.0)
    assert track.samples.shape == (SR, 2) and not track.samples.any()
    assert render_audio([], _spec(), 0.0).samples.shape == (0, 2)


def test_unknown_audio_keys_raise():
    for bad in ({"instrument": "kazoo"}, {"music_bed": "disco"}, {"sfx_set": "loud"}, {"melody": "baby_shark"}):
        with pytest.raises(ValueError):
            render_audio([AudioEvent(0.1, NOTE)], _spec(**bad), 1.0)


def test_note_pitch_matches_melody():
    # Twinkle in D: the first note is D4 (293.7 Hz)
    track = render_audio([AudioEvent(0.05, NOTE, 0.8)], _spec(melody="twinkle_twinkle", root_midi=62,
                                                              instrument="marimba"), 1.0)
    x = track.samples[:, 0].astype(np.float64)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    assert freqs[int(np.argmax(spec))] == pytest.approx(midi_hz(62), rel=0.01)


def test_melody_keeps_its_contour_on_high_instruments():
    from ytagent.production.audio.melodies import MELODIES

    box = INSTRUMENTS["music_box"]
    melody = MELODIES["twinkle_twinkle"].pitches(60)
    shift = box.octave_shift(melody)
    assert shift == 12 and all(box.lo <= p + shift <= box.hi for p in melody)


def test_pluck_is_in_tune():
    for key, midi in (("pluck", 57), ("ukulele", 69), ("pluck", 81)):
        x = render_note(key, midi, 0.7).astype(np.float64)
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 19))
        freqs = np.fft.rfftfreq(1 << 19, 1 / SR)
        f0 = midi_hz(midi)
        near = (freqs > 0.94 * f0) & (freqs < 1.06 * f0)  # within a semitone of the fundamental
        assert freqs[near][int(np.argmax(spec[near]))] == pytest.approx(f0, rel=0.003), (key, midi)  # ~5 cents


def test_rate_limit_bounds_thousands_of_events():
    ev = sorted((AudioEvent(float(t), NOTE) for t in np.random.default_rng(1).uniform(0, 3, 5000)),
                key=lambda e: e.t)
    rate, burst = RATE_LIMITS[NOTE]
    kept = limit_density(ev)
    assert len(kept) <= rate * 3 + burst
    assert len(kept) >= rate * 3 * 0.8  # still busy, just not noise


def test_polyphony_cap_with_voice_stealing():
    buf = np.ones(SR, np.float32)
    voices = [_Voice(i * 100, buf, 1.0, 0.0, i * 100 + SR) for i in range(100)]
    fade = 384
    _apply_polyphony(voices, fade)
    for s in range(0, 100 * 100, 50):  # a stolen voice may overlap its successor only during its short fade
        assert sum(v.start <= s < (v.end - fade if v.stolen else v.end) for v in voices) <= MAX_VOICES
    assert voices[0].stolen and not voices[-1].stolen


def test_5000_events_stay_smooth_and_safe():
    rng = np.random.default_rng(2)
    ev = [AudioEvent(float(t), NOTE if i % 3 else POP, 1.0, float(rng.uniform(-1, 1)))
          for i, t in enumerate(rng.uniform(0, 3, 5000))]
    start = time.perf_counter()
    track = render_audio(ev, _spec(instrument="soft_bell"), 3.0)
    assert time.perf_counter() - start < 5.0
    _assert_safe(track.samples, 3 * SR)


def test_blast_after_quiet_part_is_not_a_sudden_jump():
    ev = [AudioEvent(0.2 + 0.7 * i, NOTE, 0.6) for i in range(4)]
    ev += [AudioEvent(float(t), k, 1.0) for t in np.linspace(3.0, 4.5, 800) for k in (NOTE, POP)]
    track = render_audio(ev, _spec(music_bed="soft_pads"), 5.0)
    power = block_rms(track.samples, 4800) ** 2  # 100 ms blocks
    loud = 10 * np.log10(np.convolve(power, np.ones(4) / 4, mode="valid") + 1e-12)  # 400 ms short-term
    quiet, blast = np.median(loud[3:24]), np.median(loud[31:42])
    assert blast - quiet < 8.0


def test_every_instrument_and_sfx_is_finite_gentle_and_decays():
    for key in INSTRUMENTS:
        x = render_note(key, 64, 1.0).astype(np.float64)
        assert np.isfinite(x).all() and 0.1 < np.abs(x).max() <= 2.0
        head, tail = np.abs(x[: SR // 10]).max(), np.abs(x[-SR // 50:]).max()
        assert tail < 0.05 * head, key
        _assert_gentle_spectrum(x, key)
    for set_key, sfx_set in SFX_SETS.items():
        for kind, spec in sfx_set.kinds.items():
            for v in range(min(2, spec.variations)):
                x = render_sfx(set_key, kind, v, None).astype(np.float64)
                assert np.isfinite(x).all() and np.abs(x).max() <= 2.0, kind
                assert len(x) <= 2 * SR, kind  # short sounds only
                _assert_gentle_spectrum(x, kind)
        a, b = render_sfx(set_key, POP, 0, None), render_sfx(set_key, POP, 1, None)
        assert len(a) != len(b) or not np.array_equal(a, b)  # variations differ


def _assert_gentle_spectrum(x: np.ndarray, label: str) -> None:
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    assert power[freqs > 8000].sum() < 0.01 * power.sum(), label  # no harsh highs


def test_music_beds_loop_in_key_and_level():
    for key in MUSIC_BEDS:
        bed = render_music_bed(key, 62, 2.5, seed=1, rms_db=-20.0)
        assert bed.shape == (int(2.5 * SR), 2) and np.isfinite(bed).all()
        rms = np.sqrt(np.mean(bed[SR // 2:].astype(np.float64) ** 2))
        assert -30 < 20 * np.log10(rms) < -14, key
    a = render_music_bed("happy_ukulele", 60, 2.0, seed=5)
    assert np.array_equal(a, render_music_bed("happy_ukulele", 60, 2.0, seed=5))
    assert not np.array_equal(a, render_music_bed("happy_ukulele", 60, 2.0, seed=6))


def test_bed_is_quiet_under_physics():
    ev = [AudioEvent(0.25 + 0.25 * i, NOTE, 0.7) for i in range(10)]
    with_bed = render_audio(ev, _spec(music_bed="soft_pads", bed_gain_db=-20.0), 3.0).samples
    bed_only = render_audio([], _spec(music_bed="soft_pads", bed_gain_db=-20.0), 3.0).samples
    assert np.isfinite(bed_only).all() and np.abs(bed_only).max() > 0
    assert np.abs(with_bed).max() <= MINUS_1_DB


def test_speed_60s_with_2000_events():
    rng = np.random.default_rng(3)
    kinds = (NOTE, POP, "boing", "click", "crunch")
    ev = [AudioEvent(float(t), kinds[i % len(kinds)], 0.7, float(rng.uniform(-1, 1)))
          for i, t in enumerate(np.sort(rng.uniform(0, 60, 2000)))]
    spec = _spec(melody="ode_to_joy", music_bed="happy_ukulele")
    render_audio(ev[:50], spec, 1.0)  # warm the note cache, as a real run would after the first video
    start = time.perf_counter()
    track = render_audio(ev, spec, 60.0)
    assert time.perf_counter() - start < 5.0
    _assert_safe(track.samples, 60 * SR)
