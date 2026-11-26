"""Learning-layer voice: provider lookup, caching, mixing and ducking (no real TTS model needed)."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ytagent.production.audio import KokoroVoice, SilentVoice, VoiceProvider, get_voice_provider, render_audio
from ytagent.production.audio import voice as voice_mod
from ytagent.production.audio.mixer import duck_envelope
from ytagent.production.audio.voice import VOICE_RMS_DB, CachedVoice
from ytagent.production.base import NOTE, VOICE, AudioEvent
from ytagent.production.palettes import get_palette
from ytagent.production.spec import AudioSpec, SceneSpec
from ytagent.production.types import AudioTrack

SR = 48_000


class FakeVoice:
    """Speaks every line as a 3 kHz tone at 24 kHz (exercises resampling); records what it was asked."""

    name = "fake"

    def __init__(self, seconds: float = 0.5) -> None:
        self.seconds = seconds
        self.said: list[str] = []

    def say(self, text: str) -> AudioTrack | None:
        self.said.append(text)
        if text == "unspeakable":
            return None
        t = np.arange(int(self.seconds * 24_000)) / 24_000
        return AudioTrack((0.1 * np.sin(2 * np.pi * 3000 * t)).astype(np.float32), 24_000)


def _spec(**audio) -> SceneSpec:
    return SceneSpec(template="demo", seed=1, duration_s=4.0, palette=get_palette("ocean"), audio=AudioSpec(**audio))


def _band_energy(x: np.ndarray, lo: float, hi: float) -> float:
    spec = np.abs(np.fft.rfft(x.mean(axis=1).astype(np.float64))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return float(spec[(f >= lo) & (f < hi)].sum())


def test_protocol_and_silent_voice():
    assert isinstance(FakeVoice(), VoiceProvider) and isinstance(SilentVoice(), VoiceProvider)
    assert SilentVoice().say("one") is None


def test_voice_none_skips_voice_events_silently():
    notes = [AudioEvent(0.3 * i + 0.1, NOTE) for i in range(8)]
    spec = _spec(music_bed="soft_pads")
    plain = render_audio(notes, spec, 3.0).samples
    with_lines = render_audio(notes + [AudioEvent(1.0, VOICE, data={"say": "two"})], spec, 3.0, voice=None)
    assert np.array_equal(plain, with_lines.samples)
    silent = render_audio(notes + [AudioEvent(1.0, VOICE, data={"say": "two"})], spec, 3.0, voice=SilentVoice())
    assert np.array_equal(plain, silent.samples)


def test_voice_is_mixed_and_bed_is_ducked():
    spec = _spec(music_bed="soft_pads", bed_gain_db=-10.0)
    fake = FakeVoice(0.6)
    lines = [AudioEvent(2.0, VOICE, data={"say": "Blue wins!"}), AudioEvent(3.0, VOICE, data={"say": "unspeakable"})]
    voiced = render_audio(lines, spec, 4.0, voice=fake).samples
    plain = render_audio([], spec, 4.0).samples
    assert fake.said == ["Blue wins!", "unspeakable"]
    assert np.abs(voiced).max() <= 10 ** (-1 / 20) and np.isfinite(voiced).all()
    speech = slice(int(2.1 * SR), int(2.5 * SR))
    assert _band_energy(voiced[speech], 2900, 3100) > 100 * _band_energy(plain[speech], 2900, 3100)
    # bed (energy below 1 kHz) drops while the voice speaks, relative to a stretch far from it
    far = slice(int(1.0 * SR), int(1.4 * SR))

    def ratio(sl):
        return _band_energy(voiced[sl], 40, 1000) / _band_energy(plain[sl], 40, 1000)

    ducked_db = 10 * np.log10(ratio(speech) / ratio(far))
    assert ducked_db < -5.0


def test_overlapping_lines_are_queued_or_dropped():
    fake = FakeVoice(1.0)
    lines = [AudioEvent(0.5, VOICE, data={"say": "one"}), AudioEvent(1.3, VOICE, data={"say": "two"}),
             AudioEvent(1.4, VOICE, data={"say": "four"})]
    out = render_audio(lines, _spec(), 4.0, voice=fake).samples
    tone = [_band_energy(out[int(t * SR):int((t + 0.3) * SR)], 2900, 3100) for t in (0.6, 1.65, 2.75)]
    # "two" waits for "one" to finish (starts ~1.56 s); "four" would start >0.75 s late (2.62 s), so it is dropped
    assert tone[0] > 0 and tone[1] > 0.1 * tone[0] and tone[2] < 0.01 * tone[0]


def test_duck_envelope_shape():
    bus = np.zeros((4 * SR, 2), np.float32)
    bus[2 * SR:int(2.5 * SR)] = 0.1
    env = duck_envelope(bus, SR)
    assert env[int(2.25 * SR)] > 0.95 and env[int(0.5 * SR)] < 0.01 and env[int(3.5 * SR)] < 0.01
    assert np.abs(np.diff(env)).max() < 0.01  # smooth, no gain steps


class CountingVoice(CachedVoice):
    name = "counting"

    def __init__(self, cache_dir: Path, fail: bool = False) -> None:
        super().__init__(cache_dir)
        self.calls = 0
        self.fail = fail

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("espeak missing")
        t = np.arange(12_000) / 24_000
        x = np.zeros(18_000, np.float32)
        x[3000:15000] = 0.3 * np.sin(2 * np.pi * 220 * t)
        return x, 24_000


def test_cached_voice_writes_once_and_levels(tmp_path):
    v = CountingVoice(tmp_path)
    a = v.say("  Blue   wins! ")
    b = v.say("Blue wins!")
    assert v.calls == 1 and a is not None and b is not None
    assert a.sample_rate == SR and b.sample_rate == SR
    files = list((tmp_path / "counting").glob("*.wav"))
    assert len(files) == 1 and len(files[0].stem) == 40  # sha1 hex
    rms = np.sqrt(np.mean(a.samples.astype(np.float64) ** 2))
    assert abs(20 * np.log10(rms) - VOICE_RMS_DB) < 1.0
    assert len(a.samples) < 0.6 * SR  # silence trimmed (input was 0.75 s with 0.125 s of silence each side)
    assert v.say("   ") is None


def test_cached_voice_failure_returns_none(tmp_path):
    assert CountingVoice(tmp_path, fail=True).say("one") is None


def _settings(tmp_path: Path, model_dir: Path):
    return SimpleNamespace(voice_model_dir=model_dir, voice_name="af_heart", production_dir=tmp_path / "production")


def test_get_voice_provider_none_when_package_missing(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=voice_mod.__name__)
    monkeypatch.setattr(voice_mod.importlib.util, "find_spec", lambda name: None)
    assert get_voice_provider(_settings(tmp_path, tmp_path)) is None
    assert "kokoro-onnx" in caplog.text


def test_get_voice_provider_none_when_model_missing(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=voice_mod.__name__)
    monkeypatch.setattr(voice_mod.importlib.util, "find_spec", lambda name: object())
    assert get_voice_provider(_settings(tmp_path, tmp_path / "nope")) is None
    assert "voices-v1.0.bin" in caplog.text


def test_get_voice_provider_never_raises(monkeypatch):
    monkeypatch.setattr(voice_mod.importlib.util, "find_spec", lambda name: object())
    assert get_voice_provider(object()) is None  # settings without the fields


def test_get_voice_provider_builds_kokoro_lazily(tmp_path, monkeypatch):
    monkeypatch.setattr(voice_mod.importlib.util, "find_spec", lambda name: object())
    (tmp_path / "kokoro-v1.0.onnx").write_bytes(b"x")
    (tmp_path / "voices-v1.0.bin").write_bytes(b"x")
    v = get_voice_provider(_settings(tmp_path, tmp_path))
    assert isinstance(v, KokoroVoice) and v.name == "af_heart" and v._model is None  # not loaded yet
    assert v.cache_path("eight").parent == tmp_path / "production" / "cache" / "voice" / "af_heart"
