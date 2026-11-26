"""Optional learning-layer voice: counts and names colors in American English.

The real provider uses Kokoro (``pip install ytagent[voice]`` -> ``kokoro-onnx``; Apache-2.0 model) with the model
files ``kokoro-v1.0.onnx`` and ``voices-v1.0.bin`` in ``settings.voice_model_dir``. Every spoken line is cached as a
48 kHz WAV under ``settings.production_dir/cache/voice/<voice>/<sha1>.wav``, so each distinct line ("eight",
"Blue wins!") is synthesised once. When the package or the model files are missing, :func:`get_voice_provider`
returns ``None`` and logs why; videos are then made without the spoken layer. Nothing here raises.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ytagent.production.audio.dsp import SR, db_to_amp, resample
from ytagent.production.types import AudioTrack

log = logging.getLogger(__name__)

MODEL_FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
#: Download URLs for MODEL_FILES (kokoro-onnx GitHub release; Apache-2.0 model weights). Used by `produce voice-setup`.
VOICE_MODEL_FILES: dict[str, str] = {
    name: f"https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/{name}" for name in MODEL_FILES
}
ALT_MODEL_FILES = ("kokoro-v1.0.fp16.onnx", "kokoro-v1.0.int8.onnx")  # smaller official variants, also accepted
VOICE_RMS_DB = -20.0  # every line is levelled to this before mixing
KIDS_SPEED = 0.92  # a touch slower than default: clearer for young children


@runtime_checkable
class VoiceProvider(Protocol):
    name: str

    def say(self, text: str) -> AudioTrack | None:
        """Speak ``text`` (American English). ``None`` when this line cannot be spoken."""


class SilentVoice:
    """A provider that never speaks (voice disabled); the mixer treats it like ``None``."""

    name = "silent"

    def say(self, text: str) -> AudioTrack | None:
        return None


def clean_line(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def level_voice(samples: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    """Mono float voice -> resampled, silence-trimmed, faded and levelled to ``VOICE_RMS_DB``."""
    x = np.nan_to_num(np.asarray(samples, dtype=np.float64).reshape(-1))
    x = resample(x, sr_in, sr_out)
    loud = np.nonzero(np.abs(x) > 0.01 * (np.max(np.abs(x)) if len(x) else 1.0))[0]
    if len(loud) == 0:
        return np.zeros(0)
    pad = int(0.03 * sr_out)
    x = x[max(0, loud[0] - pad):loud[-1] + pad]
    k = min(len(x) // 2, int(0.01 * sr_out))
    if k:
        ramp = np.linspace(0.0, 1.0, k)
        x[:k] *= ramp
        x[-k:] *= ramp[::-1]
    rms = float(np.sqrt(np.mean(x ** 2)))
    if rms > 1e-9:
        x *= db_to_amp(VOICE_RMS_DB) / rms
    peak = float(np.max(np.abs(x)))
    if peak > 0.9:
        x *= 0.9 / peak
    return x


class CachedVoice:
    """Base for providers that synthesise once per distinct line and cache the WAV on disk."""

    name = "cached"

    def __init__(self, cache_dir: Path, speed: float = KIDS_SPEED) -> None:
        self.cache_dir = Path(cache_dir)
        self.speed = speed

    def cache_path(self, text: str) -> Path:
        digest = hashlib.sha1(f"{self.name}|{self.speed}|{text}".encode()).hexdigest()
        return self.cache_dir / self.name / f"{digest}.wav"

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:  # pragma: no cover - overridden
        raise NotImplementedError

    def say(self, text: str) -> AudioTrack | None:
        text = clean_line(text)
        if not text:
            return None
        path = self.cache_path(text)
        try:
            if path.exists():
                return AudioTrack.read_wav(path)
        except Exception as exc:  # corrupt cache entry: re-synthesise
            log.warning("voice cache %s unreadable (%s); re-synthesising", path, exc)
        try:
            samples, sr = self.synthesize(text)
            mono = level_voice(samples, sr)
        except Exception as exc:
            log.warning("voice %s could not say %r: %s", self.name, text, exc)
            return None
        if len(mono) == 0:
            return None
        track = AudioTrack(mono.astype(np.float32), SR)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            track.write_wav(tmp)
            os.replace(tmp, path)
        except OSError as exc:
            log.warning("voice cache write failed for %s: %s", path, exc)
        return track


class KokoroVoice(CachedVoice):
    """Kokoro-82M via ``kokoro-onnx`` (CPU). The model loads lazily on the first uncached line."""

    def __init__(self, model_path: Path, voices_path: Path, voice: str, cache_dir: Path,
                 speed: float = KIDS_SPEED, lang: str = "en-us") -> None:
        super().__init__(cache_dir, speed)
        self.name = voice
        self.model_path = Path(model_path)
        self.voices_path = Path(voices_path)
        self.lang = lang
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                from kokoro_onnx import Kokoro

                self._model = Kokoro(str(self.model_path), str(self.voices_path))
            return self._model

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        model = self._load()
        samples, sr = model.create(text, voice=self.name, speed=self.speed, lang=self.lang)
        return np.asarray(samples, dtype=np.float32), int(sr)


def _model_path(model_dir: Path) -> Path | None:
    for name in (MODEL_FILES[0], *ALT_MODEL_FILES):
        if (model_dir / name).is_file():
            return model_dir / name
    return None


def get_voice_provider(settings) -> VoiceProvider | None:
    """The configured TTS voice, or ``None`` (with a logged reason) when it is not installed. Never raises."""
    try:
        if importlib.util.find_spec("kokoro_onnx") is None:
            log.info("learning-layer voice off: optional package 'kokoro-onnx' is not installed "
                     "(pip install 'ytagent[voice]')")
            return None
        model_dir = Path(settings.voice_model_dir)
        model = _model_path(model_dir)
        voices = model_dir / MODEL_FILES[1]
        if model is None or not voices.is_file():
            log.info("learning-layer voice off: put %s and %s in %s (kokoro-onnx GitHub releases, "
                     "tag model-files-v1.0)", MODEL_FILES[0], MODEL_FILES[1], model_dir)
            return None
        cache = Path(settings.production_dir) / "cache" / "voice"
        return KokoroVoice(model, voices, str(settings.voice_name), cache)
    except Exception as exc:
        log.warning("learning-layer voice off: %s", exc)
        return None
