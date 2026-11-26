"""Small numpy DSP helpers shared by the synthesiser, SFX, music beds and mixer (no scipy)."""

from __future__ import annotations

import zlib

import numpy as np

SR = 48_000


def stable_seed(*parts: object) -> int:
    """Deterministic 32-bit seed from strings/numbers (Python's ``hash`` is salted per process)."""
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def midi_hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def db_to_amp(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def amp_to_db(amp: float) -> float:
    return float(20.0 * np.log10(max(amp, 1e-12)))


def times(n: int, sr: int) -> np.ndarray:
    return np.arange(n, dtype=np.float64) / sr


def attack_ramp(n: int, sr: int, attack_s: float) -> np.ndarray:
    """Raised-cosine 0->1 ramp over ``attack_s`` followed by ones (no click at the onset)."""
    env = np.ones(n)
    a = min(n, max(1, int(attack_s * sr)))
    env[:a] = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, a))
    return env


def fade_tail(x: np.ndarray, frac: float = 0.2, min_samples: int = 64) -> np.ndarray:
    """Cosine fade over the last ``frac`` of a buffer so truncated tails never click."""
    n = len(x)
    k = min(n, max(min_samples, int(n * frac)))
    if k > 0:
        x[n - k:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, k))
    return x


def truncate(x: np.ndarray, seconds: float, sr: int, fade_s: float = 0.04) -> np.ndarray:
    """A copy of ``x`` cut to ``seconds`` with a cosine fade at the cut (a hard cut clicks)."""
    n = min(len(x), max(1, int(seconds * sr)))
    y = np.array(x[:n], dtype=np.float64)
    k = min(n, max(1, int(fade_s * sr)))
    y[n - k:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, k))
    return y


def soft_highs(freqs: np.ndarray, corner: float = 6000.0, order: int = 4) -> np.ndarray:
    """Gentle low-pass curve: no harsh highs anywhere in the kids' mix."""
    return 1.0 / np.sqrt(1.0 + (np.maximum(freqs, 0.0) / corner) ** order)


def band(freqs: np.ndarray, center: np.ndarray | float, width_oct: float) -> np.ndarray:
    """Gaussian band-pass in log-frequency (``width_oct`` = standard deviation in octaves)."""
    f = np.maximum(freqs, 1.0)
    return np.exp(-0.5 * (np.log2(f / center) / width_oct) ** 2)


def fft_filter(x: np.ndarray, sr: int, gain_fn) -> np.ndarray:
    """Zero-phase static filter: multiply the spectrum by ``gain_fn(freqs)``. Pads to avoid wrap-around."""
    n = len(x)
    pad = 1 << int(np.ceil(np.log2(n + 2048)))
    spec = np.fft.rfft(x, pad)
    spec *= gain_fn(np.fft.rfftfreq(pad, 1.0 / sr))
    return np.fft.irfft(spec, pad)[:n]


def shaped_noise(rng: np.random.Generator, n: int, sr: int, gain_fn, frame: int = 1024) -> np.ndarray:
    """Noise whose spectrum changes over time: ``gain_fn(t[:, None], f[None, :]) -> (frames, bins)``.

    Each frame is independent white noise shaped in the frequency domain, Hann-windowed and overlap-added at 50 %,
    which sums to unity gain: a cheap, vectorised time-varying filter for whooshes and squishes.
    """
    hop = frame // 2
    frames = n // hop + 2
    noise = rng.standard_normal((frames, frame))
    spec = np.fft.rfft(noise, axis=1)
    t = (np.arange(frames) * hop - hop / 2) / sr
    spec *= gain_fn(t[:, None], np.fft.rfftfreq(frame, 1.0 / sr)[None, :])
    seg = np.fft.irfft(spec, frame, axis=1) * np.hanning(frame + 1)[:frame]
    out = np.zeros(frames * hop + frame)
    for i in range(frames):  # frames ~ n / 512: cheap
        out[i * hop:i * hop + frame] += seg[i]
    return out[hop:hop + n] / np.sqrt(frame / 2)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Band-limited FFT resampling along axis 0 (used for voice clips, which are short)."""
    if sr_in == sr_out or len(x) == 0:
        return np.asarray(x, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    pad = 512
    xp = np.concatenate([np.zeros((pad,) + x.shape[1:]), x, np.zeros((pad,) + x.shape[1:])])
    n_in = len(xp)
    n_out = int(round(n_in * sr_out / sr_in))
    spec = np.fft.rfft(xp, axis=0)
    bins = n_out // 2 + 1
    out_spec = np.zeros((bins,) + spec.shape[1:], dtype=complex)
    k = min(bins, spec.shape[0])
    out_spec[:k] = spec[:k]
    y = np.fft.irfft(out_spec, n_out, axis=0) * (n_out / n_in)
    p_out = int(round(pad * sr_out / sr_in))
    return y[p_out:p_out + int(round(len(x) * sr_out / sr_in))]


def pitch_shift(x: np.ndarray, ratio: float) -> np.ndarray:
    """Varispeed shift (shorter and higher for ratio > 1) by linear interpolation; fine for soft SFX."""
    if abs(ratio - 1.0) < 1e-6:
        return x
    n_out = max(1, int(len(x) / ratio))
    return np.interp(np.arange(n_out) * ratio, np.arange(len(x)), x)


def pan_gains(pan: float, width: float = 0.8) -> tuple[float, float]:
    """Constant-power pan (unity in both channels at centre); ``width`` < 1 keeps sounds out of one ear."""
    theta = (float(np.clip(pan * width, -1.0, 1.0)) + 1.0) * np.pi / 4.0
    return float(np.cos(theta) * np.sqrt(2.0)), float(np.sin(theta) * np.sqrt(2.0))


def normalize_peak(x: np.ndarray, peak: float = 1.0) -> np.ndarray:
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    return x * (peak / m) if m > 1e-12 else x


def normalize_onset(x: np.ndarray, sr: int, rms_db: float = -12.0, window_s: float = 0.25,
                    max_peak: float = 2.0) -> np.ndarray:
    """Scale so the RMS of the first ``window_s`` (the part the ear judges) is ``rms_db``; caps the peak.

    Peak normalisation makes spiky sounds (plucks, grains) far quieter than round ones; this keeps every note and
    effect at a similar perceived level so per-kind gains mean what they say.
    """
    head = x[: max(1, int(window_s * sr))]
    rms = float(np.sqrt(np.mean(np.asarray(head, dtype=np.float64) ** 2))) if len(head) else 0.0
    if rms < 1e-12:
        return x
    gain = 10 ** (rms_db / 20) / rms
    peak = float(np.max(np.abs(x))) * gain
    if peak > max_peak:
        gain *= max_peak / peak
    return x * gain


def true_peak(x: np.ndarray, threshold: float = 0.5) -> float:
    """4x-oversampled peak (ITU-R BS.1770 style) of a mono/stereo signal, checked only around loud samples."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    sample_peak = float(np.max(np.abs(x))) if len(x) else 0.0
    taps = 8  # half-length of the windowed-sinc interpolator
    k = np.arange(-taps + 1, taps + 1)
    phases = [np.sinc(k - f) * np.hanning(2 * taps + 1)[1:] for f in (0.25, 0.5, 0.75)]
    best = sample_peak
    padded = np.pad(x, ((taps, taps), (0, 0)))
    for c in range(x.shape[1]):
        idx = np.nonzero(np.abs(x[:, c]) > threshold * sample_peak)[0]
        if len(idx) == 0:
            continue
        windows = padded[idx[:, None] + taps + k[None, :], c]
        for ph in phases:
            best = max(best, float(np.max(np.abs(windows @ ph))))
    return best


def block_rms(x: np.ndarray, block: int) -> np.ndarray:
    """RMS per block of a mono or stereo signal (stereo: mean power of both channels)."""
    n = len(x) // block * block
    if n == 0:
        return np.zeros(0)
    p = np.asarray(x[:n], dtype=np.float64) ** 2
    if p.ndim == 2:
        p = p.mean(axis=1)
    return np.sqrt(p.reshape(-1, block).mean(axis=1))
