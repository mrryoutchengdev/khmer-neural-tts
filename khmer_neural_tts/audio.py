"""Audio I/O, preprocessing, Mel-spectrogram extraction, and Griffin-Lim vocoder.

Works with pure Python stdlib for WAV reading/writing, trimming, normalization,
and resampling. Uses vectorized NumPy automatically when installed for fast
STFT, Log-Mel spectrogram computation, and Griffin-Lim phase reconstruction.
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import List, Tuple

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False


def read_wav(path: Path) -> Tuple[List[float], int]:
    """Read PCM16/PCM8 mono or stereo WAV and return (mono_samples[-1..1], sample_rate)."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        total = len(raw) // 2
        ints = struct.unpack(f"<{total}h", raw)
        scale = 32768.0
    elif sampwidth == 1:
        ints = [b - 128 for b in raw]
        scale = 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit")

    if n_channels == 1:
        return [s / scale for s in ints], sample_rate

    mono: List[float] = []
    for i in range(0, len(ints), n_channels):
        mono.append(sum(ints[i : i + n_channels]) / (n_channels * scale))
    return mono, sample_rate


def write_wav(path: Path, samples, sample_rate: int = 22050) -> None:
    """Write float samples in [-1, 1] as 16-bit mono PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = bytearray()
    for s in samples:
        clamped = max(-1.0, min(1.0, float(s)))
        val = int(round(clamped * 32767.0))
        pcm.extend(struct.pack("<h", val))

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(pcm))


def resample_linear(samples: List[float], orig_sr: int, target_sr: int) -> List[float]:
    """Simple linear interpolation resampler."""
    if orig_sr == target_sr or not samples:
        return samples
    ratio = orig_sr / target_sr
    out_len = max(1, int(round(len(samples) / ratio)))
    out: List[float] = []
    last = len(samples) - 1
    for i in range(out_len):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        if idx >= last:
            out.append(samples[last])
        else:
            out.append(samples[idx] * (1.0 - frac) + samples[idx + 1] * frac)
    return out


def trim_silence(samples: List[float], threshold: float = 0.012, margin: int = 256) -> List[float]:
    """Trim leading and trailing low-energy silence."""
    if not samples:
        return samples
    start = 0
    end = len(samples) - 1
    while start < end and abs(samples[start]) < threshold:
        start += 1
    while end > start and abs(samples[end]) < threshold:
        end -= 1
    start = max(0, start - margin)
    end = min(len(samples), end + margin + 1)
    return samples[start:end]


def normalize_peak(samples: List[float], target_peak: float = 0.92) -> List[float]:
    """Scale waveform so peak absolute amplitude equals target_peak."""
    if not samples:
        return samples
    peak = max(abs(x) for x in samples)
    if peak < 1e-8:
        return samples
    gain = target_peak / peak
    return [x * gain for x in samples]


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank_np(
    sample_rate: int = 22050,
    n_fft: int = 1024,
    n_mels: int = 80,
    fmin: float = 50.0,
    fmax: float = 8000.0,
):
    """Build triangular HTK Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    if not HAS_NUMPY:
        raise RuntimeError("NumPy is required for Mel filterbank. Run: pip install -r requirements-train.txt")
    mel_min = _hz_to_mel(fmin)
    mel_max = _hz_to_mel(min(fmax, sample_rate / 2.0))
    mels = np.linspace(mel_min, mel_max, n_mels + 2)
    hzs = np.array([_mel_to_hz(m) for m in mels])
    bins = np.floor((n_fft + 1) * hzs / sample_rate).astype(int)

    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


def compute_log_mel_np(
    samples,
    sample_rate: int = 22050,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    n_mels: int = 80,
    fmin: float = 50.0,
    fmax: float = 8000.0,
):
    """Compute log-Mel spectrogram of shape (T, n_mels) using NumPy."""
    if not HAS_NUMPY:
        raise RuntimeError("NumPy is required for Mel extraction. Run: pip install -r requirements-train.txt")
    wav = np.asarray(samples, dtype=np.float32)
    pad = n_fft // 2
    wav_padded = np.pad(wav, (pad, pad), mode="reflect" if len(wav) > pad else "constant")

    window = np.hanning(win_length).astype(np.float32)
    if win_length < n_fft:
        left_pad = (n_fft - win_length) // 2
        right_pad = n_fft - win_length - left_pad
        window = np.pad(window, (left_pad, right_pad))

    n_frames = 1 + max(0, (len(wav_padded) - n_fft) // hop_length)
    mag = np.zeros((n_frames, n_fft // 2 + 1), dtype=np.float32)
    for t in range(n_frames):
        start = t * hop_length
        frame = wav_padded[start : start + n_fft] * window
        spec = np.fft.rfft(frame)
        mag[t] = np.abs(spec)

    fb = build_mel_filterbank_np(sample_rate, n_fft, n_mels, fmin, fmax)
    mel = np.dot(mag, fb.T)
    log_mel = np.log(np.clip(mel, a_min=1e-5, a_max=None))
    return log_mel.astype(np.float32)


def griffin_lim_from_mel_np(
    log_mel,
    sample_rate: int = 22050,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    n_mels: int = 80,
    fmin: float = 50.0,
    fmax: float = 8000.0,
    n_iter: int = 40,
):
    """Reconstruct time-domain waveform from log-Mel spectrogram (T, n_mels) via Griffin-Lim."""
    if not HAS_NUMPY:
        raise RuntimeError("NumPy is required for Griffin-Lim vocoder.")
    mel = np.exp(np.clip(log_mel, a_min=-11.5, a_max=5.0))
    fb = build_mel_filterbank_np(sample_rate, n_fft, n_mels, fmin, fmax)
    fb_pinv = np.linalg.pinv(fb)
    mag = np.maximum(0.0, np.dot(mel, fb_pinv.T))  # (T, n_freqs)

    window = np.hanning(win_length).astype(np.float32)
    if win_length < n_fft:
        left_pad = (n_fft - win_length) // 2
        right_pad = n_fft - win_length - left_pad
        window = np.pad(window, (left_pad, right_pad))

    rng = np.random.default_rng(42)
    angles = np.exp(2j * np.pi * rng.random(mag.shape))
    spec = mag * angles

    n_frames = mag.shape[0]
    sig_len = (n_frames - 1) * hop_length + n_fft

    def _istft(s):
        out = np.zeros(sig_len, dtype=np.float32)
        win_sum = np.zeros(sig_len, dtype=np.float32)
        win_sq = window ** 2
        for t in range(n_frames):
            start = t * hop_length
            frame = np.fft.irfft(s[t], n=n_fft).astype(np.float32) * window
            out[start : start + n_fft] += frame
            win_sum[start : start + n_fft] += win_sq
        nz = win_sum > 1e-8
        out[nz] /= win_sum[nz]
        return out

    def _stft(y):
        out = np.zeros((n_frames, n_fft // 2 + 1), dtype=np.complex64)
        for t in range(n_frames):
            start = t * hop_length
            frame = y[start : start + n_fft] * window
            out[t] = np.fft.rfft(frame)
        return out

    y = _istft(spec)
    for _ in range(n_iter):
        est = _stft(y)
        phase = np.exp(1j * np.angle(est))
        y = _istft(mag * phase)

    pad = n_fft // 2
    if len(y) > 2 * pad:
        y = y[pad:-pad]
    return np.array(normalize_peak(y.tolist(), 0.9), dtype=np.float32)


def get_wav_duration_seconds(path: Path) -> float:
    """Fast WAV duration helper without loading all audio frames."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        return wf.getnframes() / sr if sr else 0.0


def get_wav_info(path: Path) -> dict:
    """Inspect WAV header metadata."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        frames = wf.getnframes()
        return {
            "sample_rate": sr,
            "channels": wf.getnchannels(),
            "sample_width_bits": wf.getsampwidth() * 8,
            "duration_sec": round(frames / sr, 3) if sr else 0.0,
        }
