"""PyTorch STFT linear spectrogram and Mel-spectrogram helpers for VITS."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

_MEL_BASIS_CACHE: Dict[Tuple[int, int, int, float, float, str], torch.Tensor] = {}
_HANN_WINDOW_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def get_mel_basis(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
    device: torch.device,
) -> torch.Tensor:
    key = (sample_rate, n_fft, n_mels, float(fmin), float(fmax), str(device))
    if key in _MEL_BASIS_CACHE:
        return _MEL_BASIS_CACHE[key]

    mel_min = _hz_to_mel(fmin)
    mel_max = _hz_to_mel(min(fmax, sample_rate / 2.0))
    mels = torch.linspace(mel_min, mel_max, n_mels + 2)
    hzs = torch.tensor([_mel_to_hz(float(m)) for m in mels], dtype=torch.float32)
    bins = torch.floor((n_fft + 1) * hzs / sample_rate).long()

    n_freqs = n_fft // 2 + 1
    fb = torch.zeros((n_mels, n_freqs), dtype=torch.float32)
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if center > left:
            fb[m - 1, left:center] = (torch.arange(left, center, dtype=torch.float32) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - torch.arange(center, right, dtype=torch.float32)) / (right - center)

    fb = fb.to(device)
    _MEL_BASIS_CACHE[key] = fb
    return fb


def get_hann_window(win_length: int, device: torch.device) -> torch.Tensor:
    key = (win_length, str(device))
    if key not in _HANN_WINDOW_CACHE:
        _HANN_WINDOW_CACHE[key] = torch.hann_window(win_length, device=device)
    return _HANN_WINDOW_CACHE[key]


def spectrogram_torch(
    y: torch.Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    center: bool = False,
) -> torch.Tensor:
    """Compute linear magnitude spectrogram (B, n_fft//2+1, T_frames) from waveform (B, T_wav)."""
    pad = (n_fft - hop_length) // 2
    y_pad = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    window = get_hann_window(win_length, y.device)
    spec = torch.stft(
        y_pad,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-6)
    return mag


def spec_to_mel_torch(
    spec: torch.Tensor,
    n_fft: int = 1024,
    n_mels: int = 80,
    sample_rate: int = 22050,
    fmin: float = 0.0,
    fmax: float = 8000.0,
) -> torch.Tensor:
    """Convert linear magnitude spectrogram (B, F, T) to log-Mel spectrogram (B, n_mels, T)."""
    fb = get_mel_basis(sample_rate, n_fft, n_mels, fmin, fmax, spec.device)
    mel = torch.matmul(fb, spec)
    return torch.log(torch.clamp(mel, min=1e-5))


def mel_spectrogram_torch(
    y: torch.Tensor,
    n_fft: int = 1024,
    n_mels: int = 80,
    sample_rate: int = 22050,
    hop_length: int = 256,
    win_length: int = 1024,
    fmin: float = 0.0,
    fmax: float = 8000.0,
    center: bool = False,
) -> torch.Tensor:
    """Compute log-Mel spectrogram directly from waveform (B, T_wav)."""
    spec = spectrogram_torch(y, n_fft=n_fft, hop_length=hop_length, win_length=win_length, center=center)
    return spec_to_mel_torch(spec, n_fft=n_fft, n_mels=n_mels, sample_rate=sample_rate, fmin=fmin, fmax=fmax)
