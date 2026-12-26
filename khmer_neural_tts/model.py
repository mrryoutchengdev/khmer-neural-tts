"""Non-autoregressive FastSpeech-style Khmer Neural TTS Acoustic Model (PyTorch).

Architecture (built cleanly from scratch):
  Phoneme IDs -> Embedding + Positional Encoding
              -> N x FFTBlock (Multi-Head Self-Attention + Conv1D FFN)
              -> DurationPredictor (log-duration MSE training, speed control at infer)
              -> LengthRegulator (expands encoder states to mel frame length)
              -> M x FFTBlock Decoder
              -> Linear Mel Head (mel_before)
              -> 5-layer Conv1D PostNet Residual Refinement (mel_after)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TTSModelConfig:
    vocab_size: int = 80
    n_mels: int = 80
    d_model: int = 256
    encoder_layers: int = 4
    decoder_layers: int = 4
    n_heads: int = 4
    conv_filter_size: int = 1024
    conv_kernel_size: int = 9
    dropout: float = 0.1
    duration_filter_size: int = 256
    duration_kernel_size: int = 3
    postnet_channels: int = 256
    postnet_kernel_size: int = 5
    max_seq_len: int = 2048
    n_speakers: int = 1
    speaker_emb_dim: int = 0


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.pe.size(1)}")
        return x + self.pe[:, :seq_len, :]


class FFTBlock(nn.Module):
    """Feed-Forward Transformer block with Conv1D FFN (FastSpeech style)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        conv_filter_size: int,
        conv_kernel_size: int = 9,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)

        pad = (conv_kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(d_model, conv_filter_size, kernel_size=conv_kernel_size, padding=pad)
        self.conv2 = nn.Conv1d(conv_filter_size, d_model, kernel_size=1)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-attention with residual
        attn_out, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        x = self.norm1(x + self.drop1(attn_out))

        # Mask padded frames before Conv1D so padding never leaks into neighbors
        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

        # Conv1D FFN: (B, T, D) -> (B, D, T) -> (B, T, D)
        y = x.transpose(1, 2)
        y = F.relu(self.conv1(y))
        y = self.drop2(self.conv2(y)).transpose(1, 2)
        x = self.norm2(x + y)

        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return x


class DurationPredictor(nn.Module):
    """Predicts log(duration_frames + 1) per phoneme token."""

    def __init__(self, d_model: int, filter_size: int = 256, kernel_size: int = 3, dropout: float = 0.2):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(d_model, filter_size, kernel_size=kernel_size, padding=pad)
        self.norm1 = nn.LayerNorm(filter_size)
        self.conv2 = nn.Conv1d(filter_size, filter_size, kernel_size=kernel_size, padding=pad)
        self.norm2 = nn.LayerNorm(filter_size)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(filter_size, 1)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, T, D) -> returns (B, T) log-durations
        y = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        y = self.dropout(F.relu(self.norm1(y)))
        y = self.conv2(y.transpose(1, 2)).transpose(1, 2)
        y = self.dropout(F.relu(self.norm2(y)))
        out = self.linear(y).squeeze(-1)
        if pad_mask is not None:
            out = out.masked_fill(pad_mask, 0.0)
        return out


class LengthRegulator(nn.Module):
    """Expands phoneme-level hidden states (B, T_text, D) to mel-frame length (B, T_mel, D)."""

    def forward(
        self,
        x: torch.Tensor,
        durations: torch.Tensor,
        max_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_outputs = []
        lengths = []
        for b in range(x.size(0)):
            dur_b = durations[b].clamp(min=0).long()
            expanded = torch.repeat_interleave(x[b], dur_b, dim=0)
            if expanded.size(0) == 0:
                expanded = x[b, :1, :]
            batch_outputs.append(expanded)
            lengths.append(expanded.size(0))

        target_len = max_len if max_len is not None else max(lengths)
        out = x.new_zeros((x.size(0), target_len, x.size(2)))
        out_lengths = torch.tensor(lengths, device=x.device, dtype=torch.long).clamp(max=target_len)
        for b, exp in enumerate(batch_outputs):
            cur = min(exp.size(0), target_len)
            out[b, :cur, :] = exp[:cur, :]
        return out, out_lengths


class PostNet(nn.Module):
    """5-layer Conv1D residual network to sharpen predicted Mel spectrograms."""

    def __init__(self, n_mels: int = 80, channels: int = 256, kernel_size: int = 5, dropout: float = 0.2):
        super().__init__()
        pad = (kernel_size - 1) // 2
        layers = []
        in_ch = n_mels
        for i in range(4):
            layers.append(nn.Sequential(
                nn.Conv1d(in_ch, channels, kernel_size=kernel_size, padding=pad),
                nn.BatchNorm1d(channels),
                nn.Tanh(),
                nn.Dropout(dropout),
            ))
            in_ch = channels
        layers.append(nn.Sequential(
            nn.Conv1d(channels, n_mels, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(n_mels),
            nn.Dropout(dropout),
        ))
        self.net = nn.Sequential(*layers)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: (B, T, n_mels)
        return self.net(mel.transpose(1, 2)).transpose(1, 2)


class KhmerTTSModel(nn.Module):
    """Complete FastSpeech-style Acoustic Model for Khmer TTS."""

    def __init__(self, cfg: TTSModelConfig):
        super().__init__()
        self.cfg = cfg
        self.phoneme_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, cfg.max_seq_len)

        self.encoder = nn.ModuleList([
            FFTBlock(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                conv_filter_size=cfg.conv_filter_size,
                conv_kernel_size=cfg.conv_kernel_size,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.encoder_layers)
        ])

        self.duration_predictor = DurationPredictor(
            d_model=cfg.d_model,
            filter_size=cfg.duration_filter_size,
            kernel_size=cfg.duration_kernel_size,
            dropout=cfg.dropout,
        )
        self.length_regulator = LengthRegulator()

        self.decoder = nn.ModuleList([
            FFTBlock(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                conv_filter_size=cfg.conv_filter_size,
                conv_kernel_size=cfg.conv_kernel_size,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.decoder_layers)
        ])

        self.mel_linear = nn.Linear(cfg.d_model, cfg.n_mels)
        self.postnet = PostNet(
            n_mels=cfg.n_mels,
            channels=cfg.postnet_channels,
            kernel_size=cfg.postnet_kernel_size,
            dropout=cfg.dropout,
        )

        # Optional multi-speaker conditioning (e.g., Lyheng=0 male, Lyhour=1 female)
        if cfg.n_speakers > 1:
            spk_dim = cfg.speaker_emb_dim if cfg.speaker_emb_dim > 0 else cfg.d_model
            self.speaker_emb = nn.Embedding(cfg.n_speakers, spk_dim)
            self.speaker_proj = nn.Linear(spk_dim, cfg.d_model) if spk_dim != cfg.d_model else nn.Identity()
        else:
            self.speaker_emb = None
            self.speaker_proj = None

    def _make_pad_mask(self, lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        idx = torch.arange(max_len, device=lengths.device).unsqueeze(0)
        return idx >= lengths.unsqueeze(1)  # True where padded

    def _apply_speaker(
        self,
        enc_out: torch.Tensor,
        speaker_ids: Optional[torch.Tensor],
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.speaker_emb is None:
            return enc_out
        if speaker_ids is None:
            speaker_ids = torch.zeros(enc_out.size(0), device=enc_out.device, dtype=torch.long)
        spk_vec = self.speaker_proj(self.speaker_emb(speaker_ids)).unsqueeze(1)  # (B, 1, D)
        out = enc_out + spk_vec
        if pad_mask is not None:
            out = out.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return out

    def encode(self, token_ids: torch.Tensor, text_lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pad_mask = self._make_pad_mask(text_lengths, token_ids.size(1))
        x = self.phoneme_emb(token_ids)
        x = self.pos_enc(x)
        for block in self.encoder:
            x = block(x, key_padding_mask=pad_mask)
        return x, pad_mask

    def forward(
        self,
        token_ids: torch.Tensor,
        text_lengths: torch.Tensor,
        durations: torch.Tensor,
        mel_lengths: torch.Tensor,
        speaker_ids: Optional[torch.Tensor] = None,
    ) -> dict:
        enc_out, text_pad_mask = self.encode(token_ids, text_lengths)
        enc_out = self._apply_speaker(enc_out, speaker_ids, text_pad_mask)
        log_dur_pred = self.duration_predictor(enc_out, text_pad_mask)

        max_mel_len = int(mel_lengths.max().item())
        expanded, _ = self.length_regulator(enc_out, durations, max_len=max_mel_len)
        mel_pad_mask = self._make_pad_mask(mel_lengths, max_mel_len)

        dec_out = self.pos_enc(expanded)
        for block in self.decoder:
            dec_out = block(dec_out, key_padding_mask=mel_pad_mask)

        mel_before = self.mel_linear(dec_out)
        mel_after = mel_before + self.postnet(mel_before)
        mel_before = mel_before.masked_fill(mel_pad_mask.unsqueeze(-1), 0.0)
        mel_after = mel_after.masked_fill(mel_pad_mask.unsqueeze(-1), 0.0)

        return {
            "mel_before": mel_before,
            "mel_after": mel_after,
            "log_dur_pred": log_dur_pred,
            "text_pad_mask": text_pad_mask,
            "mel_pad_mask": mel_pad_mask,
        }

    @torch.no_grad()
    def infer(
        self,
        token_ids: torch.Tensor,
        speed: float = 1.0,
        speaker_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate mel spectrogram from a single phoneme sequence (1, T_text)."""
        self.eval()
        text_lengths = torch.tensor([token_ids.size(1)], device=token_ids.device, dtype=torch.long)
        enc_out, text_pad_mask = self.encode(token_ids, text_lengths)
        speaker_ids = None
        if self.speaker_emb is not None:
            sid = 0 if speaker_id is None else int(speaker_id)
            speaker_ids = torch.tensor([sid], device=token_ids.device, dtype=torch.long)
        enc_out = self._apply_speaker(enc_out, speaker_ids, text_pad_mask)
        log_dur_pred = self.duration_predictor(enc_out, text_pad_mask)
        # Convert log(d + 1) -> integer frame duration scaled by 1/speed
        dur_pred = (torch.exp(log_dur_pred) - 1.0).clamp(min=1.0)
        dur_scaled = torch.round(dur_pred / max(0.25, speed)).clamp(min=1.0).long()

        expanded, mel_lengths = self.length_regulator(enc_out, dur_scaled)
        dec_out = self.pos_enc(expanded)
        mel_pad_mask = self._make_pad_mask(mel_lengths, dec_out.size(1))
        for block in self.decoder:
            dec_out = block(dec_out, key_padding_mask=mel_pad_mask)

        mel_before = self.mel_linear(dec_out)
        mel_after = mel_before + self.postnet(mel_before)
        return mel_after.squeeze(0), dur_scaled.squeeze(0)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def estimate_heuristic_durations(token_len: int, mel_len: int, pad_tokens: int = 0) -> list[int]:
    """Fallback alignment generator when MFA (Montreal Forced Aligner) durations are absent.

    Distributes mel frames evenly across non-padding phoneme tokens so initial end-to-end
    training runs cleanly before adding forced alignments.
    """
    n_active = max(1, token_len - pad_tokens)
    base, rem = divmod(mel_len, n_active)
    durs = [base + (1 if i < rem else 0) for i in range(n_active)]
    return durs + [0] * pad_tokens
