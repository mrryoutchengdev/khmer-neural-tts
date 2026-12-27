"""Complete end-to-end VITS Generator built from scratch in pure PyTorch.

Components:
  - TextEncoder (Khmer phoneme embedding + relative-position Transformer)
  - PosteriorEncoder (WaveNet stack over linear spectrogram)
  - ResidualCouplingBlock (normalizing flow linking posterior <-> prior)
  - Monotonic Alignment Search (MAS) during training (no external MFA needed!)
  - DurationPredictor (log-duration MSE)
  - HiFiGANDecoder (transposed-conv upsampler + Multi-Receptive Field fusion)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, weight_norm

from .mas import maximum_path_numpy
from .modules import (
    EncoderFFN,
    LayerNorm,
    RelPosMultiHeadAttention,
    ResBlock1,
    ResidualCouplingBlock,
    WN,
    generate_path,
    init_weights,
    rand_slice_segments,
    sequence_mask,
)


@dataclass
class VitsConfig:
    vocab_size: int = 60
    spec_channels: int = 513  # n_fft // 2 + 1 for n_fft=1024
    inter_channels: int = 192
    hidden_channels: int = 192
    filter_channels: int = 768
    n_heads: int = 2
    n_layers: int = 6
    kernel_size: int = 3
    p_dropout: float = 0.1
    upsample_rates: List[int] = field(default_factory=lambda: [8, 8, 2, 2])
    upsample_initial_channel: int = 512
    upsample_kernel_sizes: List[int] = field(default_factory=lambda: [16, 16, 4, 4])
    resblock_kernel_sizes: List[int] = field(default_factory=lambda: [3, 7, 11])
    resblock_dilation_sizes: List[List[int]] = field(
        default_factory=lambda: [[1, 3, 5], [1, 3, 5], [1, 3, 5]]
    )
    n_speakers: int = 1
    gin_channels: int = 0
    segment_size: int = 32  # mel/spec frames sliced per step (32 * 256 = 8192 samples)


class TextEncoder(nn.Module):
    def __init__(self, cfg: VitsConfig):
        super().__init__()
        self.hidden_channels = cfg.hidden_channels
        self.inter_channels = cfg.inter_channels
        self.emb = nn.Embedding(cfg.vocab_size, cfg.hidden_channels, padding_idx=0)
        nn.init.normal_(self.emb.weight, 0.0, cfg.hidden_channels ** -0.5)

        self.attn_layers = nn.ModuleList()
        self.norm1_layers = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm2_layers = nn.ModuleList()
        self.drop = nn.Dropout(cfg.p_dropout)

        for _ in range(cfg.n_layers):
            self.attn_layers.append(
                RelPosMultiHeadAttention(cfg.hidden_channels, cfg.hidden_channels, cfg.n_heads, p_dropout=cfg.p_dropout)
            )
            self.norm1_layers.append(LayerNorm(cfg.hidden_channels))
            self.ffn_layers.append(
                EncoderFFN(cfg.hidden_channels, cfg.hidden_channels, cfg.filter_channels, cfg.kernel_size, p_dropout=cfg.p_dropout)
            )
            self.norm2_layers.append(LayerNorm(cfg.hidden_channels))

        self.proj = nn.Conv1d(cfg.hidden_channels, cfg.inter_channels * 2, 1)

    def forward(self, x: torch.Tensor, x_lengths: torch.Tensor):
        x = self.emb(x) * math.sqrt(self.hidden_channels)
        x = x.transpose(1, -1)  # (B, C, T)
        x_mask = sequence_mask(x_lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)

        x = x * x_mask
        for attn, n1, ffn, n2 in zip(self.attn_layers, self.norm1_layers, self.ffn_layers, self.norm2_layers):
            y = attn(x, attn_mask)
            x = n1(x + self.drop(y))
            y = ffn(x, x_mask)
            x = n2(x + self.drop(y))
        x = x * x_mask

        stats = self.proj(x) * x_mask
        m, logs = stats.split(self.inter_channels, dim=1)
        return x, m, logs, x_mask


class PosteriorEncoder(nn.Module):
    def __init__(self, cfg: VitsConfig):
        super().__init__()
        self.out_channels = cfg.inter_channels
        self.pre = nn.Conv1d(cfg.spec_channels, cfg.hidden_channels, 1)
        self.enc = WN(
            hidden_channels=cfg.hidden_channels,
            kernel_size=5,
            dilation_rate=1,
            n_layers=12,
            gin_channels=cfg.gin_channels,
        )
        self.proj = nn.Conv1d(cfg.hidden_channels, cfg.inter_channels * 2, 1)

    def forward(self, y: torch.Tensor, y_lengths: torch.Tensor, g: Optional[torch.Tensor] = None):
        y_mask = sequence_mask(y_lengths, y.size(2)).unsqueeze(1).to(y.dtype)
        h = self.pre(y) * y_mask
        h = self.enc(h, y_mask, g=g)
        stats = self.proj(h) * y_mask
        m, logs = stats.split(self.out_channels, dim=1)
        z = (m + torch.randn_like(m) * torch.exp(logs)) * y_mask
        return z, m, logs, y_mask


class DurationPredictor(nn.Module):
    def __init__(self, in_channels: int, filter_channels: int = 256, kernel_size: int = 3, p_dropout: float = 0.2, gin_channels: int = 0):
        super().__init__()
        self.drop = nn.Dropout(p_dropout)
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_1 = LayerNorm(filter_channels)
        self.conv_2 = nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.norm_2 = LayerNorm(filter_channels)
        self.proj = nn.Conv1d(filter_channels, 1, 1)
        self.cond = nn.Conv1d(gin_channels, in_channels, 1) if gin_channels > 0 else None

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = torch.detach(x)
        if self.cond is not None and g is not None:
            x = x + self.cond(torch.detach(g))
        x = self.drop(F.relu(self.norm_1(self.conv_1(x * x_mask))))
        x = self.drop(F.relu(self.norm_2(self.conv_2(x * x_mask))))
        return self.proj(x * x_mask) * x_mask


class HiFiGANDecoder(nn.Module):
    def __init__(self, cfg: VitsConfig):
        super().__init__()
        self.num_kernels = len(cfg.resblock_kernel_sizes)
        self.num_upsamples = len(cfg.upsample_rates)
        self.conv_pre = nn.Conv1d(cfg.inter_channels, cfg.upsample_initial_channel, 7, 1, padding=3)

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(cfg.upsample_rates, cfg.upsample_kernel_sizes)):
            in_ch = cfg.upsample_initial_channel // (2 ** i)
            out_ch = cfg.upsample_initial_channel // (2 ** (i + 1))
            self.ups.append(
                weight_norm(nn.ConvTranspose1d(in_ch, out_ch, k, u, padding=(k - u) // 2))
            )
        self.ups.apply(init_weights)

        self.resblocks = nn.ModuleList()
        for i in range(self.num_upsamples):
            ch = cfg.upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(cfg.resblock_kernel_sizes, cfg.resblock_dilation_sizes):
                self.resblocks.append(ResBlock1(ch, k, tuple(d)))

        final_ch = cfg.upsample_initial_channel // (2 ** self.num_upsamples)
        self.conv_post = nn.Conv1d(final_ch, 1, 7, 1, padding=3, bias=False)
        self.cond = nn.Conv1d(cfg.gin_channels, cfg.upsample_initial_channel, 1) if cfg.gin_channels > 0 else None

    def forward(self, z: torch.Tensor, g: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.conv_pre(z)
        if self.cond is not None and g is not None:
            x = x + self.cond(g)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, 0.1)
            x = self.ups[i](x)
            xs = None
            for j in range(self.num_kernels):
                block = self.resblocks[i * self.num_kernels + j]
                xs = block(x) if xs is None else xs + block(x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x, 0.1)
        x = self.conv_post(x)
        return torch.tanh(x)

    def remove_weight_norm(self) -> None:
        for l in self.ups:
            remove_weight_norm(l)
        for block in self.resblocks:
            block.remove_weight_norm()


class VitsModel(nn.Module):
    """End-to-end VITS Generator (Text -> Waveform)."""

    def __init__(self, cfg: VitsConfig):
        super().__init__()
        self.cfg = cfg
        self.segment_size = cfg.segment_size

        self.enc_p = TextEncoder(cfg)
        self.dec = HiFiGANDecoder(cfg)
        self.enc_q = PosteriorEncoder(cfg)
        self.flow = ResidualCouplingBlock(
            channels=cfg.inter_channels,
            hidden_channels=cfg.hidden_channels,
            kernel_size=5,
            dilation_rate=1,
            n_layers=4,
            n_flows=4,
            gin_channels=cfg.gin_channels,
        )
        self.dp = DurationPredictor(
            in_channels=cfg.hidden_channels,
            filter_channels=256,
            kernel_size=3,
            p_dropout=0.2,
            gin_channels=cfg.gin_channels,
        )
        if cfg.n_speakers > 1 and cfg.gin_channels > 0:
            self.emb_g = nn.Embedding(cfg.n_speakers, cfg.gin_channels)
        else:
            self.emb_g = None

    def _speaker_cond(self, sid: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if self.emb_g is None or sid is None:
            return None
        return self.emb_g(sid).unsqueeze(-1)  # (B, gin_channels, 1)

    def forward(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        y: torch.Tensor,
        y_lengths: torch.Tensor,
        sid: Optional[torch.Tensor] = None,
    ):
        x_h, m_p, logs_p, x_mask = self.enc_p(x, x_lengths)
        g = self._speaker_cond(sid)

        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g)
        z_p = self.flow(z, y_mask, g=g)

        with torch.no_grad():
            z_p_f = z_p.float()
            m_p_f = m_p.float()
            logs_p_f = logs_p.float().clamp(min=-10.0, max=10.0)
            s_p_sq_r = torch.exp(-2.0 * logs_p_f)  # (B, C, T_x)
            neg_cent1 = torch.sum(-0.5 * math.log(2.0 * math.pi) - logs_p_f, dim=1, keepdim=True).transpose(1, 2)  # (B, T_x, 1)
            neg_cent2 = torch.matmul(-0.5 * (z_p_f.transpose(1, 2) ** 2), s_p_sq_r).transpose(1, 2)  # (B, T_x, T_y)
            neg_cent3 = torch.matmul(z_p_f.transpose(1, 2), m_p_f * s_p_sq_r).transpose(1, 2)
            neg_cent4 = torch.sum(-0.5 * (m_p_f ** 2) * s_p_sq_r, dim=1, keepdim=True).transpose(1, 2)
            neg_cent = neg_cent1 + neg_cent2 + neg_cent3 + neg_cent4

            # x_mask: (B, 1, T_x) -> (B, 1, T_x, 1); y_mask: (B, 1, T_y) -> (B, 1, 1, T_y)
            attn_mask = (x_mask.unsqueeze(3) * y_mask.unsqueeze(2)).squeeze(1)  # (B, T_x, T_y)
            attn_np = maximum_path_numpy(neg_cent.cpu().numpy(), attn_mask.float().cpu().numpy())
            attn = torch.from_numpy(attn_np).to(device=x.device, dtype=z_p.dtype).unsqueeze(1)  # (B, 1, T_x, T_y)

        # Duration loss (log-domain MSE)
        w = attn.sum(dim=3)  # (B, 1, T_x)
        logw = torch.log(w + 1e-6) * x_mask
        logw_pred = self.dp(x_h, x_mask, g=g)
        l_length = torch.sum((logw_pred - logw) ** 2, dim=[1, 2]) / torch.sum(x_mask, dim=[1, 2]).clamp(min=1.0)

        # Expand prior stats to frame length via MAS alignment
        m_p_exp = torch.matmul(attn.squeeze(1).transpose(1, 2), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p_exp = torch.matmul(attn.squeeze(1).transpose(1, 2), logs_p.transpose(1, 2)).transpose(1, 2)

        # Slice random latent segment for HiFi-GAN decoder training
        z_slice, ids_slice = rand_slice_segments(z, y_lengths, self.segment_size)
        o = self.dec(z_slice, g=g)

        return o, l_length, attn, ids_slice, x_mask, y_mask, (z, z_p, m_p_exp, logs_p_exp, m_q, logs_q)

    @torch.no_grad()
    def infer(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        sid: Optional[torch.Tensor] = None,
        noise_scale: float = 0.667,
        length_scale: float = 1.0,
        max_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        x_h, m_p, logs_p, x_mask = self.enc_p(x, x_lengths)
        g = self._speaker_cond(sid)

        logw = self.dp(x_h, x_mask, g=g)
        w = torch.exp(logw) * x_mask * length_scale
        w_ceil = torch.ceil(w).clamp(min=1.0) * x_mask
        y_lengths = torch.clamp_min(torch.sum(w_ceil, dim=[1, 2]), 1).long()
        y_mask = sequence_mask(y_lengths, None).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(3) * y_mask.unsqueeze(2)
        attn = generate_path(w_ceil, attn_mask)

        m_p_exp = torch.matmul(attn.squeeze(1).transpose(1, 2), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p_exp = torch.matmul(attn.squeeze(1).transpose(1, 2), logs_p.transpose(1, 2)).transpose(1, 2)

        z_p = m_p_exp + torch.randn_like(m_p_exp) * torch.exp(logs_p_exp) * noise_scale
        z = self.flow(z_p, y_mask, g=g, reverse=True)
        z_in = z[:, :, :max_len] if max_len is not None else z
        o = self.dec(z_in * y_mask[:, :, : z_in.size(2)], g=g)
        return o, attn

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
