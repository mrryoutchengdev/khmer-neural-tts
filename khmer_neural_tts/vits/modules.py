"""Core building blocks for VITS: WaveNet WN, Coupling Flows, Relative Attention, HiFi-GAN ResBlock."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, weight_norm


def init_weights(m: nn.Module, mean: float = 0.0, std: float = 0.01) -> None:
    classname = m.__class__.__name__
    if "Conv" in classname:
        m.weight.data.normal_(mean, std)


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def sequence_mask(lengths: torch.Tensor, max_length: Optional[int] = None) -> torch.Tensor:
    if max_length is None:
        max_length = int(lengths.max().item())
    x = torch.arange(max_length, dtype=lengths.dtype, device=lengths.device)
    return x.unsqueeze(0) < lengths.unsqueeze(1)  # True where valid


def slice_segments(x: torch.Tensor, ids_str: torch.Tensor, segment_size: int) -> torch.Tensor:
    ret = torch.zeros_like(x[:, :, :segment_size])
    for i in range(x.size(0)):
        idx_str = int(ids_str[i].item())
        idx_end = idx_str + segment_size
        ret[i] = x[i, :, idx_str:idx_end]
    return ret


def rand_slice_segments(x: torch.Tensor, x_lengths: torch.Tensor, segment_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    b, _, _ = x.size()
    ids_str_max = (x_lengths - segment_size + 1).clamp(min=1)
    ids_str = (torch.rand(b, device=x.device) * ids_str_max.float()).long()
    ret = slice_segments(x, ids_str, segment_size)
    return ret, ids_str


def generate_path(duration: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Build hard binary alignment matrix from integer durations (B, 1, T_x)."""
    b, _, t_y = mask.shape[0], mask.shape[2], mask.shape[3]
    t_x = duration.shape[2]
    cum_dur = torch.cumsum(duration, dim=2)  # (B, 1, T_x)
    cum_flat = cum_dur.view(b * t_x)
    path = sequence_mask(cum_flat, t_y).to(mask.dtype).view(b, t_x, t_y)
    path_shifted = F.pad(path, (0, 0, 1, 0))[:, :-1, :]
    path = (path - path_shifted).unsqueeze(1) * mask
    return path


class LayerNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)


class WN(nn.Module):
    """WaveNet dilated gated residual stack (used in PosteriorEncoder & Flows)."""

    def __init__(
        self,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        gin_channels: int = 0,
        p_dropout: float = 0.0,
    ):
        super().__init__()
        assert kernel_size % 2 == 1
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.gin_channels = gin_channels
        self.drop = nn.Dropout(p_dropout)

        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        if gin_channels > 0:
            self.cond_layer = weight_norm(
                nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1), name="weight"
            )

        for i in range(n_layers):
            dilation = dilation_rate ** i
            padding = (kernel_size * dilation - dilation) // 2
            self.in_layers.append(
                weight_norm(
                    nn.Conv1d(hidden_channels, 2 * hidden_channels, kernel_size, dilation=dilation, padding=padding),
                    name="weight",
                )
            )
            out_ch = 2 * hidden_channels if i < n_layers - 1 else hidden_channels
            self.res_skip_layers.append(
                weight_norm(nn.Conv1d(hidden_channels, out_ch, 1), name="weight")
            )

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: Optional[torch.Tensor] = None) -> torch.Tensor:
        output = torch.zeros_like(x)
        g_l = self.cond_layer(g) if (self.gin_channels > 0 and g is not None) else None
        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g_l is not None:
                offset = i * 2 * self.hidden_channels
                x_in = x_in + g_l[:, offset : offset + 2 * self.hidden_channels, :]
            t_act, s_act = x_in.chunk(2, dim=1)
            acts = self.drop(torch.tanh(t_act) * torch.sigmoid(s_act))
            res_skip = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                res, skip = res_skip.chunk(2, dim=1)
                x = (x + res) * x_mask
                output = output + skip
            else:
                output = output + res_skip
        return output * x_mask

    def remove_weight_norm(self) -> None:
        if self.gin_channels > 0:
            remove_weight_norm(self.cond_layer)
        for layer in self.in_layers:
            remove_weight_norm(layer)
        for layer in self.res_skip_layers:
            remove_weight_norm(layer)


class Flip(nn.Module):
    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: Optional[torch.Tensor] = None, reverse: bool = False):
        x = torch.flip(x, [1])
        if not reverse:
            return x, torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        return x


class ResidualCouplingLayer(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int = 5,
        dilation_rate: int = 1,
        n_layers: int = 4,
        p_dropout: float = 0.0,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.half_channels = channels // 2
        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = WN(hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels, p_dropout=p_dropout)
        self.post = nn.Conv1d(hidden_channels, self.half_channels, 1)
        self.post.weight.data.zero_()
        self.post.bias.data.zero_()

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: Optional[torch.Tensor] = None, reverse: bool = False):
        x0, x1 = x.split(self.half_channels, dim=1)
        h = self.pre(x0) * x_mask
        h = self.enc(h, x_mask, g=g)
        m = self.post(h) * x_mask
        if not reverse:
            x1 = (m + x1) * x_mask
            return torch.cat([x0, x1], dim=1), torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        x1 = (x1 - m) * x_mask
        return torch.cat([x0, x1], dim=1)


class ResidualCouplingBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int = 5,
        dilation_rate: int = 1,
        n_layers: int = 4,
        n_flows: int = 4,
        gin_channels: int = 0,
    ):
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(
                ResidualCouplingLayer(channels, hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
            )
            self.flows.append(Flip())

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: Optional[torch.Tensor] = None, reverse: bool = False):
        if not reverse:
            for flow in self.flows:
                x, _ = flow(x, x_mask, g=g, reverse=False)
        else:
            for flow in reversed(self.flows):
                x = flow(x, x_mask, g=g, reverse=True)
        return x


class RelPosMultiHeadAttention(nn.Module):
    """Multi-head self-attention with relative positional embeddings (VITS TextEncoder)."""

    def __init__(self, channels: int, out_channels: int, n_heads: int, p_dropout: float = 0.0, window_size: int = 4):
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.n_heads = n_heads
        self.k_channels = channels // n_heads
        self.window_size = window_size

        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, out_channels, 1)
        self.drop = nn.Dropout(p_dropout)

        rel_stddev = self.k_channels ** -0.5
        self.emb_rel_k = nn.Parameter(torch.randn(1, 2 * window_size + 1, self.k_channels) * rel_stddev)
        self.emb_rel_v = nn.Parameter(torch.randn(1, 2 * window_size + 1, self.k_channels) * rel_stddev)

    def _get_rel_embeddings(self, emb: torch.Tensor, length: int) -> torch.Tensor:
        pad_len = max(length - (self.window_size + 1), 0)
        start = max((self.window_size + 1) - length, 0)
        end = start + 2 * length - 1
        padded = F.pad(emb, (0, 0, pad_len, pad_len)) if pad_len > 0 else emb
        return padded[:, start:end]

    def _matmul_rel_keys(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, D), y: (1, 2T-1, D) -> (B, H, T, T)
        raw = torch.matmul(x, y.unsqueeze(0).transpose(-2, -1))
        b, h, t, _ = raw.shape
        raw = F.pad(raw, (0, 1))
        flat = raw.view(b, h, t * 2 * t)
        flat = F.pad(flat, (0, t - 1)).view(b, h, t + 1, 2 * t - 1)
        return flat[:, :, :t, t - 1 :]

    def _rel_to_abs(self, x: torch.Tensor) -> torch.Tensor:
        b, h, t, _ = x.shape
        x = F.pad(x, (0, 1)).view(b, h, t * 2 * t)
        x = F.pad(x, (0, t - 1)).view(b, h, t + 1, 2 * t - 1)
        return x[:, :, :t, t - 1 :]

    def _abs_to_rel(self, x: torch.Tensor) -> torch.Tensor:
        b, h, t, _ = x.shape
        x = F.pad(x, (0, t - 1)).view(b, h, t * (2 * t - 1))
        x = F.pad(x, (t, 0)).view(b, h, t, 2 * t)
        return x[:, :, :, 1:]

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        b, d, t = x.shape
        q = self.conv_q(x).view(b, self.n_heads, self.k_channels, t).transpose(2, 3)
        k = self.conv_k(x).view(b, self.n_heads, self.k_channels, t).transpose(2, 3)
        v = self.conv_v(x).view(b, self.n_heads, self.k_channels, t).transpose(2, 3)

        scores = torch.matmul(q / math.sqrt(self.k_channels), k.transpose(-2, -1))
        rel_k = self._get_rel_embeddings(self.emb_rel_k, t)
        rel_logits = torch.matmul(q / math.sqrt(self.k_channels), rel_k.unsqueeze(0).transpose(-2, -1))
        scores = scores + self._rel_to_abs(rel_logits)

        scores = scores.masked_fill(attn_mask == 0, -1e4)
        p_attn = self.drop(F.softmax(scores, dim=-1))

        out = torch.matmul(p_attn, v)
        rel_v = self._get_rel_embeddings(self.emb_rel_v, t)
        rel_weights = self._abs_to_rel(p_attn)
        out = out + torch.matmul(rel_weights, rel_v.unsqueeze(0))

        out = out.transpose(2, 3).contiguous().view(b, d, t)
        return self.conv_o(out)


class EncoderFFN(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, filter_channels: int, kernel_size: int = 3, p_dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=pad)
        self.conv2 = nn.Conv1d(filter_channels, out_channels, kernel_size, padding=pad)
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.conv1(x * x_mask))
        y = self.drop(y)
        y = self.conv2(y * x_mask)
        return y * x_mask


class ResBlock1(nn.Module):
    """HiFi-GAN Multi-Receptive Field residual block."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: Tuple[int, int, int] = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=get_padding(kernel_size, d)))
            for d in dilation
        ])
        self.convs1.apply(init_weights)
        self.convs2 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=get_padding(kernel_size, 1)))
            for _ in dilation
        ])
        self.convs2.apply(init_weights)

    def forward(self, x: torch.Tensor, x_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            if x_mask is not None:
                xt = xt * x_mask
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            if x_mask is not None:
                xt = xt * x_mask
            xt = c2(xt)
            x = xt + x
        return x * x_mask if x_mask is not None else x

    def remove_weight_norm(self) -> None:
        for l in self.convs1:
            remove_weight_norm(l)
        for l in self.convs2:
            remove_weight_norm(l)
