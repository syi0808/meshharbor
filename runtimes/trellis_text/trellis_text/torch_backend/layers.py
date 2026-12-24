"""TRELLIS transformer layers for one object: tokens are (N, C) without a batch axis.

With a batch of one, the dense and the sparse transformer blocks of TRELLIS are the same
computation, so both flow models use these. Parameter names are those of the checkpoints.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm32(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


class MultiHeadRMSNorm(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.empty(heads, dim))

    def forward(self, x):
        return (F.normalize(x.float(), dim=-1) * self.gamma * self.scale).to(x.dtype)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.half = frequency_embedding_size // 2

    def forward(self, t, device):
        steps = torch.arange(self.half, dtype=torch.float32, device=device)
        phases = t * torch.exp(-math.log(10000) * steps / self.half)
        return self.mlp(torch.cat([phases.cos(), phases.sin()])[None])


def position_embedding(coords, channels):
    """Sine and cosine of every coordinate, padded with zeros to `channels`."""
    count = channels // coords.shape[1] // 2
    steps = torch.arange(count, dtype=torch.float32, device=coords.device)
    phases = coords.reshape(-1, 1).float() * (1.0 / 10000 ** (steps / count))
    embedding = torch.cat([phases.sin(), phases.cos()], dim=-1).reshape(len(coords), -1)
    return F.pad(embedding, (0, channels - embedding.shape[1]))


def attention(q, k, v):
    """Attention between (N, heads, dim) queries and (M, heads, dim) keys and values."""
    h = F.scaled_dot_product_attention(*(x.transpose(0, 1)[None] for x in (q, k, v)))
    return h[0].transpose(0, 1)


def window_order(coords, size, shift):
    """Rows sorted by window, and the number of rows in each window."""
    _, window, counts = torch.unique(
        (coords + shift) // size, dim=0, return_inverse=True, return_counts=True)
    return torch.argsort(window, stable=True), counts.tolist()


def windowed_attention(q, k, v, order, counts):
    """Attention inside each window. Windows of the same size share one call."""
    starts, start = {}, 0
    for count in counts:
        starts.setdefault(count, []).append(start)
        start += count
    out = torch.empty_like(v)
    for count, first in starts.items():
        rows = torch.tensor(first, device=order.device)[:, None] + torch.arange(count, device=order.device)
        rows = order[rows]
        h = F.scaled_dot_product_attention(*(x[rows].transpose(1, 2) for x in (q, k, v)))
        out[rows] = h.transpose(1, 2)
    return out


class Attention(nn.Module):
    def __init__(self, channels, heads, context_channels=None, qk_rms_norm=False):
        super().__init__()
        self.heads = heads
        self.cross = context_channels is not None
        if self.cross:
            self.to_q = nn.Linear(channels, channels)
            self.to_kv = nn.Linear(context_channels, channels * 2)
        else:
            self.to_qkv = nn.Linear(channels, channels * 3)
        self.qk_rms_norm = qk_rms_norm
        if qk_rms_norm:
            self.q_rms_norm = MultiHeadRMSNorm(channels // heads, heads)
            self.k_rms_norm = MultiHeadRMSNorm(channels // heads, heads)
        self.to_out = nn.Linear(channels, channels)

    def forward(self, x, context=None, windows=None):
        if self.cross:
            q = self.to_q(x).unflatten(-1, (self.heads, -1))
            k, v = self.to_kv(context).unflatten(-1, (2, self.heads, -1)).unbind(1)
        else:
            q, k, v = self.to_qkv(x).unflatten(-1, (3, self.heads, -1)).unbind(1)
        if self.qk_rms_norm:
            q, k = self.q_rms_norm(q), self.k_rms_norm(k)
        h = attention(q, k, v) if windows is None else windowed_attention(q, k, v, *windows)
        return self.to_out(h.flatten(1))


class FeedForward(nn.Module):
    def __init__(self, channels, ratio):
        super().__init__()
        hidden = int(channels * ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, channels))

    def forward(self, x):
        return self.mlp(x)


class ModulatedCrossBlock(nn.Module):
    """Self-attention, cross-attention and MLP, modulated by the timestep."""

    def __init__(self, channels, context_channels, heads, ratio, qk_rms_norm, qk_rms_norm_cross):
        super().__init__()
        self.norm1 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm3 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(channels, heads, qk_rms_norm=qk_rms_norm)
        self.cross_attn = Attention(channels, heads, context_channels, qk_rms_norm_cross)
        self.mlp = FeedForward(channels, ratio)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(channels, 6 * channels))

    def forward(self, x, mod, context):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(mod).chunk(6, dim=1))
        x = x + self.self_attn(self.norm1(x) * (1 + scale_msa) + shift_msa) * gate_msa
        x = x + self.cross_attn(self.norm2(x), context)
        return x + self.mlp(self.norm3(x) * (1 + scale_mlp) + shift_mlp) * gate_mlp


class WindowBlock(nn.Module):
    """Shifted-window self-attention and MLP."""

    def __init__(self, channels, heads, ratio, qk_rms_norm):
        super().__init__()
        self.norm1 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(channels, heads, qk_rms_norm=qk_rms_norm)
        self.mlp = FeedForward(channels, ratio)

    def forward(self, x, windows):
        x = x + self.attn(self.norm1(x), windows=windows)
        return x + self.mlp(self.norm2(x))
