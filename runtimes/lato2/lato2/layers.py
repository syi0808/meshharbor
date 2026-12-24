"""Layers shared by the LATO.2 and TRELLIS models, for one object at a time.

Tokens are (N, C) without a batch axis. For a batch of one, the masked and packed attention
of the original code is plain attention over all tokens. Parameter names are those of the
checkpoints. Adapted from LoHhhha/LATO.2, whose modules come from microsoft/TRELLIS and
VAST-AI-Research (MIT).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def require(condition, what):
    if not condition:
        raise ValueError(f"Unsupported LATO.2 model configuration: {what}.")


class SparseTensor:
    """`feats` (N, C) on `coords` (N, 3). `cache` holds what depends on the cells only."""

    def __init__(self, feats, coords, cache=None):
        if len(feats) != len(coords) or coords.shape[1] != 3:
            raise ValueError("Sparse features need one (x, y, z) cell per row.")
        self.feats = feats
        self.coords = coords
        self.cache = {} if cache is None else cache

    def replace(self, feats):
        return SparseTensor(feats, self.coords, self.cache)

    def select(self, rows):
        return SparseTensor(self.feats[rows], self.coords[rows])


def subdivide(x):
    """Replace every cell with its eight children."""
    steps = torch.tensor([0, 1], device=x.coords.device, dtype=x.coords.dtype)
    children = torch.cartesian_prod(steps, steps, steps)
    coords = (x.coords[:, None] * 2 + children).reshape(-1, 3)
    return SparseTensor(x.feats.repeat_interleave(8, dim=0), coords)


class LayerNorm32(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


class SparseGroupNorm32(nn.GroupNorm):
    """Normalizes over all cells of the object, in float32."""

    def forward(self, feats):
        normalized = F.group_norm(
            feats.T[None].float(), self.num_groups, self.weight, self.bias, self.eps)
        return normalized[0].T.type(feats.dtype)


class MultiHeadRMSNorm(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.scale = width ** 0.5
        self.gamma = nn.Parameter(torch.empty(heads, width))

    def forward(self, x):
        return (F.normalize(x.float(), dim=-1) * self.gamma * self.scale).type(x.dtype)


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


def axis_phases(coords, count):
    """The angle of every coordinate at `count` frequencies. (N, axes, count)"""
    steps = torch.arange(count, dtype=torch.float32, device=coords.device)
    return coords[..., None].float() * (1.0 / 10000 ** (steps / count))


def position_embedding(coords, channels):
    """Sine and cosine of every coordinate, padded with zeros to `channels`."""
    phases = axis_phases(coords, channels // coords.shape[1] // 2)
    embedding = torch.cat([phases.sin(), phases.cos()], dim=-1).flatten(1)
    return F.pad(embedding, (0, channels - embedding.shape[1]))


def rotary_phases(coords, width):
    """Unit complex numbers that rotate heads of `width` channels by position. (N, width / 2)"""
    angles = axis_phases(coords, width // coords.shape[1] // 2).flatten(1)
    phases = torch.polar(torch.ones_like(angles), angles)
    # The channels that do not divide evenly between the axes are not rotated.
    return F.pad(phases, (0, width // 2 - phases.shape[1]), value=1.0)


def rotate(x, phases):
    """Apply `rotary_phases` to (N, heads, width) queries or keys."""
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * phases[:, None]).flatten(-2).type(x.dtype)


class DotProductAttention(nn.Module):
    """Attention over (batch, heads, tokens, width). A module, so that MLX can take its place."""

    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v)


def attend(attention, q, k, v):
    """Attention between (N, heads, width) queries and (M, heads, width) keys and values."""
    return attention(*(x.transpose(0, 1)[None] for x in (q, k, v)))[0].transpose(0, 1)


def window_order(coords, size, shift):
    """Rows sorted by window, and the number of rows in each window."""
    _, window, counts = torch.unique(
        (coords + shift) // size, dim=0, return_inverse=True, return_counts=True)
    return torch.argsort(window, stable=True), counts.tolist()


def attend_windows(attention, q, k, v, order, counts):
    """Attention inside each window. Windows of the same size share one call."""
    starts, start = {}, 0
    for count in counts:
        starts.setdefault(count, []).append(start)
        start += count
    out = torch.empty_like(v)
    for count, first in starts.items():
        rows = torch.tensor(first, device=order.device)[:, None] + torch.arange(count, device=order.device)
        rows = order[rows]
        out[rows] = attention(*(x[rows].transpose(1, 2) for x in (q, k, v))).transpose(1, 2)
    return out


class Attention(nn.Module):
    """Self-attention, or cross-attention when `context_channels` is given."""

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
        self.attention = DotProductAttention()

    def forward(self, x, context=None, phases=None, windows=None):
        if self.cross:
            q = self.to_q(x).unflatten(-1, (self.heads, -1))
            k, v = self.to_kv(context).unflatten(-1, (2, self.heads, -1)).unbind(1)
        else:
            q, k, v = self.to_qkv(x).unflatten(-1, (3, self.heads, -1)).unbind(1)
        if phases is not None:
            q, k = rotate(q, phases), rotate(k, phases)
        if self.qk_rms_norm:
            q, k = self.q_rms_norm(q), self.k_rms_norm(k)
        h = (attend(self.attention, q, k, v) if windows is None
             else attend_windows(self.attention, q, k, v, *windows))
        return self.to_out(h.flatten(1))


class FeedForward(nn.Module):
    def __init__(self, channels, out_channels=None, ratio=4.0):
        super().__init__()
        hidden = int(channels * ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, out_channels or channels))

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
        self.mlp = FeedForward(channels, ratio=ratio)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(channels, 6 * channels))

    def forward(self, x, mod, context, phases=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(mod).chunk(6, dim=1))
        x = x + self.self_attn(self.norm1(x) * (1 + scale_msa) + shift_msa, phases=phases) * gate_msa
        x = x + self.cross_attn(self.norm2(x), context)
        return x + self.mlp(self.norm3(x) * (1 + scale_mlp) + shift_mlp) * gate_mlp


class SelfBlock(nn.Module):
    """Self-attention, optionally inside windows, and MLP."""

    def __init__(self, channels, heads, ratio, qk_rms_norm):
        super().__init__()
        self.norm1 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(channels, heads, qk_rms_norm=qk_rms_norm)
        self.mlp = FeedForward(channels, ratio=ratio)

    def forward(self, x, phases=None, windows=None):
        x = x + self.attn(self.norm1(x), phases=phases, windows=windows)
        return x + self.mlp(self.norm2(x))


class CrossBlock(nn.Module):
    """Self-attention, cross-attention and MLP without modulation."""

    def __init__(self, channels, context_channels, heads, ratio, qk_rms_norm):
        super().__init__()
        self.norm1 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.norm3 = LayerNorm32(channels, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(channels, heads, qk_rms_norm=qk_rms_norm)
        self.cross_attn = Attention(channels, heads, context_channels)
        self.mlp = FeedForward(channels, ratio=ratio)

    def forward(self, x, context, phases=None):
        x = x + self.self_attn(self.norm1(x), phases=phases)
        x = x + self.cross_attn(self.norm2(x), context)
        return x + self.mlp(self.norm3(x))
