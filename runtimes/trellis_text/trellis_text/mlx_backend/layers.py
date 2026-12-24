"""TRELLIS transformer layers for one object: tokens are (N, C) without a batch axis.

With a batch of one, the dense and the sparse transformer blocks of TRELLIS are the same
computation, so both flow models use these. Parameter names are those of the checkpoints.
"""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .sparse import unique_rows


class LayerNorm32(nn.Module):
    """LayerNorm in float32 that returns the precision of its input."""

    def __init__(self, dim, affine, eps=1e-6):
        super().__init__()
        self.eps = eps
        if affine:
            self.weight = mx.ones((dim,))
            self.bias = mx.zeros((dim,))

    def __call__(self, x):
        weight, bias = (self.weight, self.bias) if "weight" in self else (None, None)
        return mx.fast.layer_norm(x.astype(mx.float32), weight, bias, self.eps).astype(x.dtype)


class MultiHeadRMSNorm(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.scale = math.sqrt(dim)
        self.gamma = mx.ones((heads, dim))

    def __call__(self, x):
        h = x.astype(mx.float32)
        h = h / mx.maximum(mx.linalg.norm(h, axis=-1, keepdims=True), 1e-12)
        return (h * self.gamma * self.scale).astype(x.dtype)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.half = frequency_embedding_size // 2
        self.mlp = [nn.Linear(frequency_embedding_size, hidden_size), nn.SiLU(),
                    nn.Linear(hidden_size, hidden_size)]

    def __call__(self, t):
        steps = mx.arange(self.half, dtype=mx.float32)
        phases = t * mx.exp(-math.log(10000) * steps / self.half)
        h = mx.concatenate([mx.cos(phases), mx.sin(phases)])[None]
        return self.mlp[2](nn.silu(self.mlp[0](h)))


def position_embedding(coords, channels):
    """Sine and cosine of every coordinate, padded with zeros to `channels`."""
    count = channels // coords.shape[1] // 2
    steps = mx.arange(count, dtype=mx.float32)
    phases = mx.array(coords).reshape(-1, 1).astype(mx.float32) * (1.0 / 10000 ** (steps / count))
    embedding = mx.concatenate([mx.sin(phases), mx.cos(phases)], axis=-1).reshape(len(coords), -1)
    return mx.pad(embedding, [(0, 0), (0, channels - embedding.shape[1])])


def attention(q, k, v):
    """Attention between (..., N, heads, dim) queries and (..., M, heads, dim) keys and values."""
    single = q.ndim == 3
    q, k, v = ((x[None] if single else x).swapaxes(1, 2) for x in (q, k, v))
    h = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5).swapaxes(1, 2)
    return h[0] if single else h


def window_rows(coords, size, shift):
    """The rows of every window, as one (windows, rows) array per window size."""
    _, window = unique_rows((coords + shift) // size)
    order = np.argsort(window, kind="stable")
    counts = np.bincount(window)
    starts = np.cumsum(counts) - counts
    return [mx.array(order[starts[counts == count][:, None] + np.arange(count)])
            for count in np.unique(counts)]


def windowed_attention(q, k, v, windows):
    """Attention inside each window. Windows of the same size share one call."""
    out = mx.zeros_like(v)
    for rows in windows:
        out[rows] = attention(q[rows], k[rows], v[rows])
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

    def __call__(self, x, context=None, windows=None):
        if self.cross:
            q = self.to_q(x).reshape(x.shape[0], self.heads, -1)
            kv = self.to_kv(context).reshape(context.shape[0], 2, self.heads, -1)
            k, v = kv[:, 0], kv[:, 1]
        else:
            qkv = self.to_qkv(x).reshape(x.shape[0], 3, self.heads, -1)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        if self.qk_rms_norm:
            q, k = self.q_rms_norm(q), self.k_rms_norm(k)
        h = attention(q, k, v) if windows is None else windowed_attention(q, k, v, windows)
        return self.to_out(h.reshape(x.shape[0], -1))


class FeedForward(nn.Module):
    def __init__(self, channels, ratio):
        super().__init__()
        hidden = int(channels * ratio)
        self.mlp = [nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels)]

    def __call__(self, x):
        # gelu_approx is PyTorch's GELU(approximate="tanh").
        return self.mlp[2](nn.gelu_approx(self.mlp[0](x)))


class ModulatedCrossBlock(nn.Module):
    """Self-attention, cross-attention and MLP, modulated by the timestep."""

    def __init__(self, channels, context_channels, heads, ratio, qk_rms_norm, qk_rms_norm_cross):
        super().__init__()
        self.norm1 = LayerNorm32(channels, affine=False)
        self.norm2 = LayerNorm32(channels, affine=True)
        self.norm3 = LayerNorm32(channels, affine=False)
        self.self_attn = Attention(channels, heads, qk_rms_norm=qk_rms_norm)
        self.cross_attn = Attention(channels, heads, context_channels, qk_rms_norm_cross)
        self.mlp = FeedForward(channels, ratio)
        self.adaLN_modulation = [nn.SiLU(), nn.Linear(channels, 6 * channels)]

    def __call__(self, x, mod, context):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mx.split(
            self.adaLN_modulation[1](nn.silu(mod)), 6, axis=1)
        x = x + self.self_attn(self.norm1(x) * (1 + scale_msa) + shift_msa) * gate_msa
        x = x + self.cross_attn(self.norm2(x), context)
        return x + self.mlp(self.norm3(x) * (1 + scale_mlp) + shift_mlp) * gate_mlp


class WindowBlock(nn.Module):
    """Shifted-window self-attention and MLP."""

    def __init__(self, channels, heads, ratio, qk_rms_norm):
        super().__init__()
        self.norm1 = LayerNorm32(channels, affine=False)
        self.norm2 = LayerNorm32(channels, affine=False)
        self.attn = Attention(channels, heads, qk_rms_norm=qk_rms_norm)
        self.mlp = FeedForward(channels, ratio)

    def __call__(self, x, windows):
        x = x + self.attn(self.norm1(x), windows=windows)
        return x + self.mlp(self.norm2(x))
