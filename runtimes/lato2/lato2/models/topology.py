"""Topology flow (T-Flow) and the edge decoder of the topology autoencoder (T-VAE).

Adapted from LoHhhha/LATO.2 (MIT).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..errors import check_finite
from ..layers import DotProductAttention, TimestepEmbedder, attend, position_embedding, require, rotary_phases, rotate


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(width))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def grid_positions(vertices, resolution):
    """Cell centers scaled to -1..1."""
    return (vertices.float() + 0.5) / resolution * 2.0 - 1.0


class TopologyBlock(nn.Module):
    """Self-attention, cross-attention and MLP, modulated by the timestep."""

    def __init__(self, channels, heads, ratio, eps):
        super().__init__()
        self.heads = heads
        self.width = channels // heads
        self.norm1, self.norm_ca, self.norm2 = (
            nn.LayerNorm(channels, elementwise_affine=False, eps=1e-6) for _ in range(3))
        self.norm_q, self.norm_k, self.norm_q_ca, self.norm_k_ca = (RMSNorm(self.width, eps) for _ in range(4))
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj_out = nn.Linear(channels, channels)
        self.q_ca = nn.Linear(channels, channels)
        self.kv_ca = nn.Linear(channels, channels * 2)
        self.proj_ca_out = nn.Linear(channels, channels)
        hidden = int(channels * ratio)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, channels))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(channels, 7 * channels))
        self.attention = DotProductAttention()

    def forward(self, x, mod, phases, context):
        shift, scale, gate, cross_gate, shift2, scale2, gate2 = self.adaLN_modulation(mod).chunk(7, dim=1)
        h = self.norm1(x) * (1 + scale) + shift
        q, k, v = self.qkv(h).unflatten(-1, (3, self.heads, -1)).unbind(1)
        q, k = rotate(self.norm_q(q), phases), rotate(self.norm_k(k), phases)
        x = x + gate * self.proj_out(attend(self.attention, q, k, v).flatten(1))
        q = self.norm_q_ca(self.q_ca(self.norm_ca(x)).unflatten(-1, (self.heads, -1)))
        k, v = self.kv_ca(context).unflatten(-1, (2, self.heads, -1)).unbind(1)
        x = x + cross_gate * self.proj_ca_out(attend(self.attention, q, self.norm_k_ca(k), v).flatten(1))
        return x + gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2)


class FinalLayer(nn.Module):
    def __init__(self, channels, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(channels, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(channels, out_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(channels, 2 * channels))

    def forward(self, x, mod):
        shift, scale = self.adaLN_modulation(mod).chunk(2, dim=1)
        return self.linear(self.norm_final(x) * (1 + scale) + shift)


class TopologyFlow(nn.Module):
    """Predicts the flow of the latents from which the edges are decoded."""

    # Replaces the context when the model is trained without one.
    UNUSED_KEYS = ("null_token",)

    def __init__(self, *, z_dim, hidden_size=768, depth=12, num_heads=12, mlp_ratio=4.0, max_vertices=8192,
                 num_discrete=1024, dropout=0.0, gradient_checkpointing=False, cond_in_dim=0,
                 cond_dropout_prob=0.0, qk_norm_eps=1e-5, qk_norm_variance_in_fp32=True):
        super().__init__()
        require(cond_in_dim > 0, "a topology flow without voxel context")
        self.channels = z_dim
        self.max_vertices = max_vertices
        self.resolution = num_discrete
        self.head_width = hidden_size // num_heads
        self.input_proj = nn.Linear(z_dim, hidden_size)
        self.coord_embed = nn.Sequential(nn.Linear(3, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_in_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.blocks = nn.ModuleList(
            TopologyBlock(hidden_size, num_heads, mlp_ratio, qk_norm_eps) for _ in range(depth))
        self.final_layer = FinalLayer(hidden_size, z_dim)

    def forward(self, x, t, vertices, context):
        """`x` (N, C) belongs to the grid `vertices` (N, 3), and `context` is (tokens, C)."""
        if len(x) > self.max_vertices:
            raise ValueError(f"The topology flow takes at most {self.max_vertices} vertices, got {len(x)}.")
        order = torch.arange(len(x), device=x.device)[:, None]
        h = self.input_proj(x)
        h = h + position_embedding(order, h.shape[1]) + self.coord_embed(grid_positions(vertices, self.resolution))
        mod = self.t_embedder(t, x.device)
        context = self.cond_proj(context)
        phases = rotary_phases(vertices, self.head_width)
        for block in self.blocks:
            h = block(h, mod, phases, context)
        return self.final_layer(h, mod)


class SelfAttentionBlock(nn.Module):
    """The graph and the packed blocks of the original, which are the same without a graph."""

    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = (nn.LayerNorm(channels, elementwise_affine=False, eps=1e-6) for _ in range(2))
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj_out = nn.Linear(channels, channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 4), nn.GELU(approximate="tanh"), nn.Linear(channels * 4, channels))
        self.scale_msa = nn.Parameter(torch.empty(channels))
        self.scale_mlp = nn.Parameter(torch.empty(channels))
        self.attention = DotProductAttention()

    def forward(self, x, phases=None):
        q, k, v = self.qkv(self.norm1(x)).unflatten(-1, (3, self.heads, -1)).unbind(1)
        if phases is not None:
            q, k = rotate(q, phases), rotate(k, phases)
        x = x + self.scale_msa * self.proj_out(attend(self.attention, q, k, v).flatten(1))
        return x + self.scale_mlp * self.ffn(self.norm2(x))


class Stage(nn.Module):
    def __init__(self, channels, heads, count):
        super().__init__()
        self.graph_block = SelfAttentionBlock(channels, heads)
        self.flash_blocks = nn.ModuleList(SelfAttentionBlock(channels, heads) for _ in range(count))

    def forward(self, x):
        x = self.graph_block(x)
        for block in self.flash_blocks:
            x = block(x)
        return x


class LatentDecoder(nn.Module):
    def __init__(self, z_dim, channels, heads, stages, count):
        super().__init__()
        self.input_proj = nn.Linear(z_dim, channels)
        self.backbone = nn.Module()
        self.backbone.stages = nn.ModuleList(Stage(channels, heads, count) for _ in range(stages))

    def forward(self, z):
        h = self.input_proj(z)
        for stage in self.backbone.stages:
            h = stage(h)
        return h


class ConnectionPredictor(nn.Module):
    """Scores vertex pairs, the same for both orders of a pair."""

    def __init__(self, channels):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(channels * 2, 256), nn.GELU(), nn.Linear(256, 1))

    def forward(self, u, v):
        scores = self.mlp(torch.cat([u, v], dim=-1)) + self.mlp(torch.cat([v, u], dim=-1))
        return (scores / 2.0).squeeze(-1)


def vertex_pairs(count, step, device):
    """Every pair of rows once, in the order of torch.triu_indices and in steps of bounded size."""
    rows = torch.arange(count, device=device)
    starts = rows * (2 * count - rows - 1) // 2
    for ranks in torch.arange(count * (count - 1) // 2, device=device).split(step):
        u = torch.searchsorted(starts, ranks, right=True) - 1
        yield u, ranks - starts[u] + u + 1


class TopologyDecoder(nn.Module):
    """Decodes one latent per vertex to the edges between the vertices."""

    # The encoder is for training.
    UNUSED_KEYS = ("encoder.", "point_embed.", "point_net.", "point_fusion.")

    def __init__(self, *, z_dim, hidden_dim, pc_dim=15, inner_pc_dim=256, num_heads=6, num_discrete=256,
                 dtype="float32", num_hybrid_stages=2, num_flash_per_stage=1, num_connection_blocks=None,
                 use_gradient_checkpointing=False, encoder_pc_cross_attn=False):
        super().__init__()
        self.head_width = hidden_dim // num_heads
        # The backend chooses the precision, so `dtype` has no use here.
        self.decoder = LatentDecoder(z_dim, hidden_dim, num_heads, num_hybrid_stages, num_flash_per_stage)
        if num_connection_blocks is None:
            num_connection_blocks = num_hybrid_stages * (1 + num_flash_per_stage)
        self.connection_transformer_blocks = nn.ModuleList(
            SelfAttentionBlock(hidden_dim, num_heads) for _ in range(num_connection_blocks))
        self.connection_predictor = ConnectionPredictor(hidden_dim)

    def forward(self, z, vertices, threshold=0.0, pairs_per_step=20_000):
        """Pairs of vertex rows with a score above the threshold. (E, 2)"""
        h = self.decoder(z)
        phases = rotary_phases(vertices, self.head_width)
        for block in self.connection_transformer_blocks:
            h = block(h, phases)
        edges = [torch.empty((0, 2), dtype=torch.int64, device=h.device)]
        for u, v in vertex_pairs(len(h), pairs_per_step, h.device):
            scores = check_finite("topology decoder", self.connection_predictor(h[u], h[v]))
            keep = scores > threshold
            edges.append(torch.stack([u[keep], v[keep]], dim=1))
        return torch.cat(edges)
