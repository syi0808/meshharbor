"""Vertex flow (V-Flow), the decoder of the vertex autoencoder (V-VAE), and the offset head.

Adapted from LoHhhha/LATO.2 (MIT).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..errors import Rejected, check_finite
from ..layers import (
    CrossBlock, FeedForward, ModulatedCrossBlock, SelfBlock, SparseGroupNorm32, TimestepEmbedder,
    position_embedding, require, rotary_phases, subdivide, window_order)
from ..progress import log
from ..sparse_conv import SparseConv3d

# The decoder's own blocks between two levels do not take their width from the checkpoint.
UPSAMPLE_CHANNELS = 512
# A level works on eight times as many cells. More than this cannot come from a usable sample,
# because T-Flow connects at most 10,000 vertices, and would use up the memory.
MAX_LEVEL_CELLS = 187_500


class VertexFlow(nn.Module):
    """Predicts the flow of the vertex latent on the occupied cells."""

    def __init__(self, *, resolution, in_channels, model_channels, cond_channels, out_channels, num_blocks,
                 num_heads, num_head_channels=64, mlp_ratio=4, pe_mode="rope", use_fp16=False,
                 use_checkpoint=False, share_mod=False, qk_rms_norm=False, qk_rms_norm_cross=False,
                 use_density=False):
        super().__init__()
        require(pe_mode == "rope" and use_density and not use_fp16 and not share_mod,
                "the vertex flow's positions, density, precision or modulation")
        self.in_channels = in_channels
        self.head_width = model_channels // num_heads
        self.t_embedder = TimestepEmbedder(model_channels)
        self.density_embedder = TimestepEmbedder(model_channels)
        self.input_layer = nn.Linear(in_channels, model_channels)
        self.blocks = nn.ModuleList(
            ModulatedCrossBlock(model_channels, cond_channels, num_heads, mlp_ratio,
                                qk_rms_norm, qk_rms_norm_cross)
            for _ in range(num_blocks))
        self.out_layer = nn.Linear(model_channels, out_channels)

    def forward(self, x, t, cond, cells, density):
        """`x` holds the latents (N, C) of the `cells` (N, 3), and `cond` is (tokens, C)."""
        h = self.input_layer(x).float()
        mod = (self.t_embedder(t, x.device) + self.density_embedder(density, x.device)).float()
        phases = rotary_phases(cells, self.head_width)
        for block in self.blocks:
            h = block(h, mod, cond.float(), phases)
        return self.out_layer(F.layer_norm(h, h.shape[-1:]).type(x.dtype))


class OffsetHead(nn.Module):
    """Moves each vertex inside its cell, by -1 to 1 half cells per axis."""

    def __init__(self, *, feat_dim, mlp_ratio=4.0):
        super().__init__()
        self.mlp = nn.Sequential(*FeedForward(feat_dim, 3, mlp_ratio).mlp, nn.Tanh())

    def forward(self, feats):
        return self.mlp(feats)


class Expander(nn.Module):
    """Shifted-window attention over the latents."""

    def __init__(self, in_channels, channels, blocks, heads, ratio, window_size, qk_rms_norm):
        super().__init__()
        self.window_size = window_size
        self.head_width = channels // heads
        self.input_layer = nn.Linear(in_channels, channels)
        self.blocks = nn.ModuleList(SelfBlock(channels, heads, ratio, qk_rms_norm) for _ in range(blocks))

    def forward(self, feats, coords):
        h = self.input_layer(feats)
        phases = rotary_phases(coords, self.head_width)
        # Every second block shifts the windows by half their size.
        windows = [window_order(coords, self.window_size, shift) for shift in (0, self.window_size // 2)]
        for index, block in enumerate(self.blocks):
            h = block(h, phases, windows[index % 2])
        return h


class CrossTransformer(nn.Module):
    """Full attention over the vertices and to a context, with absolute or rotary positions."""

    def __init__(self, in_channels, channels, context_channels, blocks, heads, ratio=4.0,
                 rotary=False, qk_rms_norm=False):
        super().__init__()
        self.head_width = channels // heads if rotary else None
        self.input_layer = nn.Linear(in_channels, channels)
        self.blocks = nn.ModuleList(
            CrossBlock(channels, context_channels, heads, ratio, qk_rms_norm) for _ in range(blocks))

    def forward(self, feats, coords, context):
        h = self.input_layer(feats)
        phases = None
        if self.head_width is None:
            # Here the context lies on the same cells.
            h = h + position_embedding(coords, h.shape[1])
            context = context + position_embedding(coords, context.shape[1])
        else:
            phases = rotary_phases(coords, self.head_width)
        for block in self.blocks:
            h = block(h, context, phases)
        return h


class UpsampleBlock(nn.Module):
    """Splits every cell in eight and keeps the children that a vertex goes through."""

    def __init__(self, channels, out_channels, blocks, heads, groups=32):
        super().__init__()
        self.act_layers = nn.Sequential(SparseGroupNorm32(groups, channels))
        self.out_layers = nn.ModuleList([
            SparseConv3d(channels, out_channels, 3), SparseGroupNorm32(groups, out_channels),
            nn.SiLU(), SparseConv3d(out_channels, out_channels, 3)])
        self.skip_connection = (
            SparseConv3d(channels, out_channels, 1) if channels != out_channels else nn.Identity())
        self.pruning_head = FeedForward(out_channels, 1)
        self.ca = CrossTransformer(out_channels, UPSAMPLE_CHANNELS, UPSAMPLE_CHANNELS, blocks, heads)
        self.proj_ctx = nn.Linear(out_channels, UPSAMPLE_CHANNELS)
        self.proj_out = nn.Linear(UPSAMPLE_CHANNELS, out_channels)

    def forward(self, x, threshold):
        h = subdivide(x.replace(F.silu(self.act_layers[0](x.feats))))
        h = self.out_layers[0](h)
        h = self.out_layers[3](h.replace(F.silu(self.out_layers[1](h.feats))))
        # The skip kernel is 1x1x1, so it can run before the cells are repeated.
        h = h.replace(h.feats + self.skip_connection(x).feats.repeat_interleave(8, dim=0))
        h = h.replace(self.proj_out(self.ca(h.feats, h.coords, self.proj_ctx(h.feats))))
        scores = occupancy(self.pruning_head, h.feats).view(-1, 8)
        keep = scores >= threshold
        # Every parent holds a vertex, so its best child stays even below the threshold.
        # Scores are often equal in half precision. topk chooses as the original does.
        lost = torch.nonzero(~keep.any(dim=1))
        keep[lost, scores[lost[:, 0]].topk(1, dim=1).indices] = True
        return h.select(keep.view(-1))


def occupancy(head, feats):
    logits = head(feats)
    # A comparison with NaN is false, which would drop vertices without an error.
    check_finite("vertex decoder", logits)
    return torch.sigmoid(logits).squeeze(-1)


class DecoderLevel(nn.Module):
    def __init__(self, channels, out_channels, blocks, heads):
        super().__init__()
        self.upsample = UpsampleBlock(channels, out_channels, blocks, heads)

    def forward(self, x, threshold):
        return self.upsample(x.replace(F.layer_norm(x.feats, x.feats.shape[-1:])), threshold)


class VertexDecoder(nn.Module):
    """Decodes vertex latents to vertices on a finer grid, one level at a time."""

    # The encoder is for training and for the original's reconstruction mode.
    UNUSED_KEYS = ("encoder.", "out_layer.")

    def __init__(self, *, encoder_cfg, expander_cfg, decoder_cfg, resolution, latent_dim, num_head_channels=64,
                 mlp_ratio=4.0, attn_mode="swin", window_size=8, pe_mode="rope", use_fp16=False,
                 use_checkpoint=False, qk_rms_norm=False):
        super().__init__()
        require(attn_mode == "swin" and pe_mode == "rope" and not use_fp16,
                "the vertex decoder's attention, positions or precision")
        channels = expander_cfg["model_channels"]
        self.latent_expander = Expander(latent_dim, channels, expander_cfg["num_blocks"],
                                        expander_cfg["num_heads"], mlp_ratio, window_size, qk_rms_norm)
        self.vtx_proj = nn.Linear(channels, decoder_cfg[0]["in_channels"])
        self.vtx_pruning_head = FeedForward(channels, 1)
        self.decoder_vtx = nn.ModuleList()
        self.decoder_vtx_ca = nn.ModuleList()
        self.latent_proj = nn.ModuleList()
        for level in decoder_cfg:
            blocks, heads = level["num_blocks"], level["num_heads"]
            require(level["model_channels"] == level["out_channels"], "the vertex decoder's widths")
            self.decoder_vtx.append(DecoderLevel(level["in_channels"], level["out_channels"], blocks, heads))
            self.latent_proj.append(nn.Linear(latent_dim, level["context_channels"]))
            self.decoder_vtx_ca.append(CrossTransformer(
                level["out_channels"], level["model_channels"], level["context_channels"], blocks, heads,
                mlp_ratio, rotary=True, qk_rms_norm=qk_rms_norm))

    def forward(self, latent, threshold):
        """A SparseTensor of latents to a SparseTensor of vertices on the finest grid."""
        h = latent.replace(self.latent_expander(latent.feats, latent.coords))
        scores = occupancy(self.vtx_pruning_head, h.feats)
        keep = scores >= threshold
        if not keep.any():
            count = min(2, len(scores))
            log("W", f"No cell reached the vertex threshold {threshold}. The best {count} are used.")
            keep[torch.topk(scores, count).indices] = True
        h = h.select(keep)
        h = h.replace(self.vtx_proj(h.feats))
        for level, attention, project in zip(self.decoder_vtx, self.decoder_vtx_ca, self.latent_proj):
            if len(h.coords) > MAX_LEVEL_CELLS:
                raise Rejected(f"The vertex decoder kept {len(h.coords)} cells. "
                               f"At most {MAX_LEVEL_CELLS} can be split.")
            h = level(h, threshold)
            h = h.replace(attention(h.feats, h.coords, project(latent.feats)))
        return h
