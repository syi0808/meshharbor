"""TRELLIS's text flow models, occupancy decoder and mesh decoder for one object.

Adapted from microsoft/TRELLIS (Copyright (c) Microsoft Corporation, MIT).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    LayerNorm32, ModulatedCrossBlock, TimestepEmbedder, WindowBlock, position_embedding, window_order)
from .sparse import SparseConv3d, SparseGroupNorm32, SparseTensor, downsample, subdivide, upsample

# The surface extraction reads 8 distances, 24 deformations and 21 weights per cell.
# The other 48 decoder channels are colors.
GEOMETRY_CHANNELS = 53


def require(condition, what):
    if not condition:
        raise ValueError(f"Unsupported TRELLIS model configuration: {what}.")


class StructureFlow(nn.Module):
    """Predicts the flow of the dense occupancy latent."""

    def __init__(self, *, resolution, in_channels, out_channels, model_channels, cond_channels,
                 num_blocks, num_heads, mlp_ratio=4, patch_size=1, pe_mode="ape", use_fp16=False,
                 qk_rms_norm=False, qk_rms_norm_cross=False):
        super().__init__()
        require(patch_size == 1 and pe_mode == "ape", "the structure flow's patches or positions")
        self.resolution = resolution
        self.in_channels = in_channels
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.t_embedder = TimestepEmbedder(model_channels)
        self.register_buffer("pos_emb", torch.empty(resolution ** 3, model_channels))
        self.input_layer = nn.Linear(in_channels, model_channels)
        self.blocks = nn.ModuleList(
            ModulatedCrossBlock(model_channels, cond_channels, num_heads, mlp_ratio,
                                qk_rms_norm, qk_rms_norm_cross)
            for _ in range(num_blocks))
        self.out_layer = nn.Linear(model_channels, out_channels)

    def forward(self, x, t, cond):
        """`x` is (1, C, R, R, R) and `cond` is (tokens, C)."""
        if x.shape != (1, self.in_channels, *(self.resolution,) * 3):
            raise ValueError(f"Unexpected occupancy latent shape: {tuple(x.shape)}.")
        h = self.input_layer(x[0].flatten(1).T) + self.pos_emb
        mod = self.t_embedder(t, x.device).type(self.dtype)
        h, cond = h.type(self.dtype), cond.type(self.dtype)
        for block in self.blocks:
            h = block(h, mod, cond)
        h = h.type(x.dtype)
        h = self.out_layer(F.layer_norm(h, h.shape[-1:]))
        return h.T.reshape(x.shape)


class ChannelLayerNorm32(LayerNorm32):
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1).contiguous()


class ResBlock3d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm1 = ChannelLayerNorm32(channels)
        self.norm2 = ChannelLayerNorm32(channels)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        return x + self.conv2(F.silu(self.norm2(h)))


class UpsampleBlock3d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels * 8, 3, padding=1)

    def forward(self, x):
        x = self.conv(x)
        batch, channels, *size = x.shape
        x = x.reshape(batch, channels // 8, 2, 2, 2, *size).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(batch, channels // 8, *(2 * n for n in size))


class StructureDecoder(nn.Module):
    """Decodes the occupancy latent to logits on a four times finer grid."""

    def __init__(self, *, out_channels, latent_channels, num_res_blocks, channels,
                 num_res_blocks_middle=2, norm_type="layer", use_fp16=False):
        super().__init__()
        require(norm_type == "layer", "the structure decoder's normalization")
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.input_layer = nn.Conv3d(latent_channels, channels[0], 3, padding=1)
        self.middle_block = nn.Sequential(*(ResBlock3d(channels[0]) for _ in range(num_res_blocks_middle)))
        blocks = []
        for index, width in enumerate(channels):
            blocks += [ResBlock3d(width) for _ in range(num_res_blocks)]
            if index < len(channels) - 1:
                blocks.append(UpsampleBlock3d(width, channels[index + 1]))
        self.blocks = nn.ModuleList(blocks)
        self.out_layer = nn.Sequential(
            ChannelLayerNorm32(channels[-1]), nn.SiLU(), nn.Conv3d(channels[-1], out_channels, 3, padding=1))

    def forward(self, x):
        h = self.middle_block(self.input_layer(x).type(self.dtype))
        for block in self.blocks:
            h = block(h)
        return self.out_layer(h.type(x.dtype))


class SparseResBlock(nn.Module):
    """A residual block that can also halve or restore the grid resolution."""

    def __init__(self, channels, emb_channels, out_channels, resample=None):
        super().__init__()
        self.resample = resample
        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = SparseConv3d(channels, out_channels, 3)
        self.conv2 = SparseConv3d(out_channels, out_channels, 3)
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(emb_channels, 2 * out_channels))
        self.skip_connection = (
            nn.Linear(channels, out_channels) if channels != out_channels else nn.Identity())

    def forward(self, x, emb):
        scale, shift = self.emb_layers(emb).type(x.feats.dtype).chunk(2, dim=1)
        if self.resample is not None:
            x = self.resample(x)
        h = self.conv1(x.replace(F.silu(self.norm1(x.feats))))
        h = self.conv2(h.replace(F.silu(self.norm2(h.feats) * (1 + scale) + shift)))
        return x.replace(h.feats + self.skip_connection(x.feats))


class LatentFlow(nn.Module):
    """Predicts the flow of the structured latent on the occupied cells."""

    def __init__(self, *, resolution, in_channels, out_channels, model_channels, cond_channels,
                 num_blocks, num_heads, io_block_channels, mlp_ratio=4, patch_size=2,
                 num_io_res_blocks=2, pe_mode="ape", use_fp16=False, use_skip_connection=True,
                 qk_rms_norm=False, qk_rms_norm_cross=False):
        super().__init__()
        require(patch_size == 2 ** len(io_block_channels) and pe_mode == "ape" and use_skip_connection,
                "the latent flow's patches, positions or skip connections")
        self.resolution = resolution
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.t_embedder = TimestepEmbedder(model_channels)
        self.input_layer = nn.Linear(in_channels, io_block_channels[0])
        self.input_blocks = nn.ModuleList()
        for width, following in zip(io_block_channels, [*io_block_channels[1:], model_channels]):
            for _ in range(num_io_res_blocks - 1):
                self.input_blocks.append(SparseResBlock(width, model_channels, width))
            self.input_blocks.append(SparseResBlock(width, model_channels, following, downsample))
        self.blocks = nn.ModuleList(
            ModulatedCrossBlock(model_channels, cond_channels, num_heads, mlp_ratio,
                                qk_rms_norm, qk_rms_norm_cross)
            for _ in range(num_blocks))
        self.out_blocks = nn.ModuleList()
        widths = io_block_channels[::-1]
        for width, previous in zip(widths, [model_channels, *widths[:-1]]):
            self.out_blocks.append(SparseResBlock(previous * 2, model_channels, width, upsample))
            for _ in range(num_io_res_blocks - 1):
                self.out_blocks.append(SparseResBlock(width * 2, model_channels, width))
        self.out_layer = nn.Linear(io_block_channels[0], out_channels)

    def forward(self, x, t, cond):
        """`x` is a SparseTensor and `cond` is (tokens, C)."""
        h = x.replace(self.input_layer(x.feats).type(self.dtype))
        mod = self.t_embedder(t, x.feats.device).type(self.dtype)
        cond = cond.type(self.dtype)
        skips = []
        for block in self.input_blocks:
            h = block(h, mod)
            skips.append(h.feats)
        tokens = h.feats + position_embedding(h.coords, self.model_channels).type(self.dtype)
        for block in self.blocks:
            tokens = block(tokens, mod, cond)
        h = h.replace(tokens)
        for block, skip in zip(self.out_blocks, reversed(skips)):
            h = block(h.replace(torch.cat([h.feats, skip], dim=1)), mod)
        feats = F.layer_norm(h.feats.float(), h.feats.shape[-1:])
        return self.out_layer(feats.type(x.feats.dtype))


class SubdivideBlock(nn.Module):
    """Halves the cell size and narrows the features."""

    def __init__(self, channels, out_channels, groups=32):
        super().__init__()
        self.act_layers = nn.Sequential(SparseGroupNorm32(groups, channels))
        self.out_layers = nn.ModuleList([
            SparseConv3d(channels, out_channels, 3), SparseGroupNorm32(groups, out_channels),
            nn.SiLU(), SparseConv3d(out_channels, out_channels, 3)])
        self.skip_connection = SparseConv3d(channels, out_channels, 1)

    def forward(self, x):
        h = subdivide(x.replace(F.silu(self.act_layers[0](x.feats))))
        h = self.out_layers[0](h)
        h = self.out_layers[3](h.replace(F.silu(self.out_layers[1](h.feats))))
        # The skip kernel is 1x1x1, so it can run before the cells are repeated.
        skip = self.skip_connection(x).feats.repeat_interleave(8, dim=0)
        return h.replace(h.feats + skip)


class MeshDecoder(nn.Module):
    """Decodes the structured latent to FlexiCubes features on a four times finer grid."""

    def __init__(self, *, resolution, model_channels, latent_channels, num_blocks, num_heads,
                 window_size, representation_config, mlp_ratio=4, attn_mode="swin", pe_mode="ape",
                 use_fp16=False, qk_rms_norm=False):
        super().__init__()
        require(attn_mode == "swin" and pe_mode == "ape" and representation_config["use_color"],
                "the mesh decoder's attention, positions or colors")
        self.resolution = resolution
        self.model_channels = model_channels
        self.window_size = window_size
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.input_layer = nn.Linear(latent_channels, model_channels)
        self.blocks = nn.ModuleList(
            WindowBlock(model_channels, num_heads, mlp_ratio, qk_rms_norm) for _ in range(num_blocks))
        self.upsample = nn.ModuleList([
            SubdivideBlock(model_channels, model_channels // 4),
            SubdivideBlock(model_channels // 4, model_channels // 8)])
        self.out_layer = nn.Linear(model_channels // 8, GEOMETRY_CHANNELS + 48)

    def forward(self, x):
        h = self.input_layer(x.feats) + position_embedding(x.coords, self.model_channels)
        h = h.type(self.dtype)
        # Every second block shifts the windows by half their size.
        windows = [window_order(x.coords, self.window_size, shift) for shift in (0, self.window_size // 2)]
        for index, block in enumerate(self.blocks):
            h = block(h, windows[index % 2])
        h = SparseTensor(h, x.coords)
        for block in self.upsample:
            h = block(h)
        weight, bias = self.out_layer.weight[:GEOMETRY_CHANNELS], self.out_layer.bias[:GEOMETRY_CHANNELS]
        return h.replace(F.linear(h.feats.type(x.feats.dtype), weight, bias))
