"""TRELLIS's text flow models, occupancy decoder and mesh decoder for one object.

Adapted from microsoft/TRELLIS (Copyright (c) Microsoft Corporation, MIT) and from the MLX
port in amirhossein-razlighi/mlx_diffuser (CC0-1.0). Dense volumes are channels-last.
"""

import mlx.core as mx
import mlx.nn as nn

from .layers import (
    LayerNorm32, ModulatedCrossBlock, TimestepEmbedder, WindowBlock, position_embedding, window_rows)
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
        self.precision = mx.float16 if use_fp16 else mx.float32
        self.t_embedder = TimestepEmbedder(model_channels)
        self.pos_emb = mx.zeros((resolution ** 3, model_channels))
        self.input_layer = nn.Linear(in_channels, model_channels)
        self.blocks = [
            ModulatedCrossBlock(model_channels, cond_channels, num_heads, mlp_ratio,
                                qk_rms_norm, qk_rms_norm_cross)
            for _ in range(num_blocks)]
        self.out_layer = nn.Linear(model_channels, out_channels)

    def __call__(self, x, t, cond):
        """`x` is (1, R, R, R, C) and `cond` is (tokens, C)."""
        if x.shape != (1, *(self.resolution,) * 3, self.in_channels):
            raise ValueError(f"Unexpected occupancy latent shape: {x.shape}.")
        h = self.input_layer(x.reshape(-1, self.in_channels)) + self.pos_emb
        mod = self.t_embedder(t).astype(self.precision)
        h, cond = h.astype(self.precision), cond.astype(self.precision)
        for block in self.blocks:
            h = block(h, mod, cond)
        h = mx.fast.layer_norm(h.astype(x.dtype), None, None, 1e-5)
        return self.out_layer(h).reshape(x.shape)


class ResBlock3d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm1 = LayerNorm32(channels, affine=True, eps=1e-5)
        self.norm2 = LayerNorm32(channels, affine=True, eps=1e-5)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)

    def __call__(self, x):
        h = self.conv1(nn.silu(self.norm1(x)))
        return x + self.conv2(nn.silu(self.norm2(h)))


class UpsampleBlock3d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels * 8, 3, padding=1)

    def __call__(self, x):
        x = self.conv(x)
        batch, *size, channels = x.shape
        x = x.reshape(batch, *size, channels // 8, 2, 2, 2).transpose(0, 1, 5, 2, 6, 3, 7, 4)
        return x.reshape(batch, *(2 * n for n in size), channels // 8)


class StructureDecoder(nn.Module):
    """Decodes the occupancy latent to logits on a four times finer grid."""

    def __init__(self, *, out_channels, latent_channels, num_res_blocks, channels,
                 num_res_blocks_middle=2, norm_type="layer", use_fp16=False):
        super().__init__()
        require(norm_type == "layer", "the structure decoder's normalization")
        self.precision = mx.float16 if use_fp16 else mx.float32
        self.input_layer = nn.Conv3d(latent_channels, channels[0], 3, padding=1)
        self.middle_block = [ResBlock3d(channels[0]) for _ in range(num_res_blocks_middle)]
        self.blocks = []
        for index, width in enumerate(channels):
            self.blocks += [ResBlock3d(width) for _ in range(num_res_blocks)]
            if index < len(channels) - 1:
                self.blocks.append(UpsampleBlock3d(width, channels[index + 1]))
        self.out_layer = [LayerNorm32(channels[-1], affine=True, eps=1e-5), nn.SiLU(),
                          nn.Conv3d(channels[-1], out_channels, 3, padding=1)]

    def __call__(self, x):
        h = self.input_layer(x).astype(self.precision)
        for block in [*self.middle_block, *self.blocks]:
            h = block(h)
        return self.out_layer[2](nn.silu(self.out_layer[0](h.astype(x.dtype))))


class SparseResBlock(nn.Module):
    """A residual block that can also halve or restore the grid resolution."""

    def __init__(self, channels, emb_channels, out_channels, resample=None):
        super().__init__()
        # Underscored, so that MLX does not treat the function as a parameter.
        self._resample = resample
        self.norm1 = LayerNorm32(channels, affine=True)
        self.norm2 = LayerNorm32(out_channels, affine=False)
        self.conv1 = SparseConv3d(channels, out_channels, 3)
        self.conv2 = SparseConv3d(out_channels, out_channels, 3)
        self.emb_layers = [nn.SiLU(), nn.Linear(emb_channels, 2 * out_channels)]
        self.skip_connection = (
            nn.Linear(channels, out_channels) if channels != out_channels else nn.Identity())

    def __call__(self, x, emb):
        scale, shift = mx.split(self.emb_layers[1](nn.silu(emb)).astype(x.feats.dtype), 2, axis=1)
        if self._resample is not None:
            x = self._resample(x)
        h = self.conv1(x.replace(nn.silu(self.norm1(x.feats))))
        h = self.conv2(h.replace(nn.silu(self.norm2(h.feats) * (1 + scale) + shift)))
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
        self.precision = mx.float16 if use_fp16 else mx.float32
        self.t_embedder = TimestepEmbedder(model_channels)
        self.input_layer = nn.Linear(in_channels, io_block_channels[0])
        self.input_blocks = []
        for width, following in zip(io_block_channels, [*io_block_channels[1:], model_channels]):
            for _ in range(num_io_res_blocks - 1):
                self.input_blocks.append(SparseResBlock(width, model_channels, width))
            self.input_blocks.append(SparseResBlock(width, model_channels, following, downsample))
        self.blocks = [
            ModulatedCrossBlock(model_channels, cond_channels, num_heads, mlp_ratio,
                                qk_rms_norm, qk_rms_norm_cross)
            for _ in range(num_blocks)]
        self.out_blocks = []
        widths = io_block_channels[::-1]
        for width, previous in zip(widths, [model_channels, *widths[:-1]]):
            self.out_blocks.append(SparseResBlock(previous * 2, model_channels, width, upsample))
            for _ in range(num_io_res_blocks - 1):
                self.out_blocks.append(SparseResBlock(width * 2, model_channels, width))
        self.out_layer = nn.Linear(io_block_channels[0], out_channels)

    def __call__(self, x, t, cond):
        """`x` is a SparseTensor and `cond` is (tokens, C)."""
        h = x.replace(self.input_layer(x.feats).astype(self.precision))
        mod = self.t_embedder(t).astype(self.precision)
        cond = cond.astype(self.precision)
        skips = []
        for block in self.input_blocks:
            h = block(h, mod)
            skips.append(h.feats)
        tokens = h.feats + position_embedding(h.coords, self.model_channels).astype(self.precision)
        for block in self.blocks:
            tokens = block(tokens, mod, cond)
            # Evaluating every block keeps the memory of the lazy graph down.
            mx.eval(tokens)
        h = h.replace(tokens)
        for block, skip in zip(self.out_blocks, reversed(skips)):
            h = block(h.replace(mx.concatenate([h.feats, skip], axis=1)), mod)
        feats = mx.fast.layer_norm(h.feats.astype(x.feats.dtype), None, None, 1e-5)
        return self.out_layer(feats)


class SubdivideBlock(nn.Module):
    """Halves the cell size and narrows the features."""

    def __init__(self, channels, out_channels, groups=32):
        super().__init__()
        self.act_layers = [SparseGroupNorm32(groups, channels)]
        self.out_layers = [
            SparseConv3d(channels, out_channels, 3), SparseGroupNorm32(groups, out_channels),
            nn.SiLU(), SparseConv3d(out_channels, out_channels, 3)]
        self.skip_connection = SparseConv3d(channels, out_channels, 1)

    def __call__(self, x):
        h = subdivide(x.replace(nn.silu(self.act_layers[0](x.feats))))
        h = self.out_layers[0](h)
        mx.eval(h.feats)
        h = self.out_layers[3](h.replace(nn.silu(self.out_layers[1](h.feats))))
        # The skip kernel is 1x1x1, so it can run before the cells are repeated.
        h = h.replace(h.feats + mx.repeat(self.skip_connection(x).feats, 8, axis=0))
        mx.eval(h.feats)
        # The neighbor table is as large as the features and is not needed any more.
        h.cache.clear()
        return h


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
        self.precision = mx.float16 if use_fp16 else mx.float32
        self.input_layer = nn.Linear(latent_channels, model_channels)
        self.blocks = [
            WindowBlock(model_channels, num_heads, mlp_ratio, qk_rms_norm) for _ in range(num_blocks)]
        self.upsample = [SubdivideBlock(model_channels, model_channels // 4),
                         SubdivideBlock(model_channels // 4, model_channels // 8)]
        self.out_layer = nn.Linear(model_channels // 8, GEOMETRY_CHANNELS + 48)

    def __call__(self, x):
        h = self.input_layer(x.feats) + position_embedding(x.coords, self.model_channels)
        h = h.astype(self.precision)
        # Every second block shifts the windows by half their size.
        windows = [window_rows(x.coords, self.window_size, shift) for shift in (0, self.window_size // 2)]
        for index, block in enumerate(self.blocks):
            h = block(h, windows[index % 2])
            mx.eval(h)
        h = SparseTensor(h, x.coords)
        for block in self.upsample:
            h = block(h)
        weight, bias = self.out_layer.weight[:GEOMETRY_CHANNELS], self.out_layer.bias[:GEOMETRY_CHANNELS]
        return h.replace(h.feats.astype(x.feats.dtype) @ weight.T + bias)
