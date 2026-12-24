"""TRELLIS's image-conditioned occupancy flow and its decoder.

Adapted from microsoft/TRELLIS (Copyright (c) Microsoft Corporation, MIT).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers import LayerNorm32, ModulatedCrossBlock, TimestepEmbedder, require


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
