"""Encodes the occupied cells of a dense grid as context tokens for the topology flow.

Adapted from LoHhhha/LATO.2 (MIT).
"""

import torch
import torch.nn as nn

from ..layers import position_embedding, require


def group_norm(channels):
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            group_norm(channels), nn.SiLU(), nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            group_norm(channels), nn.SiLU(), nn.Conv3d(channels, channels, 3, padding=1, bias=False))

    def forward(self, x):
        return x + self.block(x)


class DownBlock(nn.Module):
    def __init__(self, channels, out_channels, count):
        super().__init__()
        self.net = nn.Sequential(
            *(ResBlock(channels) for _ in range(count)),
            nn.Conv3d(channels, out_channels, 3, stride=2, padding=1, bias=False),
            group_norm(out_channels), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class VoxelEncoder(nn.Module):
    def __init__(self, *, in_channels, cond_in_dim, num_downsamples=2, base_channels=32, channel_mult=2,
                 blocks_per_level=2, pos_embed="sincos"):
        super().__init__()
        require(in_channels == 1 and pos_embed == "sincos", "the voxel encoder's input or positions")
        self.channels = cond_in_dim
        self.stem = nn.Sequential(
            nn.Conv3d(1, base_channels, 3, padding=1, bias=False), group_norm(base_channels), nn.SiLU())
        widths = [base_channels * channel_mult ** level for level in range(num_downsamples + 1)]
        self.down_blocks = nn.ModuleList(
            DownBlock(width, following, blocks_per_level) for width, following in zip(widths, widths[1:]))
        self.tail_blocks = nn.Sequential(*(ResBlock(widths[-1]) for _ in range(blocks_per_level)))
        self.proj = nn.Conv3d(widths[-1], cond_in_dim, 1)

    def forward(self, cells, resolution):
        """(N, 3) occupied cells to one token per cell of the coarse grid. (M, C)"""
        field = torch.zeros((1, 1, *(resolution,) * 3), device=cells.device)
        field[0, 0, *cells.long().unbind(1)] = 1.0
        x = self.stem(field)
        for block in self.down_blocks:
            x = block(x)
        features = self.proj(self.tail_blocks(x))[0]
        steps = torch.arange(features.shape[-1], device=cells.device)
        return features.flatten(1).T + position_embedding(torch.cartesian_prod(steps, steps, steps), self.channels)
