# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in licenses/MoGe-LICENSE.
#
# Changed for MeshHarbor: reduced to inference of ViT-L/14 without registers. Other
# sizes, masks, stochastic depth, xFormers and weight initialization were removed.
"""DINOv2 ViT-L/14 backbone. Parameter names match the MoGe-2 checkpoint."""

import torch
from torch import nn
from torch.nn import functional as functional

CHANNELS = 1024
HEADS = 16
BLOCKS = 24
PATCH = 14
GRID = 37  # The position embedding was trained for 518 pixels.


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(CHANNELS, CHANNELS * 3)
        self.proj = nn.Linear(CHANNELS, CHANNELS)

    def forward(self, features):
        batch, tokens, channels = features.shape
        projected = self.qkv(features).reshape(batch, tokens, 3, HEADS, channels // HEADS)
        queries, keys, values = projected.permute(2, 0, 3, 1, 4).unbind(0)
        attended = functional.scaled_dot_product_attention(queries, keys, values)
        return self.proj(attended.permute(0, 2, 1, 3).reshape(batch, tokens, channels))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(CHANNELS, CHANNELS * 4)
        self.fc2 = nn.Linear(CHANNELS * 4, CHANNELS)

    def forward(self, features):
        return self.fc2(functional.gelu(self.fc1(features)))


class LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(CHANNELS))

    def forward(self, features):
        return features * self.gamma


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(CHANNELS, eps=1e-6)
        self.attn = Attention()
        self.ls1 = LayerScale()
        self.norm2 = nn.LayerNorm(CHANNELS, eps=1e-6)
        self.mlp = MLP()
        self.ls2 = LayerScale()

    def forward(self, features):
        features = features + self.ls1(self.attn(self.norm1(features)))
        return features + self.ls2(self.mlp(self.norm2(features)))


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, CHANNELS, PATCH, stride=PATCH)

    def forward(self, image):
        return self.proj(image).flatten(2).transpose(1, 2)


class DinoV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, CHANNELS))
        self.pos_embed = nn.Parameter(torch.zeros(1, GRID * GRID + 1, CHANNELS))
        self.blocks = nn.ModuleList([Block() for _ in range(BLOCKS)])
        self.norm = nn.LayerNorm(CHANNELS, eps=1e-6)

    def position_embedding(self, rows, columns):
        if (rows, columns) == (GRID, GRID):
            return self.pos_embed
        grid = self.pos_embed[:, 1:].reshape(1, GRID, GRID, CHANNELS).permute(0, 3, 1, 2)
        # The model was trained with this offset, so it belongs to the scale factors.
        # See https://github.com/facebookresearch/dino/issues/8
        scale = ((rows + 0.1) / GRID, (columns + 0.1) / GRID)
        resized = functional.interpolate(grid, scale_factor=scale, mode="bicubic")
        if resized.shape[-2:] != (rows, columns):
            raise ValueError("The position embedding does not fit the image")
        return torch.cat((self.pos_embed[:, :1], resized.permute(0, 2, 3, 1).flatten(1, 2)), 1)

    def forward(self, image, layers):
        """Return the normalized patch tokens after each of the given blocks."""
        rows, columns = image.shape[-2] // PATCH, image.shape[-1] // PATCH
        patches = self.patch_embed(image)
        features = torch.cat((self.cls_token.expand(len(patches), -1, -1), patches), 1)
        features = features + self.position_embedding(rows, columns)
        outputs = []
        for index, block in enumerate(self.blocks):
            features = block(features)
            if index in layers:
                outputs.append(self.norm(features)[:, 1:])
        return outputs
