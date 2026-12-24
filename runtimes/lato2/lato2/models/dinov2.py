"""The DINOv2 vision transformer with registers, for images of the size it was trained on.

Adapted from facebookresearch/dinov2 (Copyright (c) Meta Platforms, Inc. and affiliates,
Apache-2.0). Only what ViT-L/14 with registers needs for inference is left.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers import DotProductAttention

IMAGE_SIZE = 518
PATCH_SIZE = 14
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class PatchEmbed(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv2d(3, channels, PATCH_SIZE, stride=PATCH_SIZE)


class SelfAttention(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)
        self.attention = DotProductAttention()

    def forward(self, x):
        qkv = self.qkv(x).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        return self.proj(self.attention(*qkv.unbind(0)).transpose(1, 2).flatten(2))


class Mlp(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fc1 = nn.Linear(channels, 4 * channels)
        self.fc2 = nn.Linear(4 * channels, channels)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(channels))

    def forward(self, x):
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels, eps=1e-6)
        self.attn = SelfAttention(channels, heads)
        self.ls1 = LayerScale(channels)
        self.norm2 = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = Mlp(channels)
        self.ls2 = LayerScale(channels)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class DinoV2(nn.Module):
    # The mask token is for training, and the last normalization is not part of the features.
    UNUSED_KEYS = ("mask_token", "norm.")

    def __init__(self, channels, depth, heads, registers):
        super().__init__()
        self.cls_token = nn.Parameter(torch.empty(1, 1, channels))
        self.pos_embed = nn.Parameter(torch.empty(1, (IMAGE_SIZE // PATCH_SIZE) ** 2 + 1, channels))
        self.register_tokens = nn.Parameter(torch.empty(1, registers, channels))
        self.patch_embed = PatchEmbed(channels)
        self.blocks = nn.ModuleList(Block(channels, heads) for _ in range(depth))

    def forward(self, image):
        """(518, 518, 3) uint8 pixels to normalized class, register and patch tokens. (N, C)"""
        if image.shape != (IMAGE_SIZE, IMAGE_SIZE, 3) or image.dtype != torch.uint8:
            raise ValueError(f"DINOv2 expects one {IMAGE_SIZE}x{IMAGE_SIZE} RGB image.")
        x = image.to(self.cls_token.device).permute(2, 0, 1)[None].float() / 255.0
        x = (x - x.new_tensor(MEAN).view(1, 3, 1, 1)) / x.new_tensor(STD).view(1, 3, 1, 1)
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token, x], dim=1) + self.pos_embed
        x = torch.cat([x[:, :1], self.register_tokens, x[:, 1:]], dim=1)
        for block in self.blocks:
            x = block(x)
        return F.layer_norm(x[0], x.shape[-1:])
