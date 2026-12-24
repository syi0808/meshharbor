# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modifications copyright 2025 VAST-AI-Research and the GeoSAM2 authors.
# Licensed under the Apache License 2.0, see licenses/GeoSAM2-LICENSE.txt.
# Changed for MeshHarbor: the modules of `sam2/modeling` and the per-view part of
# `sam2_video_predictor_geosam2.py` in one file, for one object and inference only.
"""GeoSAM2 in PyTorch. `mlx_network.py` has the same modules and methods."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from geosam2 import encodings
from geosam2.config import ABSENT, FEATURES, MEMORY, MEMORY_SLOTS, Config


class MLP(nn.Module):
    def __init__(self, *sizes, activation=F.relu):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(*pair) for pair in zip(sizes, sizes[1:]))
        self.activation = activation

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)


class ChannelNorm(nn.Module):
    """Normalizes the channels of every pixel."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        return F.layer_norm(x.movedim(1, -1), self.weight.shape, self.weight, self.bias, 1e-6).movedim(-1, 1)


# The image encoder, Hiera. Its blocks take (batch, height, width, channels).


def split_windows(x, size):
    batch, side, _, channels = x.shape
    x = F.pad(x, (0, 0, 0, -side % size, 0, -side % size))
    count = x.shape[1] // size
    return x.view(batch, count, size, count, size, channels).transpose(2, 3).reshape(-1, size, size, channels)


def join_windows(x, side):
    size, channels = x.shape[-2:]
    count = math.ceil(side / size)
    x = x.view(-1, count, count, size, size, channels).transpose(2, 3)
    return x.reshape(-1, count * size, count * size, channels)[:, :side, :side]


def halve(x):
    return F.max_pool2d(x.movedim(-1, 1), 2).movedim(1, -1)


class WindowAttention(nn.Module):
    def __init__(self, width, output, heads):
        super().__init__()
        self.heads = heads
        self.grows = width != output
        self.qkv = nn.Linear(width, 3 * output)
        self.proj = nn.Linear(output, output)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        if self.grows:
            q = halve(q)
        shape = q.shape
        q, k, v = [part.reshape(len(part), -1, self.heads, shape[-1] // self.heads).transpose(1, 2)
                   for part in (q, k, v)]
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(shape))


class Block(nn.Module):
    def __init__(self, width, output, heads, window):
        super().__init__()
        self.window = window
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.attn = WindowAttention(width, output, heads)
        self.norm2 = nn.LayerNorm(output, eps=1e-6)
        self.mlp = MLP(output, 4 * output, output, activation=F.gelu)
        if width != output:
            self.proj = nn.Linear(width, output)

    def forward(self, x):
        shortcut, x = x, self.norm1(x)
        if self.attn.grows:
            shortcut = halve(self.proj(x))
        if self.window:
            x = join_windows(self.attn(split_windows(x, self.window)), shortcut.shape[1])
        else:
            x = self.attn(x)
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.stage_ends = config.stage_ends()
        self.patch_embed = nn.Conv2d(3, config.width, 7, stride=4, padding=3)
        self.pos_embed = nn.Parameter(torch.zeros(1, config.width, 14, 14))
        self.pos_embed_window = nn.Parameter(torch.zeros(1, config.width, config.windows[0], config.windows[0]))
        blocks = config.blocks()
        self.blocks = nn.ModuleList(Block(*sizes) for sizes in blocks)
        self.convs = nn.ModuleList(nn.Conv2d(blocks[end][1], FEATURES, 1) for end in reversed(self.stage_ends))

    def forward(self, image):
        x = self.patch_embed(image)
        side = x.shape[-1]
        repeat = side // self.pos_embed_window.shape[-1]
        x = x + F.interpolate(self.pos_embed, size=(side, side), mode="bicubic")
        x = (x + self.pos_embed_window.tile(1, 1, repeat, repeat)).movedim(1, -1)
        levels = []
        for index, block in enumerate(self.blocks):
            x = block(x)
            if index in self.stage_ends:
                levels.append(self.convs[len(self.stage_ends) - 1 - len(levels)](x.movedim(-1, 1)))
        fine, middle, coarse, coarsest = levels
        return fine, middle, coarse + F.interpolate(coarsest, scale_factor=2, mode="nearest")


class FeatureFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion_high = nn.Conv2d(2 * FEATURES, FEATURES, 3, padding=1)
        self.fusion_mid = nn.Conv2d(2 * FEATURES, FEATURES, 3, padding=1)
        self.fusion_low = nn.Conv2d(2 * FEATURES, FEATURES, 3, padding=1)

    def forward(self, normals, positions):
        layers = (self.fusion_high, self.fusion_mid, self.fusion_low)
        return [normal + layer(torch.cat((normal, position), dim=1))
                for layer, normal, position in zip(layers, normals, positions, strict=True)]


# Attention between tokens: (batch, tokens, channels).


class Attention(nn.Module):
    def __init__(self, channels, inner, heads, context=None):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(channels, inner)
        self.k_proj = nn.Linear(context or channels, inner)
        self.v_proj = nn.Linear(context or channels, inner)
        self.out_proj = nn.Linear(inner, channels)

    def forward(self, q, k, v, turn=None):
        """`turn` can change the queries and keys by their position."""
        q, k, v = [layer(x).unflatten(-1, (self.heads, -1)).transpose(1, 2)
                   for layer, x in ((self.q_proj, q), (self.k_proj, k), (self.v_proj, v))]
        if turn:
            q, k = turn(q), turn(k)
        return self.out_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


class MemoryAttentionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention(FEATURES, FEATURES, 1)
        self.cross_attn_image = Attention(FEATURES, FEATURES, 1, context=MEMORY)
        self.linear1 = nn.Linear(FEATURES, 2048)
        self.linear2 = nn.Linear(2048, FEATURES)
        self.norm1 = nn.LayerNorm(FEATURES)
        self.norm2 = nn.LayerNorm(FEATURES)
        self.norm3 = nn.LayerNorm(FEATURES)

    def forward(self, x, memory, memory_position, turn):
        normed = self.norm1(x)
        x = x + self.self_attn(normed, normed, normed, turn)
        x = x + self.cross_attn_image(self.norm2(x), memory + memory_position, memory, turn)
        return x + self.linear2(F.relu(self.linear1(self.norm3(x))))


class MemoryAttention(nn.Module):
    def __init__(self, side):
        super().__init__()
        self.layers = nn.ModuleList(MemoryAttentionLayer() for _ in range(4))
        self.norm = nn.LayerNorm(FEATURES)
        angles = torch.from_numpy(encodings.rotary_angles(FEATURES, side))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def turn(self, x):
        """Rotate pairs of channels by the token's place in its view. Tokens of
        object pointers follow those of the views and have no place."""
        cells = len(self.cos)
        places = x.shape[2] // cells * cells
        a, b = x[:, :, :places].unflatten(2, (-1, cells)).unflatten(-1, (-1, 2)).unbind(-1)
        turned = torch.stack((a * self.cos - b * self.sin, a * self.sin + b * self.cos), dim=-1)
        return torch.cat((turned.flatten(-2).flatten(2, 3), x[:, :, places:]), dim=2)

    def forward(self, x, memory, memory_position):
        for layer in self.layers:
            x = layer(x, memory, memory_position, self.turn)
        return self.norm(x)


# What is remembered of a view: (batch, channels, height, width).


class MemoryFuserLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.dwconv = nn.Conv2d(FEATURES, FEATURES, 7, padding=3, groups=FEATURES)
        self.norm = ChannelNorm(FEATURES)
        self.pwconv1 = nn.Linear(FEATURES, 4 * FEATURES)
        self.pwconv2 = nn.Linear(4 * FEATURES, FEATURES)
        self.gamma = nn.Parameter(torch.ones(FEATURES))

    def forward(self, x):
        y = self.norm(self.dwconv(x)).movedim(1, -1)
        return x + (self.gamma * self.pwconv2(F.gelu(self.pwconv1(y)))).movedim(-1, 1)


class MaskDownsampler(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential()
        for channels in (1, 4, 16, 64):
            self.encoder.extend((nn.Conv2d(channels, 4 * channels, 3, stride=2, padding=1),
                                 ChannelNorm(4 * channels), nn.GELU()))
        self.encoder.append(nn.Conv2d(256, FEATURES, 1))

    def forward(self, x):
        return self.encoder(x)


class MemoryFuser(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(MemoryFuserLayer(), MemoryFuserLayer())


class MemoryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask_downsampler = MaskDownsampler()
        self.pix_feat_proj = nn.Conv2d(FEATURES, FEATURES, 1)
        self.fuser = MemoryFuser()
        self.out_proj = nn.Conv2d(FEATURES, MEMORY, 1)

    def forward(self, features, mask):
        return self.out_proj(self.fuser.layers(self.pix_feat_proj(features) + self.mask_downsampler(mask)))


# The prompt encoder and mask decoder of SAM.


class PointEncoding(nn.Module):
    def __init__(self):
        super().__init__()
        self.positional_encoding_gaussian_matrix = nn.Parameter(torch.zeros(2, FEATURES // 2))

    def forward(self, points):
        angles = 2 * math.pi * ((2 * points - 1) @ self.positional_encoding_gaussian_matrix)
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class PromptEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe_layer = PointEncoding()
        # For a place beside the part, one on it, and the two corners of a box.
        self.point_embeddings = nn.ModuleList(nn.Embedding(1, FEATURES) for _ in range(4))
        self.not_a_point_embed = nn.Embedding(1, FEATURES)
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, 4, 2, stride=2), ChannelNorm(4), nn.GELU(),
            nn.Conv2d(4, 16, 2, stride=2), ChannelNorm(16), nn.GELU(),
            nn.Conv2d(16, FEATURES, 1),
        )
        self.no_mask_embed = nn.Embedding(1, FEATURES)

    def points(self, points, labels):
        """(1, tokens, channels), with the empty point that the decoder expects at the end."""
        kinds = torch.cat([self.point_embeddings[int(label)].weight for label in labels])
        return torch.cat((self.pe_layer(points) + kinds, self.not_a_point_embed.weight))[None]

    def no_points(self):
        return self.not_a_point_embed.weight.expand(2, -1)[None]


class DecoderLayer(nn.Module):
    def __init__(self, first):
        super().__init__()
        self.first = first
        self.self_attn = Attention(FEATURES, FEATURES, 8)
        self.norm1 = nn.LayerNorm(FEATURES)
        self.cross_attn_token_to_image = Attention(FEATURES, FEATURES // 2, 8)
        self.norm2 = nn.LayerNorm(FEATURES)
        self.mlp = MLP(FEATURES, 2048, FEATURES)
        self.norm3 = nn.LayerNorm(FEATURES)
        self.cross_attn_image_to_token = Attention(FEATURES, FEATURES // 2, 8)
        self.norm4 = nn.LayerNorm(FEATURES)

    def forward(self, tokens, image, prompt, places):
        if self.first:
            tokens = self.norm1(self.self_attn(tokens, tokens, tokens))
        else:
            q = tokens + prompt
            tokens = self.norm1(tokens + self.self_attn(q, q, tokens))
        tokens = self.norm2(tokens + self.cross_attn_token_to_image(tokens + prompt, image + places, image))
        tokens = self.norm3(tokens + self.mlp(tokens))
        image = self.norm4(image + self.cross_attn_image_to_token(image + places, tokens + prompt, tokens))
        return tokens, image


class DecoderTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList((DecoderLayer(first=True), DecoderLayer(first=False)))
        self.final_attn_token_to_image = Attention(FEATURES, FEATURES // 2, 8)
        self.norm_final_attn = nn.LayerNorm(FEATURES)

    def forward(self, image, places, prompt):
        tokens = prompt
        for layer in self.layers:
            tokens, image = layer(tokens, image, prompt, places)
        tokens = tokens + self.final_attn_token_to_image(tokens + prompt, image + places, image)
        return self.norm_final_attn(tokens), image


class MaskDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = DecoderTransformer()
        self.obj_score_token = nn.Embedding(1, FEATURES)
        self.iou_token = nn.Embedding(1, FEATURES)
        self.mask_tokens = nn.Embedding(4, FEATURES)
        self.output_upscaling = nn.ModuleList((
            nn.ConvTranspose2d(FEATURES, 64, 2, stride=2), ChannelNorm(64), nn.GELU(),
            nn.ConvTranspose2d(64, 32, 2, stride=2), nn.GELU(),
        ))
        self.conv_s0 = nn.Conv2d(FEATURES, 32, 1)
        self.conv_s1 = nn.Conv2d(FEATURES, 64, 1)
        self.output_hypernetworks_mlps = nn.ModuleList(MLP(FEATURES, FEATURES, FEATURES, 32) for _ in range(4))
        self.iou_prediction_head = MLP(FEATURES, FEATURES, FEATURES, 4)
        self.pred_obj_score_head = MLP(FEATURES, FEATURES, FEATURES, 1)

    def forward(self, image, places, prompt, fine, middle, several):
        """The scores of the best mask, its token, and whether the view shows the part.

        With `several`, the best of three masks for an unclear prompt.
        """
        side = image.shape[-1]
        tokens = torch.cat((self.obj_score_token.weight, self.iou_token.weight, self.mask_tokens.weight))
        tokens, image = self.transformer(
            image.flatten(2).mT, places, torch.cat((tokens[None], prompt), dim=1))
        enlarge, norm, activate, enlarge_again, _ = self.output_upscaling
        image = enlarge(image.mT.unflatten(-1, (side, side)))
        image = activate(enlarge_again(activate(norm(image + middle))) + fine)
        best = 1 + int(self.iou_prediction_head(tokens[0, 1])[1:].argmax()) if several else 0
        token = tokens[0, 2 + best]
        mask = torch.einsum("c,chw->hw", self.output_hypernetworks_mlps[best](token), image[0])
        return mask, token, bool(self.pred_obj_score_head(tokens[0, 0]) > 0)


class Network(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        side = config.image_size // 16
        self.image_encoder = Encoder(config)
        self.pos_map_encoder = Encoder(config)
        self.feature_fusion = FeatureFusion()
        self.memory_attention = MemoryAttention(side)
        self.memory_encoder = MemoryEncoder()
        self.sam_prompt_encoder = PromptEncoder()
        self.sam_mask_decoder = MaskDecoder()
        self.mask_downsample = nn.Conv2d(1, 1, 4, stride=4)
        self.obj_ptr_proj = MLP(FEATURES, FEATURES, FEATURES, FEATURES)
        self.obj_ptr_tpos_proj = nn.Linear(FEATURES, MEMORY)
        self.maskmem_tpos_enc = nn.Parameter(torch.zeros(MEMORY_SLOTS, 1, 1, MEMORY))
        self.no_mem_embed = nn.Parameter(torch.zeros(1, 1, FEATURES))
        self.no_obj_ptr = nn.Parameter(torch.zeros(1, FEATURES))
        self.no_obj_embed_spatial = nn.Parameter(torch.zeros(1, MEMORY))
        for name, values in (
            ("feature_places", encodings.sine_grid(FEATURES, side).reshape(-1, FEATURES)),
            ("memory_places", encodings.sine_grid(MEMORY, side).reshape(-1, MEMORY)),
            ("cells", encodings.grid_points(side).reshape(-1, 2)),
        ):
            self.register_buffer(name, torch.from_numpy(values), persistent=False)

    @classmethod
    def load(cls, state, device, config=Config()):
        # Without memory for parameters that the checkpoint replaces anyway.
        with torch.device("meta"):
            network = cls(config)
        network.load_state_dict({name: torch.from_numpy(value) for name, value in state.items()}, assign=True)
        return network.to(device).eval().requires_grad_(False)

    def _tensor(self, values):
        return torch.as_tensor(values, dtype=torch.float32, device=self.no_mem_embed.device)

    @torch.inference_mode()
    def encode(self, normals, positions):
        """The features of a view, from (height, width, 3) normals and surface positions."""
        normals, positions = [self._tensor(picture).movedim(-1, 0)[None] for picture in (normals, positions)]
        fine, middle, coarse = self.feature_fusion(self.image_encoder(normals), self.pos_map_encoder(positions))
        return self.sam_mask_decoder.conv_s0(fine), self.sam_mask_decoder.conv_s1(middle), coarse

    @torch.inference_mode()
    def click(self, features, points, labels):
        """Select by clicks: pixels as (x, y), with 1 on the part and 0 beside it."""
        prompt = self.sam_prompt_encoder.points((self._tensor(points) + 0.5) / self.config.image_size, labels)
        image = features[2] + self.no_mem_embed.view(1, -1, 1, 1)
        return self._decode(features, image, prompt, several=len(labels) == 1)

    @torch.inference_mode()
    def show(self, features, mask):
        """Select by a mask with at least one pixel."""
        mask = self._tensor(mask)[None, None]
        dense = self.sam_prompt_encoder.mask_downscaling(self.mask_downsample(mask))
        _, _, pointer = self._decode(features, features[2], self.sam_prompt_encoder.no_points(), dense=dense)
        scores = F.interpolate(20 * mask - 10, scale_factor=1 / 4, mode="bilinear", antialias=True)
        return self._remember(features, scores, True, pointer)

    @torch.inference_mode()
    def track(self, features, memories, pointers, span):
        """Find the part again, from (slot, memory) and (views ago, pointer) pairs."""
        memory = [tokens for _, tokens in memories]
        places = [self.memory_places + self.maskmem_tpos_enc[slot, 0] for slot, _ in memories]
        if pointers:
            ages = [age / span for age, _ in pointers]
            ages = self.obj_ptr_tpos_proj(self._tensor(encodings.sine_line(ages, FEATURES)))
            # A pointer is as long as several memory tokens.
            memory.append(torch.stack([pointer for _, pointer in pointers]).reshape(-1, MEMORY))
            places.append(ages.repeat_interleave(FEATURES // MEMORY, dim=0))
        coarse = features[2].flatten(2).mT + 0.1 * self.feature_places
        image = self.memory_attention(coarse, torch.cat(memory)[None], torch.cat(places)[None])
        image = image.mT.reshape(features[2].shape)
        return self._decode(features, image, self.sam_prompt_encoder.no_points(), several=True)

    def _decode(self, features, image, prompt, several=False, dense=None):
        """(scores, memory, pointer) of the part in a view."""
        encoder = self.sam_prompt_encoder
        image = image + (encoder.no_mask_embed.weight.view(1, -1, 1, 1) if dense is None else dense)
        scores, token, present = self.sam_mask_decoder(
            image, encoder.pe_layer(self.cells)[None], prompt, *features[:2], several)
        pointer = self.obj_ptr_proj(token) if present else self.no_obj_ptr[0]
        if dense is not None:
            return None, None, pointer
        return self._remember(features, (scores if present else torch.full_like(scores, ABSENT))[None, None],
                              present, pointer)

    def _remember(self, features, scores, present, pointer):
        size = self.config.image_size
        scores = F.interpolate(scores, size=(size, size), mode="bilinear")
        memory = self.memory_encoder(features[2], 20 * scores.sigmoid() - 10)[0].flatten(1).mT
        if not present:
            memory = memory + self.no_obj_embed_spatial
        return scores[0, 0].cpu().numpy(), memory, pointer
