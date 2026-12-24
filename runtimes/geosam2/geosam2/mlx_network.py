# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modifications copyright 2025 VAST-AI-Research and the GeoSAM2 authors.
# Based on github.com/eisneim/sam2.1_mlx.
# Licensed under the Apache License 2.0, see licenses/GeoSAM2-LICENSE.txt.
# Changed for MeshHarbor: written anew to follow `torch_network.py` step by step.
"""GeoSAM2 in MLX. Pictures have their channels last here."""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from geosam2 import encodings
from geosam2.config import ABSENT, FEATURES, MEMORY, MEMORY_SLOTS, Config

# At most this many attention weights at once, which take 34 MB. All of them for a
# whole view would take up to 500 MB, more than once, and are slower.
WEIGHTS = 2**23
# Freed memory that MLX keeps for later use. It would otherwise keep all of it.
CACHE_BYTES = 256 * 1024 * 1024


class MLP(nn.Module):
    def __init__(self, *sizes, activation=nn.relu):
        super().__init__()
        self.layers = [nn.Linear(*pair) for pair in zip(sizes, sizes[1:])]
        self._activation = activation

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = self._activation(layer(x))
        return self.layers[-1](x)


def run(layers, x):
    for layer in layers:
        x = layer(x)
    return x


def attend(q, k, v):
    """Attention for (batch, heads, tokens, channels)."""
    batch, heads, queries, channels = q.shape
    size = max(WEIGHTS // (batch * heads * k.shape[2]), 1)
    parts = []
    for start in range(0, queries, size):
        parts.append(mx.fast.scaled_dot_product_attention(
            q[:, :, start:start + size], k, v, scale=channels**-0.5))
        if queries > size:
            mx.eval(parts[-1])
    return mx.concatenate(parts, axis=2)


# The image encoder, Hiera. Its blocks take (batch, height, width, channels).


def split_windows(x, size):
    batch, side, _, channels = x.shape
    x = mx.pad(x, ((0, 0), (0, -side % size), (0, -side % size), (0, 0)))
    count = x.shape[1] // size
    return x.reshape(batch, count, size, count, size, channels).swapaxes(2, 3).reshape(-1, size, size, channels)


def join_windows(x, side):
    size, channels = x.shape[-2:]
    count = math.ceil(side / size)
    x = x.reshape(-1, count, count, size, size, channels).swapaxes(2, 3)
    return x.reshape(-1, count * size, count * size, channels)[:, :side, :side]


def halve(x):
    batch, height, width, channels = x.shape
    return x.reshape(batch, height // 2, 2, width // 2, 2, channels).max(axis=(2, 4))


class WindowAttention(nn.Module):
    def __init__(self, width, output, heads):
        super().__init__()
        self._heads = heads
        self._grows = width != output
        self.qkv = nn.Linear(width, 3 * output)
        self.proj = nn.Linear(output, output)

    def __call__(self, x):
        q, k, v = mx.split(self.qkv(x), 3, axis=-1)
        if self._grows:
            q = halve(q)
        shape = q.shape
        q, k, v = [part.reshape(len(part), -1, self._heads, shape[-1] // self._heads).swapaxes(1, 2)
                   for part in (q, k, v)]
        return self.proj(attend(q, k, v).swapaxes(1, 2).reshape(shape))


class Block(nn.Module):
    def __init__(self, width, output, heads, window):
        super().__init__()
        self._window = window
        self._grows = width != output
        self.norm1 = nn.LayerNorm(width, eps=1e-6)
        self.attn = WindowAttention(width, output, heads)
        self.norm2 = nn.LayerNorm(output, eps=1e-6)
        self.mlp = MLP(output, 4 * output, output, activation=nn.gelu)
        if self._grows:
            self.proj = nn.Linear(width, output)

    def __call__(self, x):
        shortcut, x = x, self.norm1(x)
        if self._grows:
            shortcut = halve(self.proj(x))
        if self._window:
            x = join_windows(self.attn(split_windows(x, self._window)), shortcut.shape[1])
        else:
            x = self.attn(x)
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self._stage_ends = config.stage_ends()
        self._resize = mx.array(encodings.cubic_weights(14, config.image_size // 4))
        self.patch_embed = nn.Conv2d(3, config.width, 7, stride=4, padding=3)
        self.pos_embed = mx.zeros((1, 14, 14, config.width))
        self.pos_embed_window = mx.zeros((1, config.windows[0], config.windows[0], config.width))
        blocks = config.blocks()
        self.blocks = [Block(*sizes) for sizes in blocks]
        self.convs = [nn.Conv2d(blocks[end][1], FEATURES, 1) for end in reversed(self._stage_ends)]

    def __call__(self, image):
        x = self.patch_embed(image)
        repeat = x.shape[1] // self.pos_embed_window.shape[1]
        x = x + mx.einsum("yh,xw,bhwc->byxc", self._resize, self._resize, self.pos_embed)
        x = x + mx.tile(self.pos_embed_window, (1, repeat, repeat, 1))
        levels = []
        for index, block in enumerate(self.blocks):
            x = block(x)
            # One block at a time needs much less memory than all of them.
            mx.eval(x)
            if index in self._stage_ends:
                levels.append(self.convs[len(self._stage_ends) - 1 - len(levels)](x))
        fine, middle, coarse, coarsest = levels
        return fine, middle, coarse + mx.repeat(mx.repeat(coarsest, 2, axis=1), 2, axis=2)


class FeatureFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion_high = nn.Conv2d(2 * FEATURES, FEATURES, 3, padding=1)
        self.fusion_mid = nn.Conv2d(2 * FEATURES, FEATURES, 3, padding=1)
        self.fusion_low = nn.Conv2d(2 * FEATURES, FEATURES, 3, padding=1)

    def __call__(self, normals, positions):
        layers = (self.fusion_high, self.fusion_mid, self.fusion_low)
        return [normal + layer(mx.concatenate((normal, position), axis=-1))
                for layer, normal, position in zip(layers, normals, positions, strict=True)]


# Attention between tokens: (batch, tokens, channels).


class Attention(nn.Module):
    def __init__(self, channels, inner, heads, context=None):
        super().__init__()
        self._heads = heads
        self.q_proj = nn.Linear(channels, inner)
        self.k_proj = nn.Linear(context or channels, inner)
        self.v_proj = nn.Linear(context or channels, inner)
        self.out_proj = nn.Linear(inner, channels)

    def __call__(self, q, k, v, turn=None):
        """`turn` can change the queries and keys by their position."""
        q, k, v = [layer(x).reshape(len(x), x.shape[1], self._heads, -1).swapaxes(1, 2)
                   for layer, x in ((self.q_proj, q), (self.k_proj, k), (self.v_proj, v))]
        if turn:
            q, k = turn(q), turn(k)
        return self.out_proj(attend(q, k, v).swapaxes(1, 2).flatten(2))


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

    def __call__(self, x, memory, memory_position, turn):
        normed = self.norm1(x)
        x = x + self.self_attn(normed, normed, normed, turn)
        x = x + self.cross_attn_image(self.norm2(x), memory + memory_position, memory, turn)
        return x + self.linear2(nn.relu(self.linear1(self.norm3(x))))


class MemoryAttention(nn.Module):
    def __init__(self, side):
        super().__init__()
        self.layers = [MemoryAttentionLayer() for _ in range(4)]
        self.norm = nn.LayerNorm(FEATURES)
        angles = mx.array(encodings.rotary_angles(FEATURES, side))
        self._cos, self._sin = mx.cos(angles), mx.sin(angles)

    def turn(self, x):
        """Rotate pairs of channels by the token's place in its view. Tokens of
        object pointers follow those of the views and have no place."""
        cells = len(self._cos)
        batch, heads, tokens, channels = x.shape
        places = tokens // cells * cells
        pairs = x[:, :, :places].reshape(batch, heads, -1, cells, channels // 2, 2)
        a, b = pairs[..., 0], pairs[..., 1]
        turned = mx.stack((a * self._cos - b * self._sin, a * self._sin + b * self._cos), axis=-1)
        return mx.concatenate((turned.reshape(batch, heads, places, channels), x[:, :, places:]), axis=2)

    def __call__(self, x, memory, memory_position):
        for layer in self.layers:
            x = layer(x, memory, memory_position, self.turn)
        return self.norm(x)


# What is remembered of a view.


class MemoryFuserLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.dwconv = nn.Conv2d(FEATURES, FEATURES, 7, padding=3, groups=FEATURES)
        self.norm = nn.LayerNorm(FEATURES, eps=1e-6)
        self.pwconv1 = nn.Linear(FEATURES, 4 * FEATURES)
        self.pwconv2 = nn.Linear(4 * FEATURES, FEATURES)
        self.gamma = mx.ones((FEATURES,))

    def __call__(self, x):
        return x + self.gamma * self.pwconv2(nn.gelu(self.pwconv1(self.norm(self.dwconv(x)))))


class MaskDownsampler(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = []
        for channels in (1, 4, 16, 64):
            self.encoder += (nn.Conv2d(channels, 4 * channels, 3, stride=2, padding=1),
                             nn.LayerNorm(4 * channels, eps=1e-6), nn.GELU())
        self.encoder.append(nn.Conv2d(256, FEATURES, 1))


class MemoryFuser(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [MemoryFuserLayer(), MemoryFuserLayer()]


class MemoryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask_downsampler = MaskDownsampler()
        self.pix_feat_proj = nn.Conv2d(FEATURES, FEATURES, 1)
        self.fuser = MemoryFuser()
        self.out_proj = nn.Conv2d(FEATURES, MEMORY, 1)

    def __call__(self, features, mask):
        x = self.pix_feat_proj(features) + run(self.mask_downsampler.encoder, mask)
        return self.out_proj(run(self.fuser.layers, x))


# The prompt encoder and mask decoder of SAM.


class PointEncoding(nn.Module):
    def __init__(self):
        super().__init__()
        self.positional_encoding_gaussian_matrix = mx.zeros((2, FEATURES // 2))

    def __call__(self, points):
        angles = 2 * math.pi * ((2 * points - 1) @ self.positional_encoding_gaussian_matrix)
        return mx.concatenate((mx.sin(angles), mx.cos(angles)), axis=-1)


class PromptEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe_layer = PointEncoding()
        # For a place beside the part, one on it, and the two corners of a box.
        self.point_embeddings = [nn.Embedding(1, FEATURES) for _ in range(4)]
        self.not_a_point_embed = nn.Embedding(1, FEATURES)
        self.mask_downscaling = [
            nn.Conv2d(1, 4, 2, stride=2), nn.LayerNorm(4, eps=1e-6), nn.GELU(),
            nn.Conv2d(4, 16, 2, stride=2), nn.LayerNorm(16, eps=1e-6), nn.GELU(),
            nn.Conv2d(16, FEATURES, 1),
        ]
        self.no_mask_embed = nn.Embedding(1, FEATURES)

    def points(self, points, labels):
        """(1, tokens, channels), with the empty point that the decoder expects at the end."""
        kinds = mx.concatenate([self.point_embeddings[int(label)].weight for label in labels])
        return mx.concatenate((self.pe_layer(points) + kinds, self.not_a_point_embed.weight))[None]

    def no_points(self):
        return mx.repeat(self.not_a_point_embed.weight, 2, axis=0)[None]


class DecoderLayer(nn.Module):
    def __init__(self, first):
        super().__init__()
        self._first = first
        self.self_attn = Attention(FEATURES, FEATURES, 8)
        self.norm1 = nn.LayerNorm(FEATURES)
        self.cross_attn_token_to_image = Attention(FEATURES, FEATURES // 2, 8)
        self.norm2 = nn.LayerNorm(FEATURES)
        self.mlp = MLP(FEATURES, 2048, FEATURES)
        self.norm3 = nn.LayerNorm(FEATURES)
        self.cross_attn_image_to_token = Attention(FEATURES, FEATURES // 2, 8)
        self.norm4 = nn.LayerNorm(FEATURES)

    def __call__(self, tokens, image, prompt, places):
        if self._first:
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
        self.layers = [DecoderLayer(first=True), DecoderLayer(first=False)]
        self.final_attn_token_to_image = Attention(FEATURES, FEATURES // 2, 8)
        self.norm_final_attn = nn.LayerNorm(FEATURES)

    def __call__(self, image, places, prompt):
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
        self.output_upscaling = [
            nn.ConvTranspose2d(FEATURES, 64, 2, stride=2), nn.LayerNorm(64, eps=1e-6), nn.GELU(),
            nn.ConvTranspose2d(64, 32, 2, stride=2), nn.GELU(),
        ]
        self.conv_s0 = nn.Conv2d(FEATURES, 32, 1)
        self.conv_s1 = nn.Conv2d(FEATURES, 64, 1)
        self.output_hypernetworks_mlps = [MLP(FEATURES, FEATURES, FEATURES, 32) for _ in range(4)]
        self.iou_prediction_head = MLP(FEATURES, FEATURES, FEATURES, 4)
        self.pred_obj_score_head = MLP(FEATURES, FEATURES, FEATURES, 1)

    def __call__(self, image, places, prompt, fine, middle, several):
        """The scores of the best mask, its token, and whether the view shows the part.

        With `several`, the best of three masks for an unclear prompt.
        """
        shape = image.shape
        tokens = mx.concatenate((self.obj_score_token.weight, self.iou_token.weight, self.mask_tokens.weight))
        tokens, image = self.transformer(
            image.flatten(1, 2), places, mx.concatenate((tokens[None], prompt), axis=1))
        enlarge, norm, activate, enlarge_again, _ = self.output_upscaling
        image = activate(norm(enlarge(image.reshape(shape)) + middle))
        image = activate(enlarge_again(image) + fine)
        best = 1 + self.iou_prediction_head(tokens[0, 1])[1:].argmax().item() if several else 0
        token = tokens[0, 2 + best]
        mask = image[0] @ self.output_hypernetworks_mlps[best](token)
        return mask, token, self.pred_obj_score_head(tokens[0, 0]).item() > 0


class Network(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self._config = config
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
        self.maskmem_tpos_enc = mx.zeros((MEMORY_SLOTS, 1, 1, MEMORY))
        self.no_mem_embed = mx.zeros((1, 1, FEATURES))
        self.no_obj_ptr = mx.zeros((1, FEATURES))
        self.no_obj_embed_spatial = mx.zeros((1, MEMORY))
        self._feature_places = mx.array(encodings.sine_grid(FEATURES, side).reshape(-1, FEATURES))
        self._memory_places = mx.array(encodings.sine_grid(MEMORY, side).reshape(-1, MEMORY))
        self._cells = mx.array(encodings.grid_points(side).reshape(-1, 2))
        self._shrink = mx.array(encodings.linear_weights(config.image_size, config.image_size // 4))
        self._enlarge = mx.array(encodings.linear_weights(config.image_size // 4, config.image_size))

    @classmethod
    def load(cls, state, config=Config()):
        mx.set_cache_limit(CACHE_BYTES)
        network = cls(config)
        weights = []
        for name, value in state.items():
            if name.startswith("sam_mask_decoder.output_upscaling.") and value.ndim == 4:
                value = value.transpose(1, 2, 3, 0)
            elif value.ndim == 4 and name != "maskmem_tpos_enc":
                value = value.transpose(0, 2, 3, 1)
            weights.append((name, mx.array(value)))
        network.load_weights(weights, strict=True)
        mx.eval(network.parameters())
        return network

    def encode(self, normals, positions):
        """The features of a view, from (height, width, 3) normals and surface positions."""
        fine, middle, coarse = self.feature_fusion(
            self.image_encoder(mx.array(normals)[None]), self.pos_map_encoder(mx.array(positions)[None]))
        features = self.sam_mask_decoder.conv_s0(fine), self.sam_mask_decoder.conv_s1(middle), coarse
        mx.eval(features)
        return features

    def click(self, features, points, labels):
        """Select by clicks: pixels as (x, y), with 1 on the part and 0 beside it."""
        points = (mx.array(np.asarray(points, dtype=np.float32)) + 0.5) / self._config.image_size
        prompt = self.sam_prompt_encoder.points(points, labels)
        return self._decode(features, features[2] + self.no_mem_embed, prompt, several=len(labels) == 1)

    def show(self, features, mask):
        """Select by a mask with at least one pixel."""
        mask = mx.array(np.asarray(mask, dtype=np.float32))
        dense = run(self.sam_prompt_encoder.mask_downscaling, self.mask_downsample(mask[None, :, :, None]))
        _, _, pointer = self._decode(features, features[2], self.sam_prompt_encoder.no_points(), dense=dense)
        return self._remember(features, self._shrink @ (20 * mask - 10) @ self._shrink.T, True, pointer)

    def track(self, features, memories, pointers, span):
        """Find the part again, from (slot, memory) and (views ago, pointer) pairs."""
        memory = [tokens for _, tokens in memories]
        places = [self._memory_places + self.maskmem_tpos_enc[slot, 0] for slot, _ in memories]
        if pointers:
            ages = [age / span for age, _ in pointers]
            ages = self.obj_ptr_tpos_proj(mx.array(encodings.sine_line(ages, FEATURES)))
            # A pointer is as long as several memory tokens.
            memory.append(mx.stack([pointer for _, pointer in pointers]).reshape(-1, MEMORY))
            places.append(mx.repeat(ages, FEATURES // MEMORY, axis=0))
        coarse = features[2].flatten(1, 2) + 0.1 * self._feature_places
        image = self.memory_attention(coarse, mx.concatenate(memory)[None], mx.concatenate(places)[None])
        image = image.reshape(features[2].shape)
        return self._decode(features, image, self.sam_prompt_encoder.no_points(), several=True)

    def _decode(self, features, image, prompt, several=False, dense=None):
        """(scores, memory, pointer) of the part in a view."""
        encoder = self.sam_prompt_encoder
        image = image + (encoder.no_mask_embed.weight if dense is None else dense)
        scores, token, present = self.sam_mask_decoder(
            image, encoder.pe_layer(self._cells)[None], prompt, *features[:2], several)
        pointer = self.obj_ptr_proj(token) if present else self.no_obj_ptr[0]
        if dense is not None:
            return None, None, pointer
        return self._remember(features, scores if present else mx.full(scores.shape, ABSENT), present, pointer)

    def _remember(self, features, scores, present, pointer):
        scores = self._enlarge @ scores @ self._enlarge.T
        memory = self.memory_encoder(features[2], 20 * mx.sigmoid(scores)[None, :, :, None] - 10)[0].flatten(0, 1)
        if not present:
            memory = memory + self.no_obj_embed_spatial
        mx.eval(scores, memory, pointer)
        return np.array(scores), memory, pointer
