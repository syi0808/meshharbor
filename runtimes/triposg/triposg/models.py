"""The networks of TripoSG, written once for PyTorch and MLX.

Each network is a function of its weights, which keep the names they have in the
checkpoint. `ops` provides the array operations of a backend.

Copyright (c) 2025 VAST-AI-Research and contributors (MIT). The transformer blocks are
adapted from Hugging Face Diffusers, Copyright 2024 HunyuanDiT Authors, Qixun Wang and
The HuggingFace Team (Apache-2.0), and the MLX operations and the image encoder from
cavi-ai/mlx-agent, Copyright (c) 2026 Sasan Sotoodehfar (MIT). MeshHarbor changed all of
it: see the README.
"""

import json
import math

import numpy as np


class Weights:
    """The weights of one network and its configuration."""

    def __init__(self, ops, directory, file, dtype, skip=()):
        with open(directory / "config.json", encoding="utf-8") as config:
            self.config = json.load(config)
        self.ops = ops
        self.dtype = dtype
        # Normalization always computes in float32.
        self.tensors = {
            name: ops.cast(tensor, "float32" if "norm" in name else dtype)
            for name, tensor in ops.load(directory / file).items()
            if not name.startswith(tuple(skip))
        }

    def require(self, **expected):
        """Refuse checkpoints that need a variant this runtime does not have."""
        for name, value in expected.items():
            if self.config.get(name, value) != value:
                raise ValueError(f"Unsupported TripoSG option: {name}={self.config[name]!r}")

    def linear(self, name, x):
        return self.ops.linear(x, self.tensors[f"{name}.weight"], self.tensors.get(f"{name}.bias"))

    def norm(self, name, x, eps=1e-5):
        weight, bias = self.tensors[f"{name}.weight"], self.tensors[f"{name}.bias"]
        return self.ops.layer_norm(x, weight, bias, eps)

    def feed_forward(self, name, x):
        return self.linear(f"{name}.net.2", self.ops.gelu(self.linear(f"{name}.net.0.proj", x)))

    def attention_norm(self, name, x):
        """Normalize queries or keys, if the network does that."""
        weight = self.tensors.get(f"{name}.weight")
        return x if weight is None else self.ops.rms_norm(x, weight, 1e-6)

    def heads(self, parts, heads):
        """Split projections into heads as the checkpoints need it.

        TripoSG joins the projections, splits the result into heads, and then each
        head into its parts. Splitting each projection into heads gives another model.
        """
        joined = self.ops.concatenate(parts, -1)
        joined = joined.reshape(*joined.shape[:2], heads, -1)
        return self.ops.split(joined, len(parts))

    def self_attention(self, name, x, heads):
        q, k, v = self.heads([self.linear(f"{name}.to_{part}", x) for part in "qkv"], heads)
        q, k = self.attention_norm(f"{name}.norm_q", q), self.attention_norm(f"{name}.norm_k", k)
        return self.linear(f"{name}.to_out.0", self.ops.attention(q, k, v))

    def context(self, name, tokens, heads):
        """Keys and values of cross-attention, which stay the same for many queries."""
        if f"{name}.norm_cross.weight" in self.tensors:
            tokens = self.norm(f"{name}.norm_cross", tokens)
        k, v = self.heads([self.linear(f"{name}.to_{part}", tokens) for part in "kv"], heads)
        k = self.attention_norm(f"{name}.norm_k", k)
        self.ops.finish(k, v)
        return k, v

    def cross_attention(self, name, x, context, heads):
        q = self.linear(f"{name}.to_q", x)
        q = self.attention_norm(f"{name}.norm_q", q.reshape(*q.shape[:2], heads, -1))
        return self.linear(f"{name}.to_out.0", self.ops.attention(q, *context))


class ImageEncoder:
    """DINOv2 vision transformer. Returns its last hidden state."""

    def __init__(self, ops, directory):
        self.ops = ops
        self.weights = weights = Weights(ops, directory, "model.safetensors", "float32")
        weights.require(hidden_act="gelu", use_swiglu_ffn=False, qkv_bias=True)
        positions = ops.numpy(weights.tensors["embeddings.position_embeddings"])[0]
        self.class_position, self.positions = positions[:1], positions[1:]

    def _positions(self, rows, columns):
        side = math.isqrt(len(self.positions))
        grid = self.positions.reshape(side, side, -1)
        grid = np.einsum("ri,cj,ijw->rcw", cubic(side, rows), cubic(side, columns), grid)
        return np.concatenate([self.class_position, grid.reshape(rows * columns, -1)])

    def __call__(self, pixels):
        """`pixels` has the shape (3, height, width) and is normalized."""
        ops, weights, config = self.ops, self.weights, self.weights.config
        width, heads, size = (
            config[name] for name in ("hidden_size", "num_attention_heads", "patch_size")
        )
        eps = config["layer_norm_eps"]
        channels, rows, columns = pixels.shape[0], pixels.shape[1] // size, pixels.shape[2] // size
        patches = pixels.reshape(channels, rows, size, columns, size)
        patches = patches.transpose(1, 3, 0, 2, 4).reshape(rows * columns, -1)
        # A convolution whose stride is its kernel size is a matrix product.
        projection = "embeddings.patch_embeddings.projection"
        kernel = weights.tensors[f"{projection}.weight"].reshape(width, -1)
        x = ops.linear(ops.array(patches), kernel, weights.tensors[f"{projection}.bias"])
        x = ops.concatenate([weights.tensors["embeddings.cls_token"].reshape(1, width), x], 0)
        x = (x + ops.array(self._positions(rows, columns)))[None]
        for index in range(config["num_hidden_layers"]):
            layer = f"encoder.layer.{index}"
            h = weights.norm(f"{layer}.norm1", x, eps)
            q, k, v = (
                weights.linear(f"{layer}.attention.attention.{name}", h).reshape(1, -1, heads, width // heads)
                for name in ("query", "key", "value")
            )
            h = weights.linear(f"{layer}.attention.output.dense", ops.attention(q, k, v))
            x = x + h * weights.tensors[f"{layer}.layer_scale1.lambda1"]
            h = weights.linear(f"{layer}.mlp.fc1", weights.norm(f"{layer}.norm2", x, eps))
            h = weights.linear(f"{layer}.mlp.fc2", ops.gelu(h))
            x = x + h * weights.tensors[f"{layer}.layer_scale2.lambda1"]
            ops.finish(x)
        return weights.norm("layernorm", x, eps)


def cubic(count, size):
    """The matrix that resizes `count` samples to `size` as PyTorch's bicubic mode does."""
    centers = (np.arange(size) + 0.5) * count / size - 0.5
    near = np.floor(centers).astype(int)[:, None] + np.arange(-1, 3)
    t = np.abs(centers[:, None] - near)
    a = -0.75
    inner = (a + 2) * t**3 - (a + 3) * t**2 + 1
    outer = a * t**3 - 5 * a * t**2 + 8 * a * t - 4 * a
    matrix = np.zeros((size, count))
    np.add.at(matrix, (np.arange(size)[:, None], near.clip(0, count - 1)), np.where(t <= 1, inner, outer))
    return matrix.astype(np.float32)


class FlowTransformer:
    """Predicts the flow of the latent tokens of a shape."""

    def __init__(self, ops, directory, dtype):
        self.ops = ops
        self.weights = Weights(ops, directory, "diffusion_pytorch_model.safetensors", dtype)
        self.weights.require(use_cross_attention_2=False)
        self.channels = self.weights.config["in_channels"]
        self.heads = self.weights.config["num_attention_heads"]
        self.layers = self.weights.config["num_layers"]

    def contexts(self, features):
        """What the image contributes to every layer. It is the same in all steps."""
        features = self.ops.cast(features, self.weights.dtype)
        return [
            self.weights.context(f"blocks.{index}.attn2", features, self.heads)
            for index in range(self.layers)
        ]

    def __call__(self, latent, time, contexts):
        ops, weights = self.ops, self.weights
        half = weights.config["width"] // 2
        angles = time * np.exp(-math.log(10000) * np.arange(half, dtype=np.float32) / half)
        time = ops.cast(ops.waves(ops.array(angles[None, None].astype(np.float32))), weights.dtype)
        time = weights.linear("time_proj.linear_2", ops.gelu(weights.linear("time_proj.linear_1", time)))
        x = weights.linear("proj_in", ops.cast(latent, weights.dtype))
        x = ops.concatenate([ops.concatenate([time] * x.shape[0], 0), x], 1)
        skips = []
        for index, context in enumerate(contexts):
            block = f"blocks.{index}"
            if index > self.layers // 2:
                # The order of the norm is unusual, but the checkpoint was trained with it.
                joined = ops.concatenate([skips.pop(), x], -1)
                x = weights.norm(f"{block}.skip_norm", weights.linear(f"{block}.skip_linear", joined))
            x = x + weights.self_attention(f"{block}.attn1", weights.norm(f"{block}.norm1", x), self.heads)
            x = x + weights.cross_attention(
                f"{block}.attn2", weights.norm(f"{block}.norm2", x), context, self.heads
            )
            x = x + weights.feed_forward(f"{block}.ff", weights.norm(f"{block}.norm3", x))
            if index < self.layers // 2:
                skips.append(x)
        x = weights.linear("proj_out", weights.norm("norm_out", x)[:, 1:])
        return ops.cast(x, "float32")


class ShapeDecoder:
    """The field of a shape: a number for each point in space, positive inside the shape."""

    def __init__(self, ops, directory, dtype):
        self.ops = ops
        self.weights = Weights(
            ops, directory, "diffusion_pytorch_model.safetensors", dtype, skip=("encoder.", "quant.")
        )
        self.weights.require(embedding_type="frequency", in_channels=3)
        self.heads = self.weights.config["num_attention_heads"]
        self.layers = self.weights.config["num_layers_decoder"]

    def field(self, latent):
        """A function from an array of points (N, 3) to the numbers there."""
        ops, weights, config = self.ops, self.weights, self.weights.config
        x = weights.linear("post_quant", ops.cast(latent, weights.dtype))
        for index in range(self.layers):
            block = f"decoder.blocks.{index}"
            x = x + weights.self_attention(f"{block}.attn1", weights.norm(f"{block}.norm1", x), self.heads)
            x = x + weights.feed_forward(f"{block}.ff", weights.norm(f"{block}.norm3", x))
            ops.finish(x)
        block = f"decoder.blocks.{self.layers}"
        context = weights.context(f"{block}.attn2", x, self.heads)
        frequencies = 2.0 ** np.arange(config["embed_frequency"], dtype=np.float32)
        if config.get("embed_include_pi", False):
            frequencies *= math.pi
        frequencies = ops.array(frequencies)

        def query(points):
            waves = ops.waves((points[..., None] * frequencies).reshape(1, points.shape[0], -1))
            x = ops.cast(ops.concatenate([points[None], waves], -1), weights.dtype)
            x = weights.linear("decoder.proj_query", x)
            x = x + weights.cross_attention(
                f"{block}.attn2", weights.norm(f"{block}.norm2", x), context, self.heads
            )
            x = x + weights.feed_forward(f"{block}.ff", weights.norm(f"{block}.norm3", x))
            x = weights.linear("decoder.proj_out", weights.norm("decoder.norm_out", x))
            return -ops.cast(x, "float32").reshape(-1)

        query = ops.compile(query)

        def values(points):
            parts = []
            for start in range(0, len(points), ops.points):
                part = query(ops.array(points[start : start + ops.points]))
                ops.finish(part)
                parts.append(ops.numpy(part))
            return np.concatenate(parts)

        return values
