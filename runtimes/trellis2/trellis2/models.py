"""The networks of TRELLIS.2, written once for PyTorch and MLX.

Each network is a function of its weights, which keep the names they have in the
checkpoint. `ops` provides the array operations of a backend. There is no batch
axis: the runtime makes one model at a time.
"""

import json
import math

import torch
import torch.nn.functional as F

from .geometry.voxels import neighbor_rows


class Weights:
    """A checkpoint: a JSON file with the arguments and a safetensors file."""

    def __init__(self, ops, path, arguments=None):
        if arguments is None:
            with open(f"{path}.json", encoding="utf-8") as file:
                arguments = json.load(file)["args"]
        self.ops = ops
        self.arguments = arguments
        self.tensors = ops.load(f"{path}.safetensors")

    def cast(self, dtype, blocks=("blocks.", "middle_block.")):
        """Compute the matrices of the blocks in `dtype` and everything else in float32."""
        for name, tensor in self.tensors.items():
            low = name.startswith(blocks) and "norm" not in name and "modulation" not in name
            self.tensors[name] = self.ops.cast(tensor, dtype if low else "float32")

    def linear(self, name, x):
        return self.ops.linear(x, self.tensors[f"{name}.weight"], self.tensors.get(f"{name}.bias"))

    def norm(self, name, x, eps):
        return self.ops.layer_norm(
            x, eps, self.tensors[f"{name}.weight"], self.tensors[f"{name}.bias"]
        )

    def conv3d(self, name, x):
        return self.ops.conv3d(x, self.tensors[f"{name}.weight"], self.tensors[f"{name}.bias"])

    def sparse_conv(self, name, x, neighbors):
        return self.ops.sparse_conv(
            x, neighbors, self.tensors[f"{name}.weight"], self.tensors[f"{name}.bias"]
        )


def _require(arguments, **expected):
    """Refuse checkpoints that need a variant this runtime does not have."""
    for name, value in expected.items():
        if arguments.get(name, value) != value:
            raise ValueError(f"Unsupported TRELLIS.2 model option: {name}={arguments[name]!r}")


class ImageEncoder:
    """DINOv3 vision transformer. Returns its last hidden state as image tokens."""

    def __init__(self, ops, directory):
        with open(directory / "config.json", encoding="utf-8") as file:
            config = json.load(file)
        _require(config, hidden_act="gelu", use_gated_mlp=False)
        self.ops = ops
        self.config = config
        self.weights = Weights(ops, directory / "model", config)
        # Every weight of this model is used in float32.
        self.weights.cast("float32")

    def _phases(self, rows, columns):
        """Rotation of each patch by the position of its center in [-1, 1]."""
        head = self.config["hidden_size"] // self.config["num_attention_heads"]
        frequencies = 1 / self.config.get("rope_theta", 100.0) ** torch.arange(0, 1, 4 / head)
        y = (torch.arange(rows) + 0.5) / rows * 2 - 1
        x = (torch.arange(columns) + 0.5) / columns * 2 - 1
        centers = torch.cartesian_prod(y, x)
        angles = (2 * math.pi * centers.unsqueeze(2) * frequencies).flatten(1)
        return self.ops.from_torch(angles.cos()), self.ops.from_torch(angles.sin())

    def __call__(self, pixels):
        """`pixels` has the shape (3, height, width) and is normalized."""
        ops, weights, config = self.ops, self.weights, self.config
        width, heads = config["hidden_size"], config["num_attention_heads"]
        size, eps = config["patch_size"], config.get("layer_norm_eps", 1e-5)
        patches = pixels.unfold(1, size, size).unfold(2, size, size)
        rows, columns = patches.shape[1:3]
        patches = patches.permute(1, 2, 0, 3, 4).reshape(rows * columns, -1)
        # A convolution whose stride is its kernel size is a matrix product.
        kernel = weights.tensors["embeddings.patch_embeddings.weight"].reshape(width, -1)
        bias = weights.tensors["embeddings.patch_embeddings.bias"]
        x = ops.linear(ops.from_torch(patches), kernel, bias)
        special = [
            weights.tensors[f"embeddings.{name}"] for name in ("cls_token", "register_tokens")
        ]
        special = ops.concatenate([token.reshape(-1, width) for token in special], 0)
        prefix = special.shape[0]
        x = ops.concatenate([special, x], 0)
        cos, sin = self._phases(rows, columns)

        def turn(x):
            patches = ops.rotate(x[prefix:], cos, sin, interleaved=False)
            return ops.concatenate([x[:prefix], patches], 0)

        for index in range(config["num_hidden_layers"]):
            layer = f"layer.{index}"
            h = weights.norm(f"{layer}.norm1", x, eps)
            q, k, v = (
                weights.linear(f"{layer}.attention.{name}_proj", h).reshape(
                    -1, heads, width // heads
                )
                for name in "qkv"
            )
            h = weights.linear(f"{layer}.attention.o_proj", ops.attention(turn(q), turn(k), v))
            x = x + h * weights.tensors[f"{layer}.layer_scale1.lambda1"]
            h = weights.linear(f"{layer}.mlp.up_proj", weights.norm(f"{layer}.norm2", x, eps))
            h = weights.linear(f"{layer}.mlp.down_proj", ops.gelu(h, approximate=False))
            x = x + h * weights.tensors[f"{layer}.layer_scale2.lambda1"]
            ops.finish(x)
        return ops.to_torch(ops.layer_norm(x, 1e-5))


class FlowTransformer:
    """Predicts the flow of the latent of each voxel.

    The same network makes the coarse structure, the shape and the texture. Only
    the voxels and the number of channels are different.
    """

    def __init__(self, ops, path):
        weights = Weights(ops, path)
        arguments = weights.arguments
        _require(
            arguments, pe_mode="rope", share_mod=True, qk_rms_norm=True, qk_rms_norm_cross=True
        )
        self.ops = ops
        self.weights = weights
        self.resolution = arguments["resolution"]
        self.in_channels = arguments["in_channels"]
        self.channels = arguments["model_channels"]
        head = arguments.get("num_head_channels", 64)
        self.heads = arguments.get("num_heads") or self.channels // head
        self.depth = arguments["num_blocks"]
        self.dtype = arguments.get("dtype", "float32")
        weights.cast(self.dtype)
        self._run_blocks = ops.compile(self._blocks)

    def place(self, coords):
        """Prepare the rotary position embedding of the voxels."""
        half = self.channels // self.heads // 2
        count = half // 3
        frequencies = 1 / 10000 ** (torch.arange(count, dtype=torch.float32) / count)
        angles = (coords.cpu().float().unsqueeze(2) * frequencies).flatten(1)
        # Channels that are left over do not rotate.
        angles = F.pad(angles, (0, half - angles.shape[1]))
        self.phases = self.ops.from_torch(angles.cos()), self.ops.from_torch(angles.sin())

    def condition(self, tokens):
        """Prepare image tokens for the network."""
        return self.ops.cast(self.ops.from_torch(tokens), self.dtype)

    def __call__(self, x, t, condition):
        ops, weights = self.ops, self.weights
        frequencies = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)
        angles = 1000 * t * frequencies
        time = ops.from_torch(torch.cat([angles.cos(), angles.sin()]).unsqueeze(0))
        time = weights.linear("t_embedder.mlp.0", time)
        time = weights.linear("t_embedder.mlp.2", ops.silu(time))
        time = ops.cast(weights.linear("adaLN_modulation.1", ops.silu(time)), self.dtype)
        x = ops.cast(weights.linear("input_layer", ops.from_torch(x)), self.dtype)
        x = self._run_blocks(x, time, condition, *self.phases)
        x = ops.layer_norm(ops.cast(x, "float32"), 1e-5)
        return ops.to_torch(weights.linear("out_layer", x))

    def _blocks(self, x, time, condition, cos, sin):
        ops, weights, tensors = self.ops, self.weights, self.weights.tensors
        head = (self.heads, self.channels // self.heads)
        for index in range(self.depth):
            block = f"blocks.{index}"
            modulation = ops.cast(tensors[f"{block}.modulation"] + time, self.dtype)
            shift1, scale1, gate1, shift2, scale2, gate2 = ops.split(modulation, 6)

            h = ops.layer_norm(x, 1e-6) * (1 + scale1) + shift1
            qkv = weights.linear(f"{block}.self_attn.to_qkv", h).reshape(-1, 3, *head)
            q = ops.rms_norm(qkv[:, 0], tensors[f"{block}.self_attn.q_rms_norm.gamma"])
            k = ops.rms_norm(qkv[:, 1], tensors[f"{block}.self_attn.k_rms_norm.gamma"])
            q, k = (ops.rotate(x, cos, sin, interleaved=True) for x in (q, k))
            h = ops.attention(q, k, qkv[:, 2])
            x = x + weights.linear(f"{block}.self_attn.to_out", h) * gate1

            h = weights.norm(f"{block}.norm2", x, 1e-6)
            q = weights.linear(f"{block}.cross_attn.to_q", h).reshape(-1, *head)
            kv = weights.linear(f"{block}.cross_attn.to_kv", condition).reshape(-1, 2, *head)
            q = ops.rms_norm(q, tensors[f"{block}.cross_attn.q_rms_norm.gamma"])
            k = ops.rms_norm(kv[:, 0], tensors[f"{block}.cross_attn.k_rms_norm.gamma"])
            x = x + weights.linear(f"{block}.cross_attn.to_out", ops.attention(q, k, kv[:, 1]))

            h = ops.layer_norm(x, 1e-6) * (1 + scale2) + shift2
            h = ops.gelu(weights.linear(f"{block}.mlp.mlp.0", h), approximate=True)
            x = x + weights.linear(f"{block}.mlp.mlp.2", h) * gate2
        return x


class StructureDecoder:
    """Turns the latent of the coarse structure into occupancy logits."""

    def __init__(self, ops, path):
        weights = Weights(ops, path)
        _require(weights.arguments, norm_type="layer")
        self.ops = ops
        self.weights = weights
        self.dtype = "float16" if weights.arguments.get("use_fp16") else "float32"
        weights.cast(self.dtype)

    def _residual(self, name, x):
        ops, weights = self.ops, self.weights
        h = weights.conv3d(f"{name}.conv1", ops.silu(weights.norm(f"{name}.norm1", x, 1e-5)))
        return x + weights.conv3d(f"{name}.conv2", ops.silu(weights.norm(f"{name}.norm2", h, 1e-5)))

    def _double(self, name, x):
        """Move eight channels into the eight halves of each voxel."""
        x = self.weights.conv3d(f"{name}.conv", x)
        a, b, c, channels = x.shape
        x = x.reshape(a, b, c, channels // 8, 2, 2, 2)
        x = self.ops.permute(x, (0, 4, 1, 5, 2, 6, 3))
        return x.reshape(2 * a, 2 * b, 2 * c, channels // 8)

    def __call__(self, latent):
        """`latent` has the shape (x, y, z, channels). Returns a volume of logits."""
        ops, weights, arguments = self.ops, self.weights, self.weights.arguments
        x = ops.cast(weights.conv3d("input_layer", ops.from_torch(latent)), self.dtype)
        for index in range(arguments["num_res_blocks_middle"]):
            x = self._residual(f"middle_block.{index}", x)
        index = 0
        for level in range(len(arguments["channels"])):
            if level > 0:
                x = self._double(f"blocks.{index}", x)
                index += 1
            for _ in range(arguments["num_res_blocks"]):
                x = self._residual(f"blocks.{index}", x)
                index += 1
            ops.finish(x)
        x = ops.silu(weights.norm("out_layer.0", ops.cast(x, "float32"), 1e-5))
        return ops.to_torch(weights.conv3d("out_layer.2", x))[..., 0]


class VoxelDecoder:
    """Turns latents of coarse voxels into features of fine voxels.

    Each level halves the voxels. The shape decoder decides which of the eight
    halves exist. The texture decoder repeats the decisions of the shape decoder.
    """

    def __init__(self, ops, path):
        weights = Weights(ops, path)
        arguments = weights.arguments
        levels = len(arguments["num_blocks"])
        _require(
            arguments,
            block_type=["SparseConvNeXtBlock3d"] * levels,
            up_block_type=["SparseResBlockC2S3d"] * (levels - 1),
        )
        self.ops = ops
        self.weights = weights
        self.dtype = "float16" if arguments.get("use_fp16") else "float32"
        self.margin = arguments.get("voxel_margin", 0.5)
        weights.cast(self.dtype)

    def __call__(self, latent, coords, size, splits=None):
        """Decode latents of voxels in a grid with `size` voxels along each side.

        Returns the features, the fine voxels and the splits of each level.
        """
        ops, weights, arguments = self.ops, self.weights, self.weights.arguments
        depths, channels = arguments["num_blocks"], arguments["model_channels"]
        made = []
        x = ops.cast(weights.linear("from_latent", ops.from_torch(latent)), self.dtype)
        neighbors = ops.from_torch(neighbor_rows(coords, size))
        for level, depth in enumerate(depths):
            for index in range(depth):
                block = f"blocks.{level}.{index}"
                h = weights.sparse_conv(f"{block}.conv", x, neighbors)
                h = weights.norm(f"{block}.norm", h, 1e-6)
                h = weights.linear(f"{block}.mlp.2", ops.silu(weights.linear(f"{block}.mlp.0", h)))
                x = x + h
                ops.finish(x)
            if level + 1 == len(depths):
                break

            block = f"blocks.{level}.{depth}"
            if splits is None:
                exists = ops.to_torch(weights.linear(f"{block}.to_subdiv", x)) > 0
            else:
                exists = splits[level]
            made.append(exists)
            parents, halves = torch.nonzero(exists, as_tuple=True)
            if len(parents) == 0:
                raise ValueError(
                    "The model made an empty shape from this image. Try another seed or image."
                )
            rows = ops.from_torch(parents * 8 + halves)

            h = ops.silu(weights.norm(f"{block}.norm1", x, 1e-6))
            h = weights.sparse_conv(f"{block}.conv1", h, neighbors)
            width = channels[level + 1]
            h = h.reshape(-1, width)[rows]
            x = x.reshape(-1, channels[level] // 8)[rows]
            bits = torch.stack([halves & 1, halves >> 1 & 1, halves >> 2], dim=1)
            coords, size = coords[parents] * 2 + bits.to(coords.dtype), size * 2
            neighbors = ops.from_torch(neighbor_rows(coords, size))
            h = weights.sparse_conv(f"{block}.conv2", ops.silu(ops.layer_norm(h, 1e-6)), neighbors)
            x = h + ops.repeat(x, width // (channels[level] // 8))
            ops.finish(x)
        x = ops.layer_norm(ops.cast(x, "float32"), 1e-5)
        return ops.to_torch(weights.linear("output_layer", x)), coords, made
