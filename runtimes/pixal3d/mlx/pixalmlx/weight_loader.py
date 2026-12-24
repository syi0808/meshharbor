"""Load safetensors weights into MLX models.

Handles key remapping between PyTorch checkpoint naming and MLX module tree,
plus the axis order of convolution weights.
"""

import re

import mlx.core as mx
import mlx.utils
from safetensors import safe_open


# Key remapping: checkpoint key → MLX parameter tree key
_REMAP_PATTERNS = [
    # MLX nn.Sequential inserts .layers. prefix
    (r"^adaLN_modulation\.(\d+)\.", r"adaLN_modulation.layers.\1."),
    # FeedForward uses mlp_0/mlp_2 attrs instead of Sequential .0/.2
    (r"\.mlp\.mlp\.(\d+)\.", r".mlp.mlp_\1."),
    # Decoder ConvNeXt blocks: blocks.X.Y.mlp.0 → blocks.X.Y.mlp_0
    (r"(blocks\.\d+\.\d+)\.mlp\.(\d+)\.", r"\1.mlp_\2."),
    # TimestepEmbedder same pattern
    (r"^t_embedder\.mlp\.(\d+)\.", r"t_embedder.mlp_\1."),
    # Decoder out_layer Sequential: out_layer.0 → out_layer_0, out_layer.2 → out_layer_2
    (r"^out_layer\.(\d+)\.", r"out_layer_\1."),
    # Middle block Sequential: middle_block.N → middle_block.N (list indexing, should work as-is)
]


def _remap_key(key: str) -> str:
    """Remap a checkpoint key to match the MLX parameter tree."""
    for pattern, replacement in _REMAP_PATTERNS:
        key = re.sub(pattern, replacement, key)
    return key


def _should_permute_conv(key: str, shape: tuple) -> bool:
    """Check if a 5D weight needs permutation for MLX conv_general.

    PyTorch dense Conv3d: [out_C, in_C, kD, kH, kW] → permute to [out_C, kD, kH, kW, in_C]
    Sparse conv (flex_gemm): [out_C, kD, kH, kW, in_C] → already correct, don't permute

    Heuristic: if shape is [C, 3, 3, 3, C'] with dims 1-3 all equal (kernel),
    it's already in flex_gemm layout. If shape is [C, C', 3, 3, 3] with dims 2-4
    all equal, it's PyTorch layout and needs permutation.
    """
    if len(shape) != 5 or not key.endswith(".weight"):
        return False
    # Check if dims 2,3,4 are all equal (PyTorch layout: [out, in, K, K, K])
    if shape[2] == shape[3] == shape[4] and shape[2] <= 7:
        return True
    # Check if dims 1,2,3 are all equal (flex_gemm layout: [out, K, K, K, in])
    if shape[1] == shape[2] == shape[3] and shape[1] <= 7:
        return False  # already correct
    return False


def load_weights(model, checkpoint_path):
    """Load a decoder checkpoint one tensor at a time, as float16."""
    expected = dict(mlx.utils.tree_flatten(model.parameters()))
    with safe_open(checkpoint_path, framework="mlx") as checkpoint:
        for checkpoint_key in checkpoint.keys():
            key = _remap_key(checkpoint_key)
            if key not in expected:
                continue
            tensor = checkpoint.get_tensor(checkpoint_key)
            if _should_permute_conv(key, tensor.shape):
                tensor = tensor.transpose(0, 2, 3, 4, 1)
            if tensor.dtype in (mx.float32, mx.bfloat16):
                tensor = tensor.astype(mx.float16)
            if tensor.shape != expected[key].shape:
                raise ValueError(f"Shape mismatch for {key}: {tensor.shape} != {expected[key].shape}")
            mx.eval(tensor)
            model.load_weights([(key, tensor)], strict=False)
            del expected[key]
    if expected:
        raise ValueError(f"Missing model weights: {sorted(expected)}")


def load_flow_weights(model, checkpoint_path, target_dtype=mx.float16):
    """Load one of the four flow checkpoints without per-tensor host copies.

    The flow models have linear weights only. The convolutional decoders need
    another axis order and use `load_weights`.
    """
    # Round even float32 checkpoint tensors to float16 *before* upcasting the
    # structure weights. Skipping that round trip changes the guidance.
    weights = {}
    lazy = mx.load(checkpoint_path)
    for name in sorted(lazy):
        tensor = lazy.pop(name)
        if name == "rope_phases":  # Computed by the model, not a parameter.
            continue
        key = _remap_key(name)
        if key in weights or tensor.ndim not in (1, 2) or tensor.dtype not in (
            mx.float16, mx.bfloat16, mx.float32
        ):
            raise ValueError(f"Unexpected Pixal3D flow weight: {name}")
        weights[key] = tensor.astype(mx.float16).astype(target_dtype)
    # Strict validation checks all names and shapes before evaluating the graph.
    model.load_weights(list(weights.items()), strict=True)
    # mx.load is lazy. Bound the live conversion buffers rather than evaluating
    # a second, checkpoint-sized copy. A single large matrix is never split.
    batch = []
    size = 0
    for tensor in weights.values():
        if batch and size + tensor.nbytes > 32 * 1024 ** 2:
            mx.eval(batch)
            batch = []
            size = 0
        batch.append(tensor)
        size += tensor.nbytes
    if batch:
        mx.eval(batch)
