"""Load the PyTorch NAF checkpoint into the MLX NAF model.

Weight mapping:
    PyTorch (upstream)                → MLX
    image_encoder.encoder.N.*         → encoder_1x1.N.*
    image_encoder.sem_encoder.N.*     → encoder_3x3.N.*
    image_encoder.rope.periods        → rope.periods

Conv2d weight transposition: PyTorch [out, in, H, W] → MLX [out, H, W, in]
"""

import mlx.core as mx

from ..torch_checkpoint import load_state_dict


_KEY_MAP = {
    "image_encoder.encoder.": "encoder_1x1.",
    "image_encoder.sem_encoder.": "encoder_3x3.",
    "image_encoder.rope.": "rope.",
}

# The first layer in each encoder is now a ReflectConv2d wrapper,
# so "encoder_1x1.0.weight" → "encoder_1x1.0.conv.weight"
_FIRST_CONV_REMAP = {
    "encoder_1x1.0.weight": "encoder_1x1.0.conv.weight",
    "encoder_1x1.0.bias": "encoder_1x1.0.conv.bias",
    "encoder_3x3.0.weight": "encoder_3x3.0.conv.weight",
    "encoder_3x3.0.bias": "encoder_3x3.0.conv.bias",
}


def _remap_key(key: str) -> str:
    for old, new in _KEY_MAP.items():
        if key.startswith(old):
            key = new + key[len(old):]
            break
    # Handle ReflectConv2d wrapper for first encoder layers
    if key in _FIRST_CONV_REMAP:
        key = _FIRST_CONV_REMAP[key]
    return key


def load_naf_weights(model, checkpoint_path):
    """Load the PyTorch NAF checkpoint into the MLX model."""
    weights = {}
    for name, tensor in load_state_dict(checkpoint_path).items():
        # Conv2d weights: PyTorch [out, in, H, W] → MLX [out, H, W, in]
        if tensor.ndim == 4 and name.endswith(".weight"):
            tensor = tensor.transpose(0, 2, 3, 1)
        weights[_remap_key(name)] = mx.array(tensor)
    model.load_weights(list(weights.items()), strict=True)
