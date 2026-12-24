"""A small checkpoint with random weights that has the layout of the real one."""

import json

import numpy as np
from safetensors.numpy import save_file

ENCODER = dict(
    hidden_act="gelu", hidden_size=32, image_size=70, layer_norm_eps=1e-6, num_attention_heads=4,
    num_hidden_layers=2, patch_size=14, qkv_bias=True, use_swiglu_ffn=False,
)
TRANSFORMER = dict(
    cross_attention_dim=32, in_channels=8, num_attention_heads=4, num_layers=5, width=48
)
DECODER = dict(
    embed_frequency=4, embed_include_pi=False, embedding_type="frequency", in_channels=3,
    latent_channels=8, num_attention_heads=4, num_layers_decoder=2, width_decoder=32,
)
PREPROCESSOR = dict(
    crop_size=dict(height=56, width=56), image_mean=[0.485, 0.456, 0.406],
    image_std=[0.229, 0.224, 0.225], resample=3, rescale_factor=1 / 255,
    size=dict(shortest_edge=64),
)
SCHEDULER = dict(_class_name="RectifiedFlowScheduler", num_train_timesteps=1000, shift=1)


class Tensors(dict):
    def __init__(self, seed):
        super().__init__()
        self.random = np.random.default_rng(seed)

    def add(self, name, *shape, scale=1.0, offset=0.0):
        self[name] = (self.random.standard_normal(shape) * scale + offset).astype(np.float32)

    def linear(self, name, inputs, outputs, bias=True):
        self.add(f"{name}.weight", outputs, inputs, scale=inputs**-0.5)
        if bias:
            self.add(f"{name}.bias", outputs, scale=0.1)

    def norm(self, name, width):
        self.add(f"{name}.weight", width, scale=0.2, offset=1)
        self.add(f"{name}.bias", width, scale=0.1)

    def attention(self, name, width, context, bias=False):
        self.linear(f"{name}.to_q", width, width, bias)
        for part in "kv":
            self.linear(f"{name}.to_{part}", context, width, bias)
        self.linear(f"{name}.to_out.0", width, width)

    def feed_forward(self, name, width):
        self.linear(f"{name}.net.0.proj", width, 4 * width)
        self.linear(f"{name}.net.2", 4 * width, width)


def encoder():
    tensors, width = Tensors(1), ENCODER["hidden_size"]
    size = ENCODER["patch_size"]
    tensors.add("embeddings.cls_token", 1, 1, width)
    tensors.add("embeddings.mask_token", 1, width)
    tensors.add("embeddings.position_embeddings", 1, (ENCODER["image_size"] // size) ** 2 + 1, width)
    tensors.add("embeddings.patch_embeddings.projection.weight", width, 3, size, size, scale=1 / size)
    tensors.add("embeddings.patch_embeddings.projection.bias", width)
    for index in range(ENCODER["num_hidden_layers"]):
        layer = f"encoder.layer.{index}"
        for name in ("query", "key", "value"):
            tensors.linear(f"{layer}.attention.attention.{name}", width, width)
        tensors.linear(f"{layer}.attention.output.dense", width, width)
        tensors.linear(f"{layer}.mlp.fc1", width, 4 * width)
        tensors.linear(f"{layer}.mlp.fc2", 4 * width, width)
        for number in (1, 2):
            tensors.norm(f"{layer}.norm{number}", width)
            tensors.add(f"{layer}.layer_scale{number}.lambda1", width, offset=1)
    tensors.norm("layernorm", width)
    return tensors


def transformer():
    tensors, width = Tensors(2), TRANSFORMER["width"]
    head = width // TRANSFORMER["num_attention_heads"]
    tensors.linear("time_proj.linear_1", width, 4 * width)
    tensors.linear("time_proj.linear_2", 4 * width, width)
    tensors.linear("proj_in", TRANSFORMER["in_channels"], width)
    for index in range(TRANSFORMER["num_layers"]):
        block = f"blocks.{index}"
        tensors.attention(f"{block}.attn1", width, width)
        tensors.attention(f"{block}.attn2", width, TRANSFORMER["cross_attention_dim"])
        for attention in ("attn1", "attn2"):
            for part in "qk":
                tensors.add(f"{block}.{attention}.norm_{part}.weight", head, scale=0.2, offset=1)
        for number in (1, 2, 3):
            tensors.norm(f"{block}.norm{number}", width)
        tensors.feed_forward(f"{block}.ff", width)
        if index > TRANSFORMER["num_layers"] // 2:
            tensors.linear(f"{block}.skip_linear", 2 * width, width)
            tensors.norm(f"{block}.skip_norm", width)
    tensors.norm("norm_out", width)
    tensors.linear("proj_out", width, TRANSFORMER["in_channels"])
    return tensors


def decoder():
    tensors, width = Tensors(3), DECODER["width_decoder"]
    # The real file has an encoder, too. Nothing reads it.
    tensors.linear("encoder.proj_in", 3, 8)
    tensors.linear("quant", 8, 16)
    tensors.linear("post_quant", DECODER["latent_channels"], width)
    tensors.linear("decoder.proj_query", 3 * (1 + 2 * DECODER["embed_frequency"]), width)
    layers = DECODER["num_layers_decoder"]
    for index in range(layers + 1):
        block = f"decoder.blocks.{index}"
        number = 1 if index < layers else 2
        tensors.attention(f"{block}.attn{number}", width, width)
        tensors.norm(f"{block}.norm{number}", width)
        tensors.norm(f"{block}.norm3", width)
        tensors.feed_forward(f"{block}.ff", width)
    tensors.norm(f"decoder.blocks.{layers}.attn2.norm_cross", width)
    tensors.norm("decoder.norm_out", width)
    tensors.linear("decoder.proj_out", width, 1)
    # With this constant, about half of the field is positive.
    tensors["decoder.proj_out.bias"][:] = -1
    return tensors


def write_model(directory):
    """Write all the files that the pipeline reads."""
    networks = {
        "image_encoder_dinov2/model": (ENCODER, encoder()),
        "transformer/diffusion_pytorch_model": (TRANSFORMER, transformer()),
        "vae/diffusion_pytorch_model": (DECODER, decoder()),
    }
    for name, (config, tensors) in networks.items():
        file = directory / f"{name}.safetensors"
        file.parent.mkdir(parents=True)
        save_file(dict(tensors), file)
        (file.parent / "config.json").write_text(json.dumps(config))
    for name, config in (
        ("feature_extractor_dinov2/preprocessor_config.json", PREPROCESSOR),
        ("scheduler/scheduler_config.json", SCHEDULER),
    ):
        (directory / name).parent.mkdir()
        (directory / name).write_text(json.dumps(config))
