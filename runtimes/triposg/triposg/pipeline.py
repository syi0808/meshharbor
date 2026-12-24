"""The way from an image to a mesh.

Adapted from TripoSG, Copyright (c) 2025 VAST-AI-Research and contributors (MIT), and
from the image preparation of cavi-ai/mlx-agent, Copyright (c) 2026 Sasan Sotoodehfar
(MIT). MeshHarbor changed it: see the README.
"""

import json

import numpy as np

from . import surface
from .models import FlowTransformer, ImageEncoder, ShapeDecoder

STEPS = 50
GUIDANCE = 7.0
# Latent tokens of one shape.
TOKENS = 2048

FILES = (
    "feature_extractor_dinov2/preprocessor_config.json",
    "image_encoder_dinov2/config.json",
    "image_encoder_dinov2/model.safetensors",
    "scheduler/scheduler_config.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)


def _read(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def preprocess(image, config):
    """Scale the shorter side, cut out the middle and normalize the colors."""
    from PIL import Image

    size = config["size"]["shortest_edge"]
    scale = size / min(image.size)
    image = image.resize([int(side * scale) for side in image.size], Image.Resampling(config["resample"]))
    width, height = config["crop_size"]["width"], config["crop_size"]["height"]
    left, top = (image.width - width) // 2, (image.height - height) // 2
    image = image.crop((left, top, left + width, top + height))
    pixels = np.asarray(image, dtype=np.float32) * np.float32(config["rescale_factor"])
    mean, deviation = (np.array(config[name], dtype=np.float32) for name in ("image_mean", "image_std"))
    return ((pixels - mean) / deviation).transpose(2, 0, 1)


class Pipeline:
    """Loads each network when it is needed and drops it after use."""

    def __init__(self, ops, model, dtype="float16", progress=lambda done, total: None):
        for name in FILES:
            if not (model / name).is_file():
                raise FileNotFoundError(f"Missing model file: {model / name}")
        scheduler = _read(model / "scheduler/scheduler_config.json")
        if scheduler["_class_name"] != "RectifiedFlowScheduler" or scheduler.get("shift", 1) != 1:
            raise ValueError("Unsupported TripoSG scheduler.")
        self.times = scheduler["num_train_timesteps"]
        self.preprocessor = _read(model / "feature_extractor_dinov2/preprocessor_config.json")
        self.ops = ops
        self.model = model
        self.dtype = dtype
        self.progress = progress

    def encode(self, image):
        features = ImageEncoder(self.ops, self.model / "image_encoder_dinov2")(
            preprocess(image, self.preprocessor)
        )
        self.ops.finish(features)
        self.ops.release()
        return features

    def sample(self, features, seed):
        """Follow the flow from noise to the latent tokens of a shape."""
        ops = self.ops
        transformer = FlowTransformer(ops, self.model / "transformer", self.dtype)
        # The first half of the batch is without the image, for guidance.
        contexts = transformer.contexts(ops.concatenate([features * 0, features], 0))
        noise = np.random.default_rng(seed).standard_normal((1, TOKENS, transformer.channels))
        latent = ops.array(noise.astype(np.float32))
        for step in range(STEPS):
            time = self.times * (1 - step / STEPS)
            prediction = transformer(ops.concatenate([latent, latent], 0), time, contexts)
            without, along = prediction[:1], prediction[1:]
            latent = latent + (without + GUIDANCE * (along - without)) / STEPS
            ops.finish(latent)
            self.progress(step + 1, STEPS)
        return latent

    def decode(self, latent, resolution):
        field = ShapeDecoder(self.ops, self.model / "vae", self.dtype).field(latent)
        return surface.extract(field, resolution)
