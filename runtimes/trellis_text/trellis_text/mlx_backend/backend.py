"""Runs the stages on Apple Silicon with MLX."""

import gc

import mlx.core as mx
import numpy as np

from .. import checkpoints
from ..sampler import sample
from .clip_text import CLIPTextEncoder
from .models import LatentFlow, MeshDecoder, StructureDecoder, StructureFlow
from .sparse import SparseTensor

# The structured latent of more cells does not fit the memory of small Macs.
MAX_OCCUPIED_CELLS = 32_768


def settle(x):
    mx.eval(x)
    return x


def build(model, state):
    """Replace all parameters of a new model, which also sets its precision."""
    model.load_weights(list(state.items()), strict=True)
    return model.eval()


def channels_last(state):
    """PyTorch keeps dense Conv3d kernels as (out, in, k, k, k), MLX as (out, k, k, k, in)."""
    return {key: value.transpose(0, 2, 3, 4, 1) if value.ndim == 5 else value
            for key, value in state.items()}


class MlxBackend:
    def __init__(self, weights, seed):
        self.weights = weights
        self.structure_key, self.latent_key = mx.random.split(mx.random.key(seed))

    def load(self, name, model_class, convert=lambda state: state):
        self.release()
        config, path = checkpoints.component(self.weights, name)
        return build(model_class(**config), convert(mx.load(str(path))))

    def release(self):
        gc.collect()
        mx.clear_cache()

    def encode_text(self, token_ids):
        config, path = checkpoints.clip(self.weights)
        # Older transformers releases also stored the position ids.
        state = {key: value for key, value in mx.load(str(path)).items()
                 if key.startswith("text_model.") and not key.endswith("position_ids")}
        hidden = settle(build(CLIPTextEncoder(config), state)(mx.array(token_ids)))
        return hidden[0], hidden[1]

    def sample_structure(self, positive, negative, spec):
        flow = self.load("structure_flow", StructureFlow)
        noise = mx.random.normal((1, *(flow.resolution,) * 3, flow.in_channels), key=self.structure_key)
        latent = sample(flow, noise, positive, negative, spec, settle)
        del flow
        logits = self.load("structure_decoder", StructureDecoder, channels_last)(latent)
        cells = np.argwhere(np.array(logits[0, ..., 0] > 0)).astype(np.int32)
        if len(cells) > MAX_OCCUPIED_CELLS:
            raise RuntimeError(f"TRELLIS produced {len(cells)} occupied cells, more than "
                               f"{MAX_OCCUPIED_CELLS}; try another seed or prompt.")
        return cells

    def sample_latents(self, cells, positive, negative, spec, normalization):
        flow = self.load("latent_flow", LatentFlow)
        # The cells do not change between steps, so neither do their neighbors.
        grid = SparseTensor(mx.random.normal((len(cells), flow.in_channels), key=self.latent_key), cells)
        latents = sample(lambda x, t, cond: flow(grid.replace(x), t, cond),
                         grid.feats, positive, negative, spec, settle)
        return settle(latents * mx.array(normalization["std"]) + mx.array(normalization["mean"]))

    def decode_mesh(self, cells, latents):
        decoder = self.load("mesh_decoder", MeshDecoder)
        decoded = decoder(SparseTensor(latents, cells))
        return decoded.coords, np.array(decoded.feats, dtype=np.float32), 4 * decoder.resolution
