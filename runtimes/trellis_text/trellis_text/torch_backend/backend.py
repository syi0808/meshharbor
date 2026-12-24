"""Runs the stages with PyTorch. The worker only uses it with CUDA; tests use the CPU."""

import gc

import torch

from .. import checkpoints
from ..sampler import sample
from .clip_text import CLIPTextEncoder
from .models import LatentFlow, MeshDecoder, StructureDecoder, StructureFlow
from .sparse import SparseTensor


def build(factory, state):
    """Create a model around already loaded tensors, which also sets its precision."""
    with torch.device("meta"):
        model = factory()
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False)


class TorchBackend:
    def __init__(self, weights, seed, device="cuda"):
        self.weights = weights
        self.device = torch.device(device)
        # The noise comes from the CPU generator so that a seed gives the same start on every GPU.
        self.random = torch.Generator().manual_seed(seed)

    def noise(self, *shape):
        return torch.randn(shape, generator=self.random).to(self.device)

    def load(self, name, model_class):
        from safetensors.torch import load_file

        self.release()
        config, path = checkpoints.component(self.weights, name)
        return build(lambda: model_class(**config), load_file(path, device=str(self.device)))

    def release(self):
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def encode_text(self, token_ids):
        from safetensors import safe_open

        config, path = checkpoints.clip(self.weights)
        with safe_open(path, framework="pt", device=str(self.device)) as tensors:
            # Older transformers releases also stored the position ids.
            state = {key: tensors.get_tensor(key) for key in tensors.keys()
                     if key.startswith("text_model.") and not key.endswith("position_ids")}
        encoder = build(lambda: CLIPTextEncoder(config), state).float()
        return encoder(torch.tensor(token_ids, device=self.device)).unbind(0)

    @torch.inference_mode()
    def sample_structure(self, positive, negative, spec):
        flow = self.load("structure_flow", StructureFlow)
        latent = sample(flow, self.noise(1, flow.in_channels, *(flow.resolution,) * 3),
                        positive, negative, spec)
        del flow
        logits = self.load("structure_decoder", StructureDecoder)(latent)
        return torch.nonzero(logits[0, 0] > 0).int()

    @torch.inference_mode()
    def sample_latents(self, cells, positive, negative, spec, normalization):
        flow = self.load("latent_flow", LatentFlow)
        # The cells do not change between steps, so neither do their neighbors.
        grid = SparseTensor(self.noise(len(cells), flow.in_channels), cells)
        latents = sample(lambda x, t, cond: flow(grid.replace(x), t, cond),
                         grid.feats, positive, negative, spec)
        mean, std = (latents.new_tensor(normalization[key]) for key in ("mean", "std"))
        return latents * std + mean

    @torch.inference_mode()
    def decode_mesh(self, cells, latents):
        decoder = self.load("mesh_decoder", MeshDecoder)
        decoded = decoder(SparseTensor(latents, cells))
        return decoded.coords.cpu().numpy(), decoded.feats.float().cpu().numpy(), 4 * decoder.resolution
