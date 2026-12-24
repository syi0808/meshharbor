"""Loads the models from a LATO.2 weights directory. Nothing is downloaded."""

import json

import torch

from . import models

LATO2 = {
    "vertex_flow": ("vflow", models.VertexFlow),
    "vertex_decoder": ("vvae", models.VertexDecoder),
    "offset_head": ("offset_head", models.OffsetHead),
    "topology_flow": ("tflow", models.TopologyFlow),
    "topology_decoder": ("tvae", models.TopologyDecoder),
    "voxel_encoder": ("voxel_encoder", models.VoxelEncoder),
}
TRELLIS = {
    "structure_flow": ("ss_flow_img_dit_L_16l8_fp16", "SparseStructureFlowModel", models.StructureFlow),
    "structure_decoder": ("ss_dec_conv3d_16l8_fp16", "SparseStructureDecoder", models.StructureDecoder),
}
DINO = "dinov2/checkpoints/dinov2_vitl14_reg4_pretrain.pth"
DINO_ARGS = {"channels": 1024, "depth": 24, "heads": 16, "registers": 4}
BACKGROUND_REMOVER = "rembg/BiRefNet"
BACKGROUND_REMOVER_FILES = ("config.json", "model.safetensors", "BiRefNet_config.py", "birefnet.py")


def missing_files(weights, mode, cut_out=False):
    paths = [f"lato2/{stem}.pt" for stem, _ in LATO2.values()] + [DINO]
    if mode == "image":
        paths += [f"trellis/ckpts/{stem}{suffix}" for stem, *_ in TRELLIS.values()
                  for suffix in (".json", ".safetensors")]
        if not cut_out:
            paths += [f"{BACKGROUND_REMOVER}/{name}" for name in BACKGROUND_REMOVER_FILES]
    return [path for path in paths if not (weights / path).is_file()]


def _read(path):
    # The tensors stay in the file until they are used.
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def build(cls, args, state):
    """Construct without initializing the weights, and require every key to match."""
    unused = tuple(getattr(cls, "UNUSED_KEYS", ()))
    with torch.device("meta"):
        model = cls(**args)
    model.load_state_dict({key: value for key, value in state.items() if not key.startswith(unused)},
                          strict=True, assign=True)
    return model.requires_grad_(False).eval()


class Checkpoint:
    """One of LATO.2's own files: its configuration, and the model on request."""

    def __init__(self, weights, name):
        stem, self._cls = LATO2[name]
        saved = _read(weights / f"lato2/{stem}.pt")
        self.config, self._state = saved["config"], saved["state_dict"]

    def load(self):
        return build(self._cls, self.config["args"], self._state)


def load_trellis(weights, name):
    from safetensors.torch import load_file

    stem, expected, cls = TRELLIS[name]
    base = weights / "trellis/ckpts"
    config = json.loads((base / f"{stem}.json").read_text(encoding="utf-8"))
    if config["name"] != expected:
        raise ValueError(f"Unexpected TRELLIS component: {config['name']} instead of {expected}.")
    return build(cls, config["args"], load_file(base / f"{stem}.safetensors"))


def load_dino(weights):
    return build(models.DinoV2, DINO_ARGS, _read(weights / DINO))


def load_background_remover(weights):
    """BiRefNet, whose code is part of its weights."""
    from transformers import AutoModelForImageSegmentation

    # The file is half precision, which most of its layers do not support on a CPU.
    model = AutoModelForImageSegmentation.from_pretrained(
        weights / BACKGROUND_REMOVER, trust_remote_code=True, local_files_only=True, dtype=torch.float32)
    return model.requires_grad_(False).eval()
