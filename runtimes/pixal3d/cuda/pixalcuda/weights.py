"""Local weight files, and strict tensor-at-a-time loading into meta models."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
import torch

NAF_SHA256 = "c096c1ab2217a5c3ac136365f721685e2201379cb69d509cfb0261183847c98f"
CHECKPOINTS = {
    "structure": "ss_flow_img_dit_1_3B_64_bf16",
    "structure_decoder": "ss_dec_conv3d_16l8_fp16",
    "shape_lr": "slat_flow_img2shape_dit_1_3B_512_bf16",
    "shape_hr": "slat_flow_img2shape_dit_1_3B_1024_bf16",
    "shape_decoder": "shape_dec_next_dc_f16c32_fp16",
    "texture": "slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
    "texture_decoder": "tex_dec_next_dc_f16c32_fp16",
}
MULTIVIEW_FLOWS = ("structure", "shape_lr", "shape_hr", "texture")


def sha256_file(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@dataclass(frozen=True)
class Weights:
    """Where each model's file is. Posed views need their own flow models."""

    directory: Path
    dinov3: Path
    naf: Path
    moge: Path | None = None
    multiview: bool = False

    @classmethod
    def locate(cls, directory, dinov3, naf, moge=None, multiview=False):
        """Find every file that a run needs before the first model is loaded."""
        dinov3 = Path(dinov3)
        weights = cls(Path(directory), dinov3 / "model.safetensors" if dinov3.is_dir() else dinov3,
                      Path(naf), Path(moge) if moge else None, multiview)
        missing = [str(path) for path in (weights.config_path, *weights.files().values()) if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing model files: {', '.join(missing)}")
        if sha256_file(weights.naf) != NAF_SHA256:
            raise ValueError("NAF checkpoint failed SHA-256 verification")
        return weights

    def checkpoint(self, name):
        suffix = "_mv" if self.multiview and name in MULTIVIEW_FLOWS else ""
        return self.directory / "ckpts" / f"{CHECKPOINTS[name]}{suffix}.safetensors"

    def files(self):
        files = {name: self.checkpoint(name) for name in CHECKPOINTS}
        files.update(dinov3=self.dinov3, naf=self.naf)
        return files if self.moge is None else {**files, "moge": self.moge}

    @property
    def config_path(self):
        return self.directory / ("pipeline_mv.json" if self.multiview else "pipeline.json")

    def config(self):
        return json.loads(self.config_path.read_text())["args"]


def load_model(factory, source, device, dtype, ignored=()):
    """Build a model from a safetensors or PyTorch file, or from a state dictionary.

    Every tensor must match in name and shape, except for the names in ignored.
    """
    with torch.device("meta"):
        model = factory()
    expected = model.state_dict()
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    if str(source).endswith(".safetensors"):
        with safe_open(source, framework="pt", device="cpu") as checkpoint:
            _check_keys(expected, set(checkpoint.keys()), ignored)
            for key in expected:
                _assign(model, key, checkpoint.get_tensor(key), expected[key], parameters, buffers, device, dtype)
    else:
        checkpoint = source if isinstance(source, dict) else read_checkpoint(source)
        _check_keys(expected, set(checkpoint), ignored)
        for key in expected:
            _assign(model, key, checkpoint.pop(key), expected[key], parameters, buffers, device, dtype)
    return model.eval().requires_grad_(False)


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _check_keys(expected, actual, ignored):
    missing = set(expected) - actual
    extra = actual - set(expected) - set(ignored)
    if missing or extra:
        raise ValueError(f"Checkpoint mismatch: missing={sorted(missing)}, unexpected={sorted(extra)}")


def _assign(model, key, tensor, expected, parameters, buffers, device, dtype):
    if tensor.shape != expected.shape:
        raise ValueError(f"Checkpoint shape mismatch for {key}: {tuple(tensor.shape)} != {tuple(expected.shape)}")
    parent_name, _, attribute = key.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    tensor = tensor.to(device=device, dtype=dtype if tensor.is_floating_point() else tensor.dtype)
    if tensor.is_floating_point() and not torch.isfinite(tensor).all():
        raise FloatingPointError(f"Non-finite checkpoint tensor {key} after conversion to {tensor.dtype}; use a wider dtype")
    if key in parameters:
        setattr(parent, attribute, torch.nn.Parameter(tensor, requires_grad=False))
    elif key in buffers:
        setattr(parent, attribute, tensor)
    else:
        raise ValueError(f"Unknown model tensor {key}")
