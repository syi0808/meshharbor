"""Image to textured voxel mesh, the 512 and 1024 pipelines of TRELLIS.2."""

import json
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .geometry.remesh import fill_holes
from .geometry.voxels import dual_grid_mesh
from .models import FlowTransformer, ImageEncoder, StructureDecoder, VoxelDecoder
from .sampler import sample

# Voxels along each side of the coarse structure for each output resolution.
STRUCTURE_SIZE = {512: 32, 1024: 64}
# Holes with a shorter border than this are closed. The model is one unit wide.
MAX_HOLE_PERIMETER = 3e-2


@dataclass
class VoxelMesh:
    """A mesh in the cube [-0.5, 0.5] with a material on the voxels around it.

    The six material channels are base color, metallic, roughness and alpha.
    """

    vertices: torch.Tensor
    faces: torch.Tensor
    coords: torch.Tensor
    materials: torch.Tensor
    resolution: int


class Pipeline:
    """Loads each network when it is needed and drops it after use."""

    def __init__(self, ops, model, dinov3, resolution, on_progress=lambda done, total: None):
        if resolution not in STRUCTURE_SIZE:
            raise ValueError(f"TRELLIS.2 has no {resolution} pipeline.")
        with open(model / "pipeline.json", encoding="utf-8") as file:
            self.arguments = json.load(file)["args"]
        self.ops = ops
        self.resolution = resolution
        self.on_progress = on_progress
        self.dinov3 = dinov3
        self.paths = {
            name: model / self.arguments["models"][key]
            for name, key in {
                "structure_flow": "sparse_structure_flow_model",
                "structure_decoder": "sparse_structure_decoder",
                "shape_flow": f"shape_slat_flow_model_{resolution}",
                "shape_decoder": "shape_slat_decoder",
                "texture_flow": f"tex_slat_flow_model_{resolution}",
                "texture_decoder": "tex_slat_decoder",
            }.items()
        }
        needed = [dinov3 / "config.json", dinov3 / "model.safetensors"]
        for path in self.paths.values():
            needed += [path.with_name(path.name + suffix) for suffix in (".json", ".safetensors")]
        missing = [str(path) for path in needed if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing model files: {', '.join(missing)}")

    def _sampler(self, name):
        options = self.arguments[name]
        if options["name"] != "FlowEulerGuidanceIntervalSampler":
            raise ValueError(f"Unsupported TRELLIS.2 sampler: {options['name']}")
        return {**options["args"], **options["params"]}

    def _normalization(self, name):
        options = self.arguments[name]
        return [torch.tensor(options[key], device=self.ops.device) for key in ("mean", "std")]

    def _encode_image(self, image, sizes):
        encoder = ImageEncoder(self.ops, self.dinov3)
        mean = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        tokens = {}
        for size in sizes:
            resized = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
            pixels = torch.from_numpy(np.array(resized).astype(np.float32) / 255).permute(2, 0, 1)
            tokens[size] = encoder((pixels - mean) / std)
        return tokens

    def _sample(self, flow, coords, tokens, noise, sampler, extra=None):
        """Sample one latent per voxel. `extra` channels are given to the network as they are."""
        flow.place(coords)
        conditions = {True: flow.condition(tokens), False: flow.condition(torch.zeros_like(tokens))}

        def predict(x, t, conditioned):
            x = x if extra is None else torch.cat([x, extra], dim=1)
            return flow(x, t, conditions[conditioned])

        def on_step():
            self.done += 1
            self.on_progress(self.done, self.total)

        return sample(predict, noise, **sampler, on_step=on_step)

    def _make_structure(self, tokens, sampler):
        flow = FlowTransformer(self.ops, self.paths["structure_flow"])
        size, channels = flow.resolution, flow.in_channels
        # The noise is always made on the CPU, so that a seed means the same everywhere.
        noise = torch.randn(1, channels, size, size, size).reshape(channels, -1).T
        line = torch.arange(size)
        coords = torch.cartesian_prod(line, line, line)
        latent = self._sample(flow, coords, tokens, noise.to(self.ops.device), sampler)
        del flow
        self.ops.release()

        decoder = StructureDecoder(self.ops, self.paths["structure_decoder"])
        filled = decoder(latent.reshape(size, size, size, channels)) > 0
        factor = filled.shape[0] // STRUCTURE_SIZE[self.resolution]
        if factor > 1:
            filled = F.max_pool3d(filled[None, None].float(), factor)[0, 0] > 0.5
        coords = torch.nonzero(filled).int()
        if len(coords) == 0:
            raise ValueError("The model found no object in this image. Try another seed or image.")
        return coords

    def _make_shape(self, coords, tokens, sampler):
        flow = FlowTransformer(self.ops, self.paths["shape_flow"])
        noise = torch.randn(len(coords), flow.in_channels).to(self.ops.device)
        return self._sample(flow, coords, tokens, noise, sampler)

    def _make_texture(self, coords, tokens, sampler, shape):
        flow = FlowTransformer(self.ops, self.paths["texture_flow"])
        noise = torch.randn(len(coords), flow.in_channels - shape.shape[1]).to(self.ops.device)
        return self._sample(flow, coords, tokens, noise, sampler, extra=shape)

    @torch.inference_mode()
    def run(self, image, seed):
        """Make a mesh from a square image of an object on black."""
        samplers = [
            self._sampler(f"{name}_sampler")
            for name in ("sparse_structure", "shape_slat", "tex_slat")
        ]
        self.done, self.total = 0, sum(sampler["steps"] for sampler in samplers)
        torch.manual_seed(seed)
        size = STRUCTURE_SIZE[self.resolution]
        # Each step releases its network before the next one is loaded.
        tokens = self._encode_image(image, sorted({512, self.resolution}))
        self.ops.release()
        coords = self._make_structure(tokens[512], samplers[0])
        self.ops.release()
        shape = self._make_shape(coords, tokens[self.resolution], samplers[1])
        self.ops.release()
        # The texture network reads the shape latent before its scale is restored.
        texture = self._make_texture(coords, tokens[self.resolution], samplers[2], shape)
        self.ops.release()

        mean, std = self._normalization("shape_slat_normalization")
        decoder = VoxelDecoder(self.ops, self.paths["shape_decoder"])
        features, voxels, splits = decoder(shape * std + mean, coords, size)
        inside = (1 + 2 * decoder.margin) * features[:, :3].sigmoid() - decoder.margin
        vertices, faces = dual_grid_mesh(
            voxels, inside, features[:, 3:6] > 0, F.softplus(features[:, 6:7]), self.resolution
        )
        vertices, faces = fill_holes(vertices, faces, MAX_HOLE_PERIMETER)
        del decoder, features, inside
        self.ops.release()

        mean, std = self._normalization("tex_slat_normalization")
        decoder = VoxelDecoder(self.ops, self.paths["texture_decoder"])
        materials, voxels, _ = decoder(texture * std + mean, coords, size, splits)
        del decoder
        self.ops.release()
        if len(faces) == 0:
            raise ValueError(
                "The model made an empty shape from this image. Try another seed or image."
            )
        return VoxelMesh(vertices, faces, voxels, materials * 0.5 + 0.5, self.resolution)
