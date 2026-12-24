"""LATO.2 from an image or a mesh to a closed mesh, with other seeds if one fails."""

import json
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from . import checkpoints, image_input, mesh_input, surface
from .errors import Rejected, check_finite
from .layers import SparseTensor
from .models import dinov2
from .progress import log, stage
from .samplers import sample_forward, sample_guided

# The settings of LATO.2's inference scripts.
STRUCTURE = {"steps": 25, "strength": 5.0, "rescale_t": 3.0, "interval": (0.5, 1.0)}
VERTEX = {"steps": 24, "strength": 3.0, "rescale_t": 1.0}
TOPOLOGY = {"steps": 50}
VERTEX_THRESHOLD = 0.5
MATTE_SIZE = 1024


@dataclass
class Conditioning:
    """What all attempts share."""

    features: torch.Tensor
    # A mesh gives the occupied cells. For an image every attempt samples them.
    cells: torch.Tensor | None = None
    # The engine measures the result against the source's size. An image has none.
    diagonal: float | None = None


def structure_cells(occupied):
    """TRELLIS's (R, R, R) occupancy, which is Z-up, as LATO.2's Y-up cells in row order."""
    return torch.argwhere(occupied.transpose(1, 2).flip(2))


class Pipeline:
    def __init__(self, weights, backend):
        self.weights = weights
        self.backend = backend
        # Read all configurations first, so that a wrong file fails before minutes of work.
        self.saved = {name: checkpoints.Checkpoint(weights, name) for name in checkpoints.LATO2}
        config = {name: checkpoint.config for name, checkpoint in self.saved.items()}
        flow, decoder = config["vertex_flow"], config["vertex_decoder"]
        self.resolution = decoder["resolution"]
        self.coarse_resolution = decoder["min_resolution"]
        self.latent_channels = flow["latent_dim"]
        self.full_density = flow["max_vertex_num"]
        self.latent_scale = float(config["topology_flow"]["latent_scale"])
        if (config["topology_flow"]["args"]["num_discrete"] != self.resolution
                or config["voxel_encoder"]["resolution"] != self.coarse_resolution
                or (flow["dino_version"], flow["image_resolution"]) != ("dinov2_vitl14_reg", dinov2.IMAGE_SIZE)):
            raise ValueError("The LATO.2 checkpoints do not belong together.")
        self._models = {}
        self._context = None

    def _model(self, name):
        """Models that every attempt needs stay loaded."""
        if name not in self._models:
            model = (self.saved.pop(name).load() if name in self.saved
                     else checkpoints.load_trellis(self.weights, name))
            self._models[name] = self.backend.place(model)
        return self._models[name]

    def _once(self, load, use):
        """Load a model that only the conditioning needs, and free it again."""
        model = self.backend.place(load(self.weights))
        result = use(model)
        del model
        self.backend.release()
        return result

    def _features(self, pixels):
        stage("dino_features")
        features = self._once(checkpoints.load_dino, lambda model: model(torch.from_numpy(np.array(pixels))))
        return check_finite("image conditioning", features)

    def condition_image(self, path):
        image = image_input.load(path)
        if not image_input.is_cut_out(image):
            stage("background_removal")
            image = self._once(checkpoints.load_background_remover,
                               lambda model: self._remove_background(model, image.convert("RGB")))
        return Conditioning(self._features(image_input.crop_foreground(image, dinov2.IMAGE_SIZE)))

    def _remove_background(self, model, image):
        pixels = image.resize((MATTE_SIZE, MATTE_SIZE), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.asarray(pixels).astype(np.float32) / 255).permute(2, 0, 1)
        mean, std = (torch.tensor(values).view(3, 1, 1) for values in (dinov2.MEAN, dinov2.STD))
        logits = check_finite("background removal", model(((x - mean) / std)[None].to(self.backend.device))[-1])
        matte = (logits[0, 0].float().sigmoid() * 255).byte().cpu().numpy()
        image = image.copy()
        image.putalpha(Image.fromarray(matte).resize(image.size))
        return image

    def condition_mesh(self, path):
        stage("mesh_conditioning")
        vertices, faces = mesh_input.read_obj(path)
        normalized = mesh_input.normalize(vertices)
        cells, faces = mesh_input.quantize(normalized, faces, self.resolution)
        occupied = mesh_input.occupied_cells(cells, faces, self.resolution, self.coarse_resolution)
        if not len(occupied):
            raise ValueError("The input mesh does not occupy any cell of LATO.2's grid.")
        pixels = mesh_input.render(cells / self.resolution - 0.5, faces, dinov2.IMAGE_SIZE)
        diagonal = float(np.linalg.norm(np.ptp(normalized, axis=0)))
        return Conditioning(self._features(pixels), torch.from_numpy(occupied).to(self.backend.device), diagonal)

    def _sample_structure(self, features, generator):
        stage("sparse_structure")
        flow = self._model("structure_flow")
        noise = torch.randn((1, flow.in_channels, *(flow.resolution,) * 3), generator=generator)
        latent = check_finite("sparse structure flow", sample_guided(
            flow, noise.to(self.backend.device), features, **STRUCTURE))
        logits = check_finite("sparse structure decoder", self._model("structure_decoder")(latent))
        if logits.shape[-1] != self.coarse_resolution:
            raise ValueError("The TRELLIS decoder does not match LATO.2's grid.")
        return structure_cells(logits[0, 0] > 0)

    def _sample_vertices(self, features, cells, vertex_count, generator):
        stage("vertex_flow")
        flow = self._model("vertex_flow")
        noise = torch.randn((len(cells), self.latent_channels), generator=generator).to(self.backend.device)
        density = vertex_count / self.full_density * 1000.0
        with self.backend.autocast():
            latent = check_finite("vertex flow", sample_guided(
                lambda x, t, cond: flow(x, t, cond, cells, density), noise, features, **VERTEX))
            stage("vertex_decode")
            decoded = self._model("vertex_decoder")(SparseTensor(latent, cells), VERTEX_THRESHOLD)
            offsets = check_finite("vertex offset head", self._model("offset_head")(decoded.feats))
        return decoded.coords, offsets.float()

    def _voxel_context(self, cells):
        if self._context is None or self._context[0] is not cells:
            context = self._model("voxel_encoder")(cells, self.coarse_resolution)
            self._context = cells, check_finite("voxel conditioning", context)
        return self._context[1]

    def _sample_edges(self, vertices, cells, generator):
        stage("topology_flow")
        context = self._voxel_context(cells)
        flow = self._model("topology_flow")
        if not 3 <= len(vertices) <= flow.max_vertices:
            raise Rejected(f"The vertex decoder found {len(vertices)} vertices. "
                           f"Between 3 and {flow.max_vertices} can be connected.")
        noise = torch.randn((len(vertices), flow.channels), generator=generator).to(self.backend.device)
        latent = check_finite("topology flow", sample_forward(
            lambda x, t: flow(x, t, vertices, context), noise, **TOPOLOGY))
        stage("topology_decode")
        with self.backend.autocast():
            return self._model("topology_decoder")(latent.float() / self.latent_scale, vertices)

    def sample(self, conditioning, seed, vertex_count):
        """One prediction as FP32 positions and faces. Everything random follows from the seed."""
        generator = torch.Generator().manual_seed(seed)
        cells = conditioning.cells
        if cells is None:
            cells = self._sample_structure(conditioning.features, generator)
            if not len(cells):
                raise Rejected("The sparse structure is empty.")
        grid, offsets = self._sample_vertices(conditioning.features, cells, vertex_count, generator)
        edges = self._sample_edges(grid, cells, generator)
        grid, offsets, edges = grid.cpu().numpy(), offsets.cpu().numpy().astype(np.float64), edges.cpu().numpy()
        faces = surface.edges_to_faces(edges, grid)
        positions = grid / self.resolution - 0.5 + offsets / (2 * self.resolution)
        return surface.compact(positions.astype(np.float32), faces)


def write_obj(path, vertices, faces):
    # The shortest text that reads back as the same FP32 value.
    lines = [f"v {x} {y} {z}\n" for x, y, z in vertices.astype(np.float32).astype(str).tolist()]
    lines += [f"f {a} {b} {c}\n" for a, b, c in (faces + 1).tolist()]
    path.write_text("".join(lines), encoding="ascii")


def generate(pipeline, conditioning, out_dir, seed, attempts, vertex_count):
    """Write the first closed mesh of the seeds from `seed` on. Returns whether there was one.

    `mesh.obj` is the mesh and `result.json` tells which seed gave it and why earlier
    ones were rejected. Without a closed mesh, `rejected.obj` holds the last one.
    """
    rejected, accepted = [], None
    for attempt in range(attempts):
        vertices = None
        try:
            vertices, faces = pipeline.sample(conditioning, seed + attempt, vertex_count)
            vertices, faces, patched = surface.close(vertices, faces)
            faces = surface.closed_faces(vertices, faces, conditioning.diagonal)
        except Rejected as error:
            rejected.append({"seed": seed + attempt, "reason": str(error)})
            log("W", f"Attempt {attempt + 1} of {attempts} with seed {seed + attempt} was rejected: {error}")
            if vertices is not None and len(faces):
                write_obj(out_dir / "rejected.obj", vertices, faces)
            pipeline.backend.release()
            continue
        accepted = seed + attempt
        break
    if accepted is not None:
        stage("mesh_export")
        write_obj(out_dir / "mesh.obj", vertices, faces)
        (out_dir / "rejected.obj").unlink(missing_ok=True)
    result = {"seed": accepted, "attempts": len(rejected) + (accepted is not None), "rejected": rejected}
    if accepted is not None:
        result.update(vertices=len(vertices), faces=len(faces), patched=patched)
        if patched:
            log("I", f"Filled holes of {patched:.2%} of the surface.")
    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if accepted is None:
        seeds = f"seed {seed}" if attempts == 1 else f"seeds {seed} to {seed + attempts - 1}"
        log("E", f"LATO.2 found no closed mesh with {seeds}. The last one was rejected: {rejected[-1]['reason']}")
    return accepted is not None
