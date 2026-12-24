"""Pixal3D on CUDA: one image, or posed views, to one textured GLB.

  1. Image -> camera, DINOv3 features at 512 and 1024 pixels
  2. Sparse structure flow -> occupied cells of a 32^3 grid
  3. LR shape flow -> decoder subdivision -> HR cells of the same grid size
  4. HR shape flow -> shape decode at 512^3
  5. Texture flow -> texture decode, while a second process extracts, cleans,
     simplifies and unwraps the mesh
  6. PBR bake -> GLB
"""

from dataclasses import asdict
from pathlib import Path
import time

import torch
from torch.nn import functional as functional

from .conditioning import Dino, NAF, build_conditioning, build_multiview_conditioning, image_tensor
from .decoder import SparseDecoder, StructureDecoder
from .export import export_pbr
from .flow import Flow, sample_flow
from .limits import Limits
from .mesh_worker import MeshOptions, MeshTask
from .multiview import PosedViews, encode_views, read_views
from .preprocess import camera_from_fov, prepare_image
from .runtime import Runtime
from .samplers import STAGES, check_overrides, tuned_params
from .sparse import requantize
from .weights import NAF_SHA256, sha256_file

RESOLUTION = 512
DEFAULT_FOV_DEGREES = 49.13


def dense_coordinates(resolution, device):
    axis = torch.arange(resolution, device=device)
    spatial = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    return functional.pad(spatial, (1, 0)).int()


def source_hashes():
    root = Path(__file__).parent
    return {path.relative_to(root).as_posix(): sha256_file(path) for path in sorted(root.rglob("*.py"))}


class Pipeline:
    def __init__(self, weights, device="cuda", limits=Limits(), samplers=None, guidance_reuse=1):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        self.weights = weights
        self.limits = limits
        self.guidance_reuse = guidance_reuse
        self.config = weights.config()
        samplers = check_overrides(samplers or {})
        self.samplers = {stage: tuned_params(self.config[stage]["params"], samplers.get(stage, {})) for stage in STAGES}

    @torch.inference_mode()
    def generate(self, output_dir, image_path=None, *, images=None, camera_metadata=None,
                 seed=42, texture_size=1024, target_faces=100000, fov_degrees=None):
        multiview = images is not None
        if multiview == bool(image_path) or multiview != (camera_metadata is not None):
            raise ValueError("Supply one image, or posed images with their cameras")
        if multiview != self.weights.multiview:
            raise ValueError("Posed views and single images need different flow models")
        if fov_degrees is not None and (multiview or self.weights.moge):
            raise ValueError("The field of view comes from the posed cameras, from MoGe, or from fov_degrees")
        self.seed = seed
        camera = "posed" if multiview else "auto" if self.weights.moge else "fixed"
        if camera == "fixed" and fov_degrees is None:
            fov_degrees = DEFAULT_FOV_DEGREES
        views = read_views(images, camera_metadata) if multiview else None
        identity = {"input_sha256": None if multiview else sha256_file(image_path),
                    "conditioning_mode": "multiview_average" if multiview else "single",
                    "views": views.identity if multiview else None,
                    "seed": seed, "geometry_resolution": RESOLUTION,
                    "texture_size": texture_size, "target_faces": target_faces, "camera": camera,
                    "fov_degrees": fov_degrees,
                    "samplers": self.samplers, "guidance_reuse": self.guidance_reuse,
                    "dino_precision": "float32", "flow_precision": "float32", "sparse_decoder_precision": "float32",
                    "limits": asdict(self.limits), "naf_sha256": NAF_SHA256,
                    "runtime_schema": 1, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                    "source_files": source_hashes(),
                    "local_checkpoints": {name: {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                                          for name, path in self.weights.files().items()}}
        self.runtime = Runtime(output_dir, self.device, identity)
        with self.runtime.recording():
            return self.run(views, image_path, camera, fov_degrees, MeshOptions(RESOLUTION, target_faces, texture_size))

    def run(self, views, image_path, camera, fov_degrees, mesh_options):
        runtime, weights = self.runtime, self.weights
        with runtime.stage("preprocess_camera"):
            image = views or prepare_image(image_path)
            if camera == "auto":
                fov_degrees = self.estimate_fov(image)
            camera = None if views else camera_from_fov(fov_degrees)

        with runtime.stage("dino_features"):
            def encode(model):
                if views:
                    return {size: encode_views(model, views, size, self.device) for size in (512, 1024)}
                return {size: model(image_tensor(image, size, self.device)).cpu() for size in (512, 1024)}
            encoded = runtime.run_model(
                lambda: Dino(limits=self.limits), weights.dinov3, encode,
                ignored=("embeddings.mask_token", "norm.weight", "norm.bias", "rope_embeddings.inv_freq"))

        with runtime.stage("sparse_structure"):
            grid = dense_coordinates(16, self.device)
            context = self.condition(encoded[512], image, 512, grid, camera, resolution=16)
            latent = self.sample("structure", "sparse_structure_sampler", lambda: Flow(8, 8, 1024, dense=True, limits=self.limits),
                                 (1, 8, 16, 16, 16), 0, context, grid, ignored=("rope_phases",))
            del context
            logits = runtime.run_model(StructureDecoder, weights.checkpoint("structure_decoder"),
                                       lambda model: model(latent.to(torch.float16)), dtype=torch.float16)
            occupancy = functional.max_pool3d((logits > 0).float(), 2, stride=2)[0, 0]
            lr_coordinates = functional.pad(occupancy.nonzero(), (1, 0)).int()
            self.check_tokens(lr_coordinates)
            del latent, logits, occupancy

        with runtime.stage("shape_lr"):
            context = self.condition(encoded[512], image, 512, lr_coordinates, camera, naf_target=512)
            latent = self.sample("shape_lr", "shape_slat_sampler", lambda: Flow(limits=self.limits),
                                 (len(lr_coordinates), 32), 1, context, lr_coordinates)
            lr_latent = self.denormalize(latent, "shape_slat_normalization")
            del context, latent

        with runtime.stage("coordinate_subdivision"):
            decoded = runtime.run_model(
                lambda: SparseDecoder(limits=self.limits), weights.checkpoint("shape_decoder"),
                lambda model: model(lr_latent, lr_coordinates, coordinates_only=True))
            coordinates = requantize(decoded, RESOLUTION)
            self.check_tokens(coordinates)
            del decoded, lr_latent, lr_coordinates

        # Conditioning waits on the CPU while other models use the GPU.
        with runtime.stage("hr_conditioning"):
            context = to_device(self.condition(encoded[1024], image, 1024, coordinates, camera, naf_target=512), "cpu")
        texture_context = context
        if views:
            with runtime.stage("texture_conditioning"):
                texture_context = to_device(
                    self.condition(encoded[1024], image, 1024, coordinates, camera, naf_target=1024), "cpu")
        del encoded

        with runtime.stage("shape_hr"):
            shape = self.sample("shape_hr", "shape_slat_sampler", lambda: Flow(limits=self.limits),
                                (len(coordinates), 32), 2, to_device(context, self.device), coordinates)
            del context

        with runtime.stage("shape_decode"):
            latent = self.denormalize(shape, "shape_slat_normalization")
            attributes, voxels, guides = runtime.run_model(
                lambda: SparseDecoder(limits=self.limits), weights.checkpoint("shape_decoder"),
                lambda model: model(latent, coordinates))
            decoded = attributes.float().cpu().numpy(), voxels.cpu().numpy()
            del latent, attributes, voxels

        with MeshTask(*decoded, mesh_options) as mesh_task:
            del decoded
            with runtime.stage("texture_flow"):
                texture = self.sample("texture", "tex_slat_sampler", lambda: Flow(64, limits=self.limits),
                                      (len(coordinates), 32), 3, to_device(texture_context, self.device), coordinates, concat=shape)
                del texture_context, shape
            with runtime.stage("texture_decode"):
                latent = self.denormalize(texture, "tex_slat_normalization")
                attributes, voxels, _ = runtime.run_model(
                    lambda: SparseDecoder(texture=True, limits=self.limits), weights.checkpoint("texture_decoder"),
                    lambda model: model(latent, coordinates, guides=guides))
                attributes, voxels = (attributes.float() * 0.5 + 0.5).cpu().numpy(), voxels[:, 1:].cpu().numpy()
                del latent, texture, guides, coordinates
            with runtime.stage("pbr_export"):
                started = time.perf_counter()
                mesh = mesh_task.result()
                waited = time.perf_counter() - started
                destination = runtime.directory / "result.glb"
                validation = export_pbr(mesh, voxels, attributes, destination)
        runtime.report.update(
            status="complete", output=str(destination), validation=validation, mesh_cleanup=mesh["cleanup"],
            mesh_process={"elapsed_seconds": mesh["elapsed_seconds"], "waited_seconds": waited,
                          "peak_rss_bytes": mesh["peak_rss_bytes"]})
        runtime.write_report()
        return destination

    def estimate_fov(self, image):
        from .moge import estimate_fov, load_moge

        model = load_moge(self.weights.moge, self.device)
        degrees = estimate_fov(model, image_tensor(image, 512, self.device))
        self.runtime.report["estimated_fov_degrees"] = degrees
        print(f"    field of view: {degrees:.1f} degrees", flush=True)
        return degrees

    def condition(self, encoded, image, size, coordinates, camera, resolution=32, naf_target=None):
        """Project image features onto the given cells. The 16^3 structure grid does not use NAF."""
        def build(naf=None):
            if isinstance(image, PosedViews):
                return build_multiview_conditioning(encoded, image, coordinates, resolution, size, self.device, naf, naf_target)
            return build_conditioning(encoded.to(self.device), image_tensor(image, size, self.device), coordinates,
                                      resolution, camera, naf, naf_target)
        if naf_target is None:
            return build()
        return self.runtime.run_model(lambda: NAF(self.limits), self.weights.naf, build)

    def sample(self, checkpoint, sampler, factory, shape, seed_offset, context, coordinates, concat=None, ignored=()):
        generator = torch.Generator(device=self.device).manual_seed(self.seed + seed_offset)
        noise = torch.randn(shape, generator=generator, device=self.device, dtype=torch.float32)
        return self.runtime.run_model(
            factory, self.weights.checkpoint(checkpoint),
            lambda model: sample_flow(model, noise, context, coordinates[:, 1:], self.samplers[sampler],
                                      concat=concat, guidance_reuse=self.guidance_reuse),
            ignored=ignored)

    def check_tokens(self, coordinates):
        if not 0 < len(coordinates) <= self.limits.max_tokens:
            raise MemoryError(f"Active tokens={len(coordinates):,}, limit={self.limits.max_tokens:,}. No geometry tokens were pruned and resolution remains {RESOLUTION}.")

    def denormalize(self, latent, name):
        normalization = self.config[name]
        return latent * latent.new_tensor(normalization["std"]) + latent.new_tensor(normalization["mean"])


def to_device(context, device):
    return {name: value.to(device) for name, value in context.items()}
