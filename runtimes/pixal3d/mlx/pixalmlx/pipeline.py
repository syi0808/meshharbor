"""Pixal3D on MLX: one image to one textured GLB.

  1. Image -> DINOv3 + projection grid -> global and projected features
  2. Sparse structure flow -> occupancy grid -> LR coordinates
  3. LR shape flow -> decoder upsample -> HR coordinates
  4. HR shape flow -> shape decode
  5. Texture flow -> texture decode, while a second process extracts, cleans,
     simplifies and unwraps the mesh
  6. PBR bake -> GLB
"""

import math
import os
from pathlib import Path
import time

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps

from .camera import DEFAULT_FOV, camera_params, estimate_fov
from .cleanup import cleanup
from .conditioning import ZeroConditioning
from .flow_attention import accelerate
from .mesh_worker import MeshOptions, MeshTask
from .models.dinov3 import DINOv3ViT, load_dinov3_weights
from .models.dinov3_proj import DinoV3ProjFeatureExtractor, preprocess_image
from .models.naf import NAF
from .models.naf_loader import load_naf_weights
from .models.pixal3d_flow import Pixal3DSLatFlowModel, Pixal3DSparseStructureFlowModel
from .models.shape_slat_decoder import SLatDecoder
from .models.sparse_structure_decoder import SparseStructureDecoder
from .quantize import quantize_model
from .runtime import checkpoint_fingerprint, image_fingerprint
from .sample_cache import LatentSample, StructureSample
from .samplers import flow_euler_sample
from .weight_loader import load_flow_weights, load_weights

# The only output resolution. Its grids have 32 cells (LR) and 32 cells (HR).
RESOLUTION = 512
LR_GRID = 32
GRID_CELL = 16

CHECKPOINTS = {
    "structure_flow": "ss_flow_img_dit_1_3B_64_bf16.safetensors",
    "structure_decoder": "ss_dec_conv3d_16l8_fp16.safetensors",
    "lr_flow": "slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
    "hr_flow": "slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
    "shape_decoder": "shape_dec_next_dc_f16c32_fp16.safetensors",
    "texture_flow": "slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
    "texture_decoder": "tex_dec_next_dc_f16c32_fp16.safetensors",
}

# Sampler settings and latent statistics from Pixal3D's pipeline.json.
SAMPLERS = {
    "sparse_structure_sampler": dict(guidance_strength=7.5, guidance_rescale=0.7,
                                     guidance_interval=(0.6, 1.0), rescale_t=5.0),
    "shape_slat_sampler": dict(guidance_strength=7.5, guidance_rescale=0.5,
                               guidance_interval=(0.6, 1.0), rescale_t=3.0),
    "tex_slat_sampler": dict(guidance_strength=1.0, guidance_rescale=0.0,
                             guidance_interval=(0.6, 0.9), rescale_t=3.0),
}

SHAPE_SLAT_MEAN = np.array([
    0.781296, 0.018091, -0.495192, -0.558457, 1.06053, 0.093252,
    1.518149, -0.933218, -0.732996, 2.604095, -0.118341, -2.143904,
    0.495076, -2.179512, -2.130751, -0.996944, 0.261421, -2.217463,
    1.260067, -0.150213, 3.790713, 1.481266, -1.046058, -1.523667,
    -0.059621, 2.22078, 1.621212, 0.87723, 0.567247, -3.175944,
    -3.186688, 1.578665,
], dtype=np.float32)

SHAPE_SLAT_STD = np.array([
    5.972266, 4.706852, 5.44501, 5.209927, 5.32022, 4.547237,
    5.020802, 5.444004, 5.226681, 5.683095, 4.831436, 5.286469,
    5.652043, 5.367606, 5.525084, 4.730578, 4.805265, 5.124013,
    5.530808, 5.619001, 5.10393, 5.41767, 5.269677, 5.547194,
    5.634698, 5.235274, 6.110351, 5.511298, 6.237273, 4.879207,
    5.347008, 5.405691,
], dtype=np.float32)

TEX_SLAT_MEAN = np.array([
    3.501659, 2.212398, 2.226094, 0.251093, -0.026248, -0.687364,
    0.439898, -0.928075, 0.029398, -0.339596, -0.869527, 1.038479,
    -0.972385, 0.126042, -1.129303, 0.455149, -1.209521, 2.069067,
    0.544735, 2.569128, -0.323407, 2.293, -1.925608, -1.217717,
    1.213905, 0.971588, -0.023631, 0.10675, 2.021786, 0.250524,
    -0.662387, -0.768862,
], dtype=np.float32)

TEX_SLAT_STD = np.array([
    2.665652, 2.743913, 2.765121, 2.595319, 3.037293, 2.291316,
    2.144656, 2.911822, 2.969419, 2.501689, 2.154811, 3.163343,
    2.621215, 2.381943, 3.186697, 3.021588, 2.295916, 3.234985,
    3.233086, 2.26014, 2.874801, 2.810596, 3.29272, 2.674999,
    2.680878, 2.372054, 2.451546, 2.353556, 2.995195, 2.379849,
    2.786195, 2.77519,
], dtype=np.float32)


# === Camera parameter estimation ===


def conditioning_image(image_path, output_path):
    """Keep the supplied framing, and never expose colors of transparent pixels."""
    with Image.open(image_path) as source:
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
    alpha = rgba.getchannel("A")
    if alpha.getbbox() is None:
        raise ValueError("Input has no foreground pixels")
    canvas = Image.new("RGB", rgba.size, "black")
    canvas.paste(rgba, mask=alpha)
    prepared = Path(output_path).with_suffix(".conditioning.png")
    canvas.save(prepared)
    return str(prepared)


def tuned_sampler(stage, overrides, guidance_reuse=1):
    """Apply the request's settings to the defaults of one sampler."""
    params = dict(SAMPLERS[stage])
    interval = list(params["guidance_interval"])
    for key, value in overrides.get(stage, {}).items():
        if key == "guidance_start":
            interval[0] = value
        elif key == "guidance_end":
            interval[1] = value
        elif key in params:
            params[key] = value
        else:
            raise ValueError(f"Unknown sampler setting: {stage}.{key}")
    params["guidance_interval"] = tuple(interval)
    if guidance_reuse != 1:
        params["guidance_reuse"] = guidance_reuse
    return params


def check_tokens(count, limit):
    if not 0 < count <= limit:
        raise ValueError(
            f"Active tokens={count}, limit={limit}. Resolution remains fixed at {RESOLUTION}.")


def to_pixal3d_glb_frame(vertices):
    """Map mesh-grid vertices into the frame upstream Pixal3D exports.

    Upstream inference.py first runs o_voxel ``to_glb`` (x, y, z) -> (x, z, -y),
    then applies its own rotation (inference.py:271-278). Composite: (-x, y, -z),
    a proper rotation (no winding flip).
    """
    v = np.asarray(vertices)
    return v * np.array([-1, 1, -1], dtype=v.dtype)


def _denormalize(latent, mean, std):
    return latent * mx.array(std) + mx.array(mean)


def _normalize(latent, mean, std):
    return (latent - mx.array(mean)) / mx.array(std)


def requantize_coords(hr_coords_np, lr_resolution, hr_resolution):
    """Requantize decoder output coords to target resolution.

    Matches upstream Pixal3D formula:
        ((coord + 0.5) / lr_resolution * (grid_res - 1)).round().int()
    where grid_res = hr_resolution // 16.
    """
    grid_res = hr_resolution // 16
    spatial = hr_coords_np[:, 1:4].astype(np.float64)
    spatial = np.round((spatial + 0.5) / lr_resolution * (grid_res - 1)).astype(np.int32)
    result = hr_coords_np.copy()
    result[:, 1:4] = spatial
    return np.unique(result, axis=0)


def extract_proj_features(image_path, dinov3_model, grid_resolution, image_size, camera,
                          naf_model=None, upsample_target_size=128, coords=None, feature_cache=None):
    """Extract DINOv3 and projection features for one stage.

    Returns the conditioning {'global': [1, 5, 1024], 'proj': [1, tokens, D]} and
    the same arrays filled with zeros for the unconditional pass. D is 1024, or
    2048 with NAF upsampling. Without coords the tokens are the whole grid.
    """
    extractor = DinoV3ProjFeatureExtractor(
        dinov3_model, image_size=image_size, grid_resolution=grid_resolution,
        use_naf_upsample=naf_model is not None, upsample_target_size=upsample_target_size,
        naf_model=naf_model)
    with Image.open(image_path) as image:
        pixels = preprocess_image(image.convert("RGB"), size=image_size)

    # The LR and HR shape stages see the same image, at different sizes.
    key = (image_fingerprint(image_path), image_size)
    backbone = None if feature_cache is None else feature_cache.get(key)
    if backbone is None:
        backbone = extractor.encode_image(pixels)
        mx.eval(backbone)
        if feature_cache is not None:
            feature_cache[key] = backbone

    options = {} if coords is None else {"coords": coords}
    z_global, z_proj = extractor(
        pixels, *(mx.array([camera[name]]) for name in ("camera_angle_x", "distance", "mesh_scale")),
        backbone_features=backbone, **options)
    mx.eval(z_global, z_proj)
    return ({"global": z_global, "proj": z_proj},
            ZeroConditioning({"global": mx.zeros_like(z_global), "proj": mx.zeros_like(z_proj)}))


def cast_conditioning_to_dtype(cond, dtype):
    """Cast an MLX conditioning payload without changing its container shape."""
    if isinstance(cond, dict):
        result = {key: cast_conditioning_to_dtype(value, dtype) for key, value in cond.items()}
        return ZeroConditioning(result) if isinstance(cond, ZeroConditioning) else result
    return cond.astype(dtype)


def index_proj_by_coords(cond, neg_cond, coords_4d, grid_resolution, target_dim=None,
                         preindexed=False):
    """Index full-grid projection features by sparse coordinates.

    For SLat stages, we need per-token projection features indexed by
    the sparse occupancy coordinates.

    Args:
        cond: dict with 'proj' of shape [1, R^3, D]
        neg_cond: dict with 'proj' of shape [1, R^3, D]
        coords_4d: [N, 4] int array (batch, x, y, z)
        grid_resolution: R (grid was R^3)
        target_dim: If set, zero-pad proj features to this dimension.
                    Used when model expects NAF-upsampled 2048-dim features
                    but we provide 1024-dim features without NAF.

    Returns:
        sparse_cond, sparse_neg_cond: dicts with 'proj' of shape [1, N, D]
    """
    R = grid_resolution
    if preindexed:
        return cond, neg_cond
    z_proj = cond['proj']  # [1, R^3, D]
    z_proj_grid = z_proj.reshape(1, R, R, R, -1)

    batch_idx = coords_4d[:, 0].astype(np.int32)
    x_idx = coords_4d[:, 1].astype(np.int32)
    y_idx = coords_4d[:, 2].astype(np.int32)
    z_idx = coords_4d[:, 3].astype(np.int32)

    # Index into the grid
    flat_indices = (((batch_idx * R + x_idx) * R + y_idx) * R + z_idx).astype(np.int32)
    z_proj_sparse = z_proj_grid.reshape(-1, z_proj.shape[-1])[mx.array(flat_indices)]

    # Zero-pad if model expects wider features (NAF upsample path)
    if target_dim is not None and z_proj_sparse.shape[-1] < target_dim:
        pad_width = target_dim - z_proj_sparse.shape[-1]
        z_proj_sparse = mx.concatenate([
            z_proj_sparse,
            mx.zeros((*z_proj_sparse.shape[:-1], pad_width), dtype=z_proj_sparse.dtype),
        ], axis=-1)

    z_proj_sparse = z_proj_sparse[None]

    sparse_cond = {'global': cond['global'], 'proj': z_proj_sparse}
    sparse_neg_cond = {
        'global': neg_cond['global'],
        'proj': mx.zeros_like(z_proj_sparse),
    }
    if isinstance(neg_cond, ZeroConditioning):
        sparse_neg_cond = ZeroConditioning(sparse_neg_cond)

    return sparse_cond, sparse_neg_cond


def _progress(done, total):
    print(f"=== progress {done}/{total} ===", flush=True)


class Pipeline:
    def __init__(self, args, runtime):
        self.args = args
        self.runtime = runtime
        self.metadata = runtime.job_metadata

    def checkpoint(self, name):
        return os.path.join(self.args.pixal3d_dir, "ckpts", CHECKPOINTS[name])

    def sampler(self, stage):
        return tuned_sampler(stage, self.args.samplers, self.args.guidance_reuse)

    def load_flow(self, name, factory, precision):
        """Load a flow model for one stage. It is never kept for the next one."""
        dtype = mx.float32 if precision == "float32" else mx.float16
        structure = name == "structure_flow"
        model = self.runtime.load_model(
            name, factory,
            lambda model: load_flow_weights(model, self.checkpoint(name), dtype if structure else mx.float16),
            retain=False)
        if self.args.quantize:
            quantize_model(model, bits=self.args.quantize)
        if structure:
            # float16 noise grows about 5x per Euler step through the ratio of the
            # guidance rescale and diverges after 4 steps. float32 prevents that.
            model.apply(lambda value: value.astype(dtype) if mx.issubdtype(value.dtype, mx.floating) else value)
        if precision == "mixed":
            model.compute_dtype = mx.float16
        return model

    def load_decoder(self, name, factory):
        path = self.checkpoint(name)
        key = (name, checkpoint_fingerprint(path), self.args.sparse_order, self.args.decoder_eval_interval)
        return self.runtime.load_model(key, factory, lambda model: load_weights(model, path))

    def latent_decoder(self, name, **shape):
        return self.load_decoder(name, lambda: SLatDecoder(
            **shape, spatial_order=self.args.sparse_order,
            final_upsample_eval_interval=self.args.decoder_eval_interval))

    def sample(self, stage, model, noise, conditioning, steps, sampler, **inputs):
        args = self.args
        accelerate(model, args, self.metadata, stage)
        started = time.perf_counter()
        result = flow_euler_sample(
            model, noise, *conditioning, steps=steps, progress=_progress,
            conditioning_cache_bytes=int(args.conditioning_cache_mb * 1024 ** 2),
            ffn_chunk_size=args.ffn_chunk_size, compile_step=args.compile_step,
            selective_compile=args.compile_transformer, **sampler, **inputs)
        mx.eval(result)
        self.metadata[f"{stage}_sample_ms"] = round((time.perf_counter() - started) * 1000)
        return result

    def sample_latent(self, stage, flow, cache, seed, conditioning, coords, sampler, statistics, concat=None):
        """Sample one latent row per coordinate, or reuse the previous job's rows."""
        cached = cache.read()
        self.metadata[f"{stage}_cache_hit"] = cached is not None
        if cached is not None:
            print(f"  Reused {stage} latent.", flush=True)
            return mx.array(cached)
        args = self.args
        model = self.load_flow(flow, lambda: Pixal3DSLatFlowModel(
            in_channels=32 if concat is None else 64, out_channels=32,
            model_channels=1536, num_heads=12, num_blocks=30, mlp_hidden=8192,
            context_channels=1024, proj_in_channels=2048), args.slat_precision)
        noise = mx.random.normal((len(coords), 32), key=mx.random.key(args.seed + seed))
        inputs = {} if concat is None else {"concat_cond": concat}
        latent = self.sample(stage, model, noise, conditioning, getattr(args, f"{stage}_steps"), sampler,
                             coords=mx.array(coords), **inputs)
        latent = _denormalize(latent, *statistics)
        mx.eval(latent)
        del model
        cleanup()
        cache.save(latent)
        return latent

    def camera(self, image):
        args = self.args
        fov = math.radians(args.fov_degrees) if args.fov_degrees else DEFAULT_FOV
        if args.moge:
            with Image.open(image) as source:
                fov = estimate_fov(source.convert("RGB"), args.moge)
            self.metadata["estimated_fov_degrees"] = math.degrees(fov)
        print(f"  Field of view: {math.degrees(fov):.1f} degrees", flush=True)
        return camera_params(fov)

    def structure(self, image, dinov3, camera):
        """Return the occupied cells of the LR grid, and the record that caches them."""
        args = self.args
        conditioning = extract_proj_features(
            image, dinov3, grid_resolution=16, image_size=512, camera=camera,
            feature_cache=self.runtime.features)
        sampler = self.sampler("sparse_structure_sampler")
        cache = StructureSample(
            args, {**sampler, "steps": args.ss_steps}, camera, conditioning[0],
            [self.checkpoint("structure_flow"), self.checkpoint("structure_decoder")],
            (mx.__version__, image_fingerprint(image), checkpoint_fingerprint(args.dinov3_dir)))
        coords = cache.read()
        self.metadata["ss_cache_hit"] = coords is not None
        if coords is not None:
            print("  Reused sparse structure grid.", flush=True)
            return coords, cache

        started = time.perf_counter()
        flow = self.load_flow("structure_flow", lambda: Pixal3DSparseStructureFlowModel(
            in_channels=8, out_channels=8, model_channels=1536, num_heads=12, num_blocks=30, mlp_hidden=8192,
            context_channels=1024, proj_in_channels=1024, resolution=16), args.ss_precision)
        self.metadata["ss_load_ms"] = round((time.perf_counter() - started) * 1000)
        dtype = mx.float32 if args.ss_precision == "float32" else mx.float16
        noise = mx.random.normal((1, 8, 16, 16, 16), key=mx.random.key(args.seed)).astype(mx.float32)
        latent = self.sample("ss", flow, noise, [cast_conditioning_to_dtype(value, dtype) for value in conditioning],
                             args.ss_steps, sampler)
        # The decoder needs the latent only. Release the flow before it allocates.
        del flow, conditioning
        cleanup()

        started = time.perf_counter()
        decoder = self.load_decoder("structure_decoder", SparseStructureDecoder)
        logits = decoder(latent.astype(mx.float32))
        mx.eval(logits)
        occupied = np.array(logits[0, 0] > 0)
        ratio = occupied.shape[0] // LR_GRID
        occupied = occupied.reshape(LR_GRID, ratio, LR_GRID, ratio, LR_GRID, ratio).any(axis=(1, 3, 5))
        del decoder, logits, latent
        cleanup()
        self.metadata["ss_decode_ms"] = round((time.perf_counter() - started) * 1000)
        cache.save(occupied)
        return np.argwhere(occupied), cache

    def latent_conditioning(self, image, dinov3, naf, camera, coords, image_size):
        dense = self.args.dense_conditioning
        conditioning = extract_proj_features(
            image, dinov3, grid_resolution=LR_GRID, image_size=image_size, camera=camera, naf_model=naf,
            upsample_target_size=512, coords=None if dense else coords, feature_cache=self.runtime.features)
        return index_proj_by_coords(*conditioning, coords, grid_resolution=LR_GRID, preindexed=not dense)

    def run(self):
        args, runtime = self.args, self.runtime
        mx.random.seed(args.seed)
        started = time.perf_counter()

        runtime.advance("preprocess_camera")
        image = conditioning_image(args.image, args.output)
        camera = self.camera(image)
        dinov3 = runtime.load_model(("dinov3", checkpoint_fingerprint(args.dinov3_dir)), DINOv3ViT,
                                    lambda model: load_dinov3_weights(model, args.dinov3_dir))

        runtime.advance("sparse_structure")
        lr_coords, structure_cache = self.structure(image, dinov3, camera)
        if not len(lr_coords):
            raise ValueError("The sparse structure is empty. Try another seed.")
        print(f"  {len(lr_coords)} sparse voxels at {LR_GRID}³", flush=True)

        runtime.advance("shape_lr")
        naf = runtime.load_model(("naf", checkpoint_fingerprint(args.naf)), NAF,
                                 lambda model: load_naf_weights(model, args.naf))
        naf.upsampler.backend = args.naf_backend
        naf.upsampler.threadgroup_size = args.naf_threads
        naf.encoder_tile_rows = args.naf_tile_rows
        lr_coords_4d = np.column_stack([np.zeros(len(lr_coords), dtype=np.int32), lr_coords])
        shape_sampler = self.sampler("shape_slat_sampler")
        shape_statistics = (SHAPE_SLAT_MEAN, SHAPE_SLAT_STD)
        conditioning = self.latent_conditioning(image, dinov3, naf, camera, lr_coords_4d, 512)
        lr_cache = LatentSample(args, "lr", self.checkpoint("lr_flow"), structure_cache, shape_sampler,
                                lr_coords, conditioning[0])
        lr_latent = self.sample_latent("lr", "lr_flow", lr_cache, 1, conditioning, lr_coords,
                                       shape_sampler, shape_statistics)
        del conditioning

        runtime.advance("coordinate_subdivision")
        decoder = self.latent_decoder("shape_decoder", out_channels=7, pred_subdiv=True)
        upsampled = decoder.upsample(lr_latent, mx.array(lr_coords_4d), upsample_times=4)
        mx.eval(upsampled)
        hr_coords_4d = requantize_coords(np.array(upsampled), LR_GRID * GRID_CELL, RESOLUTION)
        del decoder, upsampled, lr_latent
        cleanup()
        check_tokens(len(hr_coords_4d), args.max_tokens)
        self.metadata["hr_tokens"] = len(hr_coords_4d)
        hr_coords = hr_coords_4d[:, 1:4]
        print(f"  {len(hr_coords):,} tokens at {RESOLUTION}", flush=True)

        runtime.advance("shape_hr")
        # The texture stage uses the same conditioning.
        conditioning = self.latent_conditioning(image, dinov3, naf, camera, hr_coords_4d, 1024)
        del dinov3, naf
        cleanup()
        hr_cache = LatentSample(args, "hr", self.checkpoint("hr_flow"), lr_cache, shape_sampler,
                                hr_coords, conditioning[0])
        shape_latent = self.sample_latent("hr", "hr_flow", hr_cache, 2, conditioning, hr_coords,
                                          shape_sampler, shape_statistics)

        runtime.advance("shape_decode")
        decoder = self.latent_decoder("shape_decoder", out_channels=7, pred_subdiv=True)
        shape_out, shape_coords, subdivisions = decoder(shape_latent, mx.array(hr_coords_4d), return_subs=True)
        mx.eval(shape_out, shape_coords)
        voxels = np.array(shape_out), np.array(shape_coords)
        del decoder, shape_out, shape_coords
        cleanup()

        options = MeshOptions(resolution=RESOLUTION, target_faces=args.target_faces, max_faces=args.max_faces,
                              no_cleanup=args.no_cleanup, keep_largest=args.keep_largest)
        with MeshTask(*voxels, options) as mesh_task:
            del voxels
            texture, texture_coords = self.texture(
                shape_latent, conditioning, hr_cache, hr_coords, hr_coords_4d, subdivisions)
            runtime.advance("pbr_export")
            waited = time.perf_counter()
            mesh = mesh_task.result()
            self.metadata["mesh_wait_ms"] = round((time.perf_counter() - waited) * 1000)
        self.metadata.update(mesh["timings"])
        print(f"  Mesh: {mesh['raw_faces']:,} → {len(mesh['faces']):,} triangles", flush=True)
        self.export(mesh, texture, texture_coords)
        print(f"  Total: {time.perf_counter() - started:.1f}s, "
              f"peak GPU memory {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)

    def texture(self, shape_latent, conditioning, shape_cache, coords, coords_4d, subdivisions):
        args = self.args
        self.runtime.advance("texture_flow")
        sampler = self.sampler("tex_slat_sampler")
        cache = LatentSample(args, "texture", self.checkpoint("texture_flow"), shape_cache, sampler,
                             coords, conditioning[0])
        shape_condition = _normalize(shape_latent, SHAPE_SLAT_MEAN, SHAPE_SLAT_STD)
        latent = self.sample_latent("texture", "texture_flow", cache, 3, conditioning, coords, sampler,
                                    (TEX_SLAT_MEAN, TEX_SLAT_STD), concat=shape_condition)

        self.runtime.advance("texture_decode")
        decoder = self.latent_decoder("texture_decoder", out_channels=6, pred_subdiv=False)
        attributes, voxels = decoder(latent, mx.array(coords_4d), guide_subs=subdivisions)
        attributes = attributes * 0.5 + 0.5
        mx.eval(attributes, voxels)
        result = np.array(attributes), np.array(voxels)[:, 1:4]
        del decoder, attributes, voxels
        cleanup()
        return result

    def export(self, mesh, texture, texture_coords):
        import trimesh
        from trimesh.visual.material import PBRMaterial

        from .glb_normals import export_with_corrected_normals
        from .texture_bake import bake_texture

        args = self.args
        base_color, metallic_roughness, alpha_mode = bake_texture(
            mesh["vertices"], mesh["faces"], mesh["uvs"], texture_coords, texture, RESOLUTION,
            texture_size=args.texture_size, backend="gpu")
        vertices = to_pixal3d_glb_frame(mesh["vertices"])
        uvs = mesh["uvs"].copy()
        uvs[:, 1] = 1 - uvs[:, 1]
        normals = trimesh.Trimesh(vertices=vertices, faces=mesh["faces"], process=False).vertex_normals
        material = PBRMaterial(
            baseColorTexture=Image.fromarray(base_color),
            baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
            metallicRoughnessTexture=Image.fromarray(metallic_roughness),
            metallicFactor=1.0, roughnessFactor=1.0, alphaMode=alpha_mode, doubleSided=True)
        textured = trimesh.Trimesh(
            vertices=vertices, faces=mesh["faces"], vertex_normals=normals, process=False,
            visual=trimesh.visual.TextureVisuals(uv=uvs, material=material))
        export_with_corrected_normals(textured, args.output, max_faces=args.max_faces)
