"""Generate a textured GLB from one image with Pixal3D on MLX.

This is the only entry point that the engine starts. It reads local files only:
every weight is an explicit path, and nothing is downloaded.
"""

import argparse
import json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True, help="GLB to write. Records of the samples go beside it.")
    parser.add_argument("--runtime-report", help="JSON file for timings and memory use")

    weights = parser.add_argument_group("weights")
    weights.add_argument("--pixal3d-dir", required=True, help="Pixal3D snapshot with a ckpts directory")
    weights.add_argument("--dinov3-dir", required=True, help="DINOv3 ViT-L/16 snapshot")
    weights.add_argument("--naf", required=True, help="PyTorch checkpoint of the feature upsampler")
    weights.add_argument("--moge", help="PyTorch checkpoint of MoGe-2. Estimates the field of view from the image.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fov-degrees", type=float, help="Horizontal field of view (default: 49.1)")
    for stage in ("ss", "lr", "hr", "texture"):
        parser.add_argument(f"--{stage}-steps", type=int, default=12, help="Sampling steps, 1 to 100")
    parser.add_argument("--samplers", type=json.loads, default={},
                        help="JSON object of sampler settings that differ from the model's defaults")
    parser.add_argument("--guidance-reuse", type=int, default=1,
                        help="Run the unconditional pass on every n-th guided step (1 = every step)")

    mesh = parser.add_argument_group("mesh")
    mesh.add_argument("--texture-size", type=int, default=1024)
    mesh.add_argument("--target-faces", type=int, default=100_000, help="Soft triangle target before the last repair")
    mesh.add_argument("--max-faces", type=int, default=0, help="Strict triangle limit after the last repair (0 = none)")
    mesh.add_argument("--no-cleanup", action="store_true")
    mesh.add_argument("--keep-largest", action="store_true")

    tuning = parser.add_argument_group("performance")
    tuning.add_argument("--max-tokens", type=int, default=49152)
    tuning.add_argument("--quantize", type=int, default=0, choices=[0, 4, 8], help="Bits of the flow models (0 = off)")
    tuning.add_argument("--dense-conditioning", action="store_true",
                        help="Project the whole grid instead of the active coordinates")
    tuning.add_argument("--naf-backend", choices=["auto", "metal", "reference"], default="auto")
    tuning.add_argument("--naf-tile-rows", type=int, default=128)
    tuning.add_argument("--naf-threads", type=int, choices=[64, 128, 256], default=128)
    tuning.add_argument("--memory-budget-gb", type=float, default=10.0, help="Guideline in decimal GB, not a hard limit")
    tuning.add_argument("--model-cache-gb", type=float, default=2.0)
    tuning.add_argument("--feature-cache-mb", type=float, default=256.0)
    tuning.add_argument("--conditioning-cache-mb", type=float, default=128.0)
    tuning.add_argument("--ffn-chunk-size", type=int, default=2048)
    tuning.add_argument("--compile-step", action="store_true")
    tuning.add_argument("--compile-transformer", action=argparse.BooleanOptionalAction, default=True)
    tuning.add_argument("--sparse-order", choices=["preserve", "morton"], default="morton")
    tuning.add_argument("--decoder-eval-interval", type=int, default=1,
                        help="Evaluate every n sparse kernels of the last upsampling (0 = all at once)")
    tuning.add_argument("--slat-precision", choices=["float32", "mixed"], default="float32")
    tuning.add_argument("--ss-precision", choices=["float32", "mixed"], default="float32")

    args = parser.parse_args(argv)
    if any(not 1 <= steps <= 100 for steps in (args.ss_steps, args.lr_steps, args.hr_steps, args.texture_steps)):
        parser.error("Sampling steps must be integers from 1 to 100")
    if min(args.feature_cache_mb, args.conditioning_cache_mb, args.naf_tile_rows, args.ffn_chunk_size,
           args.decoder_eval_interval, args.max_faces) < 0:
        parser.error("Cache and chunk sizes must be nonnegative")
    if args.guidance_reuse < 1:
        parser.error("Guidance reuse must be positive")
    if args.moge and args.fov_degrees:
        parser.error("Set a field of view or estimate it, not both")
    if not isinstance(args.samplers, dict):
        parser.error("Sampler settings must be a JSON object")
    return args


def main(argv=None):
    args = parse_args(argv)
    # The mesh process imports this file again. Keep MLX out of it.
    from pixalmlx.pipeline import Pipeline
    from pixalmlx.runtime import InferenceRuntime

    with InferenceRuntime(memory_budget_bytes=int(args.memory_budget_gb * 1e9),
                          model_cache_bytes=int(args.model_cache_gb * 1e9),
                          feature_cache_bytes=int(args.feature_cache_mb * 1024 ** 2)) as runtime:
        with runtime.job(args.runtime_report, metadata=vars(args)):
            Pipeline(args, runtime).run()


if __name__ == "__main__":
    main()
