"""Generate a textured GLB with Pixal3D on an NVIDIA GPU.

Reads local files only: every weight is an explicit path, and nothing is downloaded.
Writes only below --output-dir.
"""

import argparse
from dataclasses import fields
import json

# The mesh process imports this file again. Keep torch out of the top level.
from pixalcuda.limits import Limits
from pixalcuda.samplers import check_overrides


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", help="One image. Transparent pixels are background.")
    inputs.add_argument("--images", nargs="+", help="Posed images, one for each camera in --transforms")
    parser.add_argument("--transforms", help="Camera JSON for --images")
    parser.add_argument("--output-dir", required=True, help="Directory for result.glb and report.json")

    weights = parser.add_argument_group("weights")
    weights.add_argument("--model-dir", required=True, help="Pixal3D snapshot with pipeline.json or pipeline_mv.json, and ckpts")
    weights.add_argument("--dinov3", required=True, help="DINOv3 ViT-L/16 safetensors file, or the snapshot that contains it")
    weights.add_argument("--naf", required=True, help="PyTorch checkpoint of the feature upsampler")
    weights.add_argument("--moge", help="PyTorch checkpoint of MoGe-2. Estimates the field of view from the image.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fov-degrees", type=float, help="Horizontal field of view (default: 49.13)")
    parser.add_argument("--samplers", default="{}",
                          help="JSON object of sampler settings that differ from the model's defaults")
    parser.add_argument("--guidance-reuse", type=int, default=1,
                          help="Run the unconditional pass on every n-th guided step (1 = every step)")
    parser.add_argument("--texture-size", type=int, choices=(512, 1024, 2048), default=1024)
    parser.add_argument("--target-faces", type=int, default=100000, help="Simplification target, not a strict limit")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    limits = parser.add_argument_group("limits")
    for field in fields(Limits):
        limits.add_argument("--" + field.name.replace("_", "-"), type=int, default=field.default)

    args = parser.parse_args(argv)
    if bool(args.images) != bool(args.transforms):
        parser.error("--images and --transforms must be supplied together")
    if args.images and (args.fov_degrees is not None or args.moge):
        parser.error("Posed cameras supply the field of view; --fov-degrees and --moge are not allowed")
    if args.moge and args.fov_degrees is not None:
        parser.error("Set a field of view or estimate it, not both")
    if args.fov_degrees is not None and not 1 <= args.fov_degrees <= 150:
        parser.error("--fov-degrees must be between 1 and 150")
    if args.target_faces < 4:
        parser.error("--target-faces must be at least 4")
    if args.guidance_reuse < 1:
        parser.error("--guidance-reuse must be positive")
    try:
        args.limits = Limits(**{field.name: getattr(args, field.name) for field in fields(Limits)})
    except ValueError as error:
        parser.error(str(error))
    try:
        args.samplers = check_overrides(json.loads(args.samplers))
    except ValueError as error:
        parser.error(f"--samplers: {error}")
    args.camera_metadata = None
    if args.transforms:
        try:
            with open(args.transforms, encoding="utf-8") as source:
                args.camera_metadata = json.load(source)
        except (OSError, ValueError) as error:
            parser.error(f"--transforms: {error}")
    return args


def main(argv=None):
    args = parse_args(argv)
    from pixalcuda.pipeline import Pipeline
    from pixalcuda.weights import Weights

    weights = Weights.locate(args.model_dir, args.dinov3, args.naf, args.moge, multiview=bool(args.images))
    output = Pipeline(weights, args.device, args.limits, args.samplers, args.guidance_reuse).generate(
        args.output_dir, args.image, images=args.images, camera_metadata=args.camera_metadata, seed=args.seed,
        texture_size=args.texture_size, target_faces=args.target_faces, fov_degrees=args.fov_degrees)
    print(f"Saved PBR GLB: {output}")


if __name__ == "__main__":
    main()
