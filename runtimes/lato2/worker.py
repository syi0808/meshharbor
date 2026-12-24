"""Turns an image or a mesh into a closed low-poly mesh with LATO.2.

    worker.py --backend {mlx,cuda} --mode {image,mesh} --input FILE --out-dir DIR
              --weights DIR --seed N --attempts N --vert-num N

Writes `mesh.obj` and `result.json`, see pipeline.generate. Exits with 1 if no
attempt gave a closed mesh and with 2 for wrong arguments. Nothing is downloaded.
"""

import argparse
import os
import sys
from pathlib import Path

from lato2.progress import log

MAX_SEED = 2 ** 32 - 1


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive number")
    return value


def seed(text):
    value = int(text)
    if not 0 <= value <= MAX_SEED:
        raise argparse.ArgumentTypeError(f"expected a number from 0 to {MAX_SEED}")
    return value


def parse_arguments(arguments=None):
    parser = argparse.ArgumentParser(description="LATO.2 image-to-mesh and mesh-to-mesh worker")
    parser.add_argument("--backend", choices=("mlx", "cuda"), required=True)
    parser.add_argument("--mode", choices=("image", "mesh"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--seed", type=seed, default=42)
    parser.add_argument("--attempts", type=positive, default=1)
    parser.add_argument("--vert-num", type=positive, default=2000)
    return parser.parse_args(arguments)


def run(args):
    import torch

    from lato2 import backends, checkpoints, image_input
    from lato2.pipeline import Pipeline, generate

    cut_out = args.mode == "image" and image_input.is_cut_out(image_input.load(args.input))
    missing = checkpoints.missing_files(args.weights, args.mode, cut_out)
    if missing:
        raise FileNotFoundError(f"LATO.2 model files are missing: {', '.join(missing)}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        pipeline = Pipeline(args.weights, backends.create(args.backend))
        condition = pipeline.condition_image if args.mode == "image" else pipeline.condition_mesh
        return generate(pipeline, condition(args.input), args.out_dir, args.seed, args.attempts, args.vert_num)


def main():
    args = parse_arguments()
    try:
        done = run(args)
    except Exception as error:
        # The engine shows this line. The traceback stays in the job's log.
        log("E", f"{type(error).__name__}: {error}")
        raise
    return 0 if done else 1


if __name__ == "__main__":
    # Set before any library is imported that could look at the Hugging Face hub.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.exit(main())
