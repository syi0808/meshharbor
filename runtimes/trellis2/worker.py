"""Makes a textured GLB from an image with TRELLIS.2. The engine starts this file."""

import argparse
from pathlib import Path


def stage(name):
    print(f"=== {name} ===", flush=True)


def progress(done, total):
    print(f"=== progress {done}/{total} ===", flush=True)


def foreground(path):
    """Crop the object and center it on a black square."""
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    bounds = image.getchannel("A").getbbox()
    if bounds is None:
        raise ValueError("The reference image is fully transparent.")
    image = image.crop(bounds)
    side = max(image.size)
    canvas = Image.new("RGBA", (side, side), "black")
    canvas.alpha_composite(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas.convert("RGB")


def make_ops(backend):
    """Array operations of the backend. Fails if its GPU cannot be used."""
    import torch

    if backend == "trellis2-mlx":
        if not torch.backends.mps.is_available():
            raise RuntimeError("The configured PyTorch build cannot use the required GPU.")
        from trellis2.backends.mlx_ops import MlxOps

        return MlxOps()
    if not torch.cuda.is_available():
        raise RuntimeError("The configured PyTorch build cannot use the required GPU.")
    from trellis2.backends.torch_ops import TorchOps

    return TorchOps("cuda")


def generate(args):
    from trellis2.export import export_on_cpu, export_on_cuda
    from trellis2.pipeline import Pipeline

    ops = make_ops(args.backend)
    image = foreground(args.image)
    pipeline = Pipeline(
        ops, args.weights / "model", args.weights / "dinov3", args.resolution, progress
    )
    stage("generate_mesh")
    mesh = pipeline.run(image, args.seed)
    stage("pbr_export")
    if args.backend == "trellis2-mlx":
        scene = export_on_cpu(mesh, args.target_faces, args.texture_size, "mps")
    else:
        scene = export_on_cuda(mesh, args.target_faces, args.texture_size)
    scene.export(str(args.output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("trellis2-cuda", "trellis2-mlx"))
    for parameter in ("weights", "image", "output"):
        parser.add_argument(parameter, type=Path)
    for parameter in ("seed", "resolution", "texture_size", "target_faces"):
        parser.add_argument(parameter, type=int)
    args = parser.parse_args()
    stage("initialize_model")
    generate(args)


if __name__ == "__main__":
    main()
