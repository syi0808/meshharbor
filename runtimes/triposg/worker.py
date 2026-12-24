"""Makes geometry from an image with TripoSG. The engine starts this file."""

import argparse
from pathlib import Path


def stage(name):
    print(f"=== {name} ===", flush=True)


def progress(done, total):
    print(f"=== progress {done}/{total} ===", flush=True)


def foreground(path, padding=0.1):
    """The object on a white square, with some space around it."""
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    bounds = image.getchannel("A").getbbox()
    if bounds is None:
        raise ValueError("The reference image is fully transparent.")
    image = image.crop(bounds)
    edge = max(image.size)
    side = edge + 2 * round(edge * padding)
    canvas = Image.new("RGBA", (side, side), "white")
    canvas.alpha_composite(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas.convert("RGB")


def make_ops(backend):
    """Array operations of the backend. Fails if its GPU cannot be used."""
    if backend == "triposg-mlx":
        import mlx.core as mx

        if not mx.metal.is_available():
            raise RuntimeError("MLX cannot use the GPU.")
        from triposg.backends.mlx_ops import MlxOps

        return MlxOps()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The installed PyTorch cannot use an NVIDIA GPU.")
    # Nothing here is trained.
    torch.set_grad_enabled(False)
    from triposg.backends.torch_ops import TorchOps

    return TorchOps("cuda")


def generate(args):
    import trimesh
    from triposg.pipeline import Pipeline
    from triposg.surface import simplify

    ops = make_ops(args.backend)
    image = foreground(args.image)
    pipeline = Pipeline(ops, args.weights / "model", progress=progress)
    stage("generate_mesh")
    latent = pipeline.sample(pipeline.encode(image), args.seed)
    ops.release()
    stage("shape_decode")
    vertices, faces = pipeline.decode(latent, args.resolution)
    stage("mesh_export")
    vertices, faces = simplify(vertices, faces, args.target_faces)
    trimesh.Trimesh(vertices, faces, process=False).export(str(args.output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("triposg-cuda", "triposg-mlx"))
    for name in ("weights", "image", "output"):
        parser.add_argument(name, type=Path)
    for name in ("seed", "resolution", "target_faces"):
        parser.add_argument(name, type=int)
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
