"""Checks a new installation: `check.py <backend-id>`. Needs no weights.

Imports everything that the worker imports and uses the GPU once.
"""

import json
import platform
import sys
from importlib.metadata import version

BACKENDS = ("trellis2-mlx", "trellis2-cuda")


def check_baking(device):
    """Find the texels of one triangle and their closest points on it."""
    import torch
    from trellis2.geometry.nearest import NearestSurface
    from trellis2.geometry.raster import rasterize_uv

    uvs = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], device=device)
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    vertices = torch.nn.functional.pad(uvs, (0, 1))
    covered, weights = rasterize_uv(uvs, faces, 16)
    points = weights[covered == 0] @ vertices
    distance, _ = NearestSurface(vertices, faces).query(points)
    # The triangle covers the texels below the diagonal of the image and those on it.
    if len(points) != 136 or float(distance.max()) > 1e-4:
        raise RuntimeError("PyTorch gives wrong results on this GPU.")


def check_mlx():
    import fast_simplification  # noqa: F401
    import mlx.core as mx
    import networkx  # noqa: F401
    import xatlas  # noqa: F401
    from trellis2.geometry import orient  # noqa: F401

    if not mx.metal.is_available():
        raise RuntimeError("MLX cannot use the GPU.")
    if mx.sum(mx.arange(8), stream=mx.gpu).item() != 28:
        raise RuntimeError("MLX gives wrong results on this GPU.")
    check_baking("mps")
    return "mlx", "torch", "numpy", "scipy", "trimesh", "xatlas", "fast-simplification"


def check_cuda(device="cuda"):
    import torch
    import xatlas  # noqa: F401
    from cumesh import CuMesh

    check_baking(device)
    corners = [[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    mesh = CuMesh()
    mesh.init(
        torch.tensor(corners, device=device), torch.tensor(faces, dtype=torch.int32, device=device)
    )
    mesh.compute_vertex_normals()
    # The slanted face pushes the normal of the last corner upwards.
    if len(mesh.read()[1]) != 4 or float(mesh.read_vertex_normals()[3, 2]) <= 0:
        raise RuntimeError("CuMesh gives wrong results on this GPU.")
    return "torch", "cumesh", "numpy", "trimesh", "xatlas", "safetensors"


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in BACKENDS:
        sys.exit(f"usage: check.py {{{','.join(BACKENDS)}}}")
    backend = sys.argv[1]
    try:
        import trellis2.export  # noqa: F401
        import trellis2.pipeline  # noqa: F401
        from worker import make_ops

        make_ops(backend)
        packages = check_mlx() if backend == "trellis2-mlx" else check_cuda()
        versions = {name: version(name) for name in packages}
    except Exception as error:
        # Import errors of compiled packages can have many lines.
        message = " ".join(str(error).split())
        sys.exit(f"{backend} cannot run here: {type(error).__name__}: {message}")
    print(json.dumps({"backend": backend, "python": platform.python_version(), **versions}))


if __name__ == "__main__":
    main()
