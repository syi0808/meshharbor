"""Checks an installed environment before it is used: `check.py pixal3d-mlx`.

Imports everything that the worker needs and uses the GPU and the compiled mesh
packages once. It needs no weights.
"""
import json
import sys
from importlib.metadata import version

PACKAGES = ("mlx", "numpy", "scipy", "trimesh", "xatlas", "fast-simplification", "opencv-python-headless")


def check():
    import mlx.core as mx
    import numpy as np
    import fast_simplification
    import xatlas

    import moge_mlx.model  # noqa: F401
    import pixalmlx.mesh_worker  # noqa: F401
    import pixalmlx.pipeline  # noqa: F401
    import pixalmlx.texture_bake  # noqa: F401

    if not mx.metal.is_available():
        raise RuntimeError("MLX found no Metal GPU")
    mx.set_default_device(mx.gpu)
    if mx.sum(mx.arange(8)).item() != 28:
        raise RuntimeError("the GPU returned a wrong result")

    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32)
    xatlas.parametrize(corners, faces)
    fast_simplification.simplify(corners, faces.astype(np.int64), target_reduction=0.0)
    return {"backend": "pixal3d-mlx", "python": sys.version.split()[0],
            **{name: version(name) for name in PACKAGES}}


if __name__ == "__main__":
    if sys.argv[1:] != ["pixal3d-mlx"]:
        sys.exit("usage: check.py pixal3d-mlx")
    try:
        print(json.dumps(check()))
    except Exception as error:
        sys.exit(f"Pixal3D MLX cannot run here: {type(error).__name__}: {error}")
