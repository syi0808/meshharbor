"""Checks a new installation: `check.py <backend-id>`. Needs no weights.

Imports everything that the worker imports and uses the GPU once.
"""

import json
import platform
import sys
from importlib.metadata import version

BACKENDS = {
    "triposg-mlx": ("mlx", "numpy", "scikit-image"),
    "triposg-cuda": ("torch", "numpy", "safetensors", "scikit-image"),
}


def check_attention(ops):
    """Two equal keys, so attention gives the mean of their values."""
    import numpy as np

    q = ops.array(np.ones((1, 3, 1, 4), dtype=np.float32))
    k = ops.array(np.ones((1, 2, 1, 4), dtype=np.float32))
    v = ops.array(np.array([1, 5], dtype=np.float32).repeat(4).reshape(1, 2, 1, 4))
    if not np.allclose(ops.numpy(ops.attention(q, k, v)), 3):
        raise RuntimeError("Attention gives wrong results on this GPU.")


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in BACKENDS:
        sys.exit(f"usage: check.py {{{','.join(BACKENDS)}}}")
    backend = sys.argv[1]
    try:
        import fast_simplification  # noqa: F401
        import skimage.measure  # noqa: F401
        import trimesh  # noqa: F401
        import triposg.pipeline  # noqa: F401
        from worker import make_ops

        check_attention(make_ops(backend))
        versions = {name: version(name) for name in BACKENDS[backend]}
    except Exception as error:
        # Import errors of compiled packages can have many lines.
        message = " ".join(str(error).split())
        sys.exit(f"{backend} cannot run here: {type(error).__name__}: {message}")
    print(json.dumps({"backend": backend, "python": platform.python_version(), **versions}))


if __name__ == "__main__":
    main()
