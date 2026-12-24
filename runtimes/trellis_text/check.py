"""Checks a new installation: `check.py {trellis-text-mlx,trellis-text-cuda}`. Needs no weights.

Imports everything that the worker imports and uses the GPU once.
"""

import json
import platform
import sys
from importlib.metadata import version


def check_mlx(cells):
    import mlx.core as mx
    from trellis_text.mlx_backend import backend, kernels, sparse  # noqa: F401

    if not mx.metal.is_available():
        raise RuntimeError("MLX cannot use the GPU.")
    result = kernels.sparse_conv3d(
        mx.ones((27, 2), dtype=mx.float16), sparse.neighbor_table(cells),
        mx.ones((27, 2, 1), dtype=mx.float16), mx.ones(1, dtype=mx.float16))
    return result, ("mlx",)


def check_cuda(cells, device="cuda"):
    import torch
    from safetensors import safe_open  # noqa: F401
    from safetensors.torch import load_file  # noqa: F401
    from trellis_text.torch_backend import backend, sparse_conv  # noqa: F401

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot use an NVIDIA GPU.")
    ones = dict(dtype=torch.float16, device=device)
    result = sparse_conv.sparse_conv3d(
        torch.ones((27, 2), **ones), sparse_conv.neighbor_table(torch.tensor(cells, device=device), 3),
        torch.ones((1, 3, 3, 3, 2), **ones), torch.ones(1, **ones))
    return result, ("torch", "safetensors")


CHECKS = {"trellis-text-mlx": check_mlx, "trellis-text-cuda": check_cuda}


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in CHECKS:
        sys.exit(f"usage: check.py {{{','.join(CHECKS)}}}")
    backend = sys.argv[1]
    try:
        import fast_simplification  # noqa: F401
        import numpy as np
        import tokenizers  # noqa: F401
        import trimesh  # noqa: F401
        from trellis_text import flexicubes_tables, pipeline, surface  # noqa: F401

        result, packages = CHECKS[backend](np.argwhere(np.ones((3, 3, 3))))
        # All 27 neighbors of the middle cell are there, and 8 cells reach the corner.
        # Each has two channels of ones, and the bias is one more.
        if (result[13, 0].item(), result[0, 0].item()) != (55, 17):
            raise RuntimeError("A sparse convolution gives wrong results on this GPU.")
        packages += ("numpy", "tokenizers", "trimesh", "fast-simplification")
        versions = {name: version(name) for name in packages}
    except Exception as error:
        # Import errors of compiled packages can have many lines.
        sys.exit(f"{backend} cannot run here: {type(error).__name__}: {' '.join(str(error).split())}")
    print(json.dumps({"backend": backend, "python": platform.python_version(), **versions}))


if __name__ == "__main__":
    main()
