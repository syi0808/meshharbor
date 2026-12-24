"""Checks an installed environment before it is used: `check.py <backend-id>`.

Imports everything that the worker needs and uses the accelerator once. It needs
no weights.
"""

import json
import sys
from importlib.metadata import version

import worker


def check(backend):
    import OpenEXR  # noqa: F401
    from PIL import Image  # noqa: F401
    from geosam2 import checkpoint, separator  # noqa: F401

    if backend == "geosam2-mlx":
        import mlx.core as mx
        from geosam2 import mlx_network  # noqa: F401

        if not mx.metal.is_available():
            raise RuntimeError("MLX found no Metal GPU")
        total, framework = mx.sum(mx.arange(8)).item(), "mlx"
    else:
        import torch
        from geosam2 import torch_network  # noqa: F401

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch found no NVIDIA GPU")
        total, framework = torch.arange(8, device="cuda").sum().item(), "torch"
    if total != 28:
        raise RuntimeError("the GPU returned a wrong result")
    return (framework, "numpy", "pillow", "OpenEXR")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in worker.BACKENDS:
        sys.exit(f"usage: check.py {{{','.join(worker.BACKENDS)}}}")
    backend = sys.argv[1]
    try:
        names = check(backend)
        print(json.dumps({"backend": backend, "python": sys.version.split()[0],
                          **{name: version(name) for name in names}}))
    except Exception as error:
        sys.exit(f"{backend} cannot run here: {type(error).__name__}: {error}")
