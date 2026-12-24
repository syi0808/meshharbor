"""Checks a new installation: `check.py {lato2-mlx,lato2-cuda}`. Needs no weights.

Imports everything that the worker and BiRefNet's code import and uses the GPU once.
"""

import json
import platform
import sys
from importlib.metadata import version

PACKAGES = ("torch", "torchvision", "numpy", "pillow", "safetensors", "transformers", "einops", "kornia", "timm")


def check_layers(backend):
    """A sparse convolution and an attention over the 27 cells of a cube."""
    import torch
    from lato2.layers import DotProductAttention, SparseTensor
    from lato2.sparse_conv import SparseConv3d

    cells = torch.argwhere(torch.ones(3, 3, 3)).to(backend.device)
    feats = torch.ones((27, 2), device=backend.device)
    conv = SparseConv3d(2, 1, 3).requires_grad_(False)
    conv.conv.weight.fill_(1)
    conv.conv.bias.fill_(1)
    summed = backend.place(conv)(SparseTensor(feats, cells)).feats
    heads = feats[None, None]
    with backend.autocast():
        attended = backend.place(DotProductAttention())(heads, heads, 2 * heads)
    # All 27 neighbors of the middle cell are there, and 8 cells reach the corner.
    # Each has two channels of ones, and the bias is one more.
    if (summed[13].item(), summed[0].item()) != (55, 17) or not torch.allclose(attended.float(), 2 * heads):
        raise RuntimeError("PyTorch or MLX gives wrong results on this GPU.")


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("lato2-mlx", "lato2-cuda"):
        sys.exit("usage: check.py {lato2-mlx,lato2-cuda}")
    backend = sys.argv[1]
    try:
        import torch
        from einops import rearrange  # noqa: F401
        from kornia.filters import laplacian  # noqa: F401
        from lato2 import backends, pipeline  # noqa: F401
        from safetensors.torch import load_file  # noqa: F401
        from timm.layers import DropPath  # noqa: F401
        from torchvision.ops import deform_conv2d  # noqa: F401
        from transformers import AutoModelForImageSegmentation, PreTrainedModel  # noqa: F401

        with torch.inference_mode():
            check_layers(backends.create(backend.removeprefix("lato2-")))
        packages = ("mlx", *PACKAGES) if backend == "lato2-mlx" else PACKAGES
        versions = {name: version(name) for name in packages}
    except Exception as error:
        # Import errors of compiled packages can have many lines.
        sys.exit(f"{backend} cannot run here: {type(error).__name__}: {' '.join(str(error).split())}")
    print(json.dumps({"backend": backend, "python": platform.python_version(), **versions}))


if __name__ == "__main__":
    main()
