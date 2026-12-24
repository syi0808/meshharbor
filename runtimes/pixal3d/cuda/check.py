"""Check that this installation can run worker.py.

The engine runs `check.py pixal3d-cuda` once after it has installed the packages.
Standard output gets a report as one line of JSON. When something is unusable,
standard error gets one line that says what, and the exit code is 1.
"""

import argparse
import importlib
import json
import pkgutil
import sys
import warnings

TORCH = "2.11.0"
CUDA = "12.8"
# Our code and trimesh import these on first use, which would be late in a run.
LATE_IMPORTS = ("fast_simplification", "scipy.ndimage", "scipy.spatial", "xatlas")


def import_everything():
    import pixalcuda

    modules = pkgutil.walk_packages(pixalcuda.__path__, "pixalcuda.")
    for name in ("worker", *(module.name for module in modules), *LATE_IMPORTS):
        importlib.import_module(name)


def attention_is_finite(dtype, device):
    import torch
    from pixalcuda.ops import attention

    with torch.inference_mode():
        tensor = torch.randn(1, 12, 513, 128, device=device, dtype=dtype)
        return bool(attention(tensor, tensor, tensor, 128).isfinite().all())


def inspect():
    """Return a report, and what is unusable or None."""
    import psutil
    import torch

    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        available = torch.cuda.is_available()
    memory = psutil.virtual_memory()
    report = {"torch": torch.__version__, "cuda_available": available, "cuda_runtime": torch.version.cuda,
              "system_ram_gib": memory.total / 1024 ** 3, "available_ram_gib": memory.available / 1024 ** 3}
    if torch.__version__.split("+")[0] != TORCH or torch.version.cuda != CUDA:
        return report, (f"PyTorch {TORCH} for CUDA {CUDA} is required, but {torch.__version__} for "
                        f"{f'CUDA {torch.version.cuda}' if torch.version.cuda else 'the CPU'} is installed")
    if not available:
        # PyTorch warns when it finds a driver that is too old.
        return report, ": ".join(["PyTorch finds no usable NVIDIA GPU", *(first_line(note.message) for note in notes[:1])])
    report.update(gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                  vram_gib=torch.cuda.get_device_properties(0).total_memory / 1024 ** 3)
    for dtype in (torch.float16, torch.float32):
        report[f"sdpa_{dtype}"] = attention_is_finite(dtype, "cuda")
        if not report[f"sdpa_{dtype}"]:
            return report, f"Attention in {dtype} gives results that are not finite on {report['gpu']}"
    return report, None


def first_line(error):
    return next(iter(str(error).splitlines()), "") or type(error).__name__


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("backend", choices=("pixal3d-cuda",))
    parser.parse_args(argv)
    try:
        import_everything()
    except Exception as error:
        sys.exit(f"A module of the Pixal3D worker cannot be imported: {first_line(error)}")
    try:
        report, problem = inspect()
    except Exception as error:
        sys.exit(f"The GPU cannot run the attention check: {first_line(error)}")
    print(json.dumps(report), flush=True)
    if problem:
        sys.exit(problem)


if __name__ == "__main__":
    main()
