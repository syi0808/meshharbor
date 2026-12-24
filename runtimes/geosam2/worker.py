"""Separates a part of a model with GeoSAM2, from views that `render_views.py` drew.

With `--serve` it keeps the model loaded and answers requests, one JSON object per
line: `{"preview": SELECTION}` with the selected pixels of the view as a PNG file,
and `{"separate": SELECTION, "output": FILE}` like a run without `--serve`.
SELECTION has the fields `views`, `view`, `include` and `exclude`.
"""

import argparse
import base64
import io
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

BACKENDS = ("geosam2-mlx", "geosam2-cuda")


def load(backend, checkpoint):
    from geosam2 import checkpoint as weights
    from geosam2.separator import Separator

    if backend == "geosam2-mlx":
        from geosam2.mlx_network import Network

        return Separator(Network.load(weights.load(checkpoint)))
    import torch
    from geosam2.torch_network import Network

    if not torch.cuda.is_available():
        raise RuntimeError("The installed PyTorch cannot use the NVIDIA GPU.")
    return Separator(Network.load(weights.load(checkpoint), "cuda"))


def separate(separator, selection, output):
    output = Path(output)
    if output.suffix.lower() != ".glb" or output.exists():
        raise ValueError("The output must be a new .glb file.")
    binary, report = separator.separate(**selection)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".repart-") as staged:
        staged.write(binary)
        staged.flush()
        os.link(staged.name, output)
    return report


def preview(separator, selection):
    """One bit per pixel: white on the part, and transparent elsewhere."""
    from PIL import Image

    picture = Image.fromarray(separator.select(**selection).astype("uint8"), "P")
    picture.putpalette((0, 0, 0, 255, 255, 255))
    file = io.BytesIO()
    picture.save(file, "PNG", bits=1, transparency=0)
    return {"mask": base64.b64encode(file.getvalue()).decode()}


def answer(work):
    """The report of some work, or why it failed."""
    from geosam2.separator import SelectionError

    try:
        return work()
    except SelectionError as error:
        return {"error": str(error)}
    except (KeyError, IndexError, OSError, RuntimeError, TypeError, ValueError) as error:
        traceback.print_exc()
        return {"error": str(error)}


def serve(separator, requests, answers):
    """Answer until the engine closes its end."""

    def handle(line):
        request = json.loads(line)
        if "preview" in request:
            return preview(separator, request["preview"])
        return separate(separator, request["separate"], request["output"])

    for line in requests:
        print(json.dumps(answer(lambda: handle(line))), file=answers, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=BACKENDS)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--views", type=Path)
    parser.add_argument("--view", type=int, default=0)
    parser.add_argument("--point", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"))
    parser.add_argument("--exclude", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.serve:
        # What libraries print must not end up between the answers.
        with os.fdopen(os.dup(1), "w", encoding="utf-8") as answers:
            os.dup2(2, 1)
            serve(load(args.backend, args.checkpoint), sys.stdin, answers)
        return 0
    if args.views is None or args.output is None:
        parser.error("--views and --output are required without --serve")
    selection = {"views": args.views, "view": args.view, "include": args.point, "exclude": args.exclude}
    report = answer(lambda: separate(load(args.backend, args.checkpoint), selection, args.output))
    print(json.dumps(report))
    return int("error" in report)


if __name__ == "__main__":
    sys.exit(main())
