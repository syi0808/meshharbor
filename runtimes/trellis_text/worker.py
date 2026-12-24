"""Turns a text prompt into a GLB mesh with TRELLIS Text Large.

    worker.py {trellis-text-mlx,trellis-text-cuda} WEIGHTS - OUTPUT SEED TARGET_FACES

The prompt comes from standard input. Nothing is downloaded.
"""

import argparse
import os
import sys
from pathlib import Path

from trellis_text.progress import stage

MAX_PROMPT_BYTES = 4096


def read_prompt():
    raw = sys.stdin.buffer.read(MAX_PROMPT_BYTES + 1)
    if len(raw) > MAX_PROMPT_BYTES:
        raise ValueError(f"Text prompt exceeds {MAX_PROMPT_BYTES} UTF-8 bytes.")
    prompt = raw.decode("utf-8")
    if not prompt.strip() or "\0" in prompt:
        raise ValueError("A nonempty text prompt without NUL characters is required.")
    return prompt


def create_backend(name, weights, seed):
    if name == "trellis-text-mlx":
        import mlx.core as mx

        if not mx.metal.is_available():
            raise RuntimeError("TRELLIS Text MLX requires Apple Silicon with Metal.")
        from trellis_text.mlx_backend.backend import MlxBackend

        return MlxBackend(weights, seed)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("TRELLIS Text Large requires CUDA-enabled PyTorch and an NVIDIA GPU.")
    from trellis_text.torch_backend.backend import TorchBackend

    return TorchBackend(weights, seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("trellis-text-mlx", "trellis-text-cuda"))
    parser.add_argument("weights", type=Path)
    parser.add_argument("prompt_input", choices=("-",))
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("target_faces", type=int)
    args = parser.parse_args()
    prompt = read_prompt()

    from trellis_text.pipeline import export_mesh, generate

    backend = create_backend(args.backend, args.weights, args.seed)
    cells, features, resolution = generate(backend, args.weights, prompt)
    backend.release()
    stage("mesh_export")
    export_mesh(cells, features, resolution, args.target_faces, args.output)


if __name__ == "__main__":
    # Set before any library is imported that could look at the Hugging Face hub.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    main()
