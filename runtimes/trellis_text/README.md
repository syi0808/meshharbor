# TRELLIS Text Large

Turns a text prompt into a geometry-only GLB with [Microsoft TRELLIS Text Large](https://huggingface.co/microsoft/TRELLIS-text-large). `trellis-text-mlx` runs on Apple Silicon with MLX and `trellis-text-cuda` on NVIDIA GPUs with PyTorch. Both read the same original weights and need no other repository.

```sh
python -E -s -B -u worker.py {trellis-text-mlx,trellis-text-cuda} WEIGHTS - OUTPUT.glb SEED TARGET_FACES < prompt.txt
```

`check.py {trellis-text-mlx,trellis-text-cuda}` tests a new installation without weights.

The worker never downloads anything. It loads one model at a time and prints `=== <stage> ===` for `text_conditioning`, `generate_structure`, `generate_latents`, `generate_mesh`, and `mesh_export`, and `=== progress <done>/<total> ===` after each sampling step. A seed gives the same start on every NVIDIA GPU, but not the same model on MLX and CUDA. The MLX backend rejects samples with more than 32,768 occupied cells.

## Files

| Path | Content |
| --- | --- |
| `trellis_text/pipeline.py`, `checkpoints.py`, `sampler.py`, `tokenizer.py`, `progress.py` | The stages, shared by both backends |
| `trellis_text/surface.py`, `flexicubes_tables.py` | FlexiCubes surface extraction in NumPy, shared by both backends |
| `trellis_text/torch_backend/` | CLIP text encoder, flow models, and decoders in PyTorch |
| `trellis_text/mlx_backend/` | The same models in MLX |

## Origin

| Source | Revision | License | Used for |
| --- | --- | --- | --- |
| [microsoft/TRELLIS](https://github.com/microsoft/TRELLIS) | `193e0502b5cb3eb5997ec457d5340e95d09b158e` | [MIT](licenses/TRELLIS-LICENSE.txt) | Models, sampler, and mesh features |
| [amirhossein-razlighi/mlx_diffuser](https://github.com/amirhossein-razlighi/mlx_diffuser) | `a26b42aee4e31999dbb4429226b66d896d49e1d8` | [CC0-1.0](licenses/mlx_diffuser-LICENSE.txt), [notices](licenses/mlx_diffuser-THIRD_PARTY_NOTICES.md) | MLX models and the Metal convolution kernel |
| [MaxtirError/FlexiCubes](https://github.com/MaxtirError/FlexiCubes) | `815e075a2a400d06c48d94c347674344ed6ae5c5` | [Apache-2.0](licenses/FlexiCubes-LICENSE.txt), Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES | Surface extraction and its lookup tables |

The model weights keep their own terms and are not part of this directory.

## What we changed

- Only text to mesh is left: no Gaussians, radiance fields, octrees, renderers, image conditioning, encoders, or training code.
- The models take one object. For a batch of one, TRELLIS's dense and sparse transformer blocks are the same computation, so both flow models share one block.
- `torch_backend/sparse_conv.py` replaces spconv. It computes a submanifold convolution from a neighbor table in steps of limited size and sums half-precision products in float32.
- Attention uses `scaled_dot_product_attention` instead of xformers. Windows of the same size share one call.
- kaolin, open3d, utils3d, rembg, and transformers are not needed. CLIP is a small module here, and `tokenizers` reads the original tokenizer.
- The CUDA backend extracts the surface with the same NumPy code as MLX and loads one model at a time instead of all of them.
- **The 1×1×1 skip kernels of the mesh decoder are read as `(in, out)`.** spconv stores them as `(out, 1, 1, 1, in)` but reads the buffer as `(in, out)` without transposing it, also in training. Earlier versions of the MLX worker transposed it and mixed up the channels of that connection.

## Test

```sh
python -B -m unittest discover -s runtimes/trellis_text/tests
```

The tests need no weights and no network. Install the requirements of `trellis-text-mlx` and also `torch==2.15.0` and `safetensors` to run all of them: they compare the sparse convolution with a dense `conv3d`, windowed attention with a masked reference, and every model on MLX with PyTorch on the CPU, and they run both workers with tiny random models.

To update the requirements, edit the `.in` file and run the command at the top of the `.txt` file. MLX 0.33 needs macOS 15 or later. `trellis-text-cuda.txt` names the PyTorch index for CUDA 12.8 itself. Install it with `uv pip install --index-strategy unsafe-best-match -r`, because that index also has old versions of other packages.

With the real weights, the MLX backend made a model of 50,000 triangles from a prompt in 164 seconds on an Apple M3 Pro with 18 GB of memory. The PyTorch backend has only run on the CPU here, with random weights. The key names and shapes of all five published checkpoints match both backends.
