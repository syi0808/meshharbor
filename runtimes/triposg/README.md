# TripoSG runtime

Makes geometry without textures from one image with TripoSG, a rectified flow transformer with 1.5B parameters by VAST AI Research. MeshHarbor maintains this code. It serves two backends:

- `triposg-mlx`: Apple silicon, macOS 15 or later. The networks run in MLX, without PyTorch.
- `triposg-cuda`: Linux x86_64 with an NVIDIA GPU. The networks run in PyTorch.

In both, surface extraction and mesh simplification run on the CPU, and nothing is compiled during the installation.

The engine starts `worker.py`:

```sh
python -E -s -B -u worker.py triposg-mlx WEIGHTS IMAGE OUTPUT SEED RESOLUTION TARGET_FACES
```

The background of the image has to be transparent, or it becomes part of the shape. The resolution is the number of grid cells per side, 512 in MeshHarbor. `WEIGHTS` has the directory `model`, a snapshot of [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG). Both backends read the published files, there is no conversion.

The worker prints `=== generate_mesh ===`, `=== shape_decode ===` and `=== mesh_export ===` when a stage starts, and `=== progress DONE/TOTAL ===` after every sampling step.

After the installation, the engine runs `check.py` with the backend as its only argument. It imports what the worker needs, uses the GPU once and prints one line of JSON with the versions. It needs no weights. If something does not work, it prints one line that says what, and exits with an error.

## Layout

| Path | Content |
| --- | --- |
| `triposg/models.py` | The image encoder, the flow transformer and the shape decoder, written once for both backends |
| `triposg/backends/` | The array operations that the networks need, in PyTorch and in MLX |
| `triposg/pipeline.py` | Image preparation, sampling, and the way from an image to a mesh |
| `triposg/surface.py` | Surface extraction from coarse to fine, and simplification |
| `requirements/` | Direct dependencies (`.in`) and resolved versions (`.txt`) of each backend |

## Where the code comes from

| Source | Revision | License | Used for |
| --- | --- | --- | --- |
| [VAST-AI-Research/TripoSG](https://github.com/VAST-AI-Research/TripoSG) | `a2fce33522cebc080247ad35ab811aeeedc19581` | [MIT](licenses/TripoSG.txt) | Transformer, decoder, scheduler, pipeline, surface extraction |
| [huggingface/diffusers](https://github.com/huggingface/diffusers), through TripoSG | not recorded by TripoSG | [Apache-2.0](licenses/diffusers.txt), Copyright 2024 HunyuanDiT Authors, Qixun Wang and The HuggingFace Team | Transformer blocks, attention, scheduler |
| [cavi-ai/mlx-agent](https://github.com/cavi-ai/mlx-agent) | `c4c04b4cbbdf563fa3ae931f9a584bb7f0b240d5` | [MIT](licenses/mlx-agent.txt) | MLX operations, image encoder and image preparation |

Earlier revisions of TripoSG named the Tencent Hunyuan community license for the parts from Diffusers. The project corrected this in the revision above. Its FlashVDM decoder does have a license by Tencent, which excludes the European Union, the United Kingdom and South Korea, and needs the non-commercial package `diso`. TripoSG does not use it by default, and it is not in this directory.

What is different from these projects:

- Only image to mesh is left. Training, the shape encoder, sketch and text conditions, background removal and batches are gone.
- One implementation of the networks replaces the separate PyTorch and MLX ones. With the published weights it gives the same results as the PyTorch code of TripoSG, up to rounding. Each network is loaded when it is needed and dropped after use.
- diffusers, transformers, torchvision, einops and other packages that TripoSG imports are not used.
- Both backends draw the first noise with NumPy, so a seed starts from the same noise on both.
- The transformer and the decoder compute in float16, normalization, the image encoder and the positions of points in float32. TripoSG rounds the points to float16, too, which moves them by up to a sixteenth of a cell at 512 cells per side.
- The decoder prepares the shape once and then looks up all points. TripoSG repeats the preparation for every chunk of points.
- The surface search starts with 64 cells per side, not 256, and keeps only the box around the surface in memory. It refines cells in which the sign changes, not only those with a small value, and the limit for a small value depends on the size of the cells. All grids use the same positions. On the two shapes that were compared, it found the same surface as a complete grid with 256 cells per side, with about a tenth of its points.

## Tests

The tests need no weights, no network and no GPU of NVIDIA:

```sh
uv venv --python 3.13 venv
uv pip install --python venv/bin/python -r requirements/triposg-mlx.txt torch==2.15.0 safetensors
venv/bin/python -m unittest discover -s tests
```

They compare both backends on small networks with random weights and run the whole worker. The CUDA path runs on the CPU. Tests with MLX are skipped if it is missing.

With the real weights, the MLX backend made models of 100,000 triangles from two images, the second in 207 seconds on an Apple M3 Pro with 18 GB of memory: 153 seconds for the 50 sampling steps and 51 for the surface, while other programs were running. The CUDA backend has not been run on an NVIDIA GPU yet. On the CPU, its networks gave the same results as those of TripoSG with the real weights.

## Update the dependencies

Edit the `.in` file, then run the command at the top of the `.txt` file in `requirements/`. Set `MACOSX_DEPLOYMENT_TARGET=15.0` for the MLX backend. The CUDA file names the package index of PyTorch, because PyTorch 2.11 on PyPI is built for another CUDA version; set `UV_INDEX_STRATEGY=unsafe-best-match` to install from it.
