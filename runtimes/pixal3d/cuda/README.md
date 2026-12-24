# Pixal3D on CUDA

Generates a textured GLB from one image, or from several images with known cameras, on an NVIDIA GPU under Linux x86_64. The geometry grid is 512. The engine starts `check.py` once after an installation, and `worker.py` for each model.

## Layout

- `worker.py`: generates one model
- `check.py`: tells whether the installation can run the worker
- `pixalcuda/`: models, sampling, mesh and texture code. `pixalcuda/moge/` estimates the field of view.
- `requirements/`: direct dependencies (`.in`) and the locked set (`.txt`) for Python 3.13
- `docs/`: [posed views](docs/multiview.md) and [mesh cleanup](docs/mesh-cleanup.md)
- `licenses/`: licenses of the projects below
- `tests/`: CPU tests, not part of the application

## Worker

```sh
python check.py pixal3d-cuda
python worker.py --image in.png --output-dir out \
  --model-dir PIXAL3D_SNAPSHOT --dinov3 DINOV3_SNAPSHOT --naf naf_release.pth
```

`check.py` imports everything that the worker needs and runs one attention call on the GPU in each precision. It prints a report as one line of JSON. When something is unusable, it prints one line about it to standard error and exits with 1.

`worker.py` writes `result.glb` and `report.json` to `--output-dir`, and nothing anywhere else. It reads only the files that it is given and does not download anything. `--model-dir` holds `pipeline.json` and `ckpts/`, or `pipeline_mv.json` and the `_mv` checkpoints for `--images`. Missing files are named before the first model is loaded.

- `--moge FILE` estimates the field of view from the image. Without it, `--fov-degrees` applies (default 49.13).
- `--samplers JSON` replaces settings of the model's samplers, for example `{"tex_slat_sampler": {"steps": 20}}`. The samplers are `sparse_structure_sampler`, `shape_slat_sampler` and `tex_slat_sampler`; the settings are `steps`, `guidance_strength`, `guidance_rescale`, `guidance_start`, `guidance_end` and `rescale_t`.
- `--guidance-reuse N` runs the unconditional pass only on every n-th guided step and reuses the difference in between. It saves time and changes the result. 1 turns it off.
- `--attention-queries` to `--max-voxels` bound the memory of single operations. A model that needs more tokens or voxels than allowed fails; it never falls back to a lower resolution.

The background must already be transparent. There is no background removal here.

Standard output has a line `=== <stage> ===` for each stage and `=== progress <done>/<total> ===` after each sampler step. `report.json` has the schema `pixalcuda.runtime.v1`.

The mesh is extracted, cleaned, simplified and unwrapped in a second process while the GPU samples and decodes the texture. The result is the same as in sequence. That process does not import PyTorch and ends with its parent.

## Origin

Copied from [syi0808/pixal3d-cuda](https://github.com/syi0808/pixal3d-cuda) at `a4cb2b226cdb2bf3328eb280d4a02e510cc78e8c` (MIT), and changed here since. That port and this copy build on:

| Project | What it is used for | License |
|---|---|---|
| [TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D) at `f7cf38429b0bd264f1995f0f8743a88b1c728b94` | Model architecture, projection, sampling | [MIT](licenses/TencentARC-Pixal3D-LICENSE) |
| [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | Sparse decoders, dual grid mesh extraction | [MIT](licenses/TRELLIS2-LICENSE) |
| [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) at `6876159a11b4df116f30f667f8c9888617df0751` | Image backbone | [DINOv3 License](licenses/DINOv3-LICENSE.md), not an open source license |
| [valeoai/NAF](https://github.com/valeoai/NAF) at `37f2dfc180f2de53d98bd601109c0da0dd6b0f43` | Feature upsampler | [Apache-2.0](licenses/NAF-LICENSE) |
| [microsoft/MoGe](https://github.com/microsoft/MoGe) at `b942f00bdc2a2a23ebb474fbe034d487e6dcceec` | `pixalcuda/moge/`. Its DINOv2 backbone is from Meta. | [MIT, and Apache-2.0 for DINOv2](licenses/MoGe-LICENSE) |
| [lyonsno/pixal3d-mlx](https://github.com/lyonsno/pixal3d-mlx) at `abc9a2e9f18568887dab7cba9814ea101bd0a430` and its fork [syi0808/pixal3d-mlx](https://github.com/syi0808/pixal3d-mlx) | 512 cascade, DINOv3 and NAF port, mesh extraction, texture baking | MIT, [same text as pixal3d-cuda](licenses/pixal3d-cuda-LICENSE) |
| [shivampkumar/trellis-mac](https://github.com/shivampkumar/trellis-mac) at `d58628f4f5b9c3de8274cb110074154f4b31cef2` | Mesh extraction in numpy | [MIT](licenses/trellis-mac-LICENSE) |

The revisions are those that the license texts were copied from. Only the MoGe files were copied directly from the named revision; the rest came with pixal3d-cuda. No revision of TRELLIS.2 was recorded.

Model weights are not included and have their own terms. Access to the DINOv3 weights has to be requested from Meta. Whether the NAF checkpoint may be used commercially is not settled by its authors.

Changed since the copy:

- Removed the Modal deployment, HTTP API, notebooks, Colab scripts, demo files, model downloads, background removal, separate CPU export, and resuming from stage files.
- `worker.py` with explicit file paths replaces the `pixal3d-cuda` command and the environment variable for sampler settings. `check.py` replaces its `doctor` command.
- Added guidance reuse, progress lines, the mesh process, and a MoGe-2 port that no longer needs the `moge`, `utils3d` and OpenCV packages.
- Python 3.13 and PyTorch 2.11 (CUDA 12.8). torchvision, OpenCV and huggingface-hub are no longer needed.

## Tests

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv torch==2.11.0 fast-simplification numpy pillow psutil safetensors scipy trimesh xatlas pytest
.venv/bin/python -m pytest tests
```

The tests use no weights and no network. Two of them need an NVIDIA GPU and are skipped without one.

To update the locked dependencies, edit `requirements/pixal3d-cuda.in` and run the command at the top of `requirements/pixal3d-cuda.txt` in that directory. torch has to be the `+cu128` build from PyTorch's index, because the one on PyPI is for CUDA 13. uv looks at both indexes only with this setting:

```sh
UV_INDEX_STRATEGY=unsafe-best-match uv pip install -r requirements/pixal3d-cuda.txt
```
