# Model runtimes

A model runtime is the Python code that runs a model on this computer. All of it is in this repository, below [`runtimes/`](../runtimes), and is embedded in the MeshHarbor binary. Installing a backend downloads Python packages and model weights, but no source code of a model.

## Backends

Every model has one backend for Apple Silicon (MLX, macOS 15 or later) and one for Linux x86-64 with an NVIDIA GPU (CUDA). Both are optional and are installed one by one.

| Model | Backends | Input | Output | Details |
| --- | --- | --- | --- | --- |
| Pixal3D | `pixal3d-mlx`, `pixal3d-cuda` | Image. CUDA also takes 2 to 8 views | Textured GLB | [MLX](../runtimes/pixal3d/mlx/README.md), [CUDA](../runtimes/pixal3d/cuda/README.md) |
| TRELLIS.2 | `trellis2-mlx`, `trellis2-cuda` | Image | Textured GLB | [README](../runtimes/trellis2/README.md) |
| TripoSG | `triposg-mlx`, `triposg-cuda` | Image | Geometry | [README](../runtimes/triposg/README.md) |
| TRELLIS Text Large | `trellis-text-mlx`, `trellis-text-cuda` | Text | Geometry | [README](../runtimes/trellis_text/README.md) |
| LATO.2 | `lato2-mlx`, `lato2-cuda` | Image, or a mesh to give a new topology | Low-poly mesh | [README](../runtimes/lato2/README.md) |
| GeoSAM2 | `geosam2-mlx`, `geosam2-cuda` | A mesh and clicks on it | One part as its own object | [README](../runtimes/geosam2/README.md) |

`auto` chooses Pixal3D for an image and TRELLIS Text for text.

All backends use the same Python and the same version of their framework:

| | Version | Why |
| --- | --- | --- |
| Python | 3.13 | The newest one for which every backend has packages. `xatlas`, which unwraps textures, has none for 3.14. |
| MLX | 0.33.0 | It needs macOS 15. |
| PyTorch on CUDA | 2.11.0 for CUDA 12.8 | It supports the RTX 50 series, which needs driver 570 or later. |

## Install

1. In Studio, open **Settings → Environment** and set up the shared tools: uv, Python and the Hugging Face tool. MeshHarbor links what the computer already has and downloads the rest. See [uv bootstrap](uv-bootstrap.md).
2. Sign in to Hugging Face under **Connections**. Pixal3D and TRELLIS.2 need DINOv3, which is gated: accept its terms on Hugging Face with the same account first.
3. Open **Settings → Models**, choose a model and then **Install model**. One job installs the packages, checks that they work with the GPU, and downloads the weights.

The same from the command line, with a running engine and its token set as described in the [CLI guide](cli.md#control-the-running-engine):

```sh
meshharbor engine runtime setup-environment --confirmed
meshharbor engine connections login-start mlx
meshharbor engine runtime install pixal3d-mlx --confirmed --confirm-gated-access
meshharbor engine runtime status
```

Every weight has a pinned revision and a SHA-256, which is compared after the download. Files that the regular Hugging Face cache already has are linked instead of downloaded again. An installation that stops halfway can be started again and keeps what was downloaded.

Optional packages add to an installed backend: **multiview** for several images with `pixal3d-cuda`, and **camera** to estimate the field of view of a photo with either Pixal3D backend.

Some packages have compiled parts. If a backend needs a compiler, its README says so; on macOS that is `xcode-select --install`.

## Generate

```sh
meshharbor engine generation image "$IMAGE_ASSET_ID" --backend pixal3d-mlx
meshharbor engine generation image "$IMAGE_ASSET_ID" --variants 4
meshharbor engine generation text "A ceramic cup"
meshharbor engine jobs show "$JOB_ID"
```

`--variants` starts one job for each seed, so that you can compare the results and keep one. Settings of each backend are in its README and in the `parameters` of `GET /api/v1/runtime`.

A worker runs offline, with its own home directory and without your tokens, proxy settings or Python packages. This is not a sandbox: it can read what your account can read.

## Update and remove

After an update of MeshHarbor, a backend whose packages changed shows that it has to be installed again. The weights are kept. Changes to the code alone take effect with the next job.

**Delete model files** removes the weights of a backend and keeps its environment. The environments are in the data directory, below `runtimes/<backend>` or `runtimes/<backend>-managed`, and one package cache for all of them is in `model-environment/uv-cache`. All of it can be deleted while MeshHarbor is not running and installed again.

## Environment variables

Only Pixal3D has these, for people who keep its large files elsewhere:

| Variable | Replaces |
| --- | --- |
| `MESHHARBOR_PIXAL3D_MLX_HOME`, `MESHHARBOR_PIXAL3D_CUDA_HOME` | The directory of the backend. MeshHarbor does not delete model files there. |
| `MESHHARBOR_PIXAL3D_MLX_PYTHON`, `MESHHARBOR_PIXAL3D_CUDA_PYTHON` | The Python interpreter, which must have the packages from `requirements/` |
| `MESHHARBOR_PIXAL3D_WEIGHTS_DIR` | The directory with `naf_release.pth` |

`MESHHARBOR_GENERATION_TIMEOUT_SECS` is the time limit of one generation, for every backend.

## Work on a runtime

A runtime is a directory with a `worker.py`. The engine finds and embeds it at build time.

| Path | Content |
| --- | --- |
| `worker.py` | The program that the engine starts for a job |
| `check.py <backend>` | Imports everything the worker needs and uses the GPU once. It runs after an installation. |
| `requirements/<backend>.in`, `.txt` | The direct packages, and all packages at fixed versions. The first lines of the `.txt` have the command that made it. |
| `requirements/<backend>.native` | Compiled packages from this directory, one path in each line, in the order of installation |
| `licenses/` | The licenses of the code that was copied |
| `tests/`, `docs/` | Not embedded |

A worker reports its progress with lines on standard output: `=== <stage> ===` starts a stage, and `=== progress <done>/<total> ===` says how far it is. It writes only below its working directory, and exits with an error message on standard error if it cannot finish.

To change Python, MLX or PyTorch, change `PYTHON` in [`model_environment.rs`](../crates/core/src/model_environment.rs) or the version in every `.in` file, and resolve all `.txt` files again. A test compares them.

A copied runtime is ours to change. Its README names the original and what differs; keep that current. For a fix that is made upstream, copy the change, not the repository.

## What was tested

Each README lists the runs of its backend. In short: the MLX backends were run on an Apple M3 Pro with 18 GB of memory. The CUDA backends pass their tests on the CPU, but no release of this code has run on an NVIDIA GPU yet.
