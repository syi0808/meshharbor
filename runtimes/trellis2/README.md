# TRELLIS.2 runtime

Makes a textured GLB from one image with Microsoft's TRELLIS.2 4B model. MeshHarbor maintains this code. It serves two backends:

- `trellis2-mlx`: Apple silicon, macOS 15 or later. The networks run in MLX, texture baking runs in PyTorch on Metal, and mesh cleanup runs on the CPU. Nothing is compiled during the installation.
- `trellis2-cuda`: Linux x86_64 with an NVIDIA GPU. Everything runs in PyTorch, except mesh simplification and chart clustering, which come from the CUDA extension in `native/cumesh`. Building it needs the CUDA toolkit 12.8, the version that PyTorch is built with, and a C++ compiler.

The engine starts `worker.py`:

```sh
python -E -s -B -u worker.py trellis2-mlx WEIGHTS IMAGE OUTPUT SEED RESOLUTION TEXTURE_SIZE TARGET_FACES
```

The resolution is 512 or 1024. `WEIGHTS` has the directory `model`, a snapshot of [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) with the structure decoder of [microsoft/TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) in `model/microsoft/TRELLIS-image-large`, and the directory `dinov3`, a snapshot of `facebook/dinov3-vitl16-pretrain-lvd1689m`. Only the checkpoints of the chosen resolution are read, so an installation that makes models at 512 does not need the two `1024` flow models.

The worker prints `=== initialize_model ===`, `=== generate_mesh ===` and `=== pbr_export ===` when a stage starts, and `=== progress DONE/TOTAL ===` after every sampling step. The total counts the steps of all three samplers.

After the installation, the engine runs `check.py` with the backend as its only argument. It imports what the worker needs, uses the GPU once and prints one line of JSON with the versions. It needs no weights. If something does not work, it prints one line that says what, and exits with an error.

## Layout

| Path | Content |
| --- | --- |
| `trellis2/models.py` | The networks, written once for both backends |
| `trellis2/backends/` | The array operations that the networks need, in PyTorch and in MLX |
| `trellis2/sampler.py`, `trellis2/pipeline.py` | Sampling, and the way from an image to a mesh with voxels |
| `trellis2/geometry/` | Voxel lookup and sampling, UV rasterizer, closest points, remeshing, hole filling, winding |
| `trellis2/export.py` | Simplification, UV unwrapping, texture baking and the GLB scene |
| `native/cumesh/` | CUDA extension for simplification and chart clustering |
| `requirements/` | Direct dependencies (`.in`) and resolved versions (`.txt`) of each backend |

## Where the code comes from

| Source | Revision | License | Used for |
| --- | --- | --- | --- |
| [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | `75fbf0183001ed9876c8dbb35de6b68552ee08bd` | [MIT](licenses/TRELLIS.2.txt) | Networks, sampler, pipeline, mesh extraction and export |
| [gtrg55/trellis2-mlx](https://github.com/gtrg55/trellis2-mlx) | `60a3b508177250f92edc8453fd451ab804abc028` | MIT, the same file | MLX operations and the export on the CPU |
| [JeffreyXiang/CuMesh](https://github.com/JeffreyXiang/CuMesh) | `12289e1062f0603f2f0d0771b02e1395d247f26f` | [MIT](licenses/CuMesh.txt) | `native/cumesh`, and the methods of `geometry/remesh.py` |

What is different from these projects:

- Only image to textured mesh is left. Training, rendering, texturing of other meshes, cascades, background removal and batches are gone.
- One implementation of the networks replaces the separate PyTorch and MLX ones. On random weights it gives the same results as the PyTorch code of TRELLIS.2, up to rounding. Each network is loaded when it is needed and dropped after use.
- nvdiffrast is not used, because its license allows only non-commercial use. `geometry/raster.py` finds the texels of each face instead. It uses integer coordinates, so a texel on a shared edge belongs to exactly one face.
- cubvh is not used, because parts of it have a non-commercial license. `geometry/nearest.py` finds closest points instead.
- FlexGEMM, spconv, o-voxel, utils3d, xformers and flash-attn are not used. Sparse convolutions gather the 27 neighbors of each voxel and multiply once, which is the `explicit_gemm` algorithm of FlexGEMM. Voxels are found by binary search in sorted keys.
- The CUDA backend rebuilds the surface as the official exporter does. Its result has one layer on each side of the original surface. The MLX backend keeps the original faces, as trellis2-mlx does, and marks the material as double-sided.
- The MLX backend removes only parts that are really loose. trellis2-mlx also removed pieces of the surface that lie between edges of three or more faces, which left holes. Faces get a consistent winding along a tree of their neighbors, so one place without a consistent winding does not spoil the rest.
- The MLX backend reads the color of a texel at the closest point of the full mesh, as the official exporter does. trellis2-mlx reads it at the simplified face, where voxels can be missing.
- `native/cumesh` is CuMesh without its hash map, remeshing, cubvh and xatlas parts. `src/ext.cpp` lost the bindings of the first two. The other files in `src` are unchanged. `cumesh/__init__.py` has only the functions that the exporter calls, and `simplify` stops when no edge can be collapsed any more.

## Tests

The tests need no weights, no network and no NVIDIA GPU:

```sh
uv venv --python 3.13 venv
uv pip install --python venv/bin/python -r requirements/trellis2-mlx.txt
venv/bin/python -m unittest discover -s tests
```

They run the whole worker on small networks with random weights. The CUDA path runs on the CPU with a stand-in for `native/cumesh`. Tests of the other backend are skipped if its packages are missing.

With the real weights, the MLX backend made models of about 96,000 triangles with a 1024 px texture from two images, each in 150 to 200 seconds on an Apple M3 Pro with 18 GB of memory. The CUDA backend has not been run on an NVIDIA GPU yet.

## Update the dependencies

Edit the `.in` file, then run the command at the top of the `.txt` file in `requirements/`. Set `MACOSX_DEPLOYMENT_TARGET=15.0` for the MLX backend.

The CUDA file names the package index of PyTorch, because PyTorch 2.11 on PyPI is built for another CUDA version. The CUDA backend is installed like this:

```sh
export UV_INDEX_STRATEGY=unsafe-best-match
uv pip install -r requirements/trellis2-cuda.txt
uv pip install --no-build-isolation --no-deps native/cumesh
python -E -s -B check.py trellis2-cuda
```
