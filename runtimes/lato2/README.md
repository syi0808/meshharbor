# LATO.2

Turns an image or a mesh into a closed low-poly mesh with [LATO.2](https://github.com/LoHhhha/LATO.2). `lato2-mlx` runs on Apple Silicon and `lato2-cuda` on NVIDIA GPUs. Both use the same PyTorch models and the same original weights, and need no other repository.

```sh
python -E -s -B -u worker.py --backend {mlx,cuda} --mode {image,mesh} --input FILE --out-dir DIR --weights DIR \
    [--seed 42] [--attempts 1] [--vert-num 2000]
```

`--mode mesh` takes an OBJ file with triangles. `--vert-num` is the vertex density that the model is asked for, not a limit. `check.py {lato2-mlx,lato2-cuda}` tests a new installation without weights.

## Output

- `mesh.obj`: the mesh. It is one or more closed, consistently oriented surfaces.
- `result.json`: `seed` (or `null`), `attempts`, `rejected` with the `seed` and `reason` of every failed attempt, the numbers of `vertices` and `faces`, and `patched`, the share of the surface that fills holes.
- `rejected.obj`: the last rejected mesh. Only written if no attempt worked.

Almost every prediction has a few edges with three triangles or a small hole left. `surface.py` repairs them: it takes away the extra triangles and those that connect the inside with the outside, fills the holes, and separates parts that touch in one vertex. If that would make up more than a fifth of the surface, or the result still breaks a rule of the engine, the prediction is rejected. With `--attempts N` the worker then keeps the models and the conditioning, and samples again with the next seed. The exit status is 0 for a closed mesh, 1 if there is none or something failed, and 2 for wrong arguments.

The worker never downloads anything and loads only what the mode needs. BiRefNet is code that comes with its weights. It runs only for an image without transparency of its own.

The stages are `mesh_conditioning` or `background_removal`, `dino_features`, `sparse_structure` (images only), `vertex_flow`, `vertex_decode`, `topology_flow`, `topology_decode`, and `mesh_export`. The ones from `sparse_structure` to `topology_decode` repeat with every attempt. Sampling loops print `=== progress <done>/<total> ===`.

## Files

| Path | Content |
| --- | --- |
| `lato2/pipeline.py`, `samplers.py`, `checkpoints.py`, `backends.py` | The stages, shared by both backends |
| `lato2/image_input.py`, `mesh_input.py` | Cropping, the OBJ reader, the 64³ grid, and the conditioning view, in NumPy |
| `lato2/surface.py` | Predicted edges to triangles, the repair, and the check for closed surfaces |
| `lato2/layers.py`, `sparse_conv.py`, `models/` | The models in PyTorch |
| `lato2/mlx_backend/` | Metal versions of the heavy layers |

## Origin

| Source | Revision | License | Used for |
| --- | --- | --- | --- |
| [LoHhhha/LATO.2](https://github.com/LoHhhha/LATO.2) | `650b48fb1257c83ec1358f0c9f1d95d5cb9c7468` | [MIT](licenses/LATO.2-LICENSE.txt), [sparse modules](licenses/LATO.2-sparse-modules-LICENSE.txt) | Models, samplers, input preparation, and triangulation |
| [microsoft/TRELLIS](https://github.com/microsoft/TRELLIS) | `193e0502b5cb3eb5997ec457d5340e95d09b158e` | [MIT](licenses/TRELLIS-LICENSE.txt) | Sparse structure models, and the base of LATO.2's modules |
| [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | `7764ea0f912e53c92e82eb78a2a1631e92725fc8` | [Apache-2.0](licenses/dinov2-LICENSE.txt) | The ViT-L/14 image encoder |

`mlx_backend/`, `sparse_conv.py`, and the grid and view code in `mesh_input.py` are MeshHarbor's own. The model weights keep their own terms and are not part of this directory.

## What we changed

- Only inference with one object is left. Encoders and other training parts of the checkpoints are skipped by name, and every other key has to match.
- `sparse_conv.py` replaces spconv, `scaled_dot_product_attention` replaces xformers and flash-attn, and torch's own reductions replace torch_scatter. open3d, o-voxel, trimesh, utils3d, and rembg are not needed.
- Both backends build the 64³ grid and the flat-shaded conditioning view on the CPU. The CUDA backend used o-voxel and Open3D before, so its view of a mesh is not the same as earlier.
- All noise comes from one CPU generator, so a seed gives the same start on every machine, and attempt 2 of seed 5 is the same as attempt 1 of seed 6. The results differ from earlier versions with the same seed.
- A sample with NaN, too many cells, or too few vertices is rejected with a reason.

## Metal

`mlx_backend.convert` replaces the linear layers, attention, and dense and sparse convolutions of a loaded model. They take and return PyTorch tensors and compute in FP16. The V-Flow and T-Flow stacks also keep their FP32 residuals on Metal between blocks and reuse the keys and values of the conditioning.

FP16 overflows above 65,504, so the pipeline checks every stage for NaN and infinity.

Each optional kernel is compared with its PyTorch reference on first use, bit for bit. If it differs or Metal rejects it, the job continues on the slower path and the log has one line: `MeshHarbor: <kernel> disabled, using the slower reference path: <reason>`.

**The norm kernels follow the order in which one PyTorch version adds numbers on Arm.** PyTorch 2.15 changed that order, and the kernels made for 2.11 failed their check with it. When `torch` changes in `lato2-mlx.in`, run `tests/test_metal.py`: it fails if a kernel no longer matches.

## Test

```sh
python -B -m unittest discover -s runtimes/lato2/tests
```

The tests need no weights and no network. They compare the sparse convolution with a dense `conv3d`, windowed attention with a masked reference, and the models on Metal with PyTorch on the CPU, and they run the worker in every mode with tiny random models. Without MLX the Metal tests are skipped.

To update the requirements, edit the `.in` file and run the command at the top of the `.txt` file, for `lato2-mlx` with `MACOSX_DEPLOYMENT_TARGET=15.0`: MLX 0.33 needs macOS 15 or later. `lato2-cuda.txt` names the PyTorch index for CUDA 12.8 itself. Install it with `uv pip install --index-strategy unsafe-best-match -r`, because that index also has old versions of other packages.

### With the real model

`lato2-mlx` through the engine on an Apple M3 Pro with 18 GB, seed 42, one attempt each, while the Mac was busy with other work:

| Input | Result | Filled holes | Time |
| --- | --- | --- | --- |
| Photo-like image of a dragon with thin wings | 5,298 triangles | 8.7% | 257 s |
| Upstream's `crocodile.glb` (11,222 triangles), 4,000 asked for | 4,890 triangles with the projected texture | none | 127 s |
| Upstream's `spaceman.glb` (12,366 triangles), 4,000 asked for | Closed mesh, but no result: 94.7% of the texture could be projected, and the engine wants 95% | 0.3% | 126 s |
| A dragon from TRELLIS.2 (95,672 triangles), 4,000 asked for | Closed mesh, but no result: 88.8% of the texture | 6.6% | 79 s |

The engine's limit for the texture is not part of this runtime. It refuses places where two surfaces of the source are too close to tell apart, such as thin wings.

**Not tested: `lato2-cuda` on an NVIDIA GPU.** It has only run on the CPU, with random weights.
