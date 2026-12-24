# Pixal3D MLX: managed local setup

This is the first image-generation integration profile for Apple Silicon. MeshHarbor can provision an isolated Python 3.12 environment and, after a separate explicit action, download pinned model checkpoints. Users accept terms, request access, and create tokens on Hugging Face. A token can be connected through local Studio or browser device authorization started by the CLI and is stored in a dedicated local cache. MeshHarbor's project license and Pixal3D source-port MIT notice do not replace model, checkpoint, and dependency terms.

## Prerequisites

- Apple Silicon macOS. This guide covers MLX only; the separate CUDA profile requires Linux x86_64 with NVIDIA.
- Rust/Cargo 1.89+ and native build tools required to build MeshHarbor.
- `curl` for the official uv release download if uv is not already installed. The runtime setup installs pinned uv 0.13.8 into MeshHarbor application data and verifies its SHA-256 before using it. macOS and Linux also need the system `tar` utility; Windows uses PowerShell `Expand-Archive`.
- Build the MeshHarbor executable from the repository with the MLX source tree present. The pinned source snapshot and adapter scripts are embedded into the executable and extracted under `<data-dir>/runtimes/pixal3d-mlx/source`; the original checkout is not needed when running that built binary.
- Around 25 GB of free disk space for the seven Pixal3D checkpoints, gated DINOv3, NAF and the isolated environment. MoGe is skipped for the fixed-camera generation profile.
- Hugging Face account access to the gated DINOv3 repository. The owner must review and accept any required terms and obtain access in Hugging Face before downloading. Enter a raw token only in local Studio's connection form, never in chat or source code.

## Setup and model download

Start the server and configure the CLI with its bearer token; see the [CLI guide](cli.md#control-the-running-engine).

~~~sh
meshharbor engine runtime setup-environment --confirmed
# Wait for setup to finish, then complete device authorization in your browser.
meshharbor engine connections login-start mlx
meshharbor engine connections login-status mlx "$SESSION_ID"
# Review and obtain gated DINOv3 access before approving the download.
meshharbor engine runtime install pixal3d-mlx --confirmed --confirm-gated-access
meshharbor engine runtime status
~~~

The catalog install checks access to the pinned gated DINOv3 checkpoint file with a HEAD request before transferring any weights. It delegates the pinned DINOv3 and Pixal3D transfers to `hf download` using the dedicated Hugging Face cache under `<data-dir>/runtimes/pixal3d-mlx/home`, including cached files from earlier runs. MeshHarbor verifies the Pixal3D hashes and separately fetches and verifies NAF under `<data-dir>/runtimes/pixal3d-mlx/weights`. The isolated token is used for Hugging Face access checks and downloads; MeshHarbor does not expose it to generation jobs. The downloader deliberately skips MoGe because the supported generation profile uses a fixed camera and passes `--no-moge`. After download, MeshHarbor creates a separate CPU-only converter environment with pinned PyTorch, safetensors, NumPy, and packaging versions, converts and verifies NAF, and leaves the MLX inference environment unchanged. If conversion fails after the files arrive, retry the install; it reuses compatible, verified downloads.

When a MeshHarbor update changes the bundled `pyproject.toml` or `uv.lock`, or a setup was interrupted, the backend is not ready until you choose **Install model** again. That updates the Python packages and keeps the downloaded weights. Other changes to the bundled source are applied before the next generation. This check does not apply to a checkout or interpreter that you set with `MESHHARBOR_PIXAL3D_MLX_ROOT` or `MESHHARBOR_PIXAL3D_MLX_PYTHON`.

## Generate

Import a PNG/JPEG using Studio or `meshharbor engine assets import`, then run:

~~~sh
meshharbor engine generation image "$IMAGE_ASSET_ID" --backend pixal3d-mlx
meshharbor engine jobs show "$JOB_ID"
~~~

In **Settings → Environment**, prepare the shared tools, then select **Sign in with browser** under **Connections**. Studio uses an app-managed Hugging Face CLI to complete device authorization without changing the pinned MLX environment. Manual token entry remains available in Studio. Return to **Models** and choose **Install model** on the Pixal3D MLX card to set up the runtime, download the weights, and convert NAF in one job. Use the link in the confirmation dialog to request DINOv3 access if needed. The dialog checks access before you can approve the install. The installer symlinks matching pinned Pixal3D and DINOv3 files from your regular Hugging Face Hub cache. It also uses a cached NAF from the upstream Pixal3D CUDA cache if its SHA-256 matches. Files that cannot be reused are downloaded privately. Use **Recent logs** on the backend card to inspect the setup and transfer output.

Generation uses the fixed reviewed 512 profile, the local pinned Pixal3D/DINOv3/NAF files, Hugging Face offline mode, no background-removal model, and the fan hole filler. The first DINOv3 cache revision must be the pinned revision `ea8dc2863c51be0a264bab82070e3e8836b02d51`. The managed HF cache is dedicated to MeshHarbor and avoids changing/deleting the user's existing HF cache.

The managed worker applies EXIF orientation and composites transparency over black without cropping, running a segmentation model, or changing the source file. Fully transparent references are rejected. The high-resolution token budget is inclusive: empty or over-budget grids fail rather than reducing the fixed 512 resolution. Increase the budget only if memory allows. The memory guideline must exceed the combined model cache (decimal GB), feature cache (MiB) and 128 MiB allocator cache; it is not a hard process limit.

### Flow loading and structure memory

The managed entrypoint loads the four pinned linear flow checkpoints with lazy MLX safetensors reads and bounded conversion batches (32 MiB of converted weights, or one larger tensor). It retains the pinned name mapping and float16 rounding before any float32 upcast. Missing parameters or shape mismatches fail validation. Convolutional decoders keep their original loader. Once the structure latent has been evaluated, the worker releases the structure flow weights before allocating the occupancy decoder. Neither change reduces the step counts or changes the sampling schedule.

To check loader parity without downloading models, run the managed MLX interpreter with `-B -m unittest scripts/test_pixal3d_mlx_flow.py` from the repository root.

### Transformer execution

With **Compile transformer operations** enabled (the default), unquantized FP32 flows can combine per-head query/key normalization and rotary embedding in one Metal kernel. This is limited to the pinned 12 × 128-channel heads and 1–4,096 tokens. Each flow checks the first pair of rotated tensors bit-for-bit against the pinned operators. If the check fails or Metal cannot compile the kernel, that flow uses the original attention path. The attention scores and values still use the original MLX scaled dot-product attention.

For the default structure grid and **Feed-forward chunk size** of 2,048, the engine submits the two FFN chunks asynchronously, then waits at the end of each block. This preserves chunk boundaries and prevents queued activations from accumulating across blocks. Other chunk sizes retain the original FFN schedule. Mixed-precision flows, quantized jobs and `compile_transformer: false` keep the pinned transformer path. No weights, sampling steps or precision choices change.

To reproduce the operator checks and a small paired benchmark on Apple Silicon, use the managed MLX interpreter from the repository root. Neither command loads downloaded weights or calls a model host:

```sh
python -B -m unittest scripts/test_pixal3d_mlx_transformer.py
python -B scripts/benchmark_pixal3d_mlx_transformer.py --pairs 5
```

The benchmark measures one guided sampling step through four full-width blocks with synthetic inputs. It alternates execution order, excludes the warm-up pair, verifies the output bits, and prints timings and activation flags. Check the flags before interpreting the timings. This is not end-to-end generation latency.

### Reusing the sparse structure

The running engine can reuse the sparse structure (SS), then the low-resolution shape (LR), high-resolution shape (HR) and texture latents in order. Select the **same reference asset** and keep the seed and camera fixed. The first changed sampling stage and everything after it run again.

| Change from the previous successful job | Sampling results eligible for reuse |
| --- | --- |
| Seed, camera, structure sampler, structure precision or quantization | None |
| LR steps, shared shape guidance or shape/texture precision | SS |
| HR steps only | SS, LR |
| Texture steps or guidance only | SS, LR, HR |
| Texture output size, target faces, mesh cleanup or no changes | SS, LR, HR, texture |

This is not a GLB cache. The worker still prepares the image, checks projected features, subdivides coordinates, enforces the current token limit, decodes the mesh and texture, and exports a new file. Each latent checksum covers the preceding stage’s checksum, effective sampler, flow checkpoint fingerprint, precision, ordered coordinates, projected inputs and the exact latent bytes. Missing or invalid records fall back to sampling.

The engine retains **one chain** in memory, not a history. The 32³ structure mask occupies 4,128 bytes including its checksum. Each dense row of a sparse latent costs 128 bytes (32 FP32 channels); each of the three latents is capped at 32,768 rows plus a 32-byte checksum. Only consecutive records fitting the request's **Feature cache** (`feature_cache_mb`) budget are exchanged through temporary job staging. Zero bypasses both reading and saving for that request. This engine-side limit is separate from the worker's MLX feature allocations. Cancelled or rejected jobs cannot publish new records. Restarting the engine clears them, and separate `local` CLI invocations cannot share them.

Inspect `metadata.inference` on the output asset for `ss_cache_hit`, `lr_cache_hit`, `hr_cache_hit` and `texture_cache_hit`. To exercise the checks without downloading weights, run `python -B -m unittest scripts/test_pixal3d_mlx_structure.py` in an environment with NumPy.

### Sampling presets

In Studio, select **New model → Pixal3D → Sampling preset**. These shortcuts change only the four step counts and structure precision. Manual edits remain available. Seed, camera settings, output settings and guidance are preserved.

| Preset | SS / LR / HR / texture steps | Structure precision |
| --- | --- | --- |
| Standard (default) | 12 / 12 / 12 / 12 | float32 |
| Quick draft | 8 / 8 / 8 / 8 | float32 |
| Lower memory | 12 / 12 / 12 / 12 | mixed |

Quick draft trades fidelity for fewer sampling steps. Lower memory targets the structure stage, not a hard memory cap. Neither option guarantees identical geometry or textures. The API uses the existing `parameters.tuning` fields `ss_steps`, `lr_steps`, `hr_steps`, `texture_steps`, and `ss_precision`.

### Mesh postprocessing

[Official Pixal3D export](https://github.com/TencentARC/Pixal3D/blob/master/inference.py) uses CUDA O-Voxel remeshing and simplification. The managed MLX path does not implement that CUDA remesher. It reuses the pinned MLX runtime's component filter, simplifier, edge repair, hole filling, and winding correction. The MeshHarbor overlay filters only the original disconnected components, runs simplification before splitting non-manifold edges, and then repairs the result. It does not delete newly separated parts as debris or rerun simplification on split edges. Model sampling, texture baking, and the upstream source snapshot are unchanged.

For the pinned single-primitive, two-texture GLB layout, MeshHarbor omits unused pre-correction buffers and uses the smallest legal index component width. Active vertex attributes, triangle indices, materials and texture bytes are preserved. Unknown layouts and imports are not repacked.

The face target remains soft because final hole filling can add triangles. In a replay of the same 512-profile decoded shoe mesh at a 100,000-face target, the previous order produced 10,824 edge-connected components. The new order produced 7 (126,685 faces), counting coincident vertex positions together to avoid counting seams as disconnected. A separate end-to-end CLI run on the Apple M3 Pro produced the same face and component counts and a GLB with embedded base color and metallic/roughness textures. This verifies one input, not CUDA remeshing parity.

## Runtime source and licensing boundary

- The source-port MIT notice is preserved.
- DINOv3 has a separate agreement and gated checkpoint access. NAF and all other checkpoint/dependency terms remain separate from MeshHarbor's own license.
- This feature does not clear redistribution of model weights, third-party wheels, or commercial usage.
- No model weights or user images are shipped in this repository.
- The embedded code snapshot is not a self-contained Python distribution: setup downloads the pinned uv binary only if needed and fetches dependencies and model files when explicitly requested.
- `engine runtime status` checks local readiness; it does not guarantee memory capacity, dependency health after setup, or successful end-to-end inference.

## Validation status

- On 2026-11-18, CLI and embedded Studio setup both succeeded on an Apple M3 Pro (18 GiB) running macOS 26.2. With no `uv` on PATH and a new data directory, Studio's setup job bootstrapped uv 0.13.8, installed Python 3.12.16 and the locked dependencies, and passed a Metal GPU calculation.
- Disk space did not permit a fresh transfer of all checkpoints. The test reused APFS clones of the pinned Pixal3D and DINOv3 weights in the isolated data directory and an existing authorized Hugging Face login. The managed downloader fetched the omitted Pixal3D and DINOv3 JSON files and the NAF checkpoint over the network. It verified SHA-256 for all seven Pixal3D checkpoints and the NAF file. The interactive sign-in and full clean model download were not tested.
- Fresh NAF conversion originally failed because `safetensors.torch` imports `packaging`, which was not installed in the separate converter environment. After pinning it, both the CLI retry and Studio's **Finish NAF conversion** completed without redownloading model weights.
- Studio imported a transparent 512×512 robot PNG and ran the actual Pixal3D MLX worker offline for **5 min 53 s** (geometry profile 512, texture size 512, seed 42, soft target 20,000 faces). The resulting GLB rendered in Studio with 20,152 triangles, one material, and two nonuniform embedded 512×512 PNG maps (base color and metallic/roughness). The CLI read the same persisted job. The MCP server read that Studio job and exported a GLB byte-identical to Studio's download.
- Studio optimized the generated GLB from 20,152 to 10,021 triangles, switched between Original and Result, and exported both. The Original export matched the generated file byte for byte. The material definitions, bindings, UVs, normals, and embedded textures were unchanged. The simpler GLB grew from 2.36 to 2.42 MiB; a separate CLI `mesh.compress` run reduced the generated GLB to 2.01 MiB and requires a meshopt-capable viewer.
- CLI cleanup and render optimization ran on the same GLB. A follow-up resolved two reproduced failures: seam-aware part separation finds 1,482 components and emits 256 primitives without losing triangles, and standalone `uv.unwrap` rebakes both textures into a 2,080×2,076 atlas after excluding only 99 zero-area faces. Pixal3D generation's own bake is a separate path.
- This verifies one Mac and one input. It is not a claim about visual quality across inputs, full cold installation, CUDA, or delivery of a desktop installer. QuadriFlow retopology is unavailable in the tested build because no approved signed sidecar is published.
