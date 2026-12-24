# LATO.2 in MeshHarbor

`mesh.retopology_lato2` is opt-in. It does not replace `mesh.simplify` or the QuadriFlow `mesh.retopology` job. It sends a geometry-only OBJ to local [LATO.2 Mesh2Mesh](https://github.com/LoHhhha/LATO.2#inference), validates and orients the predicted triangles, unwraps them with xatlas, and projects the source PBR textures along target normals on the CPU. The job does not use Blender or meshoptimizer. Only a validated, textured GLB is stored as a derived asset. The source is not modified.

## Install A Backend

Open **Studio → Settings → Models → LATO.2** after setting up the shared environment and connecting Hugging Face under **Connections**. Choose **Apple MLX** on Apple Silicon or **NVIDIA CUDA** on Linux x86-64 with an NVIDIA GPU, confirm the install, and track it in Jobs. This uses the same model-install and model-removal flow as the other managed models. The installation checks out pinned upstream code, creates a per-backend Python environment, and fetches local LATO.2, DINOv2, TRELLIS sparse structure, and BiRefNet files. Allow several gigabytes for the weights and extra space for the environment and caches.

- `lato2-cuda` uses the upstream CUDA graphs, spconv, and xFormers attention. Installing the pinned voxelizer requires the CUDA 12.4 toolkit (`nvcc` and a supported host compiler); the pinned Open3D wheel requires glibc 2.31 or newer, and Mesh to Mesh uses EGL for the conditioning view. Only the o-voxel converter is used, not the TRELLIS textured export path.
- `lato2-mlx` uses Metal for linear projections, masked attention, dense 3D convolution, and submanifold sparse convolution. Upstream PyTorch orchestration, 2D preprocessing, and an independent mesh voxelizer and conditioning renderer run on the CPU. It does not require CUDA, MPS, or Blender. This is a hybrid experimental port, not a pure-MLX rewrite or a guarantee of identical results to CUDA.

Both workers run offline for inference. `GET /api/v1/runtime` exposes image readiness and `mesh_to_mesh_ready` for each backend; these are environment/path checks, not model-quality guarantees. The existing operator-provisioned CUDA path (`MESHHARBOR_LATO2_DIR` and `MESHHARBOR_LATO2_PYTHON`) remains a fallback if a standard local CUDA runtime is not ready.

The managed profiles target [LATO.2 source revision `650b48f`](https://github.com/LoHhhha/LATO.2/tree/650b48fb1257c83ec1358f0c9f1d95d5cb9c7468). The pinned BiRefNet model includes Python code that runs in the local worker. Review dependency and checkpoint terms before installation.

### MLX flow execution

Both Image to 3D and Mesh to Mesh run the vertex and topology flows. For the pinned FP32 inference inputs, the worker keeps the expanded feed-forward activations on Metal. The two linear operators already round to FP16 at the MLX boundary. A 128 KiB lookup table covers every FP16 input bit pattern with the worker's own PyTorch FP32 tanh GELU followed by the existing FP16 conversion. This avoids a CPU round trip without introducing another approximation. Other input precisions retain the original feed-forward path.

For the 3,072-channel flow MLPs and the 256-channel connection predictor, one Metal pass adds the bias and looks up the activation. The matrix product still rounds to FP16 **before** adding the bias, as in the previous MLX path. Folding the bias into the matrix multiplication would change that rounding. The worker checks the fused pass against separate MLX addition and lookup on all 65,536 half input patterns with a repeating test bias. If the check fails, the worker keeps the separate operations. The two GELU modes still use distinct tables.

The worker checks each optional Metal kernel described here once, on first use. If the kernel differs from its reference, or MLX cannot compile or dispatch it, the job continues on the slower reference path and the worker log gets one line: `MeshHarbor: <kernel> disabled, using the slower reference path: <reason>`. Look for this line in the job steps when a run is slower than expected. An error after a successful check still fails the job.

At the output of each MLP and attention operation, the optimized flow stacks pass the native MLX matrix product and bias separately to a compiled residual update. It adds the bias in FP16, converts to FP32, applies the gate if present and adds the residual. This avoids writing a separate biased projection for every token. When V-Flow reuses a cached negative cross-attention row, that row is added last in the same pass. The initial check of the negative projection still uses the complete, biased output.

For single-mesh V-Flow self-attention, a Metal kernel prepares the pinned 12 heads of width 64 directly from the FP16 matrix product. It adds the Q/K/V projection bias in FP16 as it reads each head, avoiding a separate pass over all 2,304 channels. Queries and keys then rotate and normalize in FP32; values only need packing after the bias. The worker reuses the [upstream rotary phases](https://github.com/LoHhhha/LATO.2/blob/650b48fb1257c83ec1358f0c9f1d95d5cb9c7468/modules/sparse/attention/modules.py) while the voxel coordinates and frequencies match. Full MLX attention and its token order are unchanged.

Each layer first runs the original PyTorch transforms and checks all three Metal outputs against the FP16 inputs to attention, bit for bit. If the check fails, that layer stays on the host transforms. This guards against platform differences in complex multiplication and norm reduction; it is not a guarantee of CUDA parity.

For a single unpadded mesh, the worker keeps V-Flow's FP32 residuals on Metal across all 12 blocks. A 768-channel LayerNorm kernel follows the Arm PyTorch worker's reduction order, applies either the learned affine parameters or the per-mesh scale and shift in FP32, then rounds once to the existing FP16 projection input. Both gated additions stay in FP32. The worker evaluates each block to bound temporary storage but returns the residual to Torch only at the end of the stack. The sparse coordinates, sampler, and final normalization stay on the host.

During a verified V-Flow stack, the worker temporarily raises MLX's cache limit for unused buffers from 128 to 512 MiB. At 8,358 active voxels a block used about 466 MiB of temporary storage. Reusing those buffers across blocks reduces allocations without running two blocks concurrently. This can retain more memory between allocations; the limit is neither a reservation nor a cap on live tensors. The worker restores the previous limit on exit, including on errors.

On the first eligible input, the worker compares the adaptive and learned normalization outputs (FP16) and a gated residual (FP32) bit for bit with Torch on the first block's feature rows. If the check fails, the stack optimization is off for that model. Unrecognized block layouts, partial batches, training and gradient-enabled calls also retain the separate block loop. In the host path, per-mesh shifts, scales and gates use broadcast views for a single full mesh. Multi-batch inputs retain the packed attention and sparse broadcast implementations.

The [upstream sampler](https://github.com/LoHhhha/LATO.2/blob/650b48fb1257c83ec1358f0c9f1d95d5cb9c7468/models/flow_sampler.py) evaluates both guidance branches at each vertex step. The [first V-Flow block](https://github.com/LoHhhha/LATO.2/blob/650b48fb1257c83ec1358f0c9f1d95d5cb9c7468/modules/sparse/transformer/modulated.py) runs self-attention before either branch sees its conditioning. That layer can reuse its previous output once if the FP16 projection input matches bit for bit and the voxel coordinates and rotary frequencies still match. Later blocks see different features and run self-attention separately. Both branches still run at every step, with full attention over all active voxels.

V-Flow cross-attention recomputes the queries for the positive branch but reuses each layer's keys and values while the conditioning tensor matches a shared FP32 snapshot bit for bit. The negative branch does not evict those entries. Both workflows supply all-zero negative context, so every key and every value is repeated. Each layer runs the full negative projection once and caches one row only if all output rows match exactly. Reuse requires an all-zero context and matching shapes. Neither cache is shared across jobs.

For the Crocodile example with 8,358 active voxels and 1,374 conditioning tokens, the 12 layers' cached keys and values take 48.3 MiB and the shared conditioning snapshot takes 5.4 MiB. The first block holds another 24.5 MiB of FP16 input and output between the two branches, plus the coordinates and frequencies. These are tensor sizes, not a measurement of peak process memory.

The [T-Flow block](https://github.com/LoHhhha/LATO.2/blob/650b48fb1257c83ec1358f0c9f1d95d5cb9c7468/models/topo_flow.py) uses a different order: RMS normalization first, then rotary embedding for self-attention only. Each block checks its Metal self-attention Q/K/V and cross-attention query against the original Torch transforms on first use. Padded or batched inputs use the upstream block.

For one unpadded mesh, T-Flow can keep FP32 residuals on Metal across all 16 blocks. It shares V-Flow's 768-channel LayerNorm kernel, with no scale or shift on the cross-attention query. Every call checks that no vertices are padded and all conditioning tokens are valid. Only then can both attention operations omit their all-true masks. For each new pair of sequence lengths the worker first returns the masked reference result and checks the full Metal stack against its FP32 bits. A failed head or stack check disables this shortcut for the model. Later eligible steps need only one residual readback per stack.

Cross-attention keys and values depend on the conditioning tensor, not the evolving mesh. The worker caches them separately for each block, with one shared snapshot of the conditioning tensor per model. A change in shape or any FP32 bit invalidates all entries. For 512 conditioning tokens and 16 blocks, the cached FP16 keys and values occupy 24 MiB and the FP32 snapshot takes 1.5 MiB. Queries are recomputed every step.

The vertex decoder's 1³ sparse skip projections follow the [spconv 2.3.8 non-int8 fast path](https://github.com/traveller59/spconv/blob/v2.3.8/spconv/pytorch/conv.py#L225-L239). With `FILTER_HWIO=False`, it reads the contiguous checkpoint buffer as an input-by-output matrix without transposing it. Only 3³ kernels use the usual KRSC cross-correlation layout. Earlier MLX workers transposed both, distorting the predicted vertex positions. This correction can change geometry and topology at the same seed in both workflows.

The topology decoder tests every unordered vertex pair. For the pinned FP32 connection predictor, the worker transfers the two endpoint arrays once per chunk and evaluates both endpoint orders on Metal. This head uses a separate lookup table for PyTorch's default GELU, not the flow's tanh approximation. The two scores are still averaged in FP32 before the upstream edge threshold and ring triangulation.

For Mesh to Mesh, the MLX worker builds the 64³ conditioning grid by intersecting the quantized surface with grid edges along all three axes. Each intersection activates the four cells sharing that edge. Previously any overlapping triangle activated a cell, including small triangles wholly inside a cell. This changes the sparse input to both flows, so even a fixed seed can produce different predictions. The CPU implementation batches scanlines and only computes the occupied coordinates used by LATO.2. It does not solve for dual vertices.

The coordinate checks use the [pinned o-voxel intersection routine](https://github.com/microsoft/TRELLIS.2/blob/75fbf0183001ed9876c8dbb35de6b68552ee08bd/o-voxel/src/convert/flexible_dual_grid.cpp) as a reference. On the upstream Crocodile and Spaceman meshes at 64³, the sorted coordinates matched the reference (8,358 and 9,625 active cells respectively). This is not a guarantee of parity for all floating-point grid ties or for the rest of the CUDA pipeline.

The CPU conditioning renderer batches up to 65,536 candidate pixel centers at a time instead of creating a separate grid for each triangle. The nearest face wins, with input order breaking depth ties. The 518×518 RGB views for Crocodile, Spaceman, and Dragon matched the previous MLX renderer byte for byte. This checks the batching change, not visual parity with the [upstream Open3D renderer](https://github.com/LoHhhha/LATO.2/blob/650b48fb1257c83ec1358f0c9f1d95d5cb9c7468/dataset/mesh_render.py); MLX still uses flat shading.

Metal inputs round to FP16, which overflows above 65,504. The worker checks each stage's result for NaN and infinity: background removal, image conditioning, both sparse structure stages, the vertex flow and decoder, the voxel conditioning, and the topology flow and decoder. A failed check ends the job with an error naming the stage, such as `LATO.2 vertex flow produced NaN or infinite values`. Without it, NaN scores would miss the decoder thresholds and drop vertices or edges without a message. Stages are checked once; the topology decoder is checked per 20,000-pair chunk because upstream returns only the accepted edges.

The upstream scripts skip an input they cannot process, for example when too few vertices are generated, and still exit successfully. The MLX worker exits with an error if no `*_pred.obj` was written. The skipped input's reason is in the worker output.

To run the Metal operator checks without loading model weights, use the LATO.2 MLX interpreter from the repository root: `python -B -m unittest discover -s crates/core/src/lato2_mlx -p 'test_*.py'`.

## Mesh To Mesh

In Studio, select a textured GLB, open **Mesh to Mesh**, select **LATO.2**, and run the job. The model appears once; Studio automatically uses a ready backend, preferring MLX on macOS and CUDA on Linux. This is separate from **Optimize** and QuadriFlow **Retopology**. If a prediction fails validation, change **Seed** and run a new job to sample a different mesh without changing the triangle target. Retrying the original job keeps its parameters.

Submit to `POST /api/v1/assets/{asset_id}/retopology-lato2` using the imported GLB asset ID:

```json
{
  "backend_id": "lato2-mlx",
  "target_triangles": 3008,
  "atlas_resolution": 1024,
  "seed": 42
}
```

- `backend_id`: `lato2-cuda`, `lato2-mlx`, or `auto` (default: an available LATO.2 backend). Explicit selection does not fall back.
- `target_triangles`: approximate output face count, at least 4, default 4000. It replaces the former Mesh to Mesh `target_vertices` and `max_triangles` fields. MeshHarbor converts the target using the closed genus-zero estimate `ceil(target_triangles / 2) + 2`, clamped to LATO.2's 200–5000 vertex conditioning range. The actual output can be below or above the target or source face count. The job does not reject or resimplify a prediction just for missing this target.
- `atlas_resolution`: square atlas size, 512, 1024, or 2048; default 1024.
- `seed`: integer from 0 to 4294967295; defaults to 42 as in earlier releases. The same seed is passed to the upstream Mesh2Mesh script and recorded in the output report. Each job makes a single attempt. Changing the seed does not relax validation or guarantee a closed surface.

Poll `GET /api/v1/jobs/{job_id}` for the derived asset and report. The report distinguishes the triangle target, the internal vertex conditioning, and actual output counts, and records the selected backend, topology check, baked maps, direct ray-hit coverage, and counts of ambiguous, locally filled, and unfilled texels. Use `GET /api/v1/jobs/{job_id}/steps` for stage and worker logs. Inference timeouts are five minutes on CUDA and fifteen on MLX. Cancellation during native baking is checked after the bake, before saving.

## Supported Inputs

Use one static opaque indexed triangle primitive and one material with `TEXCOORD_0`, an embedded PNG base-color map, and optionally an embedded PNG metallic/roughness map. Static transform-free parent nodes are allowed. GLBs are limited to 64 MiB, 100,000 vertices, 500,000 faces, and PNG dimensions of 4,096 pixels per axis. Transparency, extra UV sets or vertex attributes, normal/occlusion/emissive maps, and compressed or external textures are not supported. Geometry-only inputs do not enter this route.

The topology checks reject open edges, nonmanifold edges/vertices, inconsistent winding, and degenerate or duplicate faces on the retopologized geometry before vertex splits at UV seams. The bake casts rays in both directions along the target face normal, and retries rejected hits along the interpolated vertex normal where it still points toward the same side. Hits must face the target and lie within 3% of the source bounds diagonal. An opposing intersection near or in front of the selected hit causes that ray to be rejected. The bake needs at least 95% direct-hit coverage before infill. Missed texels can be filled from nearby accepted pixels in the same UV chart, never across charts. If more than 0.5% of occupied texels remain empty, the job fails. Passing does not certify correct-side projection on thin shells, self-intersection freedom, or geometric distance from the source.

If either LATO.2 workflow fails the edge check, the job error reports the predicted triangle count and the number of distinct boundary edges (one incident face) and non-manifold edges (more than two). A mesh rebake that fails the 0.5% limit reports direct hits, total occupied texels, local fills and remaining gaps separately. A worker completing inference does not mean a GLB was saved. MeshHarbor does not patch holes or discard triangles to pass validation.

## Image To 3D

In Studio, open **New model**, select **LATO.2**, and provide a single PNG or JPEG. This mode uses the upstream [Image2Mesh script](https://github.com/LoHhhha/LATO.2/blob/650b48fb1257c83ec1358f0c9f1d95d5cb9c7468/scripts/image_e2e_inference.py) and outputs a geometry-only GLB; no texture or PBR map is synthesized. The job rejects open or nonmanifold predictions.

`POST /api/v1/generation` accepts `input: {"kind": "image", "asset_id": "..."}`, and parameters such as `{"backend_id": "lato2-cuda", "target_vertices": 2000, "seed": 42}`. Use `lato2-mlx` for Apple Silicon. The approximate vertex target is 200–5000. Inference timeouts are ten minutes on CUDA and twenty on MLX. Text and posed multiview input are not supported.

## Crocodile At 3,008 Triangles

On the same 11,222-triangle textured source, conventional Simplify preserved shape better: symmetric surface RMS was 0.119% of the source bounding-box diagonal, versus 0.173% for LATO.2. The 95th-percentile errors were 0.242% and 0.348%, respectively. We sampled 50,000 area-weighted points per direction and measured distance to the closest point on the other triangle surface. Simplify used a 3,008-triangle limit and `max_error=0.02`; the captured LATO.2 prediction used a 1,200-vertex hint and seed 42, and its rebaked result passed the same triangle limit.

After welding coincident positions for the topology analysis (without changing either GLB), both outputs had one component and no boundary edges. Simplify had nine nonmanifold edges, while LATO.2 had none and was watertight. The exported textured GLBs still split vertices at UV seams. Prefer Simplify for shape and UV preservation; use LATO.2 when rebuilding a watertight surface matters more than keeping fine details unchanged. This is one sample, not a global accuracy guarantee.
