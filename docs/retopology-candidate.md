# Experimental quad retopology

`mesh.retopology` rebuilds a closed triangle mesh as quads with [QuadriFlow](https://github.com/hjwdzh/QuadriFlow). The solver is part of every MeshHarbor build. There is nothing to install or download, and no model data leaves the machine.

A completed job stores two outputs together, in one database transaction:

- A triangle-only GLB preview for viewing. GLB has no quad primitive.
- The exact OBJ from the solver as a `quad_topology` artifact, which keeps the editable quad faces.

REST artifact downloads and the Studio download control retrieve the OBJ. Connected CLI and MCP export its exact bytes with `engine assets export` or `engine_assets` `export` and the artifact ID. MCP exports stay inside the configured export directory, and neither client overwrites an existing file. The offline `local process-mesh` command writes the OBJ with `--quad-output`.

## How the solver runs

`crates/quadriflow-sys` compiles the pinned C++ source and its headers from this repository; the build reads no other checkout or system library. MeshHarbor starts its own executable in a private worker mode for each job, so that a crash or a stop in native code does not take down the engine. The worker:

- gets a bounded request with positions and triangles over stdin, never the source GLB, its textures or an OBJ from a user, and validates the geometry again before it enters C++;
- runs with an empty environment in a private temporary directory, and its log output is discarded;
- uses a fixed random seed and never calls an external SAT solver.

There is no fixed time limit; stopping the job terminates the worker. This is process isolation, not an OS sandbox, and it sets no hard memory or CPU quota.

## Accepted input

The operation accepts one embedded-buffer GLB containing one closed, static, indexed TRIANGLES primitive. Geometry-only input uses POSITION-only float32 data. The optional textured path additionally requires float32 TEXCOORD_0, optional NORMAL, one PBR material, and embedded PNG base-color and metallic/roughness maps. The textured path allows up to 32 scene nodes only when they form one untransformed parent chain ending at the sole mesh leaf. It rejects other scene hierarchies, animation/skinning, morph targets, extensions, extra meshes or primitives, node transforms, tangents, vertex colors, external images, unsupported material maps, and other attributes. The source asset is never changed.

The geometry must be closed, consistently oriented, and edge- and vertex-manifold, without duplicate or degenerate faces. **Run Cleanup first** in Studio repairs unambiguous same-index duplicates on a derived version without simplifying, then checks the input again.

If an otherwise supported textured GLB fails validation, coincident boundary vertices (such as vertices split at an attribute seam) may be rejoined in the solver geometry only. Matching coordinates must be exactly equal; no tolerance, movement, or face removal is applied, and the result must pass the same full validator. The bake still reads the original UVs and textures, and `input_vertices` reports the original GLB vertex count. Geometry-only input is not changed by this fallback.

Current limits are 64 MiB input GLB, 100,000 input vertices, 200,000 input triangles, 64 MiB output OBJ, 250,000 output vertices, and 500,000 output quads. QuadriFlow chooses the mesh density by default. An explicit target of 4–50,000 quads is approximate; preflight and job reports use `"requested_quads": null` for automatic density. A target far too low for the shape can leave no quads, and the job then fails.

## Output checks

The output parser enforces UTF-8 and byte/record/count bounds, finite positions in a broad source-bounds envelope, four distinct in-range vertices per triangulable quad, duplicate-face rejection, nonzero face area, closed and consistently oriented edge manifoldness, and connected vertex links. A result that fails is not saved.

For supported textured input, MeshHarbor creates a fresh xatlas UV layout for the retopologized geometry and projects the original base-color/metallic-roughness maps through a BVH nearest-surface query. It fails closed if the distance cap is exceeded (2% of the source bounds diagonal), the source-facing-normal dot falls below 0.25, opposing near-equal surfaces make projection ambiguous, or coverage falls below 99.5%. The target atlas is capped at 16 million texels and input images are capped at 16 million pixels. Only those two maps appear in the preview; the OBJ has no UVs or appearance.

These checks do **not** certify self-intersection freedom, a Hausdorff/surface-error tolerance, thin-feature retention, or visual texture quality. The UI and operation report say so; inspect the result before production use.

## Check an asset without running the solver

In Studio, select a mesh and open **Retopology** to run the check.
From the CLI after importing the GLB, run `meshharbor local retopology-preflight <asset-id>`, or `meshharbor engine mesh preflight <asset-id>` with a running engine; add `--target-quads 1500` to check a custom target.
REST clients can POST `{}` for automatic density or `{"target_quads":1500}` for a custom target to
`/api/v1/assets/<asset-id>/retopology-preflight` under the normal local API authorization.
MCP clients use the `preflight` action of `engine_mesh`.
The response checks source eligibility only: it does not create a job or asset, run the solver,
or guarantee valid results or projected appearance. If the server is already
processing another job, retry the check after the operation ends.

For inputs with open boundaries, overlapping faces, or non-manifold edges, Studio's separate **Run Voxel Remesh** action can rebuild a geometry-only surface and recheck the new version in the same panel. It uses meshoptimizer, does not launch QuadriFlow or transfer textures, and saves no derived asset if the rebuilt geometry fails validation.

## Tests

`cargo test --package meshharbor --test retopology_e2e` runs the real solver on a cube and on a textured cube with a UV seam. CI runs it on Linux, macOS, and Windows. No broader set of real models has been checked.

## Upstream and licensing

[The crate notices](../crates/quadriflow-sys/THIRD_PARTY_NOTICES.md) record the revisions, checksums, licenses, and our changes for QuadriFlow, LEMON, pcg32, Eigen, and the algorithm ported from Boost.Graph. Distribute them with any executable. Eigen is built with `EIGEN_MPL2_ONLY`, and the solver without TBB, OpenMP, Gurobi, or external SAT solvers.
