# Source provenance

## MeshHarbor core

`crates/core` and `crates/meshharbor` are the Rust implementation created for this project and are currently distributed under the [Elastic License 2.0](../LICENSE). GLB simplification uses `meshopt` 0.7.0, pinned in `Cargo.lock`, and the upstream meshoptimizer library. Third-party code and assets retain [their own terms](../THIRD-PARTY-NOTICES.md).

## Model runtimes

The runtimes in [`runtimes/`](../runtimes) began as copies of other projects and are maintained here since. Nothing is fetched from those projects. The README of each runtime names the repositories and revisions it was copied from, their licenses, and what was changed; the license texts are in its `licenses/` directory.

| Runtime | Main origin |
| --- | --- |
| [Pixal3D MLX](../runtimes/pixal3d/mlx/README.md#origin) | `syi0808/pixal3d-mlx`, `lyonsno/moge-mlx` |
| [Pixal3D CUDA](../runtimes/pixal3d/cuda/README.md#origin) | `syi0808/pixal3d-cuda`, `microsoft/MoGe` |
| [TRELLIS.2](../runtimes/trellis2/README.md) | `microsoft/TRELLIS.2` and its MLX and Metal ports |
| [TripoSG](../runtimes/triposg/README.md) | `VAST-AI-Research/TripoSG`, `cavi-ai/mlx-agent` |
| [TRELLIS Text](../runtimes/trellis_text/README.md#origin) | `microsoft/TRELLIS`, `amirhossein-razlighi/mlx_diffuser` |
| [LATO.2](../runtimes/lato2/README.md) | `LoHhhha/LATO.2` |
| [GeoSAM2](../runtimes/geosam2/README.md) | `VAST-AI-Research/GeoSAM2`, `eisneim/sam2.1_mlx` |

Up to commit `5937907` the two Pixal3D repositories were kept as unmodified snapshots with an inventory of every file, `docs/pixal3d-source-inventory.json`. Git history has both, for comparing a file with its origin. The only difference is in `docs/runtime-optimization.md` of the MLX snapshot, where two paths on the author's computer were replaced later.

The copies leave out sample images and 3D models, whose rights were not clear, generated records, and code that MeshHarbor does not run. No model weights are in these directories.

## Atlas UV integration

Reviewed `syi0808/glb-mesh-refiner` at `35383ddab8bbe491b98264b42892c42684c7d514`, including `docs/standalone-baker.md` and its texture-baking tests. No experimental `glb-mesh-refiner` implementation is included in MeshHarbor. The separate `crates/atlas-baker` integration uses xatlas at `f700c7790aaa030e794b52ba7791a05c085faf0c` and stb_image/stb_image_write at `4e9b368bfc071e97206ea5c6adba68dd0cbf8897`; it does not copy TinyBVH, the refiner executable, or an extra meshoptimizer source tree. Full xatlas attribution and MIT license, and the full stb dual-license notices, are retained in `crates/xatlas-sys/THIRD_PARTY_NOTICES.md` and their vendored source files.

The integrated atlas operation is intentionally separate from simplification. It currently accepts one static primitive/material with embedded PNG base-color and metallic/roughness textures and rebakes those existing maps from the mesh's prior UVs. It does not project from a high-poly source or handle arbitrary material maps. The current synthetic tests are not a broad visual-quality or real-asset acceptance suite; see [`architecture.md`](architecture.md) and [`licensing-status.md`](licensing-status.md) for limits and dependency status.

## QuadriFlow solver

`crates/quadriflow-sys/vendor` holds the solver source of `hjwdzh/QuadriFlow` at `810b7a0967c35b0dc85b4464e3835e26a756c967` with its LEMON and pcg32 headers, and 266 headers of Eigen 5.0.1. The header set is the union of what the compiler reads for x86_64 and arm64 on Linux, macOS, and Windows. `src/boykov_max_flow.hpp` is a port of the maximum flow algorithm of Boost.Graph 1.92.0, which replaces the Boost headers. The crate's [notices](../crates/quadriflow-sys/THIRD_PARTY_NOTICES.md) have the revisions, checksums, licenses, and every change to an upstream file.
