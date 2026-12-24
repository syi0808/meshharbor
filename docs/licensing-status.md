# Licensing and dependency status

The first-party code and documentation in this version of MeshHarbor are licensed under the [Elastic License 2.0](../LICENSE), a source-available license. That license does not cover third-party material; see the [notice index](../THIRD-PARTY-NOTICES.md). This audit records known terms and open questions. It is not a redistribution or commercial-use approval for the complete repository, model runtimes, or a future release.

## Rust application dependencies

The current `Cargo.lock` resolves the Rust workspace dependency graph. A `cargo metadata --locked --format-version=1` inventory found no third-party package missing both `license` and `license_file` metadata in the default resolution. Most packages state MIT, Apache-2.0, or both. Some require selection or preservation of additional terms: `foldhash` is Zlib; `matchit` is MIT AND BSD-3-Clause; `ryu` allows Apache-2.0 OR BSL-1.0; `r-efi` offers MIT, Apache-2.0, or LGPL-2.1-or-later. Metadata is not a review of the license texts or the target-specific dependency closure. A complete release SBOM, binary notices, and legal review are pending.

The mesh simplifier uses `meshopt` 0.7.0 (`MIT OR Apache-2.0`), which wraps/builds upstream meshoptimizer (`MIT`). The dependency graph is in `Cargo.lock`; it includes no model weights.

Background removal runs with `rten` 0.24.0 (`MIT OR Apache-2.0`, pure Rust) and its companion crates of the same version and license. Its model, `u2netp.onnx`, is the only one in this repository and in the executable. The U-2-Net authors publish the weights with their Apache-2.0 repository, and the ONNX file comes from a release of the MIT-licensed `rembg` project. [Its provenance record](../crates/core/models/u2netp/README.md) has the checksums and the comparison with the authors' file. The authors name the public DUTS-TR dataset as training data and state no terms for its images. Binary distributions must include both license texts.

Texture optimization decodes and encodes with `image` 0.25.10 (`MIT OR Apache-2.0`, PNG, JPEG, and WebP features only). `libwebp-sys` 0.14.5 (`MIT`) compiles its vendored libwebp (`BSD-3-Clause` plus a patent grant). `basis-universal` 0.3.1 and `basis-universal-sys` 0.3.1 (`MIT OR Apache-2.0`) compile a vendored Basis Universal encoder (`Apache-2.0`). Binary distributions must include the notices of both C/C++ libraries.

The REST event stream uses `futures-util` 0.3.34 (`MIT OR Apache-2.0`), which Axum already depends on.

## Model runtimes

Every MeshHarbor executable contains the Python source in [`runtimes/`](../runtimes), with its license texts. It also contains the small [background removal model](../crates/core/models/u2netp/README.md) (Apache-2.0), but no other model weights, no credentials and no Python packages. Each runtime's README lists the origin and license of its parts. Most are MIT, Apache-2.0 or CC0. These need attention:

- **DINOv3.** Both Pixal3D runtimes and TRELLIS.2 have code derived from it. It comes under Meta's [DINOv3 License](../runtimes/pixal3d/mlx/licenses/DINOv3-LICENSE.md), which is not an open source license and has to accompany the code and its derivatives, also inside an executable. Access to the weights is a separate agreement.
- **TripoSG.** Its code and weights are MIT, and the transformer has parts of Hugging Face Diffusers under Apache-2.0. Before December 2026, the project itself named the Tencent Hunyuan community license for those parts and [has corrected that](https://github.com/VAST-AI-Research/TripoSG/pull/77). Its optional FlashVDM decoder does have a Tencent license, which excludes the European Union, the United Kingdom and South Korea. [The runtime](../runtimes/triposg/README.md) does not contain that decoder.
- **MoGe-2 on MLX.** Its port says MIT in `pyproject.toml` and its README, but has no license file.
- **NAF.** The code is Apache-2.0. Whether its release checkpoint may be used commercially [is not settled](https://github.com/valeoai/NAF/issues/13).

Two dependencies of the original projects were replaced because of their terms: `nvdiffrast`, whose license allows only non-commercial use, and CGAL, which is GPL-3.0-or-later or commercial.

Weights come with the terms of their publishers, which a user accepts by downloading them. The packages that an installation adds are listed at fixed versions in each runtime's `requirements/`; their licenses have not been reviewed one by one.

## Atlas UV integration

MeshHarbor vendors xatlas at `f700c7790aaa030e794b52ba7791a05c085faf0c` and stb_image/stb_image_write at `4e9b368bfc071e97206ea5c6adba68dd0cbf8897` for the bounded atlas baker. xatlas is MIT; its LICENSE and upstream embedded Thekla/NVIDIA attribution blocks are retained. stb has public-domain-or-MIT terms; the full alternatives and attribution are preserved in the headers, and the integration uses the MIT option. See the [native source notices](../crates/xatlas-sys/THIRD_PARTY_NOTICES.md). No source from the experimental `glb-mesh-refiner` implementation, TinyBVH, or a second meshoptimizer copy is included. Re-audit the target-specific native build before release. Current atlas tests are synthetic and do not establish broad visual or real-asset quality. See [source provenance](source-provenance.md).

## QuadriFlow solver

Every MeshHarbor executable contains the QuadriFlow solver, which `crates/quadriflow-sys` compiles from vendored source. Its [notices](../crates/quadriflow-sys/THIRD_PARTY_NOTICES.md) record revisions, checksums, and changes. The parts have these terms:

- QuadriFlow at `810b7a0967c35b0dc85b4464e3835e26a756c967`: `LICENSE.txt` has BSD-style three-clause terms plus an additional grant for publicly available enhancements, despite the README's MIT description.
- Eigen 5.0.1 headers: MPL-2.0, with a few BSD-3-Clause and Apache-2.0 files. `EIGEN_MPL2_ONLY` is defined, and Eigen's LGPL parts are neither included nor used. Recipients of an executable must be told where to get the MPL-2.0 source.
- LEMON 1.3.1 headers and the maximum flow algorithm ported from Boost.Graph: Boost Software License 1.0.
- pcg32: Apache-2.0.

The build uses no TBB, OpenMP, Gurobi, external SAT solver, or optional LEMON backend. The CI packages and the container image carry these license texts. This inventory is not a legal review of a release.

## Before redistribution

Use the [release checklist](releasing.md) to distinguish review of the source checkout from the obligations for a particular executable, installer, or optional runtime.

