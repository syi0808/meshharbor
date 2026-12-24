# Third-party notices

This crate vendors the source of the QuadriFlow solver and only those headers of its dependencies that the solver reaches on Linux, macOS, and Windows (x86_64 and arm64). The build reads nothing outside this crate except the C++ standard library. The license texts and the notices inside the source files are kept.

## QuadriFlow

- Project: [hjwdzh/QuadriFlow](https://github.com/hjwdzh/QuadriFlow)
- Pinned source revision: `810b7a0967c35b0dc85b4464e3835e26a756c967`
- Files: `vendor/quadriflow/src`, without the command line program (`main.cpp`), the unused `post-solver.cpp`, and the CUDA source (`Optimizer.cu`).
- License: `vendor/quadriflow/LICENSE.txt`, copyright 2018 Jingwei Huang, Yichao Zhou, Matthias Niessner, Jonathan Shewchuk and Leonidas Guibas. The upstream README calls it MIT, but the file has BSD-style three-clause terms and a grant for enhancements that are made public.
- Our changes:
  - `flow.hpp` uses `src/boykov_max_flow.hpp` instead of Boost.Graph.
  - `parametrizer.cpp` stops with an error when a target leaves no quads. Eigen's SparseLU does not return for the empty matrix that follows.
  - `dedge.cpp` calls an MSVC intrinsic only with MSVC, not with every Windows compiler, and includes its header.
  - The includes of `Eigen/Dense` and `Eigen/Sparse` name the smaller headers that are used.

## LEMON

- Project: [LEMON 1.3.1](https://lemon.cs.elte.hu/), as included in the QuadriFlow revision above (`3rd/lemon-1.3.1`)
- Files: 20 unmodified headers in `vendor/lemon/lemon`. `src/lemon/config.h` is ours and replaces the generated one.
- License: Boost Software License 1.0, `vendor/lemon/LICENSE`, copyright 2003–2012 Egerváry Jenő Kombinatorikus Optimalizálási Kutatócsoport (EGRES).

## pcg32

- Project: [wjakob/pcg32](https://github.com/wjakob/pcg32), as included in the QuadriFlow revision above (`3rd/pcg32`)
- File: `vendor/pcg32/pcg32/pcg32.h`, unmodified
- License: Apache-2.0, `vendor/pcg32/LICENSE`. By Wenzel Jakob, after the PCG generator by Melissa O'Neill.

## Eigen

- Project: [Eigen 5.0.1](https://gitlab.com/libeigen/eigen), commit `bc3b39870ecb690a623a3f49149a358b95c5781d`
- Source archive: `https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz`, SHA-256 `e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec`
- Files: 266 unmodified headers in `vendor/eigen/Eigen`. They include the vector code for SSE, AVX, AVX-512 and NEON, but not for other processors.
- License: MPL-2.0 (`COPYING.MPL2`), with a few files under BSD-3-Clause (`COPYING.BSD`) and Apache-2.0 (`COPYING.APACHE`), as their headers say. The build defines `EIGEN_MPL2_ONLY`, so that Eigen refuses to compile a part under stricter terms. No LGPL source is included.
- MPL-2.0 asks that recipients of an executable are told where they can get the covered source: it is this directory and the archive above.

## Boost.Graph

- Project: [boostorg/graph](https://github.com/boostorg/graph), Boost 1.92.0, commit `fc5dac2c552f945846449fd123a9b8335d5c063a`
- `src/boykov_max_flow.hpp` is our port of `boost/graph/boykov_kolmogorov_max_flow.hpp` (SHA-256 `bb4a885388c8272c2dc9c98db0e099939be6bc97b297a17bd3f791679ed6853b`), copyright 2006 Stephan Diederich. No Boost header is copied.
- License: Boost Software License 1.0, `src/BOOST-LICENSE_1_0.txt`.

The C ABI wrapper in `src/quad_wrapper.cpp` is new MeshHarbor code. The solver is built without TBB, OpenMP, Gurobi, external SAT solvers, and LEMON's optional solver backends.
