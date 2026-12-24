# MeshHarbor

[![Elastic License 2.0 for first-party code](https://img.shields.io/badge/first--party%20license-ELv2-blue)](LICENSE)
[![Build and Studio smoke](https://github.com/syi0808/meshharbor/actions/workflows/embedded-studio-package-smoke.yml/badge.svg)](https://github.com/syi0808/meshharbor/actions/workflows/embedded-studio-package-smoke.yml)

**A local-first workspace for 3D assets.**

MeshHarbor keeps imported and generated GLBs in the same local inventory. You don't need a generation runtime to work with existing assets.

- **Refine and export GLBs.** Inspect, simplify, clean, or compress meshes, shrink their textures, or prepare them for the web or a game engine in one step. Compare revisions, download them, or send them to an open Blender scene without overwriting the original. Supported textured meshes can get a new UV atlas with a same-mesh rebake. With GeoSAM2 installed, point at a part to [separate it](runtimes/geosam2/README.md) (experimental).
- **Cut out reference images.** Remove the background of a PNG or JPEG with a small bundled model that runs on any CPU, in Studio or [through the CLI, REST API, or MCP](docs/rest-api.md#remove-the-background-of-an-image).
- **Generate with local models.** Studio manages installation for Pixal3D, TRELLIS.2, and TripoSG from images, or TRELLIS Text Large from prompts, on Apple Silicon (MLX) and Linux with NVIDIA (CUDA).
- **Or connect a cloud model.** Use your own Tripo or Meshy API key to generate from an image or prompt without installing a local model. Results are saved in the same local inventory. [Recover missing files](docs/rest-api.md#recover-an-existing-cloud-result) without submitting another paid task.
- **Organize and protect your library.** Rename models, move entire version histories to Trash and restore them from **Inventory → Manage**. Make a [verified backup](docs/cli.md#library-maintenance) before moving to another machine.
- **Work in Studio or automate locally.** Use the browser workbench, CLI, loopback REST API, or stdio MCP through the same Rust engine.

![MeshHarbor Studio with the generation panel open and the Surveyor rover in the 3D viewport](docs/images/studio-workbench.png)

*The Studio generation screen with an imported example GLB.*

**Status:** Early source build. No official installer, binary release, or bundled weights of generation models. Some checkpoints require gated access and have separate usage terms. Generic high-to-low baking is not available. [Quad retopology](docs/retopology-candidate.md) with the built-in QuadriFlow solver is experimental.

## Quick start

Unsigned builds for Windows, macOS, and Linux are available as opt-in [GitHub Actions CI artifacts](docs/embedded-studio-package-smoke.md#download-a-ci-build), not as official releases.

### From source

Install Rust/Cargo 1.89 or later and a C/C++ toolchain. The checkout includes the built Studio client, so you don't need Node.js, pnpm, or a separate frontend build to run it. See the [build and smoke guide](docs/embedded-studio-package-smoke.md) for additional Windows build requirements.

Clone the repository and start the local server:

```sh
git clone https://github.com/syi0808/meshharbor.git
cd meshharbor
cargo run --locked --bin meshharbor -- serve --listen 127.0.0.1:7432
```

Open **http://127.0.0.1:7432**. The server is single-user and loopback-only; do not expose it through a public proxy. If other people have accounts on the computer, add [`--require-auth`](docs/rest-api.md#require-authentication).

- **Open and refine a model:** Select **Inventory → 3D models → Open model**. FBX, OBJ, and STL files are converted to GLB, which needs Blender 4.2 or later. Use **Optimize**, compare **Original** and **Result**, then **Export GLB**.
- **Generate with a local model:** Install a backend in **Settings → Models**. Once ready, open **New model**, provide its input, and click **Generate 3D**. Studio opens the inventory and selects the new card as it goes from queued to completed.
- **Generate with a cloud model:** Connect your API key in **Settings → Connections**, then pick a Tripo or Meshy model under **New model → Generation model**. This sends the chosen input to the provider and uses your account credits.

For the CLI, run `cargo run --locked --bin meshharbor -- --help`.

### Run the native binary in the background

Put the built `meshharbor` binary in a permanent location on `PATH`. On macOS, Linux with systemd, or Windows, run as your own user without elevation:

```sh
meshharbor service install
meshharbor service start
meshharbor service status
```

Studio and the REST API remain available at **http://127.0.0.1:7432** after you close the terminal. See the [CLI guide](docs/cli.md#background-service) for startup at login, Linux boot without login, and logs. To [remove the native installation and its data](docs/cli.md#uninstall-meshharbor), run `meshharbor uninstall` to preview what will be deleted.

### Docker

From the repository root, build and start MeshHarbor:

```sh
docker build -t meshharbor .
docker run --rm --init --network host --name meshharbor -v meshharbor-data:/data meshharbor
```

Open **http://127.0.0.1:7432**. The named volume keeps imported assets, jobs, and settings when the container is removed. Stop the container with `docker stop meshharbor`.

MeshHarbor still listens only on loopback, so use [host networking](https://docs.docker.com/engine/network/drivers/host/) rather than `-p`. On Docker Desktop 4.34 or later, enable **Settings → Resources → Network → Enable host networking**, then apply and restart. Do not expose Studio through a public proxy.

The image includes Studio, the API, and CPU mesh editing. It does not include GPU generation runtimes or model weights; [install a model runtime](docs/model-runtimes.md) on the computer itself for those.

### Send to Blender

1. In Studio, select a model version and click **Send to Blender** below the preview.
2. With Blender 4.2 or newer closed, click **Install locally**. MeshHarbor installs and enables its add-on for the next launch. If Blender is running, MeshHarbor leaves its settings untouched and asks you to quit Blender and retry.
3. Open Blender, press **N** in the 3D Viewport, and choose **MeshHarbor → Start Bridge**. Back in Studio, click **Send to Blender** again to add the model to the open scene without saving or replacing it.

The bridge works locally with both regular and MeshHarbor meshopt-compressed GLBs. The stored GLB stays unchanged, and the bridge packs embedded textures in Blender. You can also install the add-on and send models from the [CLI](docs/cli.md#send-to-blender) or [MCP](docs/mcp-workflow.md#exports-and-blender) without a Studio tab. If automatic installation is unavailable or you're using Docker, follow the [manual add-on installation steps](apps/studio/README.md#send-a-model-to-blender).

## Documentation

| I want to… | Start here |
| --- | --- |
| Use Studio, version history, or job controls | [Studio guide](apps/studio/README.md) |
| Process assets from a terminal | [CLI guide](docs/cli.md) |
| Integrate with the local API or an MCP client | [REST API](docs/rest-api.md) · [Swagger UI on the running server](http://127.0.0.1:7432/docs) · [MCP workflow](docs/mcp-workflow.md) |
| Set up a model that runs on this computer | [Model runtimes](docs/model-runtimes.md) |
| Understand format limits or work on the project | [Architecture](docs/architecture.md) · [Documentation index](docs/README.md) · [Contributing](CONTRIBUTING.md) |

## Contributing

[Issues and benchmarks](https://github.com/syi0808/meshharbor/issues) are welcome. Include the revision, platform, and a minimal shareable fixture when possible. Use the [contribution guide](CONTRIBUTING.md) for development checks and the [security policy](SECURITY.md) for private vulnerability reports.

## License

MeshHarbor's first-party code and documentation are licensed under the [Elastic License 2.0 (ELv2)](LICENSE). Under ELv2, you may run MeshHarbor for yourself or internally at your organization. You may not offer it to third parties as a hosted or managed service that exposes a substantial set of its features, whether free or paid. Examples include a hosted Studio instance and a service exposing the generation API.

ELv2 covers MeshHarbor itself, not the 3D assets you create with it. Check any terms that apply to your inputs and chosen models separately. Vendored code, bundled Studio dependencies, fonts, and model/runtime components retain their own terms; see the [third-party notices](THIRD-PARTY-NOTICES.md) and [licensing status](docs/licensing-status.md) before redistribution.
