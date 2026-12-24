# MeshHarbor Studio

This is the single-screen Studio client for the local MeshHarbor engine. It imports PNG/JPEG/GLB assets and exposes meshoptimizer simplification, conservative cleanup, render-order and texture optimization, KHR_meshopt compression, one-step web and game presets, experimental part separation with GeoSAM2, and experimental QuadriFlow retopology. The [linked development build](../../docs/retopology-candidate.md#linked-development-build) runs it with no separate installation. The default build shows backend status and a disabled install request button. The runtime ignores adjacent executables; a managed sidecar can be resolved only after an in-process verifier accepts its release attestation and the executable hash matches the trusted manifest. The in-process verifier is integrated, but the bundled manifest is empty and no approved sidecar is listed, so install/rollback requests fail closed before downloads or backend-directory writes. A signed macOS candidate passed a local archive rehearsal, not the release download or Studio installer. For the supported textured subset, base-color and metallic/roughness maps are projected only into the triangulated GLB preview; the separate quad OBJ is geometry-only. Image-to-3D jobs depend on the separately configured local MLX/CUDA backends.

## Workspace flow

Studio's workbench has tools on the left, the viewport in the center, and the inventory on the right. Inventory starts on **3D models**, where **Open model** imports GLBs for inspection. FBX, OBJ, STL, and zipped OBJ files are converted to GLB first, which needs Blender 4.2 or later on the engine's machine. Switch to **Images** to import or browse PNG/JPEG files. **New model** opens a separate image-to-3D form whether or not a model is selected. Choose a reference in that form or attach a displayed image via **Use as reference**. **Settings** in the app bar opens a separate management page. A missing or unreachable generation runtime does not block opening, exporting or optimizing local GLBs. Use **Retry runtime status** or **Retry operations** in the affected tool to reload capabilities without resetting your selection. Job history reconnects automatically and can also be refreshed in **Jobs**. If the engine itself stops, the app bar shows **Engine offline** and Studio reconnects when it is running again, or when you choose **Reconnect**. Your selection, comparison and forms are kept.

The 3D viewport works with a mouse, touch or the keyboard. Move focus to it, then use the arrow keys to orbit, Shift with the arrow keys to pan, `+` and `-` to zoom, and Home to fit the model.

The right **Inventory** dock opens on a first desktop visit. Browse the thumbnail grid, search by filename, or expand **Filters** within either tab. Use **Inventory** in the header to reopen it. The icon-only left rail always shows one tool panel, initially **New model**. Optimize, Prepare, Retopology, Cleanup, Voxel Remesh, Separate a part, UV atlas rebake, Render optimization, Textures, and Compression have their own buttons. The header **Jobs** button swaps the right dock from Inventory to job history without covering the preview. Operations that require a GLB stay disabled until one is selected. Use the dividers or arrow keys to resize the panels; Studio remembers panel sizes and the Inventory's visibility. At 760px or less, the tool panel stacks above the preview and either **Inventory** or **Jobs** opens a right drawer.

Job starts and outcomes appear as toasts. If a completed model cannot be opened, choose **Jobs → View result** to fetch it again without repeating the operation. Temporary read errors are retried at most twice. Local jobs and hosted generation each have an independent slot; only jobs that have to wait are marked **Queued**. Open **Jobs** to follow active jobs and browse completed, failed, or stopped records. In **Details**, expand a step to see saved diagnostics, commands, exit status, and available stdout/stderr. Active logs refresh while the dialog is open. Generation output is grouped under the worker command; worker stage changes appear separately in the timeline. Output is limited to the latest 16 KiB per stream before redaction, and jobs created before this feature have no saved execution log. Imports and exports appear while they run, not in persisted history.

Submit multiple generation requests without waiting for the current one to finish. A double-click, or a retry after the response was lost, returns the same job rather than starting another. To generate the same input again, wait about two seconds and submit it once more. Under **Generation queue**, move waiting jobs earlier or later, or remove them. Other operations keep their places in the local engine queue. Running or interrupted jobs cannot be reordered, and Studio never resumes interrupted jobs automatically.

Studio renders thumbnails from embedded GLB materials and texture maps, or from the imported image. It captures visible cards one at a time and caches up to 128 captures in the current browser's local site storage. The cache survives reload on the same origin, never modifies the asset, and is not part of exported files. A missing capture (for example on a browser without WebGL) leaves the asset selectable.

**Generate model** shows ready model names first, without backend suffixes. Choose a reference image next; the preview appears inside the form without replacing the inspected asset. **Model settings** groups the selected runtime's catalog controls into independently collapsible sections. Output and Sampling open by default, and closing a section does not reset its controls. Studio keeps edits separate per runtime. The form, including which images it refers to, survives a page refresh in the same tab; it is kept in that tab's session storage as text and asset IDs. Geometry resolution is fixed at 512 for the managed Pixal3D profiles. Runtime paths, debug-only flags, and options that would fetch unpinned dependencies are not model controls. Once submitted, a generation appears under **Inventory → 3D models → In progress**. Its preview links to Jobs and is replaced by the actual library asset when successful.

Pixal3D on Apple Silicon uses one reference. The NVIDIA profile also supports 4-view (front/right/back/left), 6-view (adds top/bottom), and custom (2–8 images with per-image azimuth, elevation, distance, and FOV). Presets assume a fixed rig and do not estimate calibration. Use **Set up multiview** if the separate pinned weights are not installed. Studio only starts that transfer after you approve it. Generation itself stays offline.

Mesh tools target the selected GLB. Use **Material**, **Solid**, or **Wireframe** to inspect the model and **Fit view** to restore its framing. When opening a result of **Separate a part** or of the retired connected-part operation, **Parts** uses a different color for each output part. Click a part in the preview or choose it from the dropdown to dim the others, then toggle **Isolate** to hide them completely. Click empty space or choose **All parts** to clear the selection. Dragging still orbits the model. When small fragments share an output primitive, they appear together as **Grouped fragments**. These controls do not modify the GLB.

Opening **Quad retopology (experimental)** checks the selected GLB automatically. QuadriFlow chooses the mesh density by default; enable **Set target quads** to request an approximate output count instead. Changing the model or target rechecks the input. The check does not run the solver or queue a job; **Run** also requires an available QuadriFlow backend.

If the input check finds duplicate faces, **Run Cleanup first** creates a cleaned version without simplifying the mesh and checks that version in the same panel. It removes reversed duplicates only when the surrounding faces establish which winding to keep; ambiguous or separately indexed overlaps may still need manual repair. Retopology has no fixed time limit and can be stopped from the job controls.

**Voxel Remesh** is a separate tool for rebuilding a damaged triangle surface rather than removing individual faces. Set the grid resolution in its panel (16–160, default 96), or use **Run Voxel Remesh** in the Retopology panel to rebuild and recheck at the default resolution. The new version is geometry only; UVs, materials, and textures stay on the source. Thin details may change. Voxel Remesh does not require QuadriFlow and saves no result if the rebuilt mesh fails topology validation.

**Separate a part (experimental)** cuts one part from the rest of the model, for example a door or a wheel. It needs GeoSAM2 from **Settings → Models → Repart** and Blender 4.2 or later. **Render views** draws the model from 12 sides once. **Choose a part** then shows those views: pick the one that shows the part best and click on it. If too much comes along, switch to **Leave out** and click on places that belong to the rest. With the keyboard, move the crosshair with the arrow keys and press Enter. The points stay with the model, so you can go back to **Original** and refine them after a result. The cut stays open, and hidden surfaces are not filled.

Operation failures appear as toasts. Open **Notifications** in the header to review the last 50 toasts since opening or reloading Studio, even after they close. Use **Details** on a failed job to see its saved error in a dialog. Hover, focus, or tap a **?** icon for extra information.

Each imported or generated model has one Inventory card. Select a queued or running generation card to open its result automatically when it is ready. This works even if the job finishes outside the latest 20 history entries. If you pick another model first, Studio keeps that selection. Edits such as Cleanup and Optimize create numbered versions under the card. Use **Version history** below the preview to inspect an older version temporarily or **Restore** it as current without deleting later versions. Editing the current version advances the card; editing a historical version records a branch and leaves the current card unchanged until you restore that branch. Use **Original** and **Result** to compare the job input and output at the same angle, and **Export GLB** to download the version being viewed.

Animated GLBs can be previewed and exported unchanged. Import a static GLB for mesh edits.

**Prepare** gets a model ready to ship in one job: it cleans up faces, reduces triangles, shrinks textures, reorders triangles, and drops unused data, then saves a single version. The **Web** preset also compresses the GLB. The **Game engine** preset keeps it readable by any importer and adds lower-detail files, which **Detail levels** below the preview downloads. **Textures** runs only the texture step, also on animated models, with WebP, KTX2, or the original format as output. Blender cannot open KTX2 textures, so send an earlier version instead.

Compression and the Web preset create a delivery version, not a new editable source. To keep editing, open **Version history** and view a version from before compression, or import an uncompressed GLB.

Inventory search matches literal text without distinguishing uppercase and lowercase (`école` matches `École`, not `Ecole`). In **Inventory → Filters**, enable **Show all mesh versions** to search and browse individual mesh assets by their own filenames. **Find by ID** opens a specific asset or downloads the exact bytes of a stored artifact. Imported images can also be downloaded from their preview.

In **Manage library**, Trash identifies a model that still needs a reference image. Restore that image before emptying Trash, or also trash all models using it. This includes secondary views for posed generation. See [library maintenance](../../docs/cli.md#library-maintenance) for preview and backup commands.

### Send a model to Blender

1. Select the model version you want to transfer and click **Send to Blender** below the preview.
2. Choose one installation method for Blender 4.2+. With Blender closed, click **Install locally** to install and enable MeshHarbor Bridge for the next launch. If Blender is running, quit it and retry. If automatic installation fails, or MeshHarbor runs inside Docker, use **Download add-on** instead and select the downloaded `meshharbor_bridge.py` in Blender's **Edit → Preferences → Add-ons → Install from Disk**.
3. Open Blender. If you installed the add-on manually, enable **MeshHarbor Bridge** in Blender's Add-ons preferences. In the 3D Viewport, press **N**, open the **MeshHarbor** tab, and click **Start Bridge**.
4. In Studio, click **Send to Blender** again. The add-on imports the selected version into the open scene and packs embedded textures. It does not save or replace the scene.

**Install locally** checks the system PATH and common installation locations on macOS, Windows, and Linux. It stages the activation using a copy of the existing preferences and does not update the live preferences while Blender is running. The bridge accepts one Blender instance at a time and connects to the MeshHarbor server address from installation; reinstall or download again if its listen address changes. Everything runs on loopback without a Blender account or cloud service.

MeshHarbor's meshopt-compressed GLBs are decoded specifically for Blender transfer; stored versions and **Export GLB** downloads stay unchanged. Transfer files must be self-contained, and the GLB sent to Blender cannot exceed 512 MiB after decoding.

### Workspace review

[The workspace reference review](../../docs/studio-workspace-layout.md) records the measured Meshy and Tripo layouts, feature entry points, and differences in the MeshHarbor responsive design.

The first-visit audit found an icon-only closed library, a centered empty prompt with no preview of the product's work, and setup discoverable only after loading an image. The redesign uses a compact labeled dock, a mesh study made from triangular geometry, and one contextual primary action. It borrows the review method from [unslop by Damir Sokolovsky](https://github.com/heydamir/unslop), not sample UI or artwork.

## UI primitives

Studio uses the official components generated by the shadcn CLI for [preset `bdyyHLKaG`](https://ui.shadcn.com/create?preset=bdyyHLKaG). The registry style is `radix-mira` in `components.json`, with components under `src/components/ui`. The workbench composes Sidebar with keyboard-accessible Resizable panels and uses Sheet drawers on narrow screens. Long inspector forms and operation reports use ScrollArea; generation actions stay outside the scrolling form. Reference and Settings surfaces use Card, Jobs and download history share Item rows, Inventory search uses Input Group, and the viewport mode selector uses Toggle Group. Model removal and local disconnect use Alert Dialog and restore focus when dismissed. Sonner follows Studio's saved theme. Tailwind 4 compiles the styles into the local Vite bundle. `src/index.css` contains the preset theme with MeshHarbor's mint accent, and Inter, Noto Sans, and Phosphor are bundled locally; see [third-party notices](THIRD-PARTY-NOTICES.md).

Use the registry components and their existing variants and sizes. Use utilities on workspace containers for layout rather than overriding component padding, gaps, or height. The shared Button keeps its color transitions but does not move when pressed. The local Slider forwards the accessible label to its single thumb; Progress forwards its numeric value to Radix.

Drag an image from the Inventory onto the single reference or a specific multiview slot to reuse it without uploading again. On touch devices, select the image and use **Use as reference**. The **Original** and **Result** tabs switch the preview; **Export GLB** is below it.

Models opened from Jobs while in Trash are preview/export only. Use **Inventory → Manage library → Restore** to allow editing and restoring versions again. A finished job in the Jobs list also unlocks the workbench if the individual status endpoint is unavailable.

Use **Stop job** in Jobs to cancel queued or running jobs. A running mesh job stops at its next safe checkpoint; a running generation or managed runtime command stops its worker. Once saving starts, the asset cannot be cancelled. Runtime caches and partial downloads stay available for retries.

## Local development

1. Start the Rust API in one terminal:

   ```sh
   cargo run --bin meshharbor -- serve --listen 127.0.0.1:7432
   ```

2. Use Node.js 24 and the pnpm version pinned in `package.json`. In `apps/studio`, install the locked dependencies and start the dev server:

   ```sh
   pnpm install --frozen-lockfile --ignore-scripts
   pnpm dev
   ```

3. Open `http://127.0.0.1:5173`. Studio connects to the local engine automatically. It asks for an API token only if the engine was started with [`--require-auth`](../../docs/rest-api.md#require-authentication). The Vite development server accepts API proxy requests only from that exact local Studio origin and forwards the dashboard marker, and the token if there is one, to the Rust loopback API.

By default, dashboard API calls use an explicit non-simple header plus an exact same-origin check, not a bearer token. Safe reads may use browser Fetch Metadata when a same-origin browser omits `Origin`; tokenless dashboard writes require an exact `Origin`. The dev server enforces that browser boundary and rejects cross-origin preflights and untrusted Host headers before proxying. For REST compatibility, a valid bearer-authenticated non-browser client may omit `Origin` on writes; when a bearer request does include `Origin`, it must match the loopback `Host`, so cross-origin requests remain rejected. Production and development HTML responses set `frame-ancestors 'none'` in `Content-Security-Policy` and `X-Frame-Options: DENY` to prevent clickjacking. In production the policy also limits Studio to its own scripts, styles and API, so do not add inline scripts or remote resources.

With `--require-auth`, Studio also sends `Authorization: Bearer <token>` on every request except `/health`. It checks a token on a real request before saving it, keeps it in local storage, which other loopback ports cannot read, and drops it when the engine answers 401. It never puts the token in a URL, a cookie, a log or a notification.

The marker is not a secret or local-process authentication: another process running as the same OS user can forge browser headers and is within this single-user local trust boundary. These checks are for hostile websites, cross-origin forms, and other local web origins. They do not defend against malicious code already running as the user. Non-dashboard clients can continue using the bearer token. The Rust API and Vite server must remain bound to loopback.

## Settings

Settings has its own URLs and keeps the workbench selection and preview intact. Use **Workbench** to return. Sections appear in a side navigation on desktop and across the top on narrow screens.

- At service startup, the library and CPU tools are available while MeshHarbor checks the environment in the background. Settings shows the pending check until it finishes. MeshHarbor detects compatible uv and Python 3.10/3.12 once and links them into its own downloads directory. It does not download anything at startup. Use **Environment → Set up environment** to download only the missing tools and prepare private Hugging Face account tools. Model cards stay disabled until the shared environment is ready.
- **Models → 3D Generation** lists generation models, supported inputs, and Apple MLX and NVIDIA CUDA profiles. **Install model** installs the backend and weights in one job after confirmation, including NAF conversion for Pixal3D MLX. The extra CUDA multiview weights remain optional.
- **Models → Repart** lists GeoSAM2 for guided mesh separation. **Install model** installs the selected backend and its shared 616 MB checkpoint in one job, reusing existing verified files. [**Separate a part**](../../runtimes/geosam2/README.md) in the workbench uses them.
- Both model sections show **Recent logs** for supported backends with job history and can copy full downloaded **Model file locations**, one per line. **Delete model files** removes managed weights (and their private download caches, where applicable) without deleting the environment, credentials, shared Hugging Face cache, or Studio assets.
- **Connections** shows **Forget token** if the engine requires an API token, which signs this browser out. It also manages the Hugging Face sign-in used by all Hugging Face model downloads, including public weights. **Sign in with browser** shows a one-time authorization code using the shared account tool. **Check sign-in** verifies the account, not model access. **Use an access token instead** remains available. **Disconnect locally** clears the local credentials without revoking the remote token.
- **Connections → Cloud generation** also accepts your own Tripo or Meshy API key. Once connected, select the cloud model under **New model** to generate from one image or a text prompt without local model setup. Only that input is sent to the provider, which uses your account credits. Finished models appear in the local inventory alongside local and imported assets. See [cloud generation](../../docs/rest-api.md#cloud-generation) for job and credential behavior.
- **Preferences** switches between Dark and Light themes. The choice is saved on the current browser origin, and the setting works even when the engine is offline.

Set up **Environment**, sign in through **Connections**, then choose **Install model** under **Models**. Pixal3D and TRELLIS.2 also require verified DINOv3 access; use **Recheck access** after a change on Hugging Face. The server refreshes saved connection status in the background and rechecks the account before an install. During a confirmed install, managed models symlink matching pinned files from your Hugging Face Hub cache and download only files that cannot be reused. MeshHarbor owns the links and private downloads, not the shared cache originals or manually provisioned weights. If a shared cache file is evicted, confirm installation again to repair the missing file. Generation never installs dependencies or downloads models.

## Build

You do not need to build the client to use Studio from a checkout. Rebuild it only when changing the frontend:

```sh
pnpm build
```

Vite writes the production assets and their manifest to `apps/studio/dist`. Commit the regenerated bundle alongside frontend changes. The Rust build script embeds the checked-in bundle, and `meshharbor serve` serves it at `/` on its loopback listener. Rebuild the Rust binary to embed newly rebuilt client assets.

When changing bundled dependencies, update the [Studio notices](THIRD-PARTY-NOTICES.md) and [third-party license texts](THIRD-PARTY-LICENSES.txt) for the resulting bundle.

Run `pnpm run test:security` to exercise the Vite middleware's anti-framing headers, exact local-origin guard, and rejection of originless writes/cross-origin preflights/POSTs/untrusted Hosts.

The preview uses Three.js and the browser's WebGL implementation. No remote fonts, images, or model-viewer scripts are loaded by the Studio page.

## Browser regression

From the repository root, build the binary with the checked-in bundle and install the browser test tools:

```sh
cargo build --locked --package meshharbor --bin meshharbor
cd apps/studio
pnpm install --frozen-lockfile --ignore-scripts
pnpm exec playwright install --only-shell chromium
pnpm run test:e2e
```

If testing local UI edits, rebuild the client before building the binary. On Linux, add `--with-deps` to the Chromium install command if system libraries are missing. Set `MESHHARBOR_BINARY` to test a different embedded build. The test starts and stops a loopback engine with a temporary data directory; no model setup or account is needed.

Headless Chromium imports a generated two-material GLB via the file picker, runs **Optimize**, switches between **Original** and **Result**, and downloads both. It checks that both material views render the same four color patches and that the result wireframe shows the simplified mesh. The original download must match the input byte for byte, and the result must have fewer triangles with identical material bindings, UVs, normals, and embedded base-color and metallic/roughness PNG bytes. A separate test runs **UV atlas rebake** with a supported single-material GLB and checks that both new maps decode. Browser checks cover the Mira dimensions, icon rail, panel resizing and persistence, long filenames at narrow widths, and a narrow-screen setup flow with a mocked runtime job. Further specs cover engine loss and recovery, sign-in, repeated generation requests, drafts after a refresh, keyboard control of the viewport, and the release of WebGL contexts. They do not fetch packages or weights or cover cross-browser visual QA.

Assertions wait 5 seconds locally and 15 seconds with `CI=1`. Software WebGL can need the longer limit on a busy computer.

The **Compression** regression verifies that the Studio result and the reimported download render the same four texture patches as the source. The download must be smaller and require `KHR_meshopt_compression`. Similar checks cover WebP and KTX2 textures and the **Prepare** tool with its detail levels.

### Local GLB regression benchmark

After installing the browser test tools above, run from the repository root with local, static, indexed GLBs. Example fixtures: [Avocado](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Avocado) and [Damaged Helmet](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/DamagedHelmet) from Khronos glTF Sample Assets. The runner does not fetch or redistribute models. It creates temporary libraries, leaving the source files and normal inventory untouched.

```sh
cargo build --release --locked --bin meshharbor
node apps/studio/e2e/benchmark-mesh.mjs /path/to/Avocado.glb /path/to/DamagedHelmet.glb
node apps/studio/e2e/benchmark-mesh.mjs --operation mesh.cleanup /path/to/Avocado.glb
```

Each JSON line includes the input SHA-256, triangle and byte counts, operation report, wall time (CLI startup, processing, save and export, excluding import and preview) and peak CLI RSS in bytes where supported by macOS or GNU `/usr/bin/time`. Compare runs on the same machine with the same input hash. Timings are diagnostic, not pass/fail thresholds.

The check compares vertex streams including UVs, embedded images, material bindings and triangle counts. It also compares a single fitted material view in Chromium/SwiftShader: a pixel counts as changed if any RGB channel differs by more than 18. A change across at least 3% of the viewport fails the smoke test. This does not certify surface accuracy, hidden faces or model inference quality.

### QuadriFlow release acceptance

This test must run against a binary built with the **reviewed, signed production manifest** for the host, without `bundled-quadriflow`. It uses a fresh data directory, checks that installation is available but not yet active, then clicks **Install QuadriFlow** using the normal public release downloader. It checks native retopology on geometry-only and UV-seamed textured fixtures, the exported GLB and geometry-only quad OBJ, and a byte-identical original export. It does not substitute a runner, an unsigned package, or a local manifest.

After rebuilding the embedded binary as in the browser regression instructions, run the following from `apps/studio`, substituting the actual approved release tag:

```sh
MESHHARBOR_QUADRIFLOW_RELEASE_TAG=quadriflow-vX.Y.Z pnpm run test:e2e:quadriflow-release
```

The test fails at the installer status gate when the bundled manifest has no approved release for the host. It is not part of `pnpm run test:e2e`. For evidence requirements and the separate local rehearsal, see [the packaging notes](../../docs/quadriflow-sidecar-packaging.md).

## Persisted job history

Studio loads active jobs and up to 20 recent finished records on connection. Open a completed record to show its derived asset in the preview. On restart the engine marks interrupted jobs as failed without resuming them. **Retry job** for local work starts a new attempt with the original inputs and settings, keeping the old record and logs. Text prompts are not stored and must be entered again. After force-killing the engine, verify any orphaned runtime process has exited before retrying.

## Operation limits

- **Optimize mesh** treats the triangle limit as a hard maximum across all primitives. If it cannot reach that count while keeping primitive boundaries and respecting the error tolerance, no result is saved. Increase the limit or loosen the error tolerance and try again.
- Under **Shape protection**, enter an exact geometric error tolerance from 0 to 1. UV atlas rebake exposes the atlas resolution (64–4096) and chart padding (0–64). Render optimization exposes the overdraw threshold (1.0–1.5).
- **Cleanup** removes repeated-index, exact zero-area, and same-winding duplicate faces, then reduces redundant triangles where a conservative error tolerance allows it. No target count is required. The report separates the two kinds of reduction.
- **UV atlas rebake** (`uv.unwrap`) accepts one supported static mesh/primitive/material with existing float UVs and embedded PNG base-color and metallic/roughness maps with linear filtering and repeat wrapping. It creates a new atlas from the existing UVs and reports any zero-area faces omitted from the result. This is not a high-to-low projection or generic texture bake; unsupported maps and layouts are rejected.
- **Render optimization** reorders opaque and alpha-masked triangles to improve vertex reuse and reduce overdraw, without changing the triangle count. Blended triangles retain their order. Reported cache misses are estimates, not a speed benchmark.
- Connected-part splitting has been retired. Saved assets and job reports are still accessible, but new runs and retries are not supported.
- `mesh.retopology` is available in the opt-in linked development build. The default build requires a verified managed sidecar; adjacent executables are ignored. It accepts a closed, static triangle GLB; supported textured inputs require existing float UVs, optional normals, and embedded PNG base-color and metallic/roughness maps. A nearest-surface projection is bounded by source-relative distance, normal orientation, coverage, and opposing-shell ambiguity checks. Only those maps are rebaked into the triangulated GLB preview. The separate OBJ artifact retains editable quad faces but has no UVs or appearance. Unsupported attributes/maps fail closed, and the operation does not certify texture quality, self-intersection freedom, or a measured surface-error tolerance.
- The remaining mesh operations create derived assets and leave source files unchanged. Their accepted GLB layouts and size/count limits are enforced by the Rust engine, not by the UI.

The Studio bundle and local browser workflow can be tested without a model runtime; actual 3D rendering and image-to-3D generation require a suitable WebGL and MLX/CUDA environment, respectively. The Studio sources and local bundle are not a desktop installer.


### Library and cloud recovery

Select an item in **Inventory → Manage** to rename a model or move it (all versions together) or a reference image to Trash. Shared files count once. **Restore** brings an item back. See [library maintenance](../../docs/cli.md#library-maintenance) for portable snapshots. **Empty Trash** permanently deletes all trashed items after a confirmation.

Cloud generation shows an offline estimate based on [Tripo](https://developers.tripo3d.ai/en/pricing) and [Meshy](https://docs.meshy.ai/en/api/pricing) list prices checked 2026-12-12, not a quote. Settings and conversion can affect the cost. Unknown rates are not treated as free. Local and cloud queue positions are independent.

If the extra format fails, the primary model remains available. In **Jobs → Details**, copy a remote task ID or conversion ID. **Retry download** is also available after a successful job with a provider task ID. It verifies stored files, retrieves missing ones only if their original content is available, and leaves damaged files untouched. It checks an existing task only: it never re-submits a prompt or starts a conversion. If the ID is missing check the provider dashboard first. Use **Convert & export** on the saved model when a provider download has expired.
