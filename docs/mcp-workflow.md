# MeshHarbor MCP workflow

Run `meshharbor serve` (or the background service), then start the stdio adapter with `meshharbor mcp`. Give the MCP process `MESHHARBOR_API_TOKEN` and, for a nondefault port, `MESHHARBOR_SERVER` (loopback only). Never put credentials in a tool argument. MCP talks to the same REST server and queue as Studio; it does not open another asset store or start its own scheduler.

| Tool | Capability |
| --- | --- |
| `import_engine_asset` | Upload PNG, JPEG, or GLB bytes as `filename` and `bytes_base64`. FBX, OBJ, STL, and zipped OBJ files are converted to GLB with Blender 4.2 or later. Use CLI `engine assets import` for large local files. |
| `engine_assets` | `page`, `show`, `export` exact artifact bytes, and `matte` to [remove the background of an image](rest-api.md#remove-the-background-of-an-image). |
| `engine_models` | `list`, `versions`, `restore` the selected model version. |
| `generate_model` | Generate from typed `input` and backend `parameters`; see [generation inputs](rest-api.md#generation-inputs). |
| `generate_model_variants` | The same with a `count` from 2 to 8, for models with different seeds to choose from. |
| `engine_mesh` | `simplify`, `cleanup`, `voxel_remesh`, `unwrap_uv`, `optimize_rendering`, `optimize_textures`, `compress`, `prepare`, `retopology`, `retopology_lato2`, `preflight`, `compare` to [measure the distance to another version](rest-api.md#compare-two-models), and `repart_views`, `repart_view`, `repart` to [separate a part](rest-api.md#mesh-editing). |
| `engine_generation_queue` | `list` or `swap` adjacent waiting generation jobs. |
| `engine_jobs` | `list`, `show`, `wait`, `steps`, `cancel`, `retry` an existing job. Use `recover_cloud` with a job ID to retrieve an existing paid result without resubmitting. |
| `engine_runtime` | `health`, `status`, `operations`, `jobs`, `setup_environment`, `install`, `remove_model_files`. |
| `engine_connections` | `check_account`, `check_model_access`, `login_start`, `login_status`, `login_cancel`, `disconnect` for the `mlx` or `cuda` account scope. |
| `engine_blender` | `status`, `download_addon`, `send`, `transfer`. |

For grouped tools, pass `{"request":{"action":"…", ...}}`. For instance:

- Optimize a stored mesh: `engine_mesh` with `{"request":{"action":"simplify","asset_id":"asset_…","options":{"target_triangles":4000}}}`.
- Get a stored mesh ready for a website or a game engine in one job: `engine_mesh` with `{"request":{"action":"prepare","asset_id":"asset_…","options":{"preset":"web"}}}`.
- Check what an edit changed: `engine_mesh` with `{"request":{"action":"compare","asset_id":"asset_…","options":{"reference_asset_id":"asset_…"}}}`. It answers directly, without a job.
- Separate a part: queue `repart_views`, wait for it, save a view with `{"request":{"action":"repart_view","asset_id":"asset_…","view":0,"output_path":"/…/exports/view-0.webp"}}`, and look at it. Then call `repart` with `"options":{"view":0,"include":[[512,400]]}`, using pixels of that image. The output path follows the [export rules](#exports-and-blender).
- Remove the background of a stored image first: `engine_assets` with `{"request":{"action":"matte","asset_id":"asset_…","crop":true}}`. The finished job's `result.asset_id` is the image to generate from.
- Generate from a stored image: `generate_model` with `{"input":{"kind":"image","asset_id":"asset_…"},"parameters":{"backend_id":"auto"}}`.
- Wait for either result: `engine_jobs` with `{"request":{"action":"wait","job_id":"job_…"}}`. It returns the finished job, or the running one after at most 50 seconds; call it again to keep waiting. Submit work through the corresponding feature tool, not through Jobs.

For runtime setup, use `engine_runtime` with `setup_environment` and owner confirmation; then use `engine_connections` to start device sign-in. Read the one-time code with `login_status` and ask the owner to complete authorization in their browser. Install through `engine_runtime` with `action: "install"`, a catalog `backend`, `confirmed: true`, and applicable gated-access confirmation. The optional packages of Pixal3D use `package: "camera"`, or `package: "multiview"` on CUDA. For install retries use `confirm_download: true` only with the owner's approval.

### Exports and Blender

Find the output asset through the completed job's `result.asset_id`, then use `engine_assets` `show` to obtain an artifact ID. Use `export` with that `artifact_id` and a new absolute `output_path` inside `MESHHARBOR_EXPORT_DIR`. The default export root is `<MCP --data-dir>/exports`; it can differ from the engine's data directory. Files and symlinks are never overwritten. The limit is 512 MiB, and the resulting path is on the MCP host.

For Blender, the separate `install_blender_addon` tool requires `confirmed: true` from the owner, installs locally, and refuses to change Blender preferences while Blender is running. Alternatively save the add-on with `engine_blender` `download_addon`. After starting the bridge in Blender, use `send` with an `asset_id` and `transfer` with the returned `transfer_id`. The transfer does not overwrite the stored GLB or save the scene.
