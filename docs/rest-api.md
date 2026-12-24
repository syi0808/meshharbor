# MeshHarbor REST API

## Start the server

Start the [built executable](../README.md#quick-start) on loopback (non-loopback binds are rejected):

```sh
meshharbor serve --listen 127.0.0.1:7432
```

Open [Swagger UI](http://127.0.0.1:7432/docs) to browse the API, or download the [OpenAPI JSON](http://127.0.0.1:7432/openapi.json). Both are served locally and work offline without a token. To try a protected GET in Swagger UI, enter the API token under **Authorize**. Use a REST client for write requests.

Check the server with `curl http://127.0.0.1:7432/api/v1/health`. The health endpoint needs no token. For non-Studio clients, send `Authorization: Bearer <token>` on other API calls. When `MESHHARBOR_API_TOKEN` is unset, the engine generates a temporary token and prints it to stderr. A configured token must not be empty or whitespace-only, and its value is not written to logs.

The built-in Studio connects without a token using a dashboard marker and exact same-origin browser provenance. Tokenless writes need an exact same-origin `Origin`; safe reads may use browser `Sec-Fetch-Site: same-origin` when no `Origin` is supplied. Non-browser bearer clients can omit `Origin`, but a supplied origin must still match the loopback host. Cross-origin requests are rejected even with a bearer token. The HTTP endpoints for entering a raw Hugging Face token, managing cloud API keys, and installing Blender locally remain Studio-only. CLI and MCP have a browser device flow and their own local Blender installer.

Do not expose the server through a public proxy. These browser-origin checks are not authentication: any program on the computer, including one run by another OS account, can send the same headers. See the [security policy](../SECURITY.md) for the local trust boundary.

### Require authentication

Turn this on if other people have accounts on the computer:

```sh
meshharbor serve --require-auth
```

You can set `MESHHARBOR_REQUIRE_AUTH=true` instead. For the background service, use `meshharbor service install --require-auth`.

- Every call except `/health` then needs the API token, including calls from Studio. Studio asks for the token once and keeps it in that browser. `/health` reports `"auth_required": true`.
- Unless you set `MESHHARBOR_API_TOKEN`, the server creates a token and keeps it across restarts in `access/api-token` in the data directory. Only your account can read the file. The startup message shows its path, not the token. To replace the token, stop the server, delete the file, and start again. A token you set yourself must have at least 16 characters.
- Studio-only operations need both the token and a same-origin Studio request.
- The Blender add-on uses its own key, which MeshHarbor writes into the add-on when you install or download it. An add-on from an earlier version has no key, so install it again. Do not share your copy of the add-on.

This does not identify the server to you. If MeshHarbor is stopped and another account's program listens on its port, that program receives the token or key when you open Studio, start the Blender bridge, or run a command. If that may have happened, delete both files in `access/`, restart the server, and install the add-on again.

For the CLI and MCP, pass the token as before:

```sh
export MESHHARBOR_API_TOKEN="$(cat "<data directory>/access/api-token")"
```

## Endpoints

Paths in the tables are relative to `/api/v1`. Submit new work through its feature endpoint. An asynchronous submission returns `202 Accepted` and a job record; follow that record through `GET /jobs/{job_id}`. There is no `POST /jobs`. On both library lists, `q` matches a literal substring after Unicode lowercasing, not accent folding or wildcard expansion.

| Feature | Endpoints |
| --- | --- |
| Library | `POST /assets?filename=scene.glb` uploads raw file bytes; [other model formats](#importing-other-model-formats) are converted to GLB. `GET /assets` pages saved images and individual GLB versions using optional `limit`, `cursor`, `q`, `kind`, and `derived` filters. `GET /assets/{asset_id}` reads a saved version. `GET /artifacts/{artifact_id}` downloads exact bytes. Its `ETag` is the file's SHA-256; send it back in `If-None-Match` to get `304 Not Modified` instead of the same bytes again. |
| 3D models | `GET /models` pages one current asset per model using optional `limit`, `cursor`, `q`, and `generated` filters. `GET /models/{model_id}/versions` lists versions and the current ID. `PUT /models/{model_id}/current` selects a saved version with `{"asset_id":"..."}`. |
| Organization | `GET /library` reports unique artifact bytes, reclaimable Trash bytes and up to 50 trashed items (pass `cursor` for more). `PUT /library/{asset_id}` accepts `{"action":"rename","name":"Desk"}`, `{"action":"trash"}` or `{"action":"restore"}`; returns the updated asset. A rename changes only the model label. Trash hides the whole model including branches, or one reference image, without invalidating direct IDs. A trashed image may include `required_by`, the name of a retained model using it as an input view. `POST /library/empty-trash` permanently deletes the items in Trash. Send `{"confirmed":true,"trash_count":3}` after the owner agreed to delete the items shown; it returns `removed_files`, or `409` if Trash holds another number of items by then, a job is unfinished, or a kept model needs a trashed image. MCP does not offer it. Verified snapshots use the [local CLI](cli.md#library-maintenance). |
| Format export | `POST /assets/{asset_id}/exports` returns a file for an existing model version without changing it. |
| Generation | `POST /generation` accepts tagged image or text input. Read or reorder waiting generation jobs at `/generation/queue`. |
| Jobs | `GET /jobs`, `GET /jobs/{job_id}`, `GET /jobs/{job_id}/steps`, `POST /jobs/{job_id}/cancel`, and `POST /jobs/{job_id}/retry` manage existing records only. |
| Runtime | `GET /runtime` lists the installed environment and model catalog. `POST /runtime/environment/setup` prepares shared Python, uv, and account tools. `POST /runtime/{backend}/install` installs a catalog backend or an optional package. `GET /runtime/{backend}/jobs` returns the six newest provisioning jobs; `DELETE /runtime/{backend}/model-files` removes managed files. |
| Blender | `GET /blender` checks the connection; `GET /blender/addon` downloads the add-on. `POST /blender/send` accepts `{"asset_id":"..."}` and returns a transfer ID for `GET /blender/send/{id}`. `POST /blender/install` is Studio-only and requires Blender to be closed. Native companion routes are not public API. |

`GET /library` also reports `pending_deletions`, the number of unreferenced file cleanup records from a prior purge. Emptying Trash again retries them.

Asset and model pages return `{items,next_cursor}` newest-first. Model filters and cursors are based on the original model record. Version pages accept `limit` and `before` (a version number).

### Importing other model formats

`POST /assets` stores PNG, JPEG, and GLB files unchanged. It converts a file whose name ends in `.fbx` (binary), `.obj`, `.stl`, or `.zip` to GLB with Blender 4.2 or later on the engine's machine, and answers when the model is saved, which can take up to two minutes. A ZIP must hold one OBJ, with its MTL and textures at the paths they are referenced by; a bare OBJ has no textures. Textures outside the upload are never read: only images embedded in an FBX or packed in the ZIP are kept. STL files have no units and are read as millimeters. The saved asset is named after the upload with a `.glb` extension, and its `metadata.imported_from` holds the original `format`, `filename`, and `byte_size`. The original file is not stored. A file Blender cannot read returns `400`, a missing Blender `422`, and a second conversion at the same time `409`.

### Export a saved model in another format

In Studio, open a model version and choose **Convert & export**. The equivalent API call is `POST /assets/{asset_id}/exports` with `{"format":"fbx"}` (or `glb`, `gltf`, `obj`, `stl`, `usdz`, `3mf`). The response is a binary attachment with its filename in `Content-Disposition`. A matching stored file is returned unchanged, and GLB can be converted to a self-contained glTF without Blender. Other unstored formats use Blender 4.2 or later on the machine running the engine, in a temporary background process without the bridge add-on. This does not contact a cloud generation provider, charge credits, or modify the model or its version history. OBJ conversions are packaged with their materials and textures; STL and 3MF conversions export geometry only and use millimeter dimensions.

Runtime setup, installation, and model-file removal require `confirmed: true`. A base install sets up the selected backend and weights in one job. Pixal3D and TRELLIS.2 also require DINOv3 access and `confirm_gated_access: true`. Backends advertise extra packages in `optional_packages`. For the additional Pixal3D CUDA weights use `{"confirmed":true,"package":"multiview"}` on the same install endpoint. Installation requires the shared environment and saved Hugging Face credentials, which are verified before provisioning. Matching pinned files are reused from the user's HF cache; removing managed files leaves that cache untouched. Installing GeoSAM2 makes [`mesh.repart`](#mesh-editing) available.

## Remove the background of an image

`POST /assets/{asset_id}/matte` with `{}` or `{"crop":true}` queues an `image.matte` job for a stored PNG or JPEG. It saves the picture as a new PNG asset in which everything but the subject is transparent, with `source_asset_id` pointing to the unchanged original. `crop` also trims it to the subject, with a margin of 5%. Use the new asset like any other image, for example to [generate a model](#generation-inputs).

A small model bundled with the engine finds the subject, on the CPU and without a network connection, in one to two seconds on a recent laptop (a debug build needs about half a minute). The job can run while a local generation is busy. The model looks for the most prominent object, so a plain background and one clear object work best. In a busy scene it can keep or lose parts; check the result before you generate from it.

The finished job's `result` has the `asset_id` and a `report`:

| Field | Meaning |
| --- | --- |
| `already_transparent` | `true` if at least 1% of the picture was transparent already. Nothing is saved then, and `asset_id` is the original image. |
| `width`, `height` | Size of the resulting picture in pixels. Without `crop`, it is the size of the original. |
| `subject_share` | Share of the original picture that the subject covers, from 0 to 1. |
| `cropped_to` | With `crop`: `left`, `top`, `width`, and `height` of the kept part, in pixels of the original as it is displayed. |
| `reduced` | `true` if the picture was made smaller because its PNG would exceed the 16 MiB limit for images. |

The job fails with an explanation, and saves nothing, if no subject was found or if the subject fills the whole picture. A JPEG that a camera marked as rotated is turned upright. Other metadata, such as the place of a photo, is not copied.

While you keep the new image, the original cannot be deleted permanently from Trash.

## Mesh editing

Send JSON directly to the chosen `POST /assets/{asset_id}/…` endpoint. Successful submissions return a job ID. `retopology-preflight` and [`compare`](#compare-two-models) return a report directly; they do not queue a job.

| Suffix | JSON body |
| --- | --- |
| `simplify` | `{"target_triangles":4000,"max_error":0.02}` |
| `cleanup` | `{}` or `{"for_retopology":true}` |
| `voxel-remesh` | `{}` or `{"resolution":96}` |
| `unwrap-uv` | `{}` or `{"resolution":1024,"padding":8}` |
| `optimize-rendering` | `{}` or `{"overdraw_threshold":1.05}` |
| `compress` | `{}` |
| `optimize-textures` | `{}` or `{"max_size":2048,"format":"webp","quality":85}`; `format` is `webp`, `ktx2`, or `original` |
| `prepare` | `{"preset":"web"}` or `{"preset":"game"}`, optionally with `target_triangles`, `max_error`, `texture_size`, `texture_format`, and `lods` (0–4) |
| `retopology`, `retopology-preflight` | `{}` for automatic density, or `{"target_quads":1000}` |
| `compare` | `{"reference_asset_id":"asset_…"}`, optionally with `samples` |
| `repart-views` | No body. Renders the 12 views in which a part is selected |
| `repart` | `{"view":0,"include":[[512,400]]}`, optionally with `exclude` and `backend_id` |
| `retopology-lato2` | `{}` or `{"backend_id":"lato2-mlx","target_triangles":4000,"atlas_resolution":1024,"seed":42}` |

The retired connected-part split has no submit or retry API. Its saved assets and jobs are still readable.

### Compare two models

`POST /assets/{asset_id}/compare` with `{"reference_asset_id":"asset_…"}` measures how far the surface of one stored model is from another, such as a simplified version from its source. The two may also be unrelated, but nothing is aligned first: a model that was moved or scaled is far away. The request changes nothing and answers when it is done, for models of 500,000 triangles after about half a second. Only one comparison runs at a time, and one that takes longer than a minute is stopped with `422`.

Each surface is sampled evenly by area at `samples` points (1,000–1,000,000, default 100,000), and every sample measures the exact distance to the nearest triangle of the other surface. The same request always uses the same points.

| Field | Meaning |
| --- | --- |
| `chamfer` | Symmetric Chamfer distance: the average of the two mean distances. |
| `hausdorff.max`, `hausdorff.p95` | Symmetric Hausdorff distance: the larger of the two directions. `p95` leaves out the farthest 5% of the samples. |
| `model_to_reference`, `reference_to_model` | `mean`, `p95`, and `max` of each direction. The first is large where the model has something extra, the second where it lacks something. |
| `f_score` | `score`, `precision` (share of the model near the reference), and `recall` (share of the reference near the model), from 0 to 1. Near means within `threshold`, 1% of the reference's bounding-box diagonal. |
| `normal_agreement` | How parallel the surfaces are at matching points, from 0 to 1, whichever side they face. |
| `flipped_normals` | Share of matching points that face opposite sides. A high value means that one model is inside out. |
| `model`, `reference` | `triangles`, `area`, bounding box as `min` and `max`, and its `diagonal`. |

Every distance has a `value` in model units and a `relative` share of the reference's diagonal. Node transforms, several meshes and primitives, and meshopt compression are supported, with up to 2,000,000 triangles per model. Models with skins, morph targets, GPU instancing, Draco compression, or triangle strips return `422`.

## Model versions

A mesh derived from another mesh is an immutable version of the same model. A GLB import or the result of 3D generation starts a new model. A new edit advances the current version only if it was based on the current version; an edit from an older version creates a branch without replacing the current one. Restoring changes the current pointer, not any stored file. Trashed models remain readable and exportable, but editing, renaming or changing the current version returns HTTP 409 until the model is restored from Trash. If a model moves to Trash during an edit, the new version is not published. Existing data is grouped by its recorded source lineage on first open; the latest saved version becomes current. The existing asset endpoints, CLI, MCP, and job results still address individual assets.

## Generation inputs

Use `POST /api/v1/generation` with a tagged input:

```json
{
  "input": { "kind": "image", "asset_id": "asset_example" },
  "parameters": { "backend_id": "pixal3d-mlx" }
}
```

To retry safely after a lost response, send an `Idempotency-Key` header of 1–128 visible ASCII characters, such as a UUID. A repeated request with the same key and body returns the original job instead of starting, and paying for, another one. The same key with a different body returns HTTP 409. The server remembers the 256 newest keys until it restarts. After a restart, check `GET /jobs` before you repeat a cloud request.

To choose from several results, use `POST /api/v1/generation/variants` with the same `input` and `parameters` and a `count` from 2 to 8. It returns an array of jobs, one for each model, with seeds in steps of 100 from the given one. The jobs share `parameters.batch_id`, also after a retry, and run one after another. Only local backends accept this.

`GET /api/v1/runtime` exposes each backend's `generation.input_modes`, `parameters`, `view_modes`, and `max_views`. Pick a ready backend and a supported input mode. For TRELLIS Text Large, send `input: { "kind": "text", "prompt": "..." }` and set `parameters.backend_id` to `trellis-text-mlx` or `trellis-text-cuda`. The prompt must be nonblank, at most 4,096 UTF-8 bytes, and contain no NUL characters. With `auto`, image input selects platform Pixal3D and text selects platform TRELLIS Text. A backend that is not installed or does not support the input mode returns HTTP 422 without creating a job.

Keep base fields such as `seed` at the top level of job parameters and put catalog fields marked `tuning: true` under `parameters.tuning`. For a ready multiview backend, send `parameters.view_input` with `mode` (`four`, `six`, or `custom`) and an ordered `references` array. Each entry contains an imported image's `asset_id`; the first must match `input.asset_id`. Presets use front/right/back/left order (then top/bottom for six). Custom entries each add a `camera` object with `azimuth_degrees`, `elevation_degrees`, `distance`, and `fov_degrees`. No client filesystem paths are accepted. This needs the backend's optional package `multiview`, which `installed_packages` lists once it is there.

With Pixal3D, `"tuning": {"camera_mode": "auto"}` estimates the field of view of the image instead of assuming the default. It needs the optional package `camera` and cannot be combined with `fov_degrees`.

The [LATO.2](../runtimes/lato2/README.md) backends accept one image with `backend_id: "lato2-cuda"` or `"lato2-mlx"` and an optional approximate `target_vertices` (200–5000, default 2000). The worker repairs small defects of a sample. If that does not give a closed surface, it tries the next seeds, up to `tuning.attempts` in total (1–8, default 3); `result.seed` is the one that worked. They output a geometry-only GLB and do not accept text, multiview, or a texture-size override. Install either profile through the same confirmed model-install endpoint as other catalog models.

### Cloud generation

Connect your key in **Studio → Settings → Connections**. The engine verifies it with the provider's balance endpoint before saving it in the local data directory. The API never returns the key. Keep that directory private. Disconnecting removes the saved key, not remote tasks or stored models.

`GET /api/v1/runtime` lists `cloud_models` with each model's `backend_id`, provider model ID (`model`), `input_modes`, supported `output_formats`, and connection status. Connect each provider once to enable all its models.

| Provider | MeshHarbor backend IDs |
| --- | --- |
| [Tripo v3](https://developers.tripo3d.com/en/docs/models-and-versions) | `tripo-h35` ([H3.5 public preview](https://developers.tripo3d.ai/en/docs/h35-model)), `tripo-h31`, `tripo-h30`, `tripo-p2`, `tripo-p1` |
| [Meshy v2](https://docs.meshy.ai/en/api/v2/models) | `meshy-75`, `meshy-71`, `meshy-6-lite`, `meshy-t25`, `meshy-t2`, and two legacy models with [retirement dates](https://docs.meshy.ai/en/api/deprecations): `meshy-7` (Image to 3D only, until December 31, 2026) and `meshy-6` (until January 28, 2027) |

Send one stored PNG/JPEG or a text prompt, as listed in the model's `input_modes`. Cloud settings go under `parameters.tuning` using the provider's option names. For example, `"parameters": {"backend_id":"meshy-t25","tuning":{"target_polycount":12000,"should_texture":false}}` requests an untextured Smart Topology mesh. Local top-level tuning fields and multiview do not apply.

Each cloud model's `parameters.image` or `parameters.text` describes the supported settings in dependency order. A `requires` map lists the accepted values of controlling fields, and `variants` can change choices, bounds, or defaults as those fields change. Omit optional values to keep the provider's defaults. The engine rejects unknown options, unsupported combinations, and invalid values before creating a paid task. The bundled [Tripo](../registry/models/tripo.json) and [Meshy](../registry/models/meshy.json) catalogs supply both Studio and the engine's validation.

Choose a listed `parameters.tuning.output_format`, such as `"fbx"`. Omit it for GLB as before. [Meshy](https://docs.meshy.ai/en/api/v2/image-to-3d) returns the requested FBX, OBJ, STL, USDZ, or 3MF alongside a GLB for the viewport and mesh tools. Textured OBJ is downloaded as one ZIP containing the OBJ, MTL, and texture maps. [Tripo](https://developers.tripo3d.ai/en/docs/models-convert) provides those formats and glTF via a separate conversion task, which may use additional credits; Studio keeps the actual file type delivered (for example, a binary GLB returned by glTF conversion). With `output_format: "fbx"` and `quad: true` on Tripo H3.1, H3.0, or P2, the native quad FBX is the primary asset: Studio previews and exports it without triangulating the stored file. GLB-only mesh tools do not apply to native FBX assets.

`result.asset_id` still identifies one workspace model. The validated primary model is saved before any extra conversion or download. A failed secondary export leaves a successful job with `result.export_warning` and a usable GLB. If you stop a job after the primary save, `parameters.cloud_asset_id` still points at that model. A model can therefore be present even if a job was interrupted. Download the selected alternate result from the asset's `cloud_export` artifact using `GET /api/v1/artifacts/{artifact_id}`, or use the corresponding Export button in Studio. The format is recorded in the job result and asset metadata; Tripo conversion jobs also retain `cloud_conversion_task_id`. Separate texture reference uploads and optional low-poly or provider preview results are not part of this flow.

Text limits are 1,024 characters for Tripo and 800 for Meshy. No local model, Python environment, or Hugging Face account is needed. The selected input is sent to the provider using your account credits; `auto` never selects a cloud model.

The provider, remote task ID, and non-text settings are stored in the local job. Prompts, negative prompts, and texture prompts are not saved in job records. Stopping a running cloud job stops MeshHarbor from waiting; it does not cancel the provider task or guarantee a refund. Interrupted cloud tasks are not automatically resumed or resubmitted. Check the provider's dashboard before starting a new paid job if the outcome is unclear.

### Recover an existing cloud result

Use **Retry download** in Jobs, `meshharbor engine jobs recover-cloud <job_id>`, MCP `engine_jobs` action `recover_cloud`, or `POST /api/v1/jobs/{job_id}/recover-cloud` (no body). A finished cloud job with a recorded remote ID and a connected provider is required. The response is a new job (202) with `parameters.recovery_of`. It checks the existing task and retrieves missing files only, reusing the same model. Existing files must pass size and SHA-256 checks. Missing files with saved hashes must match the original bytes; corrupt files are not overwritten. A failed primary check fails the job, while an unavailable extra export produces an `export_warning`. It never submits a generation or paid conversion, including after an ambiguous failure. If a Tripo conversion ID is unavailable or the provider no longer has the output, use **Convert & export** on a saved GLB. Recovery is explicit, not automatic on startup.

## Job history and execution

Mesh edits require a static, uncompressed GLB; `optimize-textures` also accepts animated and skinned models. Images and known compressed, animated, skinned or morph-target GLBs are rejected before queueing (400), as are out-of-range parameters and impossible triangle limits identifiable from stored metadata. Older assets without these flags and constraints requiring geometry inspection are still checked during execution. Choose an earlier compatible version or import a static, uncompressed GLB.

Pixal3D MLX and CUDA reserve three additional seed values for later stages. The maximum seed is 2^64 − 4. The fixed single-image CUDA camera accepts 1–150 degrees; posed camera rules are separate. Local generation workers have a two-hour per-command deadline (override with a positive integer `MESHHARBOR_GENERATION_TIMEOUT_SECS` on the engine). This does not change hosted polling or runtime installation.

Generated GLBs must contain usable triangle geometry. The engine checks node references and the selected scene when present, rejects wholly degenerate dense triangle meshes, and checks embedded PNG/JPEG container structure (up to 8192² pixels per texture). This is not a full glTF validator. Importing user files has separate rules.

When available, generated Pixal3D asset metadata includes `inference.stages_ms`, plus MLX peak bytes, step counts, cache counters and HR token count, or CUDA peak allocated and reserved bytes. These are worker measurements, not total machine usage. Stage names differ between backends. Raw reports are not retained. Use job timestamps to distinguish queue time from execution.

Within MLX `sparse_structure`, `ss_load_ms` (flow setup), `ss_sample_ms` (sampling) and `ss_decode_ms` (decoder setup through occupancy) are sub-timings, not additional stages. For a [reused MLX structure](../runtimes/pixal3d/mlx/docs/behavior.md#reusing-the-sparse-structure), `ss_cache_hit` is true and these three sub-timings are absent. `stages_ms.sparse_structure` still measures feature extraction and lookup.

MLX also reports `lr_cache_hit`, `hr_cache_hit` and `texture_cache_hit` for [sampling reuse](../runtimes/pixal3d/mlx/docs/behavior.md#reusing-the-sparse-structure) in the same engine. A hit skips that flow's model load and sampling, not the entire stage. For example, changing only `tuning.texture_steps` can reuse both shape latents; changing only `texture_size` can also reuse the texture latent. Token limits and output settings still apply.

The optional MLX inference flags `ss_fused_qk`, `lr_fused_qk`, `hr_fused_qk` and `texture_fused_qk` indicate which flows used the [checked Metal query/key path](../runtimes/pixal3d/mlx/docs/behavior.md#transformer-execution). `ss_paired_ffn` indicates paired feed-forward scheduling. Execution flags are absent for flows skipped on a cache hit.

Job submissions return `202 Accepted` with `state: "running"` and `started_at` set if the engine can start them immediately. Per engine, one local inference may run alongside one small CPU edit (cleanup, simplification, render optimization or compression of a static GLB up to 64 MiB, 200,000 triangles and 32 primitives). Edits stay ordered. Heavy operations, runtime work and inputs with unknown size or counts require both local slots. A waiting exclusive operation cannot be bypassed by new edits. Hosted generation and recovery share three independent slots, filled in queue order. A slow remote task does not reserve local compute. Only work that waits for the engine slot starts in `queued`.

`GET /api/v1/jobs/{job_id}/steps` returns state changes and execution stages in order. Output older than 30 days is [removed by default](cli.md#job-history), which leaves `stdout` and `stderr` empty and `truncated` set. Each entry contains `id`, `state`, `stage`, `at`, `message`, and `commands`. Each command entry contains its argument vector (`argv`), an explicit working directory (`cwd`) when set, timestamps, an `outcome` when available, and the available `stdout`/`stderr` tails. Logs are limited to the most recent 16 KiB per stream before redaction; `truncated` indicates earlier output was dropped. Environment variables, stdin, and sign-in traffic are not recorded. The response is not cached or embedded in the job list. Jobs predating this feature can have no recorded steps. Logs can still contain local paths and other diagnostic information; review them before sharing.

`GET /api/v1/jobs/{job_id}?wait_seconds=30` answers as soon as the job finishes, or with its current state after that time (at most 30 seconds). Repeat the request while the state is not `succeeded`, `failed`, or `cancelled`.

`GET /api/v1/events` keeps a `text/event-stream` response open. It sends a `jobs` event at once, and another whenever a job, its log, or the generation queue may have changed, at most five times a second. Events carry no data; read the records you need again. The stream ends when the server stops. It takes the same headers as other requests, which the browser's `EventSource` cannot send, so read it with `fetch`. Changes made by another server that shares the data directory are not announced.

`GET /api/v1/jobs?limit=20` lists the newest updated persisted job records (default 50, capped at 200). Studio polls with `include_active=true` to list all active jobs plus up to the requested number of terminal records. Use `before=<terminal_job_id>` to page through older terminal records. New jobs include a `started_at` timestamp once running; jobs also report the latest known `stage` when available, and `stage_progress` with `done` and `total` for a stage that counts its steps. `remaining_ms` estimates how long a running job still needs, from the last job of the same kind that succeeded on this computer. The CLI exposes job history through `engine jobs list` and `engine jobs show <job_id>`; MCP uses `engine_jobs`. These queries are read-only: listing or checking a saved job never resumes or restarts work.

`GET /api/v1/generation/queue` returns the IDs of waiting generation jobs in execution order within each queue (local first, then cloud). `POST` to the same endpoint with `job_id` and `swap_with` to swap two adjacent generation jobs in the same queue; other operations retain their positions. A job that has started or was left behind by an interrupted engine cannot be reordered. Use `POST /api/v1/jobs/{job_id}/cancel?queued_only=true` to remove a waiting job without stopping it if it has just started.

`mesh.simplify` requires a positive `target_triangles` lower than the input triangle count. This is the maximum for the entire output GLB; if it cannot be reached within `max_error` and border constraints, the job fails without a derived asset. By default, `mesh.cleanup` removes invalid and same-winding duplicate faces, then attempts conservative, target-free simplification and reports its additional removals as `simplified_triangles_removed`. With `"for_retopology": true`, it skips simplification and also removes same-index reversed duplicates when all three edges have a single neighboring face that agrees on the winding to keep.

`mesh.voxel_remesh` accepts optional integer `resolution` (16–160, default 96). It reads one static indexed triangle primitive under an untransformed mesh node or parent chain in a GLB up to 64 MiB, with up to 100,000 vertices and 200,000 triangles. It verifies the reconstructed mesh with the same geometry validator as QuadriFlow preflight. The derived asset contains only geometry; UVs, materials, and textures are not transferred. The source remains unchanged. Validation does not certify self-intersection freedom or exact shape preservation.

`mesh.retopology_lato2` is a separate experimental job for [local LATO.2 retopology and native CPU texture rebaking](../runtimes/lato2/README.md). It accepts an approximate `target_triangles` (default 4000), not a maximum, and produces a textured triangle GLB without Blender or meshoptimizer. The target replaces the former `target_vertices` and `max_triangles` fields for this operation. To sample another mesh at the same target, submit a new job with a different `seed` (integer 0–4294967295, default 42). If unconfigured the endpoint returns HTTP 422; if inference, topology checks, or baking fail, no derived asset is saved. It never falls back to `mesh.simplify`.

`mesh.repart` cuts one part from a model with a [locally installed GeoSAM2](../runtimes/geosam2/README.md). It is experimental. Submit `repart-views` first: this `mesh.repart_views` job draws the model from 12 sides with Blender 4.2 or later on the engine's machine and saves no new version. `GET /assets/{asset_id}/repart-views` returns `{"ready":true,"count":12,"size":1024}` once they exist, and `GET /assets/{asset_id}/repart-views/{view}` (0–11, 0 is the front) returns one as a WebP image that is transparent around the model. Then submit `repart` with the `view` and up to 16 clicks as `[x, y]` pixels from its upper-left corner: `include` for places on the part (at least one, none beside the model), `exclude` for places that belong to the rest. The new version holds the remaining model and the part as separate scene nodes with the original UVs, materials, and textures. The cut stays open, and triangles that no view shows stay in the remaining model; the report counts them as `unseen_triangles`. The input must be a static GLB up to 64 MiB with one mesh, one primitive, and at most 500,000 triangles. The engine keeps the views of the last four models. If GeoSAM2 or Blender is missing, the request or the job fails with a message that says so.

`POST /assets/{asset_id}/repart/preview` takes the same body as `repart` and answers with what the clicks select in that one view: a PNG image of its size that is white on the part and transparent elsewhere. It creates no job and saves nothing. The first preview loads the model, which then stays in memory for two minutes after the last one, and the first click in a view takes about a second longer than the next. The `repart` job uses the loaded model too. Missing views return `404`, and clicks that select nothing `422`. A newer preview replaces one that still waits, which returns `409`, and so does every preview while a job uses the GPU.

`uv.unwrap` accepts an optional `resolution` hint (64–4096, default 1024) and `padding` (0–64, default 8). For [`mesh.retopology`](retopology-candidate.md), omit `target_quads` for automatic density or supply an approximate count (4–50,000). Reports return `requested_quads: null` for automatic density. The job produces both a geometry-only `quad_topology` OBJ artifact and a triangulated GLB preview. When the supported embedded PNG maps are present, only base-color and metallic/roughness textures are projected into that preview with distance/facing/coverage/ambiguity gates. `render.optimize` accepts `overdraw_threshold` (1.0–1.5, default 1.05).

`texture.optimize` shrinks embedded PNG, JPEG, and WebP textures so that no side exceeds `max_size` (16–8192, default 2048) and never enlarges them. WebP output needs `EXT_texture_webp`. Color maps are lossy at `quality` 1–100 (default 85); normal and data maps lose only their lowest bits. KTX2 output needs `KHR_texture_basisu`, uses ETC1S for color and data maps and UASTC for normal maps, and stays compressed in video memory, but Blender cannot open it. The job fails without a new version if no texture would change.

`mesh.prepare` runs cleanup, simplification, texture optimization, render optimization, and unused-data removal in memory and saves one version. The `web` preset targets 100,000 triangles and WebP textures and adds meshopt compression. The `game` preset targets 50,000 triangles, keeps PNG and JPEG textures, skips compression, and adds three levels of detail. A preset's own triangle target gives way to `max_error` (default 0.02) with a warning; an explicit `target_triangles` is a hard limit, and the job fails if it cannot be met. Each level of detail is a complete GLB stored on the same version as an artifact named `lod_1`, `lod_2`, and so on, with about half the triangles and half the texture size of the one before. Levels that would look almost the same are left out, and the report's `lods` and `warnings` say so. The report's `steps` lists every edit or why it was skipped. Generic high-to-low texture baking is not available. Model-install endpoints require explicit large-download and gated-access confirmation. Local generation requires a ready backend and local model files; readiness does not prove quality or general GPU-memory fit.

`POST /api/v1/jobs/{job_id}/cancel` stops queued jobs immediately. Running jobs enter `cancelling` until the worker exits, then become `cancelled`. QuadriFlow, LATO.2 inference, generation, and managed runtime commands terminate their worker (process group on Unix); LATO.2 CPU rebaking and other in-process mesh work stop at the next safe checkpoint. An asset already being committed cannot be cancelled. For tracked local generation and mesh edits, the asset, version history and successful job result are committed together; a failed job transition rolls back the asset changes. Runtime caches and partial downloads are retained.

The REST server owns the queue for Studio, connected CLI, and MCP. On graceful shutdown it cancels queued and running jobs and waits for all slots to drain. On startup it marks unfinished jobs from dead service owners as `failed` with `error.code: "interrupted"` and close any unfinished command log entries. Other live services' records are left alone. Legacy records with no owner are recovered on a cold start without another service.

`POST /api/v1/jobs/{job_id}/retry` accepts a failed or cancelled job with replayable inputs and returns `202 Accepted` with a new job ID, using the original asset and parameters or the previously confirmed runtime operation. It does not carry over results, errors, or logs. Text prompts are not stored, so text generation must be submitted again with a prompt. Send `{}` to retry ordinary jobs. A runtime install that can download weights requires `{"confirm_download":true}` and rechecks runtime prerequisites. Confirm that any child process orphaned by a force-kill has exited before retrying.

## Hugging Face status

At startup, health, inventory and CPU processing are available while Python and uv are being detected. While `GET /api/v1/runtime` reports `environment.detecting: true`, tool fields are provisional; poll again before interpreting missing tools. Local generation and runtime mutations wait for discovery. Each tool probe has a five-second timeout, not a timeout on model installation.

The REST server checks saved Hugging Face credentials and gated DINOv3 file access asynchronously at startup and periodically thereafter. `GET /api/v1/runtime` returns the latest `model_backends[].huggingface.account` and `model_access` states for the Pixal3D profiles without contacting Hugging Face on each read. Invalid credentials and an unavailable check are distinct from verified access. Use the `mlx` or `cuda` account scope; the credentials apply to managed models using that accelerator.

- `POST /api/v1/connections/huggingface/{scope}/check` rechecks the saved account without a request body. `POST /api/v1/connections/huggingface/{scope}/model-access` rechecks gated access. Installs still validate gated access when needed.
- `POST /api/v1/connections/huggingface/{scope}/sessions` starts device sign-in. `GET` and `DELETE` on its `/{session}` subpath read or cancel the session. The owner enters the one-time code in their browser; no raw credential is returned.
- `DELETE /api/v1/connections/huggingface/{scope}` with `{"confirmed":true}` clears local credentials without revoking the remote token. `POST` to that path remains reserved for same-origin Studio token entry.

### Material preservation

Prefer the original GLB or its self-contained glTF export. Local OBJ and FBX conversion can bake the common glTF packed metallic/roughness channels and scalar factors into separate grayscale maps (up to 4096² pixels per map and 32 Mi pixels total). Other graphs, larger maps, USDZ shading and downstream support for FBX or MTL PBR extensions are viewer- and converter-dependent. A successful download does not guarantee that every material property survives.
