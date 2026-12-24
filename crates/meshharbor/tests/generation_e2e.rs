//! Model-free end-to-end tests for the public generation surfaces.
//!
//! These tests run only on Unix because their mock Python executable is a tiny
//! shell shim. It copies a valid fixture GLB, so no model, network access, or
//! Python package installation is required.
#![cfg(unix)]

use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::mpsc::{self, Receiver},
    thread,
    time::{Duration, Instant},
};

const IMAGE_PNG: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
    0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xb0, 0xa9, 0x38, 0x01,
    0x00, 0x02, 0x70, 0x01, 0x7d, 0xe5, 0xc6, 0x55, 0x54, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
    0x44, 0xae, 0x42, 0x60, 0x82,
];

const PIXAL_CHECKPOINTS: &[&str] = &[
    "ss_flow_img_dit_1_3B_64_bf16.safetensors",
    "ss_dec_conv3d_16l8_fp16.safetensors",
    "slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
    "shape_dec_next_dc_f16c32_fp16.safetensors",
    "slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
    "slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
    "tex_dec_next_dc_f16c32_fp16.safetensors",
];

struct TempTree(PathBuf);

impl TempTree {
    fn new(label: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("meshharbor-{label}-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&path).expect("create isolated test directory");
        Self(path)
    }
}

impl Drop for TempTree {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct MockRuntime {
    _tree: TempTree,
    runtime_root: PathBuf,
    source_root: PathBuf,
    python: PathBuf,
    weights: PathBuf,
    generated_glb: Vec<u8>,
}

impl MockRuntime {
    fn new(label: &str) -> Self {
        let tree = TempTree::new(label);
        let runtime_root = tree.0.join("runtime");
        let source_root = tree.0.join("mock-source");
        let python = tree.0.join("fake-python");
        let weights = tree.0.join("mock-weights");
        let generated_glb = minimal_triangle_glb();

        fs::create_dir_all(source_root.join("pixalmlx")).unwrap();
        fs::create_dir_all(&weights).unwrap();
        fs::write(
            source_root.join("generate_pixal3d.py"),
            include_str!("../../../runtimes/pixal3d/mlx/upstream/generate_pixal3d.py"),
        )
        .unwrap();
        fs::write(source_root.join("fixture.glb"), &generated_glb).unwrap();
        fs::write(weights.join("naf_release.safetensors"), b"mock checkpoint").unwrap();

        // The production launcher clears the Python environment and uses the
        // source root as cwd. A shell executable is sufficient because the
        // only behavior under test is the CLI contract and GLB validation.
        fs::write(
            &python,
            r#"#!/bin/sh
set -eu
input= output= resolution= texture_size= target_faces=
while [ "$#" -gt 0 ]; do
  case "$1" in
    --image) shift; input=$1 ;;
    --output) shift; output=$1 ;;
    --resolution) shift; resolution=$1 ;;
    --texture-size) shift; texture_size=$1 ;;
    --target-faces) shift; target_faces=$1 ;;
  esac
  shift
done
[ -n "$input" ] && [ -s "$input" ]
[ -n "$output" ]
[ "$resolution" = 512 ]
[ "$texture_size" = 512 ] || [ "$texture_size" = 1024 ] || [ "$texture_size" = 2048 ]
[ "$target_faces" -ge 4 ]
[ "$HF_HUB_OFFLINE" = 1 ] && [ "$TRANSFORMERS_OFFLINE" = 1 ]
[ -z "${HF_TOKEN-}" ]
if [ -f fixture.mask ]; then cp fixture.mask "${output%/*}/structure.next"; fi
printf '%s\n' '=== Stage 3: Decode Shape ==='
while [ -f hold-generation ]; do sleep 0.1; done
cp "fixture.glb" "$output"
"#,
        )
        .unwrap();
        let mut permissions = fs::metadata(&python).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&python, permissions).unwrap();

        let hub = runtime_root.join("home/.cache/huggingface/hub");
        let pixal = hub.join(
            "models--TencentARC--Pixal3D/snapshots/0b31f9160aa400719af409098bff7936a932f726/ckpts",
        );
        fs::create_dir_all(&pixal).unwrap();
        for checkpoint in PIXAL_CHECKPOINTS {
            fs::write(pixal.join(checkpoint), b"test placeholder; never loaded").unwrap();
        }
        let dino = hub.join(
            "models--facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/ea8dc2863c51be0a264bab82070e3e8836b02d51",
        );
        fs::create_dir_all(&dino).unwrap();
        fs::write(
            dino.join("mock.safetensors"),
            b"test placeholder; never loaded",
        )
        .unwrap();

        Self {
            _tree: tree,
            runtime_root,
            source_root,
            python,
            weights,
            generated_glb,
        }
    }

    fn configure(&self, command: &mut Command) {
        command
            .env("MESHHARBOR_PIXAL3D_MLX_HOME", &self.runtime_root)
            .env("MESHHARBOR_PIXAL3D_MLX_ROOT", &self.source_root)
            .env("MESHHARBOR_PIXAL3D_MLX_PYTHON", &self.python)
            .env("MESHHARBOR_PIXAL3D_WEIGHTS_DIR", &self.weights)
            .env("HF_TOKEN", "test-token-must-not-reach-worker");
    }
}

fn meshharbor() -> Command {
    Command::new(env!("CARGO_BIN_EXE_meshharbor"))
}

fn run_cli(runtime: &MockRuntime, data_dir: &Path, args: &[&str]) -> std::process::Output {
    let mut command = meshharbor();
    command.arg("--data-dir").arg(data_dir).args(args);
    runtime.configure(&mut command);
    command.output().expect("launch meshharbor CLI")
}

#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64")
))]
#[test]
fn external_triposg_requires_activation_and_runs_an_offline_worker() {
    let tree = TempTree::new("external-triposg");
    let data_dir = tree.0.join("store");
    let image = tree.0.join("input.png");
    fs::write(&image, IMAGE_PNG).unwrap();
    let execute = |args: &[&str]| {
        meshharbor()
            .arg("--data-dir")
            .arg(&data_dir)
            .env("HF_TOKEN", "must-not-reach-the-worker")
            .args(args)
            .output()
            .unwrap()
    };
    let imported = execute(&["local", "import", image.to_str().unwrap()]);
    assert!(imported.status.success());
    let source: Value = serde_json::from_slice(&imported.stdout).unwrap();
    let (backend_id, revision, entry, files): (&str, &str, &str, &[&str]) =
        if cfg!(target_os = "macos") {
            (
                "triposg-mlx",
                "c4c04b4cbbdf563fa3ae931f9a584bb7f0b240d5",
                "src/mlx_agent/resources/ports/mlx-3d/triposg/pipeline.py",
                &[
                    "config.json",
                    "image_encoder_dinov2.safetensors",
                    "transformer.safetensors",
                    "vae.safetensors",
                ],
            )
        } else {
            (
                "triposg-cuda",
                "fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c",
                "triposg/pipelines/pipeline_triposg.py",
                &[
                    "model_index.json",
                    "feature_extractor_dinov2/preprocessor_config.json",
                    "image_encoder_dinov2/config.json",
                    "image_encoder_dinov2/model.safetensors",
                    "scheduler/scheduler_config.json",
                    "transformer/config.json",
                    "transformer/diffusion_pytorch_model.safetensors",
                    "vae/config.json",
                    "vae/diffusion_pytorch_model.safetensors",
                ],
            )
        };
    let root = data_dir.join("runtimes").join(backend_id);
    let generation = [
        "local",
        "generate",
        source["id"].as_str().unwrap(),
        "--backend-id",
        backend_id,
    ];
    let declined = execute(&generation);
    assert!(!declined.status.success());
    assert!(String::from_utf8_lossy(&declined.stderr).contains("Settings → Models"));
    assert!(!root.exists());

    let write = |path: &Path, bytes: &[u8]| {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    };
    write(&root.join("source").join(entry), b"stub module");
    let glb = minimal_triangle_glb();
    write(&root.join("source/fixture.glb"), &glb);
    for file in files {
        write(&root.join("weights/model").join(file), b"stub checkpoint");
    }
    let worker = root.join(".venv/bin/python");
    write(
        &worker,
        br#"#!/bin/sh
set -eu
[ "$1 $2 $3" = '-I -B -u' ]
[ -s "$4" ]
case "$5" in triposg-mlx|triposg-cuda) ;; *) exit 1 ;; esac
[ -d "$6" ] && [ -d "$7/model" ] && [ -s "$8" ]
[ "$HF_HUB_OFFLINE" = 1 ] && [ "$TRANSFORMERS_OFFLINE" = 1 ]
[ -z "${HF_TOKEN-}" ]
[ "${10} ${11} ${12} ${13}" = '42 512 1024 100000' ]
cp "$6/fixture.glb" "$9"
"#,
    );
    fs::set_permissions(&worker, fs::Permissions::from_mode(0o755)).unwrap();
    for (pin, authorized) in [("wrong", true), (revision, false), (revision, true)] {
        write(
            &root.join("activate.json"),
            &serde_json::to_vec(&json!({"source_revision":pin,"authorized_local_use":authorized}))
                .unwrap(),
        );
        let result = execute(&generation);
        if pin != revision || !authorized {
            assert!(!result.status.success());
            continue;
        }
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let output: Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(output["backend_id"], backend_id);
        assert_eq!(output["asset"]["kind"], "mesh");
        assert!(output.get("texture_size").is_none());
    }

    let doctor: Value = serde_json::from_slice(&execute(&["local", "doctor"]).stdout).unwrap();
    let backends = doctor["model_backends"].as_array().unwrap();
    for id in [
        "trellis2-mlx",
        "trellis2-cuda",
        "triposg-mlx",
        "triposg-cuda",
    ] {
        let backend = backends.iter().find(|backend| backend["id"] == id).unwrap();
        assert_eq!(backend["generation"]["view_modes"], json!(["single"]));
        assert_eq!(backend["managed_install"], true);
        assert_eq!(backend["downloads_enabled"], backend["installable"]);
        assert!(backend["model_paths"].is_array());
        assert_eq!(backend["ready"], id == backend_id);
    }
    assert!(
        fs::read_dir(data_dir.join("staging"))
            .unwrap()
            .next()
            .is_none()
    );
}

#[test]
fn trellis_text_cli_uses_prompt_stdin_and_path_checked_runtime() {
    let tree = TempTree::new("trellis-text-generation");
    let data_dir = tree.0.join("store");
    let output_path = tree.0.join("output.glb");
    let prompt = "Private draft: 도자기 컵";
    let run = || {
        meshharbor()
            .arg("--data-dir")
            .arg(&data_dir)
            .env("HF_TOKEN", "must-not-reach-the-worker")
            .args(["local", "generate", "--prompt", prompt, "--output"])
            .arg(&output_path)
            .output()
            .unwrap()
    };
    let declined = run();
    assert!(!declined.status.success());
    assert!(!output_path.exists());
    let (backend, source_revision, entry, extractor) =
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            (
                "trellis-text-mlx",
                "a26b42aee4e31999dbb4429226b66d896d49e1d8",
                "source/src/mlx_diffuser/models/trellis_slat.py",
                "source/flexicubes/tables.py",
            )
        } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            (
                "trellis-text-cuda",
                "193e0502b5cb3eb5997ec457d5340e95d09b158e",
                "source/trellis/pipelines/trellis_text_to_3d.py",
                "source/trellis/representations/mesh/flexicubes/flexicubes.py",
            )
        } else {
            assert!(
                String::from_utf8_lossy(&declined.stderr).contains("not supported on this host")
            );
            return;
        };
    assert!(String::from_utf8_lossy(&declined.stderr).contains("Settings → Models"));

    let root = data_dir.join("runtimes").join(backend);
    let write = |relative: &str, bytes: &[u8]| {
        let file = root.join(relative);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, bytes).unwrap();
    };
    write(
        "activate.json",
        &serde_json::to_vec(
            &json!({"source_revision": source_revision, "authorized_local_use": true}),
        )
        .unwrap(),
    );
    for relative in [
        entry,
        extractor,
        "weights/model/pipeline.json",
        "weights/clip/config.json",
        "weights/clip/model.safetensors",
        "weights/clip/merges.txt",
        "weights/clip/special_tokens_map.json",
        "weights/clip/tokenizer.json",
        "weights/clip/tokenizer_config.json",
        "weights/clip/vocab.json",
    ] {
        write(relative, b"fixture");
    }
    for stem in [
        "model/ckpts/ss_flow_txt_dit_L_16l8_fp16",
        "model/ckpts/slat_flow_txt_dit_L_64l8p2_fp16",
        "decoders/ckpts/ss_dec_conv3d_16l8_fp16",
        "decoders/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16",
    ] {
        for extension in ["json", "safetensors"] {
            write(&format!("weights/{stem}.{extension}"), b"fixture");
        }
    }
    let glb = minimal_triangle_glb();
    write("source/fixture.glb", &glb);
    write(
        ".venv/bin/python",
        r#"#!/bin/sh
set -eu
[ "$# $1 $2 $3 $8 ${10} ${11}" = '11 -I -B -u - 42 100000' ]
case "$5" in
  trellis-text-mlx)
    [ -s mesh_decoder.py ]
    [ -s surface.py ]
    ;;
  trellis-text-cuda) ;;
  *) exit 1 ;;
esac
[ "$HF_HUB_OFFLINE" = 1 ]
[ "$TRANSFORMERS_OFFLINE" = 1 ]
[ -z "${HF_TOKEN-}" ]
[ "$(cat)" = 'Private draft: 도자기 컵' ]
cp "$6/fixture.glb" "$9"
"#
        .as_bytes(),
    );
    fs::set_permissions(
        root.join(".venv/bin/python"),
        fs::Permissions::from_mode(0o755),
    )
    .unwrap();
    let generated = run();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    assert!(!String::from_utf8_lossy(&generated.stdout).contains(prompt));
    let result: Value = serde_json::from_slice(&generated.stdout).unwrap();
    assert_eq!(result["backend_id"], backend);
    assert!(result.get("resolution").is_none());
    assert!(result.get("texture_size").is_none());
    assert_eq!(result["asset"]["model"]["generated"], true);
    assert_eq!(fs::read(output_path).unwrap(), glb);
}

#[test]
fn cli_import_generate_and_export_uses_mock_runtime_without_models() {
    let runtime = MockRuntime::new("cli-generation");
    let data_dir = runtime._tree.0.join("store");
    let image = runtime._tree.0.join("input.png");
    fs::write(&image, IMAGE_PNG).unwrap();

    let imported = run_cli(
        &runtime,
        &data_dir,
        &["local", "import", image.to_str().unwrap()],
    );
    assert!(
        imported.status.success(),
        "{}",
        String::from_utf8_lossy(&imported.stderr)
    );
    let asset: Value = serde_json::from_slice(&imported.stdout).unwrap();
    let asset_id = asset["id"].as_str().expect("imported image asset id");

    let output_glb = runtime._tree.0.join("cli-result.glb");
    let generated = run_cli(
        &runtime,
        &data_dir,
        &[
            "local",
            "generate",
            asset_id,
            "--backend-id",
            "pixal3d-mlx",
            "--output",
            output_glb.to_str().unwrap(),
        ],
    );
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    let result: Value = serde_json::from_slice(&generated.stdout).unwrap();
    assert_eq!(result["backend_id"], "pixal3d-mlx");
    assert_eq!(fs::read(output_glb).unwrap(), runtime.generated_glb);

    // A second worker result still advertises two triangles but relies on
    // a sibling file that will not survive the job's staging directory.
    fs::write(
        runtime.source_root.join("fixture.glb"),
        triangle_glb_with_buffer_uri(Some("model.bin")),
    )
    .unwrap();
    let rejected = run_cli(
        &runtime,
        &data_dir,
        &["local", "generate", asset_id, "--backend-id", "pixal3d-mlx"],
    );
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("external resources"));
    let saved = run_cli(&runtime, &data_dir, &["local", "assets"]);
    let assets: Vec<Value> = serde_json::from_slice(&saved.stdout).unwrap();
    assert_eq!(
        assets.len(),
        2,
        "only the image and first result should exist"
    );
}

#[test]
fn rest_upload_job_poll_and_artifact_download_share_the_generation_core() {
    let runtime = MockRuntime::new("rest-generation");
    let data_dir = runtime._tree.0.join("store");
    let auth_token = "mock-e2e-token";
    let authorization = format!("Bearer {auth_token}");
    let start_server = || start_rest(&data_dir, auth_token, |command| runtime.configure(command));
    let (mut server, address) = start_server();
    let engine_cli = |args: &[&str]| {
        let output = meshharbor()
            .args(["engine", "--server", &address.to_string()])
            .args(args)
            .env("MESHHARBOR_API_TOKEN", auth_token)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };
    let export_dir = runtime._tree.0.join("engine-exports");
    let mut mcp_command = meshharbor();
    mcp_command
        .arg("--data-dir")
        .arg(&data_dir)
        .arg("mcp")
        .env("MESHHARBOR_SERVER", address.to_string())
        .env("MESHHARBOR_API_TOKEN", auth_token)
        .env("MESHHARBOR_EXPORT_DIR", &export_dir);
    let mut mcp = McpClient::start(mcp_command);
    assert_eq!(engine_cli(&["runtime", "health"])["status"], "ok");
    assert_eq!(engine_cli(&["runtime", "jobs", "pixal3d-mlx"]), json!([]));
    let missing_session = mcp.request(
        "tools/call",
        json!({"name":"engine_connections","arguments":{"request":{
            "action":"login_status", "scope":"mlx", "session":uuid::Uuid::nil()
        }}}),
    );
    assert_eq!(
        missing_session["result"]["isError"], true,
        "{missing_session}"
    );
    assert!(
        missing_session["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("session not found")
    );

    let (status, body) = http_request(
        address,
        "POST",
        "/api/v1/assets?filename=source.png",
        &[
            ("Authorization", authorization.as_str()),
            ("Content-Type", "image/png"),
        ],
        IMAGE_PNG,
    )
    .unwrap();
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
    let source: Value = serde_json::from_slice(&body).unwrap();
    let source_id = source["id"].as_str().unwrap();
    let hold_generation = runtime.source_root.join("hold-generation");
    fs::write(&hold_generation, []).unwrap();

    // Model-free worker: exercise the engine handoff; the Python tests cover
    // the mask layout and dependency checksum itself.
    let mask = runtime.source_root.join("fixture.mask");
    fs::write(&mask, [1; 4128]).unwrap();
    let job_body = json!({
        "input": { "kind": "image", "asset_id": source_id },
        "parameters": {
            "backend_id": "pixal3d-mlx",
            "seed": 17,
            "resolution": 512,
            "texture_size": 512,
            "target_faces": 64
        }
    });
    let job_json = serde_json::to_vec(&job_body).unwrap();
    let (status, body) = http_request(
        address,
        "POST",
        "/api/v1/generation",
        &[
            ("Authorization", authorization.as_str()),
            ("Content-Type", "application/json"),
        ],
        &job_json,
    )
    .unwrap();
    assert_eq!(status, 202, "{}", String::from_utf8_lossy(&body));
    let submitted: Value = serde_json::from_slice(&body).unwrap();
    let job_id = submitted["id"].as_str().unwrap();
    assert_eq!(submitted["state"], "running");
    assert_eq!(submitted["started_at"], submitted["created_at"]);
    assert_eq!(submitted["input_asset_name"], "source.png");

    let live = (0..200)
        .find_map(|_| {
            let (status, body) = http_request(
                address,
                "GET",
                "/api/v1/jobs?limit=1&include_active=true",
                &[("Authorization", authorization.as_str())],
                &[],
            )
            .unwrap();
            assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
            let jobs: Vec<Value> = serde_json::from_slice(&body).unwrap();
            let job = jobs.into_iter().find(|job| job["id"] == job_id).unwrap();
            if job["stage"] == "shape_decode" || job["state"] == "failed" {
                return Some(job);
            }
            thread::sleep(Duration::from_millis(50));
            None
        })
        .expect("the worker stage should be visible before generation finishes");
    fs::remove_file(hold_generation).unwrap();
    assert_eq!(live["state"], "running", "job: {live}");
    assert_eq!(live["stage"], "shape_decode");
    assert!(live["started_at"].as_str().is_some());

    let mut completed = None;
    for _ in 0..200 {
        let (status, body) = http_request(
            address,
            "GET",
            &format!("/api/v1/jobs/{job_id}"),
            &[("Authorization", authorization.as_str())],
            &[],
        )
        .unwrap();
        assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
        let job: Value = serde_json::from_slice(&body).unwrap();
        if job["state"] == "succeeded" || job["state"] == "failed" {
            completed = Some(job);
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    let completed = completed.expect("generation job should reach a terminal state");
    assert_eq!(completed["state"], "succeeded", "job: {completed}");
    assert_eq!(completed["started_at"], live["started_at"]);
    assert_eq!(completed["stage"], "save_model");
    assert_eq!(completed["result"]["backend_id"], "pixal3d-mlx");
    let (status, body) = http_request(
        address,
        "GET",
        &format!("/api/v1/jobs/{job_id}/steps"),
        &[("Authorization", authorization.as_str())],
        &[],
    )
    .unwrap();
    assert_eq!(status, 200);
    let steps: Vec<Value> = serde_json::from_slice(&body).unwrap();
    assert_eq!(steps[0]["state"], "running");
    let worker_step = steps
        .iter()
        .find(|step| step["stage"] == "initialize_model")
        .unwrap();
    assert!(
        worker_step["commands"][0]["stdout"]
            .as_str()
            .unwrap()
            .contains("=== Stage 3: Decode Shape ===")
    );
    assert_eq!(steps.last().unwrap()["state"], "succeeded");
    let generated_asset_id = completed["result"]["asset_id"].as_str().unwrap();

    let (status, body) = http_request(
        address,
        "GET",
        &format!("/api/v1/assets/{generated_asset_id}"),
        &[("Authorization", authorization.as_str())],
        &[],
    )
    .unwrap();
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
    let asset: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(asset["model"]["id"], generated_asset_id);
    assert_eq!(asset["model"]["generated"], true);
    assert_eq!(asset["model_version"], 1);
    let derived = asset["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|artifact| artifact["kind"] == "derived")
        .expect("generated mesh has a derived GLB artifact");
    let artifact_id = derived["id"].as_str().unwrap();
    let (status, artifact_bytes) = http_request(
        address,
        "GET",
        &format!("/api/v1/artifacts/{artifact_id}"),
        &[("Authorization", authorization.as_str())],
        &[],
    )
    .unwrap();
    assert_eq!(status, 200);
    assert_eq!(artifact_bytes, runtime.generated_glb);
    assert_eq!(
        engine_cli(&["assets", "show", generated_asset_id])["id"],
        generated_asset_id
    );
    assert_eq!(
        mcp.tool(
            "engine_models",
            json!({"request":{"action":"versions","model_id":generated_asset_id}})
        )["current_asset_id"],
        generated_asset_id
    );
    let output_path = export_dir.join("generated.glb");
    let exported = mcp.tool(
        "engine_assets",
        json!({"request":{"action":"export","artifact_id":artifact_id,"output_path":output_path}}),
    );
    assert_eq!(exported["byte_size"], runtime.generated_glb.len());
    assert_eq!(fs::read(output_path).unwrap(), runtime.generated_glb);
    assert_eq!(
        engine_cli(&["jobs", "steps", job_id])
            .as_array()
            .unwrap()
            .len(),
        steps.len()
    );

    fs::write(&mask, [2; 4128]).unwrap();
    let staged_mask = || {
        let staging = data_dir.join("staging");
        let dir = fs::read_dir(staging)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        dir.join("structure.previous")
    };
    let hold_generation = runtime.source_root.join("hold-generation");
    fs::write(&hold_generation, []).unwrap();
    let submit_once = |body: &[u8]| {
        let headers = [
            ("Authorization", authorization.as_str()),
            ("Content-Type", "application/json"),
            ("Idempotency-Key", "double-click"),
        ];
        http_request(address, "POST", "/api/v1/generation", &headers, body).unwrap()
    };
    let (status, body) = submit_once(&job_json);
    assert_eq!(status, 202, "{}", String::from_utf8_lossy(&body));
    let submitted: Value = serde_json::from_slice(&body).unwrap();
    let (status, body) = submit_once(&job_json);
    assert_eq!(status, 202, "{}", String::from_utf8_lossy(&body));
    let repeated: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(repeated["id"], submitted["id"]);
    let mut other_body = job_body.clone();
    other_body["parameters"]["seed"] = 18.into();
    let (status, _) = submit_once(&serde_json::to_vec(&other_body).unwrap());
    assert_eq!(status, 409);
    let job_path = format!("/api/v1/jobs/{}", submitted["id"].as_str().unwrap());
    let read_job = || {
        let (status, body) = http_request(
            address,
            "GET",
            &job_path,
            &[("Authorization", authorization.as_str())],
            &[],
        )
        .unwrap();
        assert_eq!(status, 200);
        serde_json::from_slice::<Value>(&body).unwrap()
    };
    let at_worker_stage = (0..100).any(|_| {
        if read_job()["stage"] == "shape_decode" {
            return true;
        }
        thread::sleep(Duration::from_millis(50));
        false
    });
    assert!(at_worker_stage);
    assert_eq!(fs::read(staged_mask()).unwrap(), [1; 4128]);

    // The inference worker cannot finish until we release its marker. An
    // independent small edit must commit its version and result meanwhile.
    let (status, body) = http_request(
        address,
        "POST",
        &format!("/api/v1/assets/{generated_asset_id}/cleanup"),
        &[
            ("Authorization", authorization.as_str()),
            ("Content-Type", "application/json"),
        ],
        b"{}",
    )
    .unwrap();
    assert_eq!(status, 202, "{}", String::from_utf8_lossy(&body));
    let edit: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(edit["state"], "running");
    let store = meshharbor_core::Store::open(&data_dir).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    let version = loop {
        let saved = store
            .get_job(edit["id"].as_str().unwrap())
            .unwrap()
            .unwrap();
        if saved.state == meshharbor_core::JobState::Succeeded {
            let result = saved.result.unwrap();
            assert!(result["report"].is_object());
            break store
                .get_asset(result["asset_id"].as_str().unwrap())
                .unwrap()
                .unwrap();
        }
        assert!(
            Instant::now() < deadline,
            "Edit failed to complete: {saved:?}"
        );
        thread::sleep(Duration::from_millis(25));
    };
    assert_eq!(version.model_version, Some(2));
    assert_eq!(read_job()["state"], "running");
    let (status, body) = http_request(
        address,
        "POST",
        &format!("{job_path}/cancel"),
        &[("Authorization", authorization.as_str())],
        &[],
    )
    .unwrap();
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
    let stopping: Value = serde_json::from_slice(&body).unwrap();
    assert!(matches!(
        stopping["state"].as_str(),
        Some("cancelling" | "cancelled")
    ));
    let cancelled = (0..100)
        .find_map(|_| {
            let job = read_job();
            if job["state"] == "cancelled" {
                return Some(job);
            }
            assert_eq!(job["state"], "cancelling", "job: {job}");
            thread::sleep(Duration::from_millis(50));
            None
        })
        .expect("worker must exit even while its mock is blocked");
    assert!(cancelled["result"].is_null());
    assert!(
        hold_generation.is_file(),
        "the test did not release the worker"
    );
    assert_eq!(store.list_assets(10).unwrap().len(), 3);
    assert_eq!(fs::read_dir(store.staging_root()).unwrap().count(), 0);
    let model_page = engine_cli(&["models", "list", "--generated", "true"]);
    assert_eq!(model_page["items"][0]["id"], version.id);
    let restored = mcp.tool("engine_models", json!({"request":{"action":"restore","model_id":generated_asset_id,"asset_id":generated_asset_id}}));
    assert_eq!(restored["model"]["current_asset_id"], generated_asset_id);
    assert_eq!(
        engine_cli(&["models", "versions", generated_asset_id])["items"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    let (status, body) = http_request(
        address,
        "POST",
        &format!("{job_path}/retry"),
        &[
            ("Authorization", authorization.as_str()),
            ("Content-Type", "application/json"),
        ],
        b"{}",
    )
    .unwrap();
    assert_eq!(status, 202, "{}", String::from_utf8_lossy(&body));
    let retry: Value = serde_json::from_slice(&body).unwrap();
    assert_ne!(retry["id"], submitted["id"]);
    assert_eq!(retry["input_asset_id"], submitted["input_asset_id"]);
    assert_eq!(retry["parameters"], submitted["parameters"]);
    assert_eq!(read_job()["state"], "cancelled");
    let retry_id = retry["id"].as_str().unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while store.get_job(retry_id).unwrap().unwrap().stage.as_deref() != Some("shape_decode") {
        assert!(Instant::now() < deadline, "retry did not start the worker");
        thread::sleep(Duration::from_millis(25));
    }
    // Cancelling the second job must not replace the committed mask.
    assert_eq!(fs::read(staged_mask()).unwrap(), [1; 4128]);
    let queued = engine_cli(&[
        "generation",
        "image",
        source_id,
        "--parameters",
        &job_body["parameters"].to_string(),
    ]);
    let queued_id = queued["id"].as_str().unwrap();
    assert_eq!(queued["state"], "queued");
    let mcp_queued = mcp.tool(
        "generate_model",
        json!({
            "input":job_body["input"], "parameters":job_body["parameters"]
        }),
    );
    let mcp_queued_id = mcp_queued["id"].as_str().unwrap();
    assert_eq!(mcp_queued["state"], "queued");
    assert_eq!(
        engine_cli(&["generation", "queue"]),
        json!([queued_id, mcp_queued_id])
    );
    assert_eq!(
        mcp.tool(
            "engine_generation_queue",
            json!({"request":{"action":"swap","job_id":mcp_queued_id,"swap_with":queued_id}})
        ),
        json!([mcp_queued_id, queued_id])
    );
    let (status, queue) = http_request(
        address,
        "GET",
        "/api/v1/generation/queue",
        &[("Authorization", &authorization)],
        &[],
    )
    .unwrap();
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_slice::<Value>(&queue).unwrap(),
        json!([mcp_queued_id, queued_id])
    );
    assert_eq!(
        engine_cli(&["jobs", "cancel", mcp_queued_id, "--queued-only"])["state"],
        "cancelled"
    );
    assert_eq!(engine_cli(&["generation", "queue"]), json!([queued_id]));
    assert!(
        Command::new("/bin/kill")
            .args(["-TERM", &server.0.id().to_string()])
            .status()
            .unwrap()
            .success()
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = server.0.try_wait().unwrap() {
            assert!(status.success());
            break;
        }
        assert!(Instant::now() < deadline, "server did not drain its jobs");
        thread::sleep(Duration::from_millis(25));
    }
    for id in [retry_id, queued["id"].as_str().unwrap()] {
        let stopped = store.get_job(id).unwrap().unwrap();
        assert_eq!(stopped.state, meshharbor_core::JobState::Cancelled);
        assert_eq!(stopped.progress, 100);
    }
    assert_eq!(fs::read_dir(store.staging_root()).unwrap().count(), 0);

    let (mut server, address) = start_server();
    let (status, body) = http_request(
        address,
        "POST",
        "/api/v1/generation",
        &[
            ("Authorization", authorization.as_str()),
            ("Content-Type", "application/json"),
        ],
        &job_json,
    )
    .unwrap();
    assert_eq!(status, 202);
    let crashed: Value = serde_json::from_slice(&body).unwrap();
    let crashed_id = crashed["id"].as_str().unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while store.get_job(crashed_id).unwrap().unwrap().stage.as_deref() != Some("shape_decode") {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(25));
    }
    assert!(
        !staged_mask().exists(),
        "restart must clear the in-memory cache"
    );
    server.terminate();
    fs::remove_file(hold_generation).unwrap();
    let (mut server, _) = start_server();
    let recovered = store.get_job(crashed_id).unwrap().unwrap();
    assert_eq!(recovered.state, meshharbor_core::JobState::Failed);
    assert_eq!(recovered.error.unwrap()["code"], "interrupted");
    let steps = store.job_steps(crashed_id).unwrap();
    assert!(
        steps
            .iter()
            .flat_map(|step| &step.commands)
            .any(|command| command.outcome.as_deref() == Some("Interrupted"))
    );
    server.terminate();
}

#[test]
fn mcp_import_generation_and_export_run_on_the_selected_server() {
    let runtime = MockRuntime::new("mcp-generation");
    let data_dir = runtime._tree.0.join("store");
    let export_dir = runtime._tree.0.join("exports");
    fs::create_dir_all(&export_dir).unwrap();

    let (mut server, address) = start_rest(&data_dir, "mcp-e2e-token", |command| {
        runtime.configure(command)
    });

    let mut command = meshharbor();
    command
        .arg("--data-dir")
        .arg(runtime._tree.0.join("not-the-server-store"))
        .arg("mcp")
        .env("MESHHARBOR_SERVER", address.to_string())
        .env("MESHHARBOR_API_TOKEN", "mcp-e2e-token")
        .env("MESHHARBOR_EXPORT_DIR", &export_dir);
    let mut client = McpClient::start(command);

    let cli_source = runtime._tree.0.join("cli-source.png");
    fs::write(&cli_source, IMAGE_PNG).unwrap();
    let cli_import = meshharbor()
        .args([
            "engine",
            "--server",
            &address.to_string(),
            "assets",
            "import",
        ])
        .arg(&cli_source)
        .env("MESHHARBOR_API_TOKEN", "mcp-e2e-token")
        .output()
        .unwrap();
    assert!(
        cli_import.status.success(),
        "{}",
        String::from_utf8_lossy(&cli_import.stderr)
    );
    let cli_asset: Value = serde_json::from_slice(&cli_import.stdout).unwrap();
    let from_mcp = client.tool(
        "engine_assets",
        json!({
            "request":{"action":"show","asset_id":cli_asset["id"]}
        }),
    );
    assert_eq!(from_mcp["id"], cli_asset["id"]);

    let imported = client.tool(
        "import_engine_asset",
        json!({
            "filename": "source.png",
            "bytes_base64": encode_base64(IMAGE_PNG)
        }),
    );
    let source_id = imported["id"]
        .as_str()
        .expect("MCP import asset id")
        .to_owned();

    let submitted = client.tool(
        "generate_model",
        json!({
            "input": {"kind": "image", "asset_id": source_id},
            "parameters": {
                "backend_id": "pixal3d-mlx",
                "seed": 23,
                "resolution": 512,
                "texture_size": 512,
                "target_faces": 64
            }
        }),
    );
    let job_id = submitted["id"]
        .as_str()
        .expect("MCP generation job id")
        .to_owned();
    let mut completed = None;
    for _ in 0..200 {
        let job = client.tool(
            "engine_jobs",
            json!({"request":{"action":"show","job_id": job_id}}),
        );
        if job["state"] == "succeeded" || job["state"] == "failed" {
            completed = Some(job);
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    let completed = completed.expect("MCP generation job should reach terminal state");
    assert_eq!(completed["state"], "succeeded", "job: {completed}");
    assert_eq!(completed["result"]["backend_id"], "pixal3d-mlx");
    let generated_asset_id = completed["result"]["asset_id"].as_str().unwrap();
    let asset = client.tool(
        "engine_assets",
        json!({"request":{"action":"show","asset_id":generated_asset_id}}),
    );
    let artifact_id = asset["artifacts"][0]["id"].as_str().unwrap();
    let destination = export_dir.join("generated.glb");
    let export =
        json!({"request":{"action":"export","artifact_id":artifact_id,"output_path":destination}});
    let exported = client.tool("engine_assets", export.clone());
    assert_eq!(exported["overwritten"], false);
    assert_eq!(fs::read(destination).unwrap(), runtime.generated_glb);

    let conflict = client.request(
        "tools/call",
        json!({"name":"engine_assets","arguments":export}),
    );
    assert_eq!(conflict["result"]["isError"], true);
    assert!(!runtime._tree.0.join("not-the-server-store").exists());
    client.shutdown();
    server.terminate();
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn startup_checks_saved_huggingface_status_without_a_client_write() {
    let runtime = MockRuntime::new("startup-huggingface");
    let data_dir = runtime._tree.0.join("store");
    fs::write(
        runtime.runtime_root.join("home/.cache/huggingface/token"),
        b"fixture-token",
    )
    .unwrap();
    fs::write(&runtime.python, "#!/bin/sh\ncase \"$4\" in\n account) printf 'connected\\n';;\n model) printf 'verified\\n';;\n *) exit 99;;\nesac\n").unwrap();
    let (_server, address) = start_rest(&data_dir, "fixture-auth", |command| {
        runtime.configure(command)
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let (status, body) = http_request(
            address,
            "GET",
            "/api/v1/runtime",
            &[("Authorization", "Bearer fixture-auth")],
            &[],
        )
        .unwrap();
        assert_eq!(status, 200);
        let runtime: Value = serde_json::from_slice(&body).unwrap();
        let backend = runtime["model_backends"]
            .as_array()
            .unwrap()
            .iter()
            .find(|backend| backend["id"] == "pixal3d-mlx")
            .unwrap();
        if backend["huggingface"]["model_access"] == "verified" {
            assert_eq!(backend["huggingface"]["account"], "connected");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "unexpected status: {}",
            backend["huggingface"]
        );
        thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn stalled_tool_does_not_block_library_and_discovery_times_out() {
    let tree = TempTree::new("stalled-discovery");
    let uv = tree.0.join("uv");
    fs::write(&uv, "#!/bin/sh\nexec /bin/sleep 60\n").unwrap();
    fs::set_permissions(&uv, fs::Permissions::from_mode(0o755)).unwrap();
    let (_server, address) = start_rest(&tree.0.join("store"), "fixture-auth", |command| {
        command.env("MESHHARBOR_UV", uv);
    });
    let get = |route| {
        let (status, body) = http_request(
            address,
            "GET",
            route,
            &[("Authorization", "Bearer fixture-auth")],
            &[],
        )
        .unwrap();
        assert_eq!(status, 200);
        serde_json::from_slice::<Value>(&body).unwrap()
    };
    get("/api/v1/models");
    get("/api/v1/operations");
    assert_eq!(get("/api/v1/runtime")["environment"]["detecting"], true);
    let deadline = Instant::now() + Duration::from_secs(15);
    while get("/api/v1/runtime")["environment"]["detecting"] != false {
        assert!(Instant::now() < deadline, "tool discovery did not settle");
        thread::sleep(Duration::from_millis(200));
    }
}

struct McpClient {
    child: Child,
    stdin: std::process::ChildStdin,
    lines: Receiver<std::io::Result<String>>,
    next_id: u64,
}

impl McpClient {
    fn start(mut command: Command) -> Self {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("launch MCP server");
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (line_tx, line_rx) = mpsc::channel::<std::io::Result<String>>();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if line_tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut client = Self {
            child,
            stdin,
            lines: line_rx,
            next_id: 1,
        };
        let initialized = client.request(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05", "capabilities": {},
                "clientInfo": { "name": "meshharbor-mock-e2e", "version": "0.1.0" }
            }),
        );
        assert!(
            initialized.get("result").is_some(),
            "MCP initialize: {initialized}"
        );
        client.notify("notifications/initialized", json!({}));
        client
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        serde_json::to_writer(
            &mut self.stdin,
            &json!({"jsonrpc":"2.0", "id":id, "method":method, "params":params}),
        )
        .unwrap();
        self.stdin.write_all(b"\n").unwrap();
        self.stdin.flush().unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let line = self
                .lines
                .recv_timeout(remaining)
                .expect("MCP response timed out")
                .expect("read MCP response line");
            let value: Value = serde_json::from_str(&line).expect("MCP emits JSON-RPC lines");
            if value["id"] == id {
                return value;
            }
        }
    }

    fn notify(&mut self, method: &str, params: Value) {
        serde_json::to_writer(
            &mut self.stdin,
            &json!({"jsonrpc":"2.0", "method":method, "params":params}),
        )
        .unwrap();
        self.stdin.write_all(b"\n").unwrap();
        self.stdin.flush().unwrap();
    }

    fn tool(&mut self, name: &str, arguments: Value) -> Value {
        let response = self.request("tools/call", json!({"name":name,"arguments":arguments}));
        assert!(
            response.get("error").is_none(),
            "MCP {name} RPC error: {response}"
        );
        assert_ne!(
            response["result"]["isError"], true,
            "MCP {name} returned error: {response}"
        );
        let text = response["result"]["content"]
            .as_array()
            .and_then(|content| content.iter().find_map(|item| item["text"].as_str()))
            .expect("MCP tool returns a text result");
        serde_json::from_str(text)
            .unwrap_or_else(|error| panic!("MCP {name} returned invalid JSON ({error}): {text}"))
    }

    fn shutdown(mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct ChildGuard(Child);

impl ChildGuard {
    fn terminate(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.terminate();
    }
}

// Let the OS bind the final listener. Reserving then releasing a port races
// other test processes, including on restart after a simulated crash.
fn start_rest(
    data_dir: &Path,
    token: &str,
    configure: impl FnOnce(&mut Command),
) -> (ChildGuard, SocketAddr) {
    let log = data_dir.with_extension("stderr");
    let mut command = meshharbor();
    command
        .arg("--data-dir")
        .arg(data_dir)
        .args(["serve", "--listen", "127.0.0.1:0"])
        .env("MESHHARBOR_API_TOKEN", token)
        .stdout(Stdio::null())
        .stderr(fs::File::create(&log).unwrap());
    configure(&mut command);
    let mut server = ChildGuard(command.spawn().expect("launch REST server"));
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let stderr = fs::read_to_string(&log).unwrap();
        if let Some(status) = server.0.try_wait().expect("check REST server status") {
            panic!("REST server exited before becoming ready: {status}: {stderr}");
        }
        if let Some((bound, _)) = stderr.lines().find_map(|line| {
            line.strip_prefix("MeshHarbor REST API listening at http://")?
                .split_once(';')
        }) {
            let address: SocketAddr = bound.parse().unwrap();
            assert!(address.ip().is_loopback());
            if let Ok((status, _)) = http_request(address, "GET", "/api/v1/health", &[], &[]) {
                assert_eq!(status, 200, "REST API failed to become ready");
                return (server, address);
            }
        }
        assert!(
            Instant::now() < deadline,
            "REST server did not start before timeout: {stderr}"
        );
        thread::sleep(Duration::from_millis(25));
    }
}

fn http_request(
    address: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> std::io::Result<(u16, Vec<u8>)> {
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(2))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\nContent-Length: {}\r\n",
        body.len()
    )?;
    for (name, value) in headers {
        write!(stream, "{name}: {value}\r\n")?;
    }
    stream.write_all(b"\r\n")?;
    stream.write_all(body)?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;

    let header_end = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or_else(|| std::io::Error::other("invalid HTTP response headers"))?;
    let head = String::from_utf8_lossy(&raw[..header_end]);
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| std::io::Error::other("missing HTTP status"))?;
    let response_body = &raw[header_end + 4..];
    let chunked = head
        .lines()
        .any(|line| line.eq_ignore_ascii_case("transfer-encoding: chunked"));
    let body = if chunked {
        decode_chunked(response_body)?
    } else {
        response_body.to_vec()
    };
    Ok((status, body))
}

fn decode_chunked(bytes: &[u8]) -> std::io::Result<Vec<u8>> {
    let mut output = Vec::new();
    let mut cursor = 0;
    loop {
        let line_end = bytes[cursor..]
            .windows(2)
            .position(|window| window == b"\r\n")
            .map(|offset| cursor + offset)
            .ok_or_else(|| std::io::Error::other("invalid HTTP chunk size"))?;
        let size_text = std::str::from_utf8(&bytes[cursor..line_end])
            .map_err(|error| std::io::Error::other(error.to_string()))?
            .split(';')
            .next()
            .unwrap_or_default();
        let size = usize::from_str_radix(size_text.trim(), 16)
            .map_err(|error| std::io::Error::other(error.to_string()))?;
        cursor = line_end + 2;
        if size == 0 {
            return Ok(output);
        }
        let end = cursor
            .checked_add(size)
            .ok_or_else(|| std::io::Error::other("HTTP chunk size overflow"))?;
        let chunk = bytes
            .get(cursor..end)
            .ok_or_else(|| std::io::Error::other("truncated HTTP chunk"))?;
        output.extend_from_slice(chunk);
        if bytes
            .get(end..end + 2)
            .is_none_or(|terminator| terminator != b"\r\n")
        {
            return Err(std::io::Error::other("invalid HTTP chunk terminator"));
        }
        cursor = end + 2;
    }
}

fn encode_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let a = chunk[0];
        let b = *chunk.get(1).unwrap_or(&0);
        let c = *chunk.get(2).unwrap_or(&0);
        encoded.push(ALPHABET[(a >> 2) as usize] as char);
        encoded.push(ALPHABET[(((a & 0x03) << 4) | (b >> 4)) as usize] as char);
        encoded.push(if chunk.len() > 1 {
            ALPHABET[(((b & 0x0f) << 2) | (c >> 6)) as usize] as char
        } else {
            '='
        });
        encoded.push(if chunk.len() > 2 {
            ALPHABET[(c & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    encoded
}

fn minimal_triangle_glb() -> Vec<u8> {
    triangle_glb_with_buffer_uri(None)
}

fn triangle_glb_with_buffer_uri(uri: Option<&str>) -> Vec<u8> {
    let mut binary = Vec::new();
    for position in [
        [0.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
    ] {
        for component in position {
            binary.extend_from_slice(&component.to_le_bytes());
        }
    }
    let index_offset = binary.len();
    for index in [0u16, 2, 1, 1, 2, 3] {
        binary.extend_from_slice(&index.to_le_bytes());
    }
    let mut document = json!({
        "asset":{"version":"2.0"},
        "buffers":[{"byteLength":binary.len()}],
        "bufferViews":[
            {"buffer":0,"byteOffset":0,"byteLength":48,"byteStride":12,"target":34962},
            {"buffer":0,"byteOffset":index_offset,"byteLength":12,"target":34963}
        ],
        "accessors":[
            {"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"},
            {"bufferView":1,"componentType":5123,"count":6,"type":"SCALAR"}
        ],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]
    });
    if let Some(uri) = uri {
        document["buffers"][0]["uri"] = json!(uri);
    }
    let mut json_bytes = serde_json::to_vec(&document).unwrap();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    while !binary.len().is_multiple_of(4) {
        binary.push(0);
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + binary.len();
    let mut bytes = Vec::with_capacity(total_len);
    bytes.extend_from_slice(b"glTF");
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&(total_len as u32).to_le_bytes());
    bytes.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&0x4e4f_534au32.to_le_bytes());
    bytes.extend_from_slice(&json_bytes);
    bytes.extend_from_slice(&(binary.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&0x004e_4942u32.to_le_bytes());
    bytes.extend_from_slice(&binary);
    bytes
}
