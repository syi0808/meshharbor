use std::{path::PathBuf, sync::Arc};

use axum::http::{Method, StatusCode, header};
use clap::Parser;
use serde_json::{Value, json};

use crate::{
    DATA_DIR_LOCK_TEST_MUTEX, cli::*, data_dir_lock, engine_client,
    huggingface_status::HuggingFaceStatuses, job_api::*, job_scheduler::JobScheduler, mcp::*,
    output_files::*, runtime_api::*, server::*, studio::*,
};
use meshharbor_core::{
    CoreError, MODEL_GENERATION_OPERATION, MeshOperation, ModelCategory, OperationCore,
    OptionalPackage, RuntimeDoctor, RuntimeJobKind,
};

pub(super) fn minimal_png() -> Vec<u8> {
    vec![
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f,
        0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x10, 0x49, 0x44, 0x41, 0x54, 0x78, 0x01, 0x01, 0x05,
        0x00, 0xfa, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x01, 0x64, 0x78, 0x95,
        0x38, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ]
}

#[test]
fn base64_asset_decoding_honors_size_limit() {
    assert_eq!(decode_base64("AQID").unwrap(), [1, 2, 3]);
    assert_eq!(decode_base64("AQI=").unwrap(), [1, 2]);
    assert!(decode_base64_with_limit("AQID", 2).is_err());
    assert!(decode_base64("A===").is_err());
}

#[tokio::test]
async fn cli_asset_reader_never_reads_past_configured_limit() {
    let root =
        std::env::temp_dir().join(format!("meshharbor-bounded-read-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join("asset.bin");
    std::fs::write(&path, b"12345").unwrap();

    assert_eq!(read_bounded_asset(&path, 5).await.unwrap(), b"12345");
    assert!(matches!(
        read_bounded_asset(&path, 4).await.unwrap_err(),
        CoreError::InvalidInput(_)
    ));

    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn api_asset_page_filters_and_returns_a_cursor() {
    let root = std::env::temp_dir().join(format!("meshharbor-asset-page-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let bytes = minimal_png();
    let source = core.import_asset("Oak%Panel Source.png", &bytes).unwrap();
    let exact = core
        .store()
        .import_derived_asset("Oak%Panel Derived.png", &bytes, &source.id, json!({}))
        .unwrap();
    core.store()
        .import_derived_asset("OakZZPanel Derived.png", &bytes, &source.id, json!({}))
        .unwrap();
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: Arc::new(JobScheduler::default()),
        },
        "token".into(),
    );

    let response = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/v1/assets?limit=1&q=oak%25panel&kind=image&derived=true")
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, "Bearer token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let page: meshharbor_core::AssetPage =
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(
        page.items
            .iter()
            .map(|asset| asset.id.as_str())
            .collect::<Vec<_>>(),
        vec![exact.id.as_str()]
    );
    assert_eq!(page.next_cursor, None);

    let response = app
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/v1/assets?limit=1")
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, "Bearer token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let page: meshharbor_core::AssetPage =
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(page.items.len(), 1);
    assert!(page.next_cursor.is_some());

    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn model_inventory_lists_current_versions_and_restore_cannot_cross_models() {
    let root = std::env::temp_dir().join(format!(
        "meshharbor-model-versions-{}",
        uuid::Uuid::new_v4()
    ));
    let core = OperationCore::open(&root).unwrap();
    let bytes = minimal_triangle_glb();
    let original = core.import_asset("Original.glb", &bytes).unwrap();
    let other = core.import_asset("Other.glb", &bytes).unwrap();
    let edited = core
        .store()
        .import_derived_asset(
            "New filename.glb",
            &bytes,
            &original.id,
            json!({"operation":"mesh.cleanup"}),
        )
        .unwrap();
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: Arc::new(JobScheduler::default()),
        },
        "token".into(),
    );
    let request = |method: Method, uri: String, body: Body| {
        let app = app.clone();
        async move {
            let response = app
                .oneshot(
                    axum::http::Request::builder()
                        .method(method)
                        .uri(uri)
                        .header(header::HOST, "localhost:7432")
                        .header(header::AUTHORIZATION, "Bearer token")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(body)
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = response.status();
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            (status, serde_json::from_slice::<Value>(&bytes).unwrap())
        }
    };
    let (status, page) = request(
        Method::GET,
        "/api/v1/models?q=original".into(),
        Body::empty(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(page["items"].as_array().unwrap().len(), 1);
    assert_eq!(page["items"][0]["id"], edited.id);
    assert_eq!(page["items"][0]["model"]["name"], original.name);
    let current_path = format!("/api/v1/models/{}/current", original.id);
    let (status, _) = request(
        Method::PUT,
        current_path.clone(),
        Body::from(json!({"asset_id":other.id}).to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, restored) = request(
        Method::PUT,
        current_path,
        Body::from(json!({"asset_id":original.id}).to_string()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(restored["model"]["current_asset_id"], original.id);
    let branch = core
        .store()
        .import_derived_asset(
            "Parted branch.glb",
            &bytes,
            &edited.id,
            json!({"operation":"mesh.separate_parts"}),
        )
        .unwrap();
    let (status, history) = request(
        Method::GET,
        format!("/api/v1/models/{}/versions", original.id),
        Body::empty(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(history["current_asset_id"], original.id);
    assert_eq!(history["items"][0]["asset_id"], branch.id);
    assert_eq!(history["items"][0]["parent_number"], 2);
    assert_eq!(history["items"].as_array().unwrap().len(), 3);
    assert_eq!(
        core.store()
            .read_artifact(&edited.artifacts[0].id)
            .unwrap()
            .bytes,
        bytes
    );
    drop(app);
    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn retired_connected_part_jobs_are_read_only() {
    let root = std::env::temp_dir().join(format!("meshharbor-retired-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let bytes = minimal_triangle_glb();
    let source = core.import_asset("Original.glb", &bytes).unwrap();
    let operation = "mesh.separate_parts";
    let historical = core
        .store()
        .import_derived_asset(
            "Historical parts.glb",
            &bytes,
            &source.id,
            json!({"operation": operation}),
        )
        .unwrap();
    let completed = core
        .store()
        .create_running_job(operation, Some(&source.id), &json!({}))
        .unwrap();
    core.store()
        .finish_job(&completed.id, Ok(json!({ "asset_id": historical.id })))
        .unwrap();
    let failed = core
        .store()
        .create_running_job(operation, Some(&source.id), &json!({}))
        .unwrap();
    core.store()
        .finish_job(
            &failed.id,
            Err(CoreError::OperationUnavailable("Old failure.".into())),
        )
        .unwrap();
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: Arc::new(JobScheduler::default()),
        },
        "token".into(),
    );
    let request = |method: Method, uri: String, body: Body| {
        app.clone().oneshot(
            axum::http::Request::builder()
                .method(method)
                .uri(uri)
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, "Bearer token")
                .header(header::CONTENT_TYPE, "application/json")
                .body(body)
                .unwrap(),
        )
    };
    let completed_response = request(
        Method::GET,
        format!("/api/v1/jobs/{}", completed.id),
        Body::empty(),
    )
    .await
    .unwrap();
    assert_eq!(completed_response.status(), StatusCode::OK);
    let completed_record: meshharbor_core::Job = serde_json::from_slice(
        &completed_response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes(),
    )
    .unwrap();
    assert_eq!(completed_record.result.unwrap()["asset_id"], historical.id);
    let artifact = request(
        Method::GET,
        format!("/api/v1/artifacts/{}", historical.artifacts[0].id),
        Body::empty(),
    )
    .await
    .unwrap();
    assert_eq!(artifact.status(), StatusCode::OK);
    assert_eq!(
        artifact
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .as_ref(),
        bytes
    );

    let new_job = request(
        Method::POST,
        "/api/v1/jobs".into(),
        Body::from(
            json!({
                "operation": operation,
                "input": { "asset_id": source.id },
                "parameters": {}
            })
            .to_string(),
        ),
    )
    .await
    .unwrap();
    assert_eq!(new_job.status(), StatusCode::METHOD_NOT_ALLOWED);
    let retry = request(
        Method::POST,
        format!("/api/v1/jobs/{}/retry", failed.id),
        Body::from("{}"),
    )
    .await
    .unwrap();
    assert_eq!(retry.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(core.store().list_jobs(10).unwrap().len(), 2);
    drop(app);
    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn api_rejects_malformed_png_without_persisting_an_asset() {
    let root = std::env::temp_dir().join(format!(
        "meshharbor-invalid-upload-{}",
        uuid::Uuid::new_v4()
    ));
    let core = OperationCore::open(&root).unwrap();
    let app = api_router(
        AppState {
            core,
            scheduler: Arc::new(JobScheduler::default()),
        },
        "token".into(),
    );
    let response = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/api/v1/assets?filename=truncated.png")
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, "Bearer token")
                .body(Body::from(b"\x89PNG\r\n\x1a\n".to_vec()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    let reopened = OperationCore::open(&root).unwrap();
    assert!(reopened.store().list_assets(10).unwrap().is_empty());
    drop(reopened);
    std::fs::remove_dir_all(root).unwrap();
}
use axum::body::Body;
use http_body_util::BodyExt;
use tower::ServiceExt;

#[tokio::test]
async fn generation_queue_api_swaps_only_live_waiting_generation_jobs() {
    let root = std::env::temp_dir().join(format!("meshharbor-queue-{}", uuid::Uuid::new_v4()));
    let scheduler = Arc::new(JobScheduler::default());
    let core = OperationCore::open(&root).unwrap();
    let first = core
        .store()
        .create_job("image.generate", None, &json!({}))
        .unwrap();
    let mesh = core
        .store()
        .create_job("mesh.cleanup", None, &json!({}))
        .unwrap();
    let second = core
        .store()
        .create_job("image.generate", None, &json!({}))
        .unwrap();
    let interrupted = core
        .store()
        .create_job("image.generate", None, &json!({}))
        .unwrap();
    for job in [&first, &mesh, &second] {
        scheduler.enqueue(&job.id, &job.operation);
    }
    let app = api_router(
        AppState {
            core,
            scheduler: scheduler.clone(),
        },
        "queue-token".into(),
    );
    let request = |method, path: &str, body: Body| {
        axum::http::Request::builder()
            .method(method)
            .uri(path)
            .header(header::HOST, "localhost:7432")
            .header(header::AUTHORIZATION, "Bearer queue-token")
            .header(header::CONTENT_TYPE, "application/json")
            .body(body)
            .unwrap()
    };
    let endpoint = "/api/v1/generation/queue";
    let response = app
        .clone()
        .oneshot(request(Method::GET, endpoint, Body::empty()))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        serde_json::from_slice::<Value>(&body).unwrap(),
        json!([first.id, second.id])
    );
    let swap = |other: &str| {
        request(
            Method::POST,
            endpoint,
            Body::from(json!({"job_id":first.id,"swap_with":other}).to_string()),
        )
    };
    for unavailable in [&interrupted.id, &mesh.id] {
        assert_eq!(
            app.clone()
                .oneshot(swap(unavailable))
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT
        );
    }
    let response = app.clone().oneshot(swap(&second.id)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        serde_json::from_slice::<Value>(&body).unwrap(),
        json!([second.id, first.id])
    );
    let cancel_path = format!("/api/v1/jobs/{}/cancel?queued_only=true", second.id);
    assert_eq!(
        app.oneshot(request(Method::POST, &cancel_path, Body::empty()))
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(scheduler.generation_queue(), [first.id]);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn connected_cli_exposes_features_not_generic_job_submission() {
    for args in [
        vec![
            "meshharbor",
            "engine",
            "mesh",
            "simplify",
            "asset_demo",
            "--target-triangles",
            "40",
        ],
        vec!["meshharbor", "engine", "generation", "image", "asset_demo"],
        vec!["meshharbor", "engine", "generation", "text", "a cup"],
        vec!["meshharbor", "engine", "models", "list"],
    ] {
        assert!(Cli::try_parse_from(args).is_ok());
    }
    for args in [
        vec!["meshharbor", "engine", "jobs", "submit"],
        vec!["meshharbor", "runtime", "setup"],
        vec!["meshharbor", "import", "./test.glb"],
    ] {
        assert!(Cli::try_parse_from(args).is_err());
    }
}

fn data_dir_for_test(os: &str, vars: &[(&str, &str)]) -> PathBuf {
    use std::{collections::HashMap, ffi::OsString};

    let vars = vars
        .iter()
        .map(|(name, value)| (*name, OsString::from(*value)))
        .collect::<HashMap<_, _>>();
    default_data_dir_for(
        os,
        |name| vars.get(name).cloned(),
        PathBuf::from("/temporary"),
    )
}

#[test]
fn data_directory_override_takes_priority_and_empty_values_are_ignored() {
    assert_eq!(
        data_dir_for_test(
            "windows",
            &[
                ("MESHHARBOR_HOME", "/explicit"),
                ("LOCALAPPDATA", "/local-data"),
            ],
        ),
        PathBuf::from("/explicit")
    );
    assert_eq!(
        data_dir_for_test(
            "windows",
            &[("MESHHARBOR_HOME", ""), ("LOCALAPPDATA", "/local-data")],
        ),
        PathBuf::from("/local-data").join("MeshHarbor")
    );
}

#[test]
fn windows_data_directory_falls_back_to_the_user_profile() {
    assert_eq!(
        data_dir_for_test("windows", &[("USERPROFILE", "/profile")]),
        PathBuf::from("/profile")
            .join("AppData")
            .join("Local")
            .join("MeshHarbor")
    );
    assert_eq!(
        data_dir_for_test("windows", &[("LOCALAPPDATA", ""), ("USERPROFILE", "")]),
        PathBuf::from("/temporary").join("MeshHarbor")
    );
}

#[test]
fn macos_and_linux_data_directories_use_their_platform_defaults() {
    assert_eq!(
        data_dir_for_test("macos", &[("HOME", "/profile")]),
        PathBuf::from("/profile")
            .join("Library")
            .join("Application Support")
            .join("MeshHarbor")
    );
    assert_eq!(
        data_dir_for_test("linux", &[("XDG_DATA_HOME", "/xdg")]),
        PathBuf::from("/xdg").join("meshharbor")
    );
    assert_eq!(
        data_dir_for_test("linux", &[("XDG_DATA_HOME", ""), ("HOME", "/profile")]),
        PathBuf::from("/profile")
            .join(".local")
            .join("share")
            .join("meshharbor")
    );
}

#[test]
fn runtime_lock_conflicts_are_retryable_and_services_can_coexist() {
    let _lock_test_guard = DATA_DIR_LOCK_TEST_MUTEX
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let root =
        std::env::temp_dir().join(format!("meshharbor-runtime-lock-{}", uuid::Uuid::new_v4()));
    let service = data_dir_lock::DataDirLock::try_acquire_for_service(&root).unwrap();
    let installer = acquire_runtime_write_lock(&root).unwrap();

    let generation_error = acquire_generation_runtime_lock(&root).unwrap_err();
    assert!(matches!(
        generation_error,
        CoreError::Conflict(message) if message.contains("Retry generation after it finishes")
    ));
    drop(installer);

    let first_reader = acquire_generation_runtime_lock(&root).unwrap();
    let second_reader = acquire_generation_runtime_lock(&root).unwrap();
    let install_error = acquire_runtime_write_lock(&root).unwrap_err();
    assert!(matches!(
        install_error,
        CoreError::Conflict(message) if message.contains("Wait for it to finish and retry")
    ));
    drop(first_reader);
    drop(second_reader);

    let installer_after_readers = acquire_runtime_write_lock(&root).unwrap();
    drop(installer_after_readers);
    drop(service);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn process_mesh_cli_parses_uv_and_render_settings_with_bounds() {
    let uv = Cli::try_parse_from([
        "meshharbor",
        "local",
        "process-mesh",
        "asset_example",
        "--operation",
        "uv.unwrap",
        "--resolution",
        "2048",
        "--padding",
        "12",
    ])
    .unwrap();
    assert!(matches!(
        uv.command,
        Command::Local {
            command: LocalCommand::ProcessMesh {
                resolution: Some(2048),
                padding: Some(12),
                ..
            }
        }
    ));

    let render = Cli::try_parse_from([
        "meshharbor",
        "local",
        "process-mesh",
        "asset_example",
        "--operation",
        "render.optimize",
        "--overdraw-threshold",
        "1.2",
    ])
    .unwrap();
    assert!(matches!(
        render.command,
        Command::Local { command: LocalCommand::ProcessMesh {
            overdraw_threshold: Some(value),
            ..
        } } if (value - 1.2).abs() < 0.0001
    ));

    assert!(
        Cli::try_parse_from([
            "meshharbor",
            "local",
            "process-mesh",
            "asset_example",
            "--operation",
            "uv.unwrap",
            "--resolution",
            "63",
        ])
        .is_err()
    );
    assert!(
        Cli::try_parse_from([
            "meshharbor",
            "local",
            "process-mesh",
            "asset_example",
            "--operation",
            "uv.unwrap",
            "--padding",
            "65",
        ])
        .is_err()
    );

    for (resolution, padding) in [("64", "0"), ("4096", "64")] {
        let cli = Cli::try_parse_from([
            "meshharbor",
            "local",
            "process-mesh",
            "asset_example",
            "--operation",
            "uv.unwrap",
            "--resolution",
            resolution,
            "--padding",
            padding,
        ])
        .unwrap();
        let expected_resolution = resolution.parse::<u32>().unwrap();
        let expected_padding = padding.parse::<u32>().unwrap();
        assert!(matches!(
            cli.command,
            Command::Local { command: LocalCommand::ProcessMesh {
                resolution: Some(parsed_resolution),
                padding: Some(parsed_padding),
                ..
            } } if parsed_resolution == expected_resolution
                && parsed_padding == expected_padding
        ));
    }
    assert!(
        Cli::try_parse_from([
            "meshharbor",
            "local",
            "process-mesh",
            "asset_example",
            "--operation",
            "render.optimize",
            "--overdraw-threshold",
            "1.6",
        ])
        .is_err()
    );

    for (value, expected) in [("1.0", 1.0), ("1.5", 1.5)] {
        let cli = Cli::try_parse_from([
            "meshharbor",
            "local",
            "process-mesh",
            "asset_example",
            "--operation",
            "render.optimize",
            "--overdraw-threshold",
            value,
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Command::Local { command: LocalCommand::ProcessMesh {
                overdraw_threshold: Some(parsed),
                ..
            } } if parsed == expected
        ));
    }
    for value in ["NaN", "inf", "0.99", "1.51"] {
        assert!(
            Cli::try_parse_from([
                "meshharbor",
                "local",
                "process-mesh",
                "asset_example",
                "--operation",
                "render.optimize",
                "--overdraw-threshold",
                value,
            ])
            .is_err(),
            "accepted invalid overdraw threshold {value}"
        );
    }
}

#[test]
fn process_mesh_cli_settings_are_operation_scoped_and_forwarded() {
    assert!(
        validate_process_mesh_cli_options(
            MeshOperation::Cleanup,
            Some(100),
            false,
            None,
            None,
            None,
            None
        )
        .is_err()
    );
    assert!(
        validate_process_mesh_cli_options(
            MeshOperation::Cleanup,
            None,
            false,
            Some(2048),
            None,
            None,
            None
        )
        .is_err()
    );
    assert!(
        validate_process_mesh_cli_options(
            MeshOperation::Cleanup,
            None,
            false,
            None,
            None,
            None,
            Some(1.2)
        )
        .is_err()
    );
    assert!(
        validate_process_mesh_cli_options(
            MeshOperation::UnwrapUv,
            None,
            false,
            Some(2048),
            None,
            Some(12),
            None
        )
        .is_ok()
    );
    assert!(
        validate_process_mesh_cli_options(
            MeshOperation::UnwrapUv,
            None,
            false,
            None,
            Some(80),
            None,
            None
        )
        .is_err()
    );
    assert!(
        validate_process_mesh_cli_options(
            MeshOperation::VoxelRemesh,
            None,
            false,
            None,
            Some(80),
            None,
            None
        )
        .is_ok()
    );
    assert!(
        validate_process_mesh_cli_options(
            MeshOperation::OptimizeRendering,
            None,
            false,
            None,
            None,
            None,
            Some(1.2)
        )
        .is_ok()
    );

    let automatic =
        process_mesh_cli_parameters(MeshOperation::Retopology, None, None, None, None, None);
    assert_eq!(automatic, json!({}));
    let targeted =
        process_mesh_cli_parameters(MeshOperation::Retopology, Some(12), None, None, None, None);
    assert_eq!(targeted, json!({"target_quads": 12}));
    let uv_defaults =
        process_mesh_cli_parameters(MeshOperation::UnwrapUv, None, None, None, None, None);
    assert_eq!(uv_defaults["resolution"], 1024);
    assert_eq!(uv_defaults["padding"], 8);
    let uv_custom = process_mesh_cli_parameters(
        MeshOperation::UnwrapUv,
        None,
        Some(2048),
        None,
        Some(12),
        None,
    );
    assert_eq!(uv_custom["resolution"], 2048);
    assert_eq!(uv_custom["padding"], 12);
    let voxel =
        process_mesh_cli_parameters(MeshOperation::VoxelRemesh, None, None, Some(80), None, None);
    assert_eq!(voxel, json!({"resolution": 80}));
    let render = process_mesh_cli_parameters(
        MeshOperation::OptimizeRendering,
        None,
        None,
        None,
        None,
        Some(1.2),
    );
    let forwarded_threshold = render["overdraw_threshold"].as_f64().unwrap();
    assert!((forwarded_threshold - 1.2).abs() < 0.000001);
}

#[test]
fn process_mesh_cli_parses_bounded_voxel_resolution() {
    for (value, valid) in [("15", false), ("16", true), ("160", true), ("161", false)] {
        let parsed = Cli::try_parse_from([
            "meshharbor",
            "local",
            "process-mesh",
            "asset_example",
            "--operation",
            "mesh.voxel_remesh",
            "--voxel-resolution",
            value,
        ]);
        assert_eq!(parsed.is_ok(), valid, "{value}");
    }
}

#[test]
fn jobs_cli_parses_read_only_history_commands() {
    let list =
        Cli::try_parse_from(["meshharbor", "engine", "jobs", "list", "--limit", "200"]).unwrap();
    assert!(matches!(
        list.command,
        Command::Engine {
            command: engine_client::Command::Jobs {
                action: engine_client::Jobs::List {
                    limit: Some(200),
                    ..
                }
            },
            ..
        }
    ));
    assert!(Cli::try_parse_from(["meshharbor", "engine", "jobs", "show", "job_example"]).is_ok());
}

#[test]
fn job_history_queries_are_read_only_and_persist_across_reopen() {
    let root =
        std::env::temp_dir().join(format!("meshharbor-job-history-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let queued = core
        .store()
        .create_job("mesh.cleanup", None, &json!({}))
        .unwrap();
    let running = core
        .store()
        .create_job("mesh.simplify", None, &json!({}))
        .unwrap();
    core.store()
        .update_job(
            &running.id,
            meshharbor_core::JobState::Running,
            25,
            None,
            None,
        )
        .unwrap();

    let before = read_job_history(&core, 200).unwrap();
    assert_eq!(read_job_history(&core, 0).unwrap().len(), 1);
    assert_eq!(
        read_job_record(&core, "job_missing")
            .unwrap_err()
            .to_string(),
        "not found: Job 'job_missing' was not found."
    );
    for job in &before {
        let current = read_job_record(&core, &job.id).unwrap();
        assert_eq!(current.state, job.state);
        assert_eq!(current.progress, job.progress);
        assert_eq!(current.updated_at, job.updated_at);
    }

    drop(core);
    let reopened = OperationCore::open(&root).unwrap();
    let persisted = read_job_history(&reopened, 200).unwrap();
    assert!(persisted.iter().any(|job| job.id == queued.id));
    let persisted_running = read_job_record(&reopened, &running.id).unwrap();
    assert_eq!(persisted_running.state, meshharbor_core::JobState::Running);
    assert_eq!(persisted_running.progress, 25);
    drop(reopened);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn interrupted_job_recovery_requires_an_explicit_stopped_process_acknowledgement() {
    assert!(Cli::try_parse_from(["meshharbor", "recover-jobs"]).is_err());
    assert!(
        Cli::try_parse_from([
            "meshharbor",
            "recover-jobs",
            "--confirm-no-running-meshharbor",
        ])
        .is_ok()
    );
}

#[tokio::test]
async fn startup_records_tool_detection_without_queuing_a_download() {
    let root = std::env::temp_dir().join(format!("meshharbor-detect-{}", uuid::Uuid::new_v4()));
    let service = open_job_service(&root).await.unwrap();
    let discovery =
        RuntimeDiscovery::start(service.state.core.clone(), HuggingFaceStatuses::default());
    discovery.wait().await;
    assert!(!discovery.pending());
    assert!(root.join("model-environment/tools-v3.json").is_file());
    assert!(!root.join("model-environment/huggingface").exists());
    assert!(service.state.core.store().list_jobs(20).unwrap().is_empty());
    drop(service);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn startup_recovers_dead_owners_without_disturbing_a_live_service() {
    use data_dir_lock::DataDirLock;
    use meshharbor_core::JobState;

    let root = std::env::temp_dir().join(format!("meshharbor-job-owner-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let legacy = core
        .store()
        .create_running_job("mesh.cleanup", None, &json!({}))
        .unwrap();
    let live = open_job_service(&root).await.unwrap();
    assert_eq!(
        read_job_record(&core, &legacy.id).unwrap().state,
        JobState::Failed
    );
    let (live_job, live_permit) = live
        .state
        .scheduler
        .submit(live.state.core.store(), "mesh.cleanup", None, &json!({}))
        .unwrap();
    let dead_owner = uuid::Uuid::new_v4();
    let dead_lock = DataDirLock::try_acquire_for_job_owner(&root, dead_owner).unwrap();
    let interrupted = core
        .store()
        .create_owned_job(
            RuntimeJobKind::InstallModel("pixal3d-mlx").operation(),
            None,
            &json!({}),
            true,
            Some(&dead_owner.to_string()),
        )
        .unwrap();
    core.store()
        .request_job_cancellation(&interrupted.id, false)
        .unwrap();
    drop(dead_lock);

    let restarted = open_job_service(&root).await.unwrap();
    assert_eq!(
        read_job_record(&restarted.state.core, &live_job.id)
            .unwrap()
            .state,
        JobState::Running
    );
    let recovered = read_job_record(&restarted.state.core, &interrupted.id).unwrap();
    assert_eq!(recovered.state, JobState::Failed);
    assert_eq!(recovered.error.unwrap()["previous_state"], "cancelling");

    drop(live_permit);
    drop((core, restarted, live));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn validates_base64_padding() {
    assert_eq!(decode_base64("dGVzdA==").unwrap(), b"test");
    assert!(decode_base64("test===").is_err());
    assert!(decode_base64("dGV$").is_err());
}

#[tokio::test]
async fn huggingface_token_connection_requires_same_origin_studio_and_redacts_bad_input() {
    let root = std::env::temp_dir().join(format!("meshharbor-hf-access-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: Arc::new(JobScheduler::default()),
        },
        "private-test-token".into(),
    );
    for scope in ["mlx", "cuda"] {
        for (origin, dashboard, bearer, status) in [
            (
                Some("http://127.0.0.1:5173"),
                true,
                false,
                StatusCode::FORBIDDEN,
            ),
            (None, true, false, StatusCode::FORBIDDEN),
            (None, false, true, StatusCode::UNAUTHORIZED),
            (
                Some("http://127.0.0.1:7432"),
                false,
                true,
                StatusCode::UNAUTHORIZED,
            ),
            (
                Some("http://127.0.0.1:7432"),
                true,
                false,
                StatusCode::BAD_REQUEST,
            ),
        ] {
            let mut request = axum::http::Request::builder()
                .method(Method::POST)
                .uri(format!("/api/v1/connections/huggingface/{scope}"))
                .header(header::HOST, "127.0.0.1:7432")
                .header(header::CONTENT_TYPE, "application/json");
            if let Some(origin) = origin {
                request = request.header(header::ORIGIN, origin);
            }
            if dashboard {
                request = request.header("x-meshharbor-dashboard", "local-ui-v1");
            }
            if bearer {
                request = request.header(header::AUTHORIZATION, "Bearer private-test-token");
            }
            let response = app
                .clone()
                .oneshot(
                    request
                        .body(Body::from(r#"{"hf_secret_fixture":true}"#))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), status);
            let body = response.into_body().collect().await.unwrap().to_bytes();
            assert!(!String::from_utf8_lossy(&body).contains("hf_secret_fixture"));
        }
    }
    assert!(core.store().list_jobs(20).unwrap().is_empty());
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn catalog_installs_require_authorization_and_confirmation() {
    let root = std::env::temp_dir().join(format!("meshharbor-catalog-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: Arc::new(JobScheduler::default()),
        },
        "private-test-token".into(),
    );
    for (backend, confirmed, dashboard, bearer, expected) in [
        ("trellis2-mlx", true, false, false, StatusCode::UNAUTHORIZED),
        ("trellis2-mlx", false, true, false, StatusCode::BAD_REQUEST),
        ("trellis2-mlx", true, false, true, StatusCode::BAD_REQUEST),
        ("geosam2-mlx", false, false, true, StatusCode::BAD_REQUEST),
        ("geosam2-cuda", false, true, false, StatusCode::BAD_REQUEST),
        ("unknown-mlx", true, false, true, StatusCode::BAD_REQUEST),
    ] {
        let mut request = axum::http::Request::builder()
            .method(Method::POST)
            .uri(format!("/api/v1/runtime/{backend}/install"))
            .header(header::HOST, "127.0.0.1:7432")
            .header(header::ORIGIN, "http://127.0.0.1:7432")
            .header(header::CONTENT_TYPE, "application/json");
        if dashboard {
            request = request.header("x-meshharbor-dashboard", "local-ui-v1");
        }
        if bearer {
            request = request.header(header::AUTHORIZATION, "Bearer private-test-token");
        }
        let response = app
            .clone()
            .oneshot(
                request
                    .body(Body::from(
                        json!({"confirmed": confirmed, "confirm_gated_access": false}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected);
    }
    assert!(core.store().list_jobs(20).unwrap().is_empty());
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn removed_submit_routes_and_unapproved_download_retry_cannot_queue_jobs() {
    let root = tempfile::tempdir().unwrap();
    let core = OperationCore::open(root.path()).unwrap();
    let backend = if cfg!(target_os = "macos") {
        "pixal3d-mlx"
    } else {
        "pixal3d-cuda"
    };
    let retry_without_confirmation =
        match core.package_install_job(backend, OptionalPackage::Camera) {
            Ok(_) => StatusCode::BAD_REQUEST,
            // Another reason that comes first: this computer cannot run it.
            Err(_) => StatusCode::UNPROCESSABLE_ENTITY,
        };
    let saved = core
        .store()
        .create_running_job(
            RuntimeJobKind::InstallPackage(backend, OptionalPackage::Camera).operation(),
            None,
            &json!({"backend_id": backend}),
        )
        .unwrap();
    core.store()
        .finish_job(&saved.id, Err(CoreError::Cancelled))
        .unwrap();
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: Arc::default(),
        },
        "token".into(),
    );
    for (path, payload, expected) in [
        (
            "/api/v1/jobs".to_owned(),
            json!({"operation":"mesh.cleanup"}),
            StatusCode::METHOD_NOT_ALLOWED,
        ),
        (
            "/api/v1/runtime/pixal3d-mlx/setup".to_owned(),
            json!({}),
            StatusCode::NOT_FOUND,
        ),
        (
            "/api/v1/assets/example/cleanup".to_owned(),
            json!({"target_triangles":32}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            "/api/v1/runtime/pixal3d-mlx/install".to_owned(),
            json!({"confirmed":true,"package":"multiview"}),
            StatusCode::BAD_REQUEST,
        ),
        (
            format!("/api/v1/jobs/{}/retry", saved.id),
            json!({}),
            retry_without_confirmation,
        ),
    ] {
        let response = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .method(Method::POST)
                    .uri(&path)
                    .header(header::HOST, "localhost:7432")
                    .header(header::AUTHORIZATION, "Bearer token")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected, "{path}");
    }
    assert_eq!(core.store().list_jobs(10).unwrap().len(), 1);
}

#[tokio::test]
async fn environment_setup_requires_authorization_and_explicit_confirmation() {
    let root =
        std::env::temp_dir().join(format!("meshharbor-environment-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: Arc::new(JobScheduler::default()),
        },
        "private-test-token".into(),
    );
    for (confirmed, dashboard, bearer, origin, expected) in [
        (
            true,
            false,
            false,
            Some("http://127.0.0.1:7432"),
            StatusCode::UNAUTHORIZED,
        ),
        (
            false,
            true,
            false,
            Some("http://127.0.0.1:7432"),
            StatusCode::BAD_REQUEST,
        ),
        (false, false, true, None, StatusCode::BAD_REQUEST),
        (
            true,
            false,
            true,
            Some("http://127.0.0.1:5173"),
            StatusCode::FORBIDDEN,
        ),
    ] {
        let mut request = axum::http::Request::builder()
            .method(Method::POST)
            .uri("/api/v1/runtime/environment/setup")
            .header(header::HOST, "127.0.0.1:7432")
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(origin) = origin {
            request = request.header(header::ORIGIN, origin);
        }
        if bearer {
            request = request.header(header::AUTHORIZATION, "Bearer private-test-token");
        }
        if dashboard {
            request = request.header("x-meshharbor-dashboard", "local-ui-v1");
        }
        let response = app
            .clone()
            .oneshot(
                request
                    .body(Body::from(json!({"confirmed":confirmed}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected);
    }
    assert!(core.store().list_jobs(20).unwrap().is_empty());
    assert!(!core.runtime_doctor().environment.ready);
    drop(app);
    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn repart_views_need_authorization_a_suitable_model_and_an_installed_backend() {
    let root = std::env::temp_dir().join(format!("meshharbor-views-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let mesh = core
        .import_asset("triangle.glb", &minimal_triangle_glb())
        .unwrap();
    let image = core.import_asset("photo.png", &minimal_png()).unwrap();
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: Arc::new(JobScheduler::default()),
        },
        "private-test-token".into(),
    );
    let send = async |method: Method, path: String, body: Body, authorized: bool| {
        let mut request = axum::http::Request::builder()
            .method(method)
            .uri(format!("/api/v1/assets/{path}"))
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::HOST, "127.0.0.1:7432");
        if authorized {
            request = request.header(header::AUTHORIZATION, "Bearer private-test-token");
        }
        let response = app
            .clone()
            .oneshot(request.body(body).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        (status, body)
    };
    let ask = async |method: Method, asset: &str, view: &str, authorized: bool| {
        let path = format!("{asset}/repart-views{view}");
        let (status, body) = send(method, path, Body::empty(), authorized).await;
        let body: Value = serde_json::from_slice(&body).unwrap();
        (status, body)
    };

    let (status, _) = ask(Method::GET, &mesh.id, "", false).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let (status, body) = ask(Method::GET, &mesh.id, "", true).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({"ready": false, "count": 12, "size": 1024}));
    let (status, _) = ask(Method::GET, &image.id, "", true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = ask(Method::GET, &mesh.id, "/0", true).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = ask(Method::GET, &mesh.id, "/12", true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, body) = ask(Method::POST, &mesh.id, "", true).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(body["error"].as_str().unwrap().contains("GeoSAM2"));

    let preview = async |asset: &str, selection: Value, authorized: bool| {
        let path = format!("{asset}/repart/preview");
        send(
            Method::POST,
            path,
            Body::from(selection.to_string()),
            authorized,
        )
        .await
    };
    let selection = json!({"view": 0, "include": [[512, 400]]});
    let (status, _) = preview(&mesh.id, selection.clone(), false).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = preview(&image.id, selection.clone(), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = preview(&mesh.id, json!({"view": 0, "include": []}), true).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, body) = preview(&mesh.id, selection, true).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(String::from_utf8_lossy(&body).contains("GeoSAM2"));
    assert!(core.store().list_jobs(20).unwrap().is_empty());
    drop(app);
    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn repart_is_offered_only_with_an_installed_backend() {
    let root = std::env::temp_dir().join(format!("meshharbor-repart-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let doctor = core.runtime_doctor();
    let repart = doctor
        .model_catalog
        .iter()
        .find(|model| model.id == "geosam2")
        .unwrap();
    assert_eq!(repart.category, ModelCategory::Repart);
    assert_eq!(repart.backend_ids, ["geosam2-mlx", "geosam2-cuda"]);
    for backend in doctor
        .model_backends
        .iter()
        .filter(|backend| repart.backend_ids.contains(&backend.id))
    {
        assert!(!backend.ready);
        assert!(!doctor.operations.contains(&"mesh.repart".into()));
        assert!(backend.generation.is_none());
        let job = core.catalog_install_job(&backend.id, false);
        if backend.installable {
            let job = job.unwrap();
            assert_eq!(job.operation(), "runtime.models.install");
            assert_eq!(job.backend_id(), backend.id);
        } else {
            assert!(matches!(job, Err(CoreError::OperationUnavailable(_))));
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn settings_removal_is_confirmed_scoped_and_runtime_locked() {
    let root = std::env::temp_dir().join(format!("meshharbor-settings-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let mlx = root.join("runtimes/pixal3d-mlx");
    let hf = mlx.join("home/.cache/huggingface");
    let partial = hf.join("hub/models--TencentARC--Pixal3D/blobs/partial.incomplete");
    let dino = hf.join("hub/models--facebook--dinov3-vitl16-pretrain-lvd1689m/blobs/pinned");
    let xet = hf.join("xet/cache");
    let naf = mlx.join("weights/naf_release.safetensors");
    let token = hf.join("token");
    let named_tokens = hf.join("stored_tokens");
    let environment = mlx.join(".venv/bin/python");
    let other_repo = hf.join("hub/models--keep--unrelated/blob");
    let other_profile = root.join("runtimes/pixal3d-cuda/home/.cache/huggingface/token");
    let artifact = root.join("artifacts/keep");
    for path in [
        &partial,
        &dino,
        &xet,
        &naf,
        &token,
        &named_tokens,
        &environment,
        &other_repo,
        &other_profile,
        &artifact,
    ] {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"fixture data").unwrap();
    }
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: Arc::new(JobScheduler::default()),
        },
        "private-test-token".into(),
    );
    let request = |scope: &str, origin: &str, confirmed: bool| {
        let path = if scope == "huggingface" {
            "/api/v1/connections/huggingface/mlx"
        } else {
            "/api/v1/runtime/pixal3d-mlx/model-files"
        };
        axum::http::Request::builder()
            .method(Method::DELETE)
            .uri(path)
            .header(header::HOST, "127.0.0.1:7432")
            .header(header::ORIGIN, origin)
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-meshharbor-dashboard", "local-ui-v1")
            .body(Body::from(json!({"confirmed": confirmed}).to_string()))
            .unwrap()
    };
    let same_origin = "http://127.0.0.1:7432";
    let generation = acquire_generation_runtime_lock(&root).unwrap();
    for (origin, confirmed, expected) in [
        ("http://127.0.0.1:5173", true, StatusCode::FORBIDDEN),
        (same_origin, false, StatusCode::BAD_REQUEST),
        (same_origin, true, StatusCode::CONFLICT),
    ] {
        let response = app
            .clone()
            .oneshot(request("model-files", origin, confirmed))
            .await
            .unwrap();
        assert_eq!(response.status(), expected);
        assert!(partial.is_file());
    }
    drop(generation);

    let removed = app
        .clone()
        .oneshot(request("model-files", same_origin, true))
        .await
        .unwrap();
    assert_eq!(removed.status(), StatusCode::OK);
    let info: RuntimeDoctor =
        serde_json::from_slice(&removed.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let mlx_status = info
        .model_backends
        .iter()
        .find(|backend| backend.id == "pixal3d-mlx")
        .unwrap();
    assert!(!mlx_status.local_files.remove_models_available);
    assert!(mlx_status.local_files.token_saved);
    assert!(
        ![&partial, &dino, &xet, &naf]
            .into_iter()
            .any(|path| path.exists())
    );
    assert!(
        [&token, &named_tokens, &environment, &other_repo, &artifact]
            .into_iter()
            .all(|path| path.is_file())
    );

    let disconnected = app
        .oneshot(request("huggingface", same_origin, true))
        .await
        .unwrap();
    assert_eq!(disconnected.status(), StatusCode::OK);
    assert!(!token.exists());
    assert!(!named_tokens.exists());
    assert!(other_profile.is_file());
    assert!(other_repo.is_file());
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn background_removal_runs_as_a_job_beside_a_generation() {
    let root = std::env::temp_dir().join(format!("meshharbor-matte-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let import = |name, bytes: &[u8]| core.import_asset(name, bytes).unwrap().id;
    let ball = import(
        "ball.png",
        include_bytes!("../../core/tests/fixtures/red_ball.png"),
    );
    let empty = import("empty.png", &minimal_png());
    let mesh = import("model.glb", &minimal_triangle_glb());
    let scheduler = Arc::new(JobScheduler::default());
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: scheduler.clone(),
        },
        "private-test-token".into(),
    );
    let post = async |path: String, body: Value| {
        let request = axum::http::Request::builder()
            .method(Method::POST)
            .uri(format!("/api/v1/{path}"))
            .header(header::HOST, "localhost:7432")
            .header(header::AUTHORIZATION, "Bearer private-test-token")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
    };
    let finished = async |job: Value| {
        for _ in 0..1200 {
            let job = core.store().get_job(job["id"].as_str().unwrap());
            let job = job.unwrap().unwrap();
            if job.state.is_terminal() {
                return job;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        panic!("The job did not finish.");
    };
    let (_, generation) = scheduler
        .submit(core.store(), MODEL_GENERATION_OPERATION, None, &json!({}))
        .unwrap();
    assert!(generation.is_some());

    let (status, job) = post(format!("assets/{ball}/matte"), json!({"crop": true})).await;
    assert_eq!(status, StatusCode::ACCEPTED);
    assert_eq!(job["operation"], "image.matte");
    assert_eq!(job["input_asset_id"], ball);
    assert_eq!(job["parameters"], json!({"crop": true}));
    let job = finished(job).await;
    let result = job.result.unwrap();
    assert_eq!(result["report"]["already_transparent"], false);
    assert!(result["report"]["cropped_to"]["width"].as_u64().unwrap() < 80);
    let cutout = result["asset_id"].as_str().unwrap();
    let saved = core.store().get_asset(cutout).unwrap().unwrap();
    assert_eq!(saved.source_asset_id, Some(ball));

    let (_, job) = post(format!("assets/{cutout}/matte"), json!({})).await;
    let result = finished(job).await.result.unwrap();
    assert_eq!(result["report"]["already_transparent"], true);
    assert_eq!(result["asset_id"], cutout);

    let (_, job) = post(format!("assets/{empty}/matte"), json!({"crop": true})).await;
    let failed = finished(job).await;
    assert_eq!(failed.state, meshharbor_core::JobState::Failed);
    let message = failed.error.unwrap()["message"].to_string();
    assert!(message.contains("No subject was found"), "{message}");
    let (status, retried) = post(format!("jobs/{}/retry", failed.id), json!({})).await;
    assert_eq!(status, StatusCode::ACCEPTED);
    assert_eq!(retried["parameters"], json!({"crop": true}));
    finished(retried).await;

    for (asset, body, expected) in [
        ("asset_missing", json!({}), StatusCode::NOT_FOUND),
        (&mesh, json!({}), StatusCode::BAD_REQUEST),
        (&empty, json!({"size": 1}), StatusCode::UNPROCESSABLE_ENTITY),
    ] {
        let (status, _) = post(format!("assets/{asset}/matte"), body).await;
        assert_eq!(status, expected);
    }
    assert_eq!(core.store().list_assets(10).unwrap().len(), 4);
    drop(generation);
    drop((app, core));
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn preflight_does_not_create_jobs() {
    let root = std::env::temp_dir().join(format!("meshharbor-preflight-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let asset = core
        .import_asset("open-triangle.glb", &minimal_triangle_glb())
        .unwrap();
    let scheduler = Arc::new(JobScheduler::default());
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: scheduler.clone(),
        },
        "private-test-token".into(),
    );
    let endpoint = format!("/api/v1/assets/{}/retopology-preflight", asset.id);
    let request = |uri: &str, body: &'static str, authorized: bool| {
        let mut builder = axum::http::Request::builder()
            .method(Method::POST)
            .uri(uri)
            .header(header::HOST, "localhost:7432")
            .header(header::CONTENT_TYPE, "application/json");
        if authorized {
            builder = builder
                .header(header::ORIGIN, "http://localhost:7432")
                .header("x-meshharbor-dashboard", "local-ui-v1");
        }
        builder.body(Body::from(body)).unwrap()
    };
    let denied = app
        .clone()
        .oneshot(request(&endpoint, "{}", false))
        .await
        .unwrap();
    assert_eq!(denied.status(), StatusCode::FORBIDDEN);
    let invalid = app
        .clone()
        .oneshot(request(&endpoint, r#"{"target_quads":3}"#, true))
        .await
        .unwrap();
    assert_eq!(invalid.status(), StatusCode::BAD_REQUEST);
    let wrong_geometry = app
        .clone()
        .oneshot(request(&endpoint, r#"{"target_quads":12}"#, true))
        .await
        .unwrap();
    assert_eq!(wrong_geometry.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let body = wrong_geometry
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes();
    let error: Value = serde_json::from_slice(&body).unwrap();
    let expected = core
        .preflight_retopology_asset(&asset.id, retopology_options(Some(12)))
        .unwrap_err();
    assert_eq!(error["error"], expected.to_string());

    let permit = scheduler.try_acquire_owned().unwrap();
    let busy = app.oneshot(request(&endpoint, "{}", true)).await.unwrap();
    assert_eq!(busy.status(), StatusCode::CONFLICT);
    drop(permit);
    assert!(core.store().list_jobs(10).unwrap().is_empty());
    let existing = core.store().list_assets(10).unwrap();
    assert_eq!(existing.len(), 1);
    assert_eq!(existing[0].sha256, asset.sha256);
    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn two_models_are_compared_without_a_job() {
    let root = std::env::temp_dir().join(format!("meshharbor-compare-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let import = |name, subdivided| {
        core.import_asset(name, &planar_patch_glb(subdivided))
            .unwrap()
            .id
    };
    let (model, reference) = (import("model.glb", false), import("reference.glb", true));
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: Arc::new(JobScheduler::default()),
        },
        "private-test-token".into(),
    );
    let compare = async |body: Value| {
        let request = axum::http::Request::builder()
            .method(Method::POST)
            .uri(format!("/api/v1/assets/{model}/compare"))
            .header(header::HOST, "localhost:7432")
            .header(header::AUTHORIZATION, "Bearer private-test-token")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
    };
    let (status, report) = compare(json!({"reference_asset_id": reference})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(report["asset_id"], model);
    assert_eq!(report["reference_asset_id"], reference);
    assert_eq!(report["samples"], 100_000);
    assert_eq!(report["model"]["triangles"], 2);
    assert_eq!(report["reference"]["triangles"], 4);
    assert_eq!(report["f_score"]["score"], 1.0);
    assert!(report["hausdorff"]["max"]["relative"].as_f64().unwrap() < 1e-6);
    assert!(core.store().list_jobs(10).unwrap().is_empty());

    for (body, expected) in [
        (
            json!({"reference_asset_id": "asset_missing"}),
            StatusCode::NOT_FOUND,
        ),
        (
            json!({"reference_asset_id": reference, "samples": 1}),
            StatusCode::BAD_REQUEST,
        ),
        (json!({}), StatusCode::UNPROCESSABLE_ENTITY),
        (
            json!({"reference_asset_id": reference, "align": true}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
    ] {
        assert_eq!(compare(body).await.0, expected);
    }
    drop((app, core));
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn rest_api_allows_health_and_same_origin_dashboard_but_rejects_unproven_requests() {
    let root = std::env::temp_dir().join(format!("meshharbor-api-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let app = api_router(
        AppState {
            core,
            scheduler: Arc::new(JobScheduler::default()),
        },
        "correct horse".into(),
    );

    let health = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/v1/health")
                .header(header::HOST, "localhost:7432")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);

    let denied = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/v1/assets")
                .header(header::HOST, "localhost:7432")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);

    let dashboard = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/v1/runtime")
                .header(header::HOST, "localhost:7432")
                .header(header::ORIGIN, "http://localhost:7432")
                .header("x-meshharbor-dashboard", "local-ui-v1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(dashboard.status(), StatusCode::OK);

    let missing_marker = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/v1/runtime")
                .header(header::HOST, "localhost:7432")
                .header(header::ORIGIN, "http://localhost:7432")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_marker.status(), StatusCode::UNAUTHORIZED);

    let missing_origin = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/v1/runtime")
                .header(header::HOST, "localhost:7432")
                .header("x-meshharbor-dashboard", "local-ui-v1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_origin.status(), StatusCode::UNAUTHORIZED);

    let originless_dashboard_post = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/api/v1/assets?filename=originless.png")
                .header(header::HOST, "localhost:7432")
                .header("x-meshharbor-dashboard", "local-ui-v1")
                .body(Body::from(b"not an image".to_vec()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(originless_dashboard_post.status(), StatusCode::FORBIDDEN);

    let originless_bearer_post = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/api/v1/assets?filename=originless.png")
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, "Bearer correct horse")
                .body(Body::from(minimal_png()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(originless_bearer_post.status(), StatusCode::OK);

    let cross_origin_options = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("OPTIONS")
                .uri("/api/v1/jobs")
                .header(header::HOST, "localhost:7432")
                .header(header::ORIGIN, "http://localhost:5173")
                .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
                .header(
                    header::ACCESS_CONTROL_REQUEST_HEADERS,
                    "x-meshharbor-dashboard",
                )
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cross_origin_options.status(), StatusCode::FORBIDDEN);

    let cross_origin_post = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/api/v1/jobs")
                .header(header::HOST, "localhost:7432")
                .header(header::ORIGIN, "http://localhost:5173")
                .header(header::AUTHORIZATION, "Bearer correct horse")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cross_origin_post.status(), StatusCode::FORBIDDEN);

    let untrusted_host = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/v1/runtime")
                .header(header::HOST, "localhost.evil.test:7432")
                .header(header::ORIGIN, "http://localhost.evil.test:7432")
                .header(header::AUTHORIZATION, "Bearer correct horse")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(untrusted_host.status(), StatusCode::FORBIDDEN);

    let same_origin_fetch = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/v1/runtime")
                .header(header::HOST, "localhost:7432")
                .header("sec-fetch-site", "same-origin")
                .header("x-meshharbor-dashboard", "local-ui-v1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(same_origin_fetch.status(), StatusCode::OK);

    let dashboard_upload = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/api/v1/assets?filename=dashboard.png")
                .header(header::HOST, "localhost:7432")
                .header(header::ORIGIN, "http://localhost:7432")
                .header("x-meshharbor-dashboard", "local-ui-v1")
                .body(Body::from(minimal_png()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(dashboard_upload.status(), StatusCode::OK);

    let different_loopback_origin = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/v1/runtime")
                .header(header::HOST, "localhost:7432")
                .header(header::ORIGIN, "http://localhost:5173")
                .header("x-meshharbor-dashboard", "local-ui-v1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(different_loopback_origin.status(), StatusCode::FORBIDDEN);

    let upload = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/api/v1/assets?filename=sample.png")
                .header(header::HOST, "localhost:7432")
                .header(header::ORIGIN, "http://localhost:7432")
                .header(header::AUTHORIZATION, "Bearer correct horse")
                .body(Body::from(minimal_png()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(upload.status(), StatusCode::OK);
    let body = upload.into_body().collect().await.unwrap().to_bytes();
    let asset: Value = serde_json::from_slice(&body).unwrap();
    let asset_id = asset["id"].as_str().unwrap();

    let fetched = app
        .oneshot(
            axum::http::Request::builder()
                .uri(format!("/api/v1/assets/{asset_id}"))
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, "Bearer correct horse")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(fetched.status(), StatusCode::OK);
    drop(fetched);

    let bad_origin = api_router(
        AppState {
            core: OperationCore::open(&root).unwrap(),
            scheduler: Arc::new(JobScheduler::default()),
        },
        "correct horse".into(),
    )
    .oneshot(
        axum::http::Request::builder()
            .uri("/api/v1/runtime")
            .header(header::HOST, "localhost:7432")
            .header(header::ORIGIN, "https://attacker.example")
            .header(header::AUTHORIZATION, "Bearer correct horse")
            .body(Body::empty())
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(bad_origin.status(), StatusCode::FORBIDDEN);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn studio_route_is_loopback_only_and_does_not_expose_api_without_a_token() {
    let root = std::env::temp_dir().join(format!("meshharbor-studio-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let app = api_router(
        AppState {
            core,
            scheduler: Arc::new(JobScheduler::default()),
        },
        "secret".into(),
    );
    let studio = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/")
                .header(header::HOST, "127.0.0.1:7432")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    if STUDIO_ASSETS.is_empty() {
        assert_eq!(studio.status(), StatusCode::SERVICE_UNAVAILABLE);
    } else {
        assert_eq!(studio.status(), StatusCode::OK);
        assert_eq!(
            studio.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/html; charset=utf-8"
        );
    }
    assert_eq!(
        studio.headers().get("content-security-policy").unwrap(),
        STUDIO_CSP
    );
    assert_eq!(studio.headers().get("x-frame-options").unwrap(), "DENY");

    let denied_api = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/v1/not-a-route")
                .header(header::HOST, "127.0.0.1:7432")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(denied_api.status(), StatusCode::UNAUTHORIZED);

    let denied_api_prefix = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/v1")
                .header(header::HOST, "127.0.0.1:7432")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(denied_api_prefix.status(), StatusCode::UNAUTHORIZED);

    let forbidden_origin = app
        .oneshot(
            axum::http::Request::builder()
                .uri("/")
                .header(header::HOST, "127.0.0.1:7432")
                .header(header::ORIGIN, "https://attacker.example")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(forbidden_origin.status(), StatusCode::FORBIDDEN);
    std::fs::remove_dir_all(root).unwrap();
}

pub(super) fn minimal_triangle_glb() -> Vec<u8> {
    planar_patch_glb(false)
}

fn planar_patch_glb(subdivided: bool) -> Vec<u8> {
    let mut binary = Vec::new();
    let mut positions = vec![
        [0.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
    ];
    let indices: &[u16] = if subdivided {
        positions.push([0.5, 0.0, 0.5]);
        &[0, 2, 4, 2, 3, 4, 3, 1, 4, 1, 0, 4]
    } else {
        &[0, 2, 1, 1, 2, 3]
    };
    for position in &positions {
        for component in position {
            binary.extend_from_slice(&component.to_le_bytes());
        }
    }
    let index_offset = binary.len();
    for index in indices {
        binary.extend_from_slice(&index.to_le_bytes());
    }
    let document = json!({
        "asset":{"version":"2.0"},
        "buffers":[{"byteLength":binary.len()}],
        "bufferViews":[
            {"buffer":0,"byteOffset":0,"byteLength":index_offset,"byteStride":12,"target":34962},
            {"buffer":0,"byteOffset":index_offset,"byteLength":indices.len() * 2,"target":34963}
        ],
        "accessors":[
            {"bufferView":0,"componentType":5126,"count":positions.len(),"type":"VEC3"},
            {"bufferView":1,"componentType":5123,"count":indices.len(),"type":"SCALAR"}
        ],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]
    });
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

#[tokio::test]
async fn unreachable_simplification_limit_fails_the_job_without_creating_an_asset() {
    let root = std::env::temp_dir().join(format!("meshharbor-cap-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let source = core
        .import_asset("square.glb", &minimal_triangle_glb())
        .unwrap();
    let submitted = start_mesh_operation_job(
        core.clone(),
        Arc::new(JobScheduler::default()),
        &source.id,
        MeshOperation::Simplify,
        json!({"target_triangles": 1, "max_error": 1.0}),
    )
    .unwrap();
    let mut job = submitted;
    for _ in 0..100 {
        job = core.store().get_job(&job.id).unwrap().unwrap();
        if job.state.is_terminal() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(job.state, meshharbor_core::JobState::Failed);
    assert!(job.result.is_none());
    assert!(
        job.error.unwrap()["message"]
            .as_str()
            .unwrap()
            .contains("1-triangle limit")
    );
    assert_eq!(core.store().list_assets(10).unwrap().len(), 1);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn mesh_routes_reject_unsupported_inputs_before_queueing() {
    let root = tempfile::tempdir().unwrap();
    let core = OperationCore::open(root.path()).unwrap();
    let image = core.import_asset("image.png", &minimal_png()).unwrap();
    let mesh = core
        .import_asset("square.glb", &minimal_triangle_glb())
        .unwrap();
    let discarded = core
        .import_asset("discarded.glb", &minimal_triangle_glb())
        .unwrap();
    core.store()
        .organize(&discarded.id, meshharbor_core::LibraryAction::Trash)
        .unwrap();
    let animated = core
        .store()
        .import_derived_asset(
            "animated.glb",
            &minimal_triangle_glb(),
            &mesh.id,
            json!({"has_animations":true}),
        )
        .unwrap();
    let morph = core
        .store()
        .import_derived_asset(
            "morph.glb",
            &minimal_triangle_glb(),
            &mesh.id,
            json!({"has_morph_targets":true}),
        )
        .unwrap();
    let skinned = core
        .store()
        .import_derived_asset(
            "skin.glb",
            &minimal_triangle_glb(),
            &mesh.id,
            json!({"has_skins":true}),
        )
        .unwrap();
    // Older compressed versions only carried the operation, not the new flag.
    let compressed = core
        .store()
        .import_derived_asset(
            "compressed.glb",
            &minimal_triangle_glb(),
            &mesh.id,
            json!({"operation":"mesh.compress"}),
        )
        .unwrap();
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: Arc::new(JobScheduler::default()),
        },
        "token".into(),
    );
    for (asset, route, data) in [
        (
            &image,
            "simplify",
            json!({"target_triangles":2,"max_error":1.0}),
        ),
        (&image, "cleanup", json!({})),
        (&discarded, "cleanup", json!({})),
        (&morph, "cleanup", json!({})),
        (&skinned, "cleanup", json!({})),
        (&mesh, "simplify", json!({"target_triangles":2})),
        (&mesh, "voxel-remesh", json!({"resolution":161})),
        (&mesh, "unwrap-uv", json!({"padding":99})),
        (
            &mesh,
            "optimize-rendering",
            json!({"overdraw_threshold":0.5}),
        ),
        (&discarded, "simplify", json!({"target_triangles":1})),
        (&compressed, "cleanup", json!({})),
        (&animated, "cleanup", json!({})),
        (
            &animated,
            "simplify",
            json!({"target_triangles":2,"max_error":1.0}),
        ),
    ] {
        let response = app
            .clone()
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri(format!("/api/v1/assets/{}/{route}", asset.id))
                    .header(header::HOST, "localhost:7432")
                    .header(header::AUTHORIZATION, "Bearer token")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(data.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = if asset.id == discarded.id {
            StatusCode::CONFLICT
        } else {
            StatusCode::BAD_REQUEST
        };
        assert_eq!(response.status(), status);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let error = serde_json::from_slice::<Value>(&body).unwrap();
        let message = error["error"].as_str().unwrap();
        if asset.id == discarded.id {
            assert!(message.contains("Restore"));
        } else if asset.id == compressed.id {
            assert!(message.contains("mesh.cleanup") && message.contains("Version history"));
        } else if asset.id == animated.id {
            assert!(message.contains("animated GLB") && message.contains("static GLB"));
        } else if asset.id == mesh.id {
            let key = match route {
                "simplify" => "target_triangles",
                "voxel-remesh" => "resolution",
                "unwrap-uv" => "padding",
                _ => "overdraw_threshold",
            };
            assert!(message.contains(key), "{message}");
        } else if asset.id == morph.id || asset.id == skinned.id {
            assert!(message.contains("skins or morph targets"));
        } else {
            assert!(message.contains("GLB mesh"));
        }
    }
    assert!(core.store().list_jobs(10).unwrap().is_empty());
}

#[tokio::test]
async fn api_job_returns_accepted_and_completes_against_the_shared_core() {
    let root = std::env::temp_dir().join(format!("meshharbor-job-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let source = core
        .import_asset("square.glb", &planar_patch_glb(true))
        .unwrap();
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: Arc::new(JobScheduler::default()),
        },
        "token".into(),
    );
    let body = json!({"target_triangles":2,"max_error":1.0}).to_string();
    let response = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri(format!("/api/v1/assets/{}/simplify", source.id))
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, "Bearer token")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let submitted: meshharbor_core::Job = serde_json::from_slice(&body).unwrap();
    assert_eq!(submitted.state, meshharbor_core::JobState::Running);
    assert_eq!(
        submitted.started_at.as_deref(),
        Some(submitted.created_at.as_str())
    );

    let mut final_job = submitted;
    for _ in 0..100 {
        final_job = core.store().get_job(&final_job.id).unwrap().unwrap();
        if final_job.state.is_terminal() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(
        final_job.state,
        meshharbor_core::JobState::Succeeded,
        "job details: {final_job:?}"
    );
    let result = final_job.result.as_ref().unwrap();
    assert!(result["asset_id"].is_string());
    assert_eq!(result["report"]["triangles_after"], 2);
    assert_eq!(core.store().list_assets(10).unwrap().len(), 2);

    let step_request = |authenticated| {
        let mut request = axum::http::Request::builder()
            .uri(format!("/api/v1/jobs/{}/steps", final_job.id))
            .header(header::HOST, "localhost:7432");
        if authenticated {
            request = request.header(header::AUTHORIZATION, "Bearer token");
        }
        request.body(Body::empty()).unwrap()
    };
    assert_eq!(
        app.clone()
            .oneshot(step_request(false))
            .await
            .unwrap()
            .status(),
        StatusCode::UNAUTHORIZED
    );
    let steps_response = app.clone().oneshot(step_request(true)).await.unwrap();
    assert_eq!(steps_response.status(), StatusCode::OK);
    assert_eq!(steps_response.headers()[header::CACHE_CONTROL], "no-store");
    let steps: Value = serde_json::from_slice(
        &steps_response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes(),
    )
    .unwrap();
    let steps = steps.as_array().unwrap();
    assert_eq!(steps[0]["state"], "running");
    assert!(steps.iter().all(|step| step["state"] != "queued"));
    assert!(steps.iter().any(|step| step["stage"] == "process_mesh"));
    assert_eq!(steps.last().unwrap()["state"], "succeeded");

    let listed_response = app
        .oneshot(
            axum::http::Request::builder()
                .uri("/api/v1/jobs?limit=20")
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, "Bearer token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(listed_response.status(), StatusCode::OK);
    let listed: Vec<meshharbor_core::Job> = serde_json::from_slice(
        &listed_response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes(),
    )
    .unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].id, final_job.id);
    assert_eq!(listed[0].state, meshharbor_core::JobState::Succeeded);
    assert_eq!(
        core.store().get_job(&final_job.id).unwrap().unwrap().state,
        meshharbor_core::JobState::Succeeded,
        "listing jobs must not mutate their persisted state"
    );
    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn image_generation_job_route_validates_the_reviewed_profile_without_starting_inference() {
    let root =
        std::env::temp_dir().join(format!("meshharbor-generate-api-{}", uuid::Uuid::new_v4()));
    let core = OperationCore::open(&root).unwrap();
    let source = core.import_asset("source.png", &minimal_png()).unwrap();
    let app = api_router(
        AppState {
            core,
            scheduler: Arc::new(JobScheduler::default()),
        },
        "token".into(),
    );
    let body = json!({
        "input":{"kind":"image","asset_id":source.id},
        "parameters":{"backend_id":"pixal3d-mlx","resolution":1024}
    })
    .to_string();
    let response = app
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/api/v1/generation")
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, "Bearer token")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        serde_json::from_slice::<Value>(&response.into_body().collect().await.unwrap().to_bytes())
            .unwrap()["error"],
        "invalid request: resolution is fixed at 512 for pixal3d-mlx."
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn cli_generate_requires_exactly_one_input() {
    for arguments in [
        vec!["meshharbor", "local", "generate", "asset_demo"],
        vec![
            "meshharbor",
            "local",
            "generate",
            "--prompt",
            "a ceramic cup",
        ],
        vec![
            "meshharbor",
            "local",
            "generate",
            "--prompt",
            "a ceramic cup",
            "--backend-id",
            "trellis-text-cuda",
        ],
    ] {
        assert!(Cli::try_parse_from(arguments).is_ok());
    }
    assert!(Cli::try_parse_from(["meshharbor", "local", "generate"]).is_err());
    assert!(
        Cli::try_parse_from([
            "meshharbor",
            "local",
            "generate",
            "asset_demo",
            "--prompt",
            "a cup"
        ])
        .is_err()
    );
}

#[tokio::test]
async fn model_generation_checks_everything_known_before_it_queues_a_job() {
    let root = std::env::temp_dir().join(format!(
        "meshharbor-model-generate-api-{}",
        uuid::Uuid::new_v4()
    ));
    let core = OperationCore::open(&root).unwrap();
    let source = core.import_asset("source.png", &minimal_png()).unwrap();
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: Arc::default(),
        },
        "token".into(),
    );
    let submit = |input: Value, backend_id: &str| {
        app.clone().oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/api/v1/generation")
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, "Bearer token")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "input": input,
                        "parameters": { "backend_id": backend_id },
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
    };
    for input in [
        json!({"kind":"text","prompt":"  "}),
        json!({"kind":"text","prompt":"가".repeat(1366)}),
        json!({"kind":"text","prompt":"a\u{0}cup"}),
    ] {
        assert_eq!(
            submit(input, "pixal3d-mlx").await.unwrap().status(),
            StatusCode::BAD_REQUEST
        );
    }
    let response = submit(
        json!({"kind":"text","prompt":"a private draft"}),
        "pixal3d-mlx",
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let error = response.into_body().collect().await.unwrap().to_bytes();
    let error = String::from_utf8_lossy(&error);
    assert!(error.contains("does not support text-to-3D"));
    assert!(!error.contains("a private draft"));
    let response = submit(json!({"kind":"text","prompt":"a private draft"}), "auto")
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let error = response.into_body().collect().await.unwrap().to_bytes();
    let error = String::from_utf8_lossy(&error);
    assert!(error.contains("trellis-text-") || error.contains("not supported on this host"));
    assert!(!error.contains("a private draft"));
    assert!(core.store().list_jobs(10).unwrap().is_empty());
    assert_eq!(core.store().list_assets(10).unwrap().len(), 1);

    // Several models from one request: only for local backends, and 2 to 8.
    let variants = |backend_id: &str, count: u64| {
        app.clone().oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/api/v1/generation/variants")
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, "Bearer token")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "input": {"kind": "image", "asset_id": source.id},
                        "parameters": {"backend_id": backend_id},
                        "count": count,
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
    };
    for (backend_id, count) in [("auto", 1), ("auto", 9), ("tripo-h31", 2)] {
        let response = variants(backend_id, count).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
    assert!(core.store().list_jobs(10).unwrap().is_empty());

    // Nothing is installed here, which the request says instead of a failed job.
    let input = json!({"kind":"image","asset_id":source.id});
    let response = submit(input, "auto").await.unwrap();
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert!(core.store().list_jobs(10).unwrap().is_empty());
    drop(app);
    drop(core);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn cli_output_refuses_existing_files_and_preserves_contents() {
    let root = std::env::temp_dir().join(format!("meshharbor-cli-output-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let existing = root.join("existing.glb");
    let sentinel = b"do not overwrite";
    std::fs::write(&existing, sentinel).unwrap();

    let preflight = preflight_cli_output_paths(Some(&existing), None).unwrap_err();
    assert!(matches!(preflight, CoreError::Conflict(_)));
    let write = write_cli_output(&existing, b"replacement").unwrap_err();
    assert!(matches!(write, CoreError::Conflict(_)));
    assert_eq!(std::fs::read(&existing).unwrap(), sentinel);

    let new_path = root.join("new.glb");
    preflight_cli_output_paths(Some(&new_path), None).unwrap();
    let written_path = write_cli_output(&new_path, b"new output").unwrap();
    assert_eq!(
        written_path,
        std::fs::canonicalize(&root).unwrap().join("new.glb")
    );
    assert_eq!(std::fs::read(&new_path).unwrap(), b"new output");

    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[test]
fn cli_output_refuses_symlink_destinations_without_touching_targets() {
    use std::os::unix::fs::symlink;

    let root =
        std::env::temp_dir().join(format!("meshharbor-cli-symlink-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let target = root.join("protected.glb");
    let sentinel = b"protected data";
    std::fs::write(&target, sentinel).unwrap();
    let link = root.join("linked.glb");
    symlink(&target, &link).unwrap();

    let preflight = preflight_cli_output_paths(Some(&link), None).unwrap_err();
    assert!(matches!(preflight, CoreError::Conflict(_)));
    let write = write_cli_output(&link, b"replacement").unwrap_err();
    assert!(matches!(write, CoreError::Conflict(_)));
    assert_eq!(std::fs::read(&target).unwrap(), sentinel);
    assert_eq!(std::fs::read(&link).unwrap(), sentinel);

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn cli_mesh_output_paths_reject_lexical_aliases_before_processing() {
    let root = std::env::temp_dir().join(format!("meshharbor-cli-pair-{}", uuid::Uuid::new_v4()));
    let nested = root.join("nested");
    std::fs::create_dir_all(&nested).unwrap();
    let output = nested.join("../same.glb");
    let quad_output = root.join("same.glb");

    let error = preflight_cli_output_paths(Some(&output), Some(&quad_output)).unwrap_err();
    assert!(matches!(error, CoreError::InvalidInput(_)));
    assert!(!root.join("same.glb").exists());

    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[test]
fn cli_output_failure_preserves_a_replacement_destination() {
    let root =
        std::env::temp_dir().join(format!("meshharbor-cli-failure-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let destination = root.join("failed.glb");
    let moved = root.join("original.partial");
    let replacement = b"replacement from a competing writer";

    let error = write_cli_output_with(&destination, b"original output", |file, path, bytes| {
        std::io::Write::write_all(file, &bytes[..8])?;
        std::fs::rename(path, &moved)?;
        std::fs::write(path, replacement)?;
        Err(std::io::Error::other("injected write failure"))
    })
    .unwrap_err();
    match error {
        CoreError::Io(error) => assert!(error.to_string().contains("may be incomplete")),
        other => panic!("expected an I/O error, got {other:?}"),
    }
    assert_eq!(std::fs::read(&destination).unwrap(), replacement);
    assert_eq!(std::fs::read(&moved).unwrap(), b"original");

    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(windows)]
#[test]
fn cli_output_paths_reject_windows_case_only_aliases() {
    let root = std::env::temp_dir().join(format!(
        "meshharbor-cli-case-alias-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&root).unwrap();
    let output = root.join("mesh.glb");
    let quad_output = root.join("MESH.GLB");

    let error = preflight_cli_output_paths(Some(&output), Some(&quad_output)).unwrap_err();
    assert!(matches!(error, CoreError::InvalidInput(_)));
    assert!(!output.exists());
    assert!(!quad_output.exists());

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn cli_output_creation_is_race_safe() {
    let root = std::env::temp_dir().join(format!("meshharbor-cli-race-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let destination = root.join("race.glb");
    let barrier = Arc::new(std::sync::Barrier::new(3));

    let first_path = destination.clone();
    let first_barrier = Arc::clone(&barrier);
    let first = std::thread::spawn(move || {
        first_barrier.wait();
        match write_cli_output(&first_path, b"first") {
            Ok(_) => Ok(true),
            Err(CoreError::Conflict(_)) => Ok(false),
            Err(error) => Err(error.to_string()),
        }
    });
    let second_path = destination.clone();
    let second_barrier = Arc::clone(&barrier);
    let second = std::thread::spawn(move || {
        second_barrier.wait();
        match write_cli_output(&second_path, b"second") {
            Ok(_) => Ok(true),
            Err(CoreError::Conflict(_)) => Ok(false),
            Err(error) => Err(error.to_string()),
        }
    });

    barrier.wait();
    let results = [
        first.join().unwrap().unwrap(),
        second.join().unwrap().unwrap(),
    ];
    assert_eq!(results.iter().filter(|written| **written).count(), 1);
    let written = std::fs::read(&destination).unwrap();
    assert!(written == b"first" || written == b"second");

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn mcp_export_is_confined_to_the_configured_directory() {
    let root = tempfile::tempdir().unwrap();
    let export_root = root.path().join("exports");
    let target = export_root.join("result.glb");
    assert_eq!(
        canonical_mcp_export_path(root.path(), &target)
            .unwrap()
            .file_name(),
        target.file_name()
    );
    assert!(canonical_mcp_export_path(root.path(), std::path::Path::new("result.glb")).is_err());
    assert!(canonical_mcp_export_path(root.path(), &root.path().join("escape.glb")).is_err());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(root.path(), export_root.join("linked")).unwrap();
        assert!(
            canonical_mcp_export_path(root.path(), &export_root.join("linked/result.glb")).is_err()
        );
    }
}

#[tokio::test]
async fn waiting_requests_and_event_streams_follow_jobs_until_shutdown() {
    use std::time::{Duration, Instant};

    let root = tempfile::tempdir().unwrap();
    let core = OperationCore::open(root.path()).unwrap();
    let scheduler = Arc::new(JobScheduler::default());
    let app = api_router(
        AppState {
            core: core.clone(),
            scheduler: scheduler.clone(),
        },
        "token".into(),
    );
    let get = |uri: String| {
        app.clone().oneshot(
            axum::http::Request::builder()
                .uri(uri)
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, "Bearer token")
                .body(Body::empty())
                .unwrap(),
        )
    };
    let start_job = || {
        core.store()
            .create_owned_job("mesh.cleanup", None, &json!({}), true, None)
            .unwrap()
            .id
    };
    let state = async |response: axum::response::Response| {
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice::<Value>(&bytes).unwrap()["state"].clone()
    };

    let mut events = get("/api/v1/events".into()).await.unwrap();
    assert_eq!(
        events.headers()[header::CONTENT_TYPE],
        "text/event-stream",
        "{events:?}"
    );
    let mut next_event = async || {
        let frame = tokio::time::timeout(Duration::from_secs(10), events.body_mut().frame())
            .await
            .expect("an event or the end of the stream")?;
        Some(String::from_utf8(frame.unwrap().into_data().unwrap().to_vec()).unwrap())
    };
    let changed = "event: jobs\ndata: {}\n\n";
    assert_eq!(next_event().await.unwrap(), changed);

    // Without a wait the current record comes back at once.
    let job = start_job();
    assert_eq!(next_event().await.unwrap(), changed);
    let response = get(format!("/api/v1/jobs/{job}")).await.unwrap();
    assert_eq!(state(response).await, "running");

    let started = Instant::now();
    let (response, ()) = tokio::join!(get(format!("/api/v1/jobs/{job}?wait_seconds=30")), async {
        tokio::time::sleep(Duration::from_millis(50)).await;
        // An unrelated change must not end the wait.
        core.store()
            .update_running_job_stage(&job, "load_mesh")
            .unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        core.store()
            .finish_job(&job, Ok(json!({"asset_id": null})))
            .unwrap();
    });
    assert_eq!(state(response.unwrap()).await, "succeeded");
    assert!(started.elapsed() < Duration::from_secs(20));
    assert_eq!(next_event().await.unwrap(), changed);

    // Shutdown must not wait for a client that is still following a job.
    let job = start_job();
    let (response, ()) = tokio::join!(get(format!("/api/v1/jobs/{job}?wait_seconds=30")), async {
        tokio::time::sleep(Duration::from_millis(50)).await;
        scheduler.stop(core.store()).unwrap();
    });
    assert_eq!(state(response.unwrap()).await, "running");
    assert!(started.elapsed() < Duration::from_secs(20));
    while next_event().await.is_some() {}
}
