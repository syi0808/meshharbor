use std::{path::PathBuf, time::Duration};

use axum::{
    Json,
    body::Bytes,
    extract::{Path, Query, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use clap::Subcommand;
use meshharbor_core::{
    CoreError, LibraryAction, LibraryStatus, MAX_ASSET_BYTES, OperationCore, Store,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    BoxError, data_dir_lock,
    model_import::import_file,
    server::{ApiError, AppState, blocking},
};

#[derive(Debug, Subcommand)]
pub(super) enum Command {
    /// Copy the library and history into a new directory (no keys or runtimes).
    Backup { destination: PathBuf },
    /// Restore a trusted snapshot into a new --data-dir. Never overwrites a store.
    Restore { backup: PathBuf },
    /// Show artifact usage and the items in Trash.
    Status,
    /// Permanently remove trashed items and their unshared files. Preview by default.
    EmptyTrash {
        #[arg(long)]
        confirm: bool,
    },
    /// Preview old finished jobs; --confirm permanently removes their records and
    /// logs. Models, images and cloud jobs that may still be retrievable are kept.
    PruneJobs {
        /// Keep jobs that finished within this many days.
        #[arg(long, value_name = "DAYS")]
        older_than: u32,
        #[arg(long)]
        confirm: bool,
    },
}

const SECONDS_PER_DAY: u64 = 24 * 60 * 60;
const LOG_DAYS_ENV: &str = "MESHHARBOR_JOB_LOG_DAYS";

/// How long to keep the command logs of finished jobs. `None` keeps them forever.
fn job_log_age(configured: Option<&str>) -> Result<Option<Duration>, BoxError> {
    let days = match configured {
        None | Some("") => 30,
        Some(days) => days.parse::<u32>().map_err(|_| {
            format!("{LOG_DAYS_ENV} must be a number of days, or 0 to keep job logs.")
        })?,
    };
    Ok((days > 0).then(|| Duration::from_secs(u64::from(days) * SECONDS_PER_DAY)))
}

/// Empties old command logs now and once a day, which are most of the history's size.
pub(super) fn clear_old_job_logs(core: OperationCore) -> Result<Option<AbortOnDrop>, BoxError> {
    let configured = std::env::var(LOG_DAYS_ENV).ok();
    let Some(age) = job_log_age(configured.as_deref())? else {
        return Ok(None);
    };
    Ok(Some(AbortOnDrop(tokio::spawn(async move {
        loop {
            let core = core.clone();
            match blocking(move || core.store().clear_job_logs(age)).await {
                Ok(0) => {}
                Ok(commands) => tracing::info!(commands, "Cleared old job logs"),
                Err(error) => tracing::warn!(%error, "Could not clear old job logs"),
            }
            tokio::time::sleep(Duration::from_secs(SECONDS_PER_DAY)).await;
        }
    }))))
}

pub(super) struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

pub(super) fn run(command: Command, root: &std::path::Path) -> Result<(), BoxError> {
    if let Command::Restore { backup } = command {
        Store::restore_snapshot(&backup, root)?;
        println!("Library restored to {}", root.display());
        return Ok(());
    }
    if !root.join("meshharbor.sqlite3").is_file() {
        return Err("No library was found in the selected data directory.".into());
    }
    let _lock = if matches!(command, Command::EmptyTrash { confirm: true }) {
        data_dir_lock::DataDirLock::try_acquire_for_recovery(root).map_err(|_| {
            CoreError::Conflict(
                "Stop the engine and other local commands first, or empty Trash in Studio under Manage library."
                    .into(),
            )
        })?
    } else {
        data_dir_lock::DataDirLock::try_acquire_for_service(root)?
    };
    let store = Store::open(root)?;
    match command {
        Command::Backup { destination } => {
            store.backup_snapshot(&destination)?;
            println!("Library backed up to {}", destination.display());
        }
        Command::Status | Command::EmptyTrash { confirm: false } => {
            let page = store.library_overview()?;
            println!("{}", serde_json::to_string_pretty(&page)?);
            if matches!(command, Command::EmptyTrash { .. }) {
                eprintln!(
                    "Preview only. --confirm permanently removes all items in Trash, their versions and unshared files."
                );
            }
        }
        Command::EmptyTrash { confirm: true } => {
            println!("Removed {} unshared files.", store.empty_trash(None)?)
        }
        Command::PruneJobs {
            older_than,
            confirm,
        } => {
            let age = Duration::from_secs(u64::from(older_than) * SECONDS_PER_DAY);
            let summary = store.prune_job_history(age, confirm)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
            if !confirm {
                eprintln!("Preview only. --confirm permanently removes these job records.");
            }
        }
        Command::Restore { .. } => unreachable!(),
    }
    Ok(())
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(super) struct TrashQuery {
    cursor: Option<String>,
}

pub(super) async fn status(
    State(state): State<AppState>,
    Query(query): Query<TrashQuery>,
) -> Result<Json<LibraryStatus>, ApiError> {
    let status =
        blocking(move || state.core.store().library_status(query.cursor.as_deref())).await?;
    Ok(Json(status))
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct EmptyTrash {
    /// True only after the owner agreed to delete these items permanently.
    confirmed: bool,
    /// The `trash_count` the owner was shown.
    trash_count: u64,
}

#[derive(Debug, Serialize, JsonSchema)]
pub(super) struct EmptiedTrash {
    /// Deleted files. Those shared with other assets are kept.
    removed_files: u64,
}

pub(super) async fn empty_trash(
    State(state): State<AppState>,
    Json(request): Json<EmptyTrash>,
) -> Result<Json<EmptiedTrash>, ApiError> {
    if !request.confirmed {
        return Err(ApiError(CoreError::InvalidInput(
            "Emptying Trash permanently deletes its items and needs the owner's confirmation."
                .into(),
        )));
    }
    let removed_files =
        blocking(move || state.core.store().empty_trash(Some(request.trash_count))).await?;
    Ok(Json(EmptiedTrash { removed_files }))
}

pub(super) async fn organize(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(action): Json<LibraryAction>,
) -> Result<Json<meshharbor_core::Asset>, ApiError> {
    let asset = blocking(move || state.core.store().organize(&id, action)).await?;
    Ok(Json(asset))
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(super) struct UploadQuery {
    filename: String,
}

pub(super) async fn api_list_asset_page(
    State(state): State<AppState>,
    Query(query): Query<AssetPageQuery>,
) -> Result<Json<meshharbor_core::AssetPage>, ApiError> {
    let page = blocking(move || {
        state.core.store().list_assets_page(
            query.limit.unwrap_or(50),
            query.cursor.as_deref(),
            query.q.as_deref(),
            query.kind,
            query.derived,
        )
    })
    .await?;
    Ok(Json(page))
}

pub(super) async fn api_list_model_page(
    State(state): State<AppState>,
    Query(query): Query<ModelPageQuery>,
) -> Result<Json<meshharbor_core::AssetPage>, ApiError> {
    let page = blocking(move || {
        state.core.store().list_models_page(
            query.limit.unwrap_or(50),
            query.cursor.as_deref(),
            query.q.as_deref(),
            query.generated,
        )
    })
    .await?;
    Ok(Json(page))
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct ModelPageQuery {
    limit: Option<usize>,
    cursor: Option<String>,
    q: Option<String>,
    generated: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct AssetPageQuery {
    limit: Option<usize>,
    cursor: Option<String>,
    q: Option<String>,
    kind: Option<meshharbor_core::AssetKind>,
    derived: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(super) struct ModelVersionsQuery {
    limit: Option<usize>,
    before: Option<u64>,
}

pub(super) async fn api_model_versions(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
    Query(query): Query<ModelVersionsQuery>,
) -> Result<Json<meshharbor_core::ModelVersionPage>, ApiError> {
    let page = blocking(move || {
        state
            .core
            .store()
            .list_model_versions(&model_id, query.limit.unwrap_or(20), query.before)
    })
    .await?;
    Ok(Json(page))
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct RestoreModelVersion {
    asset_id: String,
}

pub(super) async fn api_restore_model_version(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
    Json(body): Json<RestoreModelVersion>,
) -> Result<Json<meshharbor_core::Asset>, ApiError> {
    let asset = blocking(move || {
        state
            .core
            .store()
            .restore_model_version(&model_id, &body.asset_id)
    })
    .await?;
    Ok(Json(asset))
}

pub(super) async fn api_import_asset(
    State(state): State<AppState>,
    Query(query): Query<UploadQuery>,
    body: Bytes,
) -> Result<Json<meshharbor_core::Asset>, ApiError> {
    if body.len() > MAX_ASSET_BYTES {
        return Err(ApiError(CoreError::InvalidInput(format!(
            "Asset exceeds the {} MiB request limit.",
            MAX_ASSET_BYTES / (1024 * 1024)
        ))));
    }
    Ok(Json(
        import_file(&state.core, query.filename, body.into()).await?,
    ))
}

pub(super) async fn api_get_asset(
    State(state): State<AppState>,
    Path(asset_id): Path<String>,
) -> Result<Json<meshharbor_core::Asset>, ApiError> {
    let asset = blocking(move || {
        state
            .core
            .store()
            .get_asset(&asset_id)?
            .ok_or_else(|| CoreError::NotFound(format!("Asset '{asset_id}' was not found.")))
    })
    .await?;
    Ok(Json(asset))
}

pub(super) async fn api_read_artifact(
    State(state): State<AppState>,
    Path(artifact_id): Path<String>,
    request: HeaderMap,
) -> Result<Response, ApiError> {
    let (artifact, bytes) = blocking(move || {
        let store = state.core.store();
        let artifact = store.get_artifact(&artifact_id)?;
        // The hash names the content, so a client that already has it needs
        // neither a disk read nor a transfer.
        let bytes = if already_held(&request, &artifact.sha256) {
            None
        } else {
            Some(store.read_artifact_bytes(&artifact)?)
        };
        Ok((artifact, bytes))
    })
    .await?;
    let mut headers = HeaderMap::new();
    headers.insert(
        header::ETAG,
        format!("\"{}\"", artifact.sha256)
            .parse()
            .expect("a hex digest is a valid header value"),
    );
    // Let a browser keep a private copy, but have every use pass the access
    // checks and confirm that the artifact still exists.
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, no-cache"),
    );
    let Some(bytes) = bytes else {
        return Ok((StatusCode::NOT_MODIFIED, headers).into_response());
    };
    headers.insert(
        header::CONTENT_TYPE,
        artifact
            .mime_type
            .parse()
            .unwrap_or(HeaderValue::from_static("application/octet-stream")),
    );
    Ok((headers, bytes).into_response())
}

fn already_held(request: &HeaderMap, sha256: &str) -> bool {
    request
        .get_all(header::IF_NONE_MATCH)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(|tag| tag.trim().trim_start_matches("W/"))
        .any(|tag| tag == "*" || tag.trim_matches('"') == sha256)
}

#[cfg(test)]
mod tests {
    use axum::{body::Body, http::Request};
    use http_body_util::BodyExt;
    use serde_json::json;
    use tower::ServiceExt;

    use super::*;

    #[test]
    fn job_logs_are_kept_for_a_month_unless_configured() {
        let days = |days: u64| Some(Duration::from_secs(days * SECONDS_PER_DAY));
        assert_eq!(job_log_age(None).unwrap(), days(30));
        assert_eq!(job_log_age(Some("")).unwrap(), days(30));
        assert_eq!(job_log_age(Some("7")).unwrap(), days(7));
        assert_eq!(job_log_age(Some("0")).unwrap(), None);
        assert!(job_log_age(Some("never")).is_err());
    }

    #[tokio::test]
    async fn emptying_trash_needs_the_owners_confirmation_of_what_is_in_it() {
        let root = tempfile::tempdir().unwrap();
        let core = meshharbor_core::OperationCore::open(root.path()).unwrap();
        let asset = core
            .import_asset("model.glb", &crate::tests::minimal_triangle_glb())
            .unwrap();
        core.store()
            .organize(&asset.id, LibraryAction::Trash)
            .unwrap();
        let app = crate::server::api_router(
            AppState {
                core: core.clone(),
                scheduler: std::sync::Arc::default(),
            },
            "token".into(),
        );
        for (body, expected) in [
            (json!({"trash_count": 1}), StatusCode::UNPROCESSABLE_ENTITY),
            (
                json!({"confirmed": false, "trash_count": 1}),
                StatusCode::BAD_REQUEST,
            ),
            (
                json!({"confirmed": true, "trash_count": 2}),
                StatusCode::CONFLICT,
            ),
            (json!({"confirmed": true, "trash_count": 1}), StatusCode::OK),
        ] {
            assert!(core.store().get_asset(&asset.id).unwrap().is_some());
            let request = Request::post("/api/v1/library/empty-trash")
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, "Bearer token")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), expected, "{body}");
        }
        assert!(core.store().get_asset(&asset.id).unwrap().is_none());
    }

    #[tokio::test]
    async fn artifact_downloads_are_revalidated_by_hash_without_reading_the_file() {
        let root = tempfile::tempdir().unwrap();
        let core = meshharbor_core::OperationCore::open(root.path()).unwrap();
        let bytes = crate::tests::minimal_triangle_glb();
        let asset = core.import_asset("model.glb", &bytes).unwrap();
        let artifact = &asset.artifacts[0];
        let file = core.store().artifact_path(&artifact.id).unwrap();
        let app = crate::server::api_router(
            AppState {
                core,
                scheduler: std::sync::Arc::default(),
            },
            "token".into(),
        );
        let get = |known: Option<String>, token: &str| {
            let mut request = Request::get(format!("/api/v1/artifacts/{}", artifact.id))
                .header(header::HOST, "localhost:7432")
                .header(header::AUTHORIZATION, format!("Bearer {token}"));
            if let Some(known) = known {
                request = request.header(header::IF_NONE_MATCH, known);
            }
            app.clone().oneshot(request.body(Body::empty()).unwrap())
        };

        let first = get(None, "token").await.unwrap();
        assert_eq!(first.status(), StatusCode::OK);
        assert_eq!(first.headers()[header::CONTENT_TYPE], "model/gltf-binary");
        assert_eq!(first.headers()[header::CACHE_CONTROL], "private, no-cache");
        let tag = first.headers()[header::ETAG].to_str().unwrap().to_owned();
        assert_eq!(tag, format!("\"{}\"", artifact.sha256));
        assert_eq!(first.into_body().collect().await.unwrap().to_bytes(), bytes);
        let stale = get(Some("\"other\"".into()), "token").await.unwrap();
        assert_eq!(stale.status(), StatusCode::OK);

        std::fs::remove_file(file).unwrap();
        for known in [tag.clone(), format!("W/{tag}"), format!("\"other\", {tag}")] {
            let held = get(Some(known), "token").await.unwrap();
            assert_eq!(held.status(), StatusCode::NOT_MODIFIED);
            assert_eq!(held.headers()[header::ETAG], tag);
            assert!(
                held.into_body()
                    .collect()
                    .await
                    .unwrap()
                    .to_bytes()
                    .is_empty()
            );
        }
        let missing = get(None, "token").await.unwrap();
        assert_eq!(missing.status(), StatusCode::CONFLICT);
        let denied = get(Some(tag), "wrong").await.unwrap();
        assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
    }

    #[test]
    fn restores_history_and_verified_artifacts_but_never_keys_or_existing_directories() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("source");
        let backup = temp.path().join("backup");
        let restored = temp.path().join("restored");
        let store = Store::open(&root).unwrap();
        let bytes = crate::tests::minimal_triangle_glb();
        let a = store.import_asset("model.glb", &bytes).unwrap();
        let extra = store
            .add_artifact(&a.id, "other", "text/plain", b"extra")
            .unwrap();
        store
            .organize(
                &a.id,
                LibraryAction::Rename {
                    name: "label".into(),
                },
            )
            .unwrap();
        std::fs::write(root.join("private-key"), "not included").unwrap();
        let job = store
            .create_running_job("mesh.cleanup", Some(&a.id), &json!({}))
            .unwrap();
        store.finish_job(&job.id, Ok(json!({}))).unwrap();
        run(
            Command::Backup {
                destination: backup.clone(),
            },
            &root,
        )
        .unwrap();
        assert!(!backup.join("private-key").exists());
        assert!(
            run(
                Command::Backup {
                    destination: backup.clone()
                },
                &root
            )
            .is_err()
        );
        assert!(
            run(
                Command::Restore {
                    backup: backup.clone()
                },
                &root
            )
            .is_err()
        );
        run(
            Command::Restore {
                backup: backup.clone(),
            },
            &restored,
        )
        .unwrap();
        let restored = Store::open(restored).unwrap();
        assert_eq!(
            restored.read_artifact(&a.artifacts[0].id).unwrap().bytes,
            bytes
        );
        assert_eq!(restored.read_artifact(&extra.id).unwrap().bytes, b"extra");
        assert_eq!(
            restored
                .get_asset(&a.id)
                .unwrap()
                .unwrap()
                .model
                .unwrap()
                .name,
            "label"
        );
        assert!(
            restored
                .get_job(&job.id)
                .unwrap()
                .unwrap()
                .state
                .is_terminal()
        );
        std::fs::write(
            backup
                .join("artifacts")
                .join(&extra.sha256[..2])
                .join(&extra.sha256),
            b"wrong",
        )
        .unwrap();
        let broken = temp.path().join("broken");
        assert!(run(Command::Restore { backup }, &broken).is_err());
        assert!(!broken.exists());
    }
}
