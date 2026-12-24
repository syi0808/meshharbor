use std::path::PathBuf;

use axum::{
    Json,
    body::Bytes,
    extract::{Path, Query, State},
    http::{HeaderMap, header},
    response::{IntoResponse, Response},
};
use clap::Subcommand;
use meshharbor_core::{CoreError, LibraryAction, LibraryStatus, MAX_ASSET_BYTES, Store};
use schemars::JsonSchema;
use serde::Deserialize;

use tokio::task;

use crate::{
    BoxError, data_dir_lock,
    server::{ApiError, AppState},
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
                "Stop the engine and other local commands before emptying Trash.".into(),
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
            println!("Removed {} unshared files.", store.empty_trash_exclusive()?)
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
        task::spawn_blocking(move || state.core.store().library_status(query.cursor.as_deref()))
            .await
            .map_err(worker_error)??;
    Ok(Json(status))
}

pub(super) async fn organize(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(action): Json<LibraryAction>,
) -> Result<Json<meshharbor_core::Asset>, ApiError> {
    let asset = task::spawn_blocking(move || state.core.store().organize(&id, action))
        .await
        .map_err(worker_error)??;
    Ok(Json(asset))
}

fn worker_error(_: task::JoinError) -> CoreError {
    CoreError::OperationUnavailable("Library worker stopped unexpectedly.".into())
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(super) struct UploadQuery {
    filename: String,
}

pub(super) async fn api_list_asset_page(
    State(state): State<AppState>,
    Query(query): Query<AssetPageQuery>,
) -> Result<Json<meshharbor_core::AssetPage>, ApiError> {
    let page = task::spawn_blocking(move || {
        state.core.store().list_assets_page(
            query.limit.unwrap_or(50),
            query.cursor.as_deref(),
            query.q.as_deref(),
            query.kind,
            query.derived,
        )
    })
    .await
    .map_err(worker_error)??;
    Ok(Json(page))
}

pub(super) async fn api_list_model_page(
    State(state): State<AppState>,
    Query(query): Query<ModelPageQuery>,
) -> Result<Json<meshharbor_core::AssetPage>, ApiError> {
    let page = task::spawn_blocking(move || {
        state.core.store().list_models_page(
            query.limit.unwrap_or(50),
            query.cursor.as_deref(),
            query.q.as_deref(),
            query.generated,
        )
    })
    .await
    .map_err(worker_error)??;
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
    Ok(Json(state.core.store().list_model_versions(
        &model_id,
        query.limit.unwrap_or(20),
        query.before,
    )?))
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
    Ok(Json(
        state
            .core
            .store()
            .restore_model_version(&model_id, &body.asset_id)?,
    ))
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
        task::spawn_blocking(move || state.core.import_asset(&query.filename, &body))
            .await
            .map_err(worker_error)??,
    ))
}

pub(super) async fn api_get_asset(
    State(state): State<AppState>,
    Path(asset_id): Path<String>,
) -> Result<Json<meshharbor_core::Asset>, ApiError> {
    state
        .core
        .store()
        .get_asset(&asset_id)?
        .map(Json)
        .ok_or_else(|| {
            ApiError(CoreError::NotFound(format!(
                "Asset '{asset_id}' was not found."
            )))
        })
}

pub(super) async fn api_read_artifact(
    State(state): State<AppState>,
    Path(artifact_id): Path<String>,
) -> Result<Response, ApiError> {
    let content = task::spawn_blocking(move || state.core.store().read_artifact(&artifact_id))
        .await
        .map_err(worker_error)??;
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        content
            .artifact
            .mime_type
            .parse()
            .unwrap_or(header::HeaderValue::from_static("application/octet-stream")),
    );
    headers.insert(
        header::CONTENT_LENGTH,
        content
            .bytes
            .len()
            .to_string()
            .parse()
            .unwrap_or(header::HeaderValue::from_static("0")),
    );
    Ok((headers, content.bytes).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
