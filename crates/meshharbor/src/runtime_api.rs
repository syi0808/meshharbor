//! Model runtimes, their Hugging Face connections and the locks that protect them.
use std::sync::Arc;

use axum::{
    Extension, Json,
    extract::{Path, State, rejection::JsonRejection},
    http::{StatusCode, header},
    response::IntoResponse,
};
use meshharbor_core::{
    CoreError, MODEL_GENERATION_OPERATION, OperationCore, Pixal3dProfile, RuntimeJobKind,
};
use schemars::JsonSchema;
use serde::Deserialize;
use tokio::task;

use crate::{
    actions, cloud_generation, data_dir_lock,
    huggingface_status::{self, HuggingFaceStatuses},
    job_api::start_runtime_job,
    job_scheduler::JobScheduler,
    server::{ApiError, AppState, RuntimeDiscovery, blocking},
};

pub(crate) async fn api_runtime(
    State(state): State<AppState>,
    Extension(discovery): Extension<RuntimeDiscovery>,
    Extension(statuses): Extension<HuggingFaceStatuses>,
) -> Result<impl IntoResponse, ApiError> {
    let runtime = task::spawn_blocking(move || {
        // Read the signal first: never return a stale manifest marked complete.
        let detecting = discovery.pending();
        let mut runtime = state.core.runtime_doctor();
        runtime.environment.detecting = detecting;
        statuses.decorate(&mut runtime);
        cloud_generation::RuntimeReport::new(runtime, state.core.store().root())
    })
    .await
    .map_err(|_| CoreError::OperationUnavailable("Runtime discovery worker failed.".into()))?;
    Ok(([(header::CACHE_CONTROL, "no-store")], Json(runtime)))
}

pub(crate) async fn api_runtime_jobs(
    State(state): State<AppState>,
    Path(backend): Path<String>,
) -> Result<Json<Vec<meshharbor_core::Job>>, ApiError> {
    Ok(Json(
        blocking(move || state.core.store().list_runtime_jobs(&backend)).await?,
    ))
}

async fn run_retopology_preflight(
    core: OperationCore,
    scheduler: Arc<JobScheduler>,
    asset_id: String,
    options: meshharbor_core::QuadRetopologyOptions,
) -> Result<meshharbor_core::QuadRetopologyPreflight, CoreError> {
    let permit = scheduler.try_acquire_owned().map_err(|_| {
        CoreError::Conflict(
            "MeshHarbor is busy. Retry the retopology check after the current operation.".into(),
        )
    })?;
    task::spawn_blocking(move || {
        let _permit = permit;
        core.preflight_retopology_asset(&asset_id, options)
    })
    .await
    .map_err(|_| CoreError::OperationUnavailable("Retopology preflight worker failed.".into()))?
}

pub(crate) async fn api_retopology_preflight(
    State(state): State<AppState>,
    Path(asset_id): Path<String>,
    Json(options): Json<meshharbor_core::QuadRetopologyOptions>,
) -> Result<Json<meshharbor_core::QuadRetopologyPreflight>, ApiError> {
    Ok(Json(
        run_retopology_preflight(state.core, state.scheduler, asset_id, options).await?,
    ))
}

pub(crate) async fn api_quadriflow_backend_status(
    State(state): State<AppState>,
) -> Result<Json<meshharbor_core::QuadriFlowBackendStatus>, ApiError> {
    Ok(Json(
        blocking(move || Ok(state.core.quadriflow_backend_status())).await?,
    ))
}

pub(crate) async fn api_install_quadriflow_backend(
    State(state): State<AppState>,
) -> Result<Json<meshharbor_core::QuadriFlowInstallResult>, ApiError> {
    let core = state.core;
    let installed = task::spawn_blocking(move || core.install_quadriflow_backend())
        .await
        .map_err(|error| {
            ApiError(CoreError::OperationUnavailable(format!(
                "QuadriFlow installer worker failed: {error}"
            )))
        })??;
    Ok(Json(installed))
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct HuggingFaceConnectionRequest {
    token: Option<String>,
}

pub(crate) async fn api_huggingface_connection(
    State(state): State<AppState>,
    Extension(statuses): Extension<HuggingFaceStatuses>,
    Path(scope): Path<actions::AccountScope>,
    payload: Result<Json<HuggingFaceConnectionRequest>, JsonRejection>,
) -> Result<impl IntoResponse, ApiError> {
    let Json(payload) = payload
        .map_err(|_| CoreError::InvalidInput("Invalid Hugging Face connection request.".into()))?;
    check_huggingface_connection(state, statuses, scope.into(), payload.token).await
}

pub(crate) async fn api_check_huggingface_connection(
    State(state): State<AppState>,
    Extension(statuses): Extension<HuggingFaceStatuses>,
    Path(scope): Path<actions::AccountScope>,
) -> Result<impl IntoResponse, ApiError> {
    check_huggingface_connection(state, statuses, scope.into(), None).await
}

async fn check_huggingface_connection(
    state: AppState,
    statuses: HuggingFaceStatuses,
    profile: Pixal3dProfile,
    token: Option<String>,
) -> Result<impl IntoResponse, ApiError> {
    let access = task::spawn_blocking(move || {
        let root = state.core.store().root();
        let _runtime_lock = if token.is_some() {
            acquire_runtime_write_lock(root)?
        } else {
            acquire_generation_runtime_lock(root)?
        };
        let result = huggingface_status::check_connection(root, profile, token.as_deref());
        if token.is_none()
            || matches!(
                result,
                Ok(meshharbor_core::HuggingFaceConnection::Connected)
            )
        {
            statuses.record_account(root, profile, result.as_ref().ok());
        }
        result
    })
    .await
    .map_err(|_| {
        CoreError::OperationUnavailable("Hugging Face connection worker failed.".into())
    })??;
    Ok(([(header::CACHE_CONTROL, "no-store")], Json(access)))
}

pub(crate) async fn api_model_access(
    State(state): State<AppState>,
    Extension(statuses): Extension<HuggingFaceStatuses>,
    Path(scope): Path<actions::AccountScope>,
) -> Result<impl IntoResponse, ApiError> {
    let profile = Pixal3dProfile::from(scope);
    let access = task::spawn_blocking(move || {
        let root = state.core.store().root();
        let _runtime_lock = acquire_generation_runtime_lock(root)?;
        let result = huggingface_status::check_access(root, profile);
        statuses.record_access(profile, result.as_ref().ok());
        result
    })
    .await
    .map_err(|_| CoreError::OperationUnavailable("Model access worker failed.".into()))??;
    Ok(([(header::CACHE_CONTROL, "no-store")], Json(access)))
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct RuntimeRemovalConfirmation {
    confirmed: bool,
}

pub(crate) async fn api_disconnect_huggingface(
    State(state): State<AppState>,
    Extension(statuses): Extension<HuggingFaceStatuses>,
    Path(scope): Path<actions::AccountScope>,
    Json(confirmation): Json<RuntimeRemovalConfirmation>,
) -> Result<Json<cloud_generation::RuntimeReport>, ApiError> {
    let profile = Pixal3dProfile::from(scope);
    remove_runtime_files(state.core, confirmation, statuses.clone(), move |core| {
        profile.disconnect_huggingface(core.store().root())?;
        statuses.disconnected(profile);
        Ok(())
    })
    .await
}

pub(crate) async fn api_remove_model_files(
    State(state): State<AppState>,
    Extension(statuses): Extension<HuggingFaceStatuses>,
    Path(backend): Path<String>,
    Json(confirmation): Json<RuntimeRemovalConfirmation>,
) -> Result<Json<cloud_generation::RuntimeReport>, ApiError> {
    remove_runtime_files(state.core, confirmation, statuses, move |core| {
        core.remove_model_files(&backend)
    })
    .await
}

async fn remove_runtime_files(
    core: OperationCore,
    confirmation: RuntimeRemovalConfirmation,
    statuses: HuggingFaceStatuses,
    remove: impl FnOnce(&OperationCore) -> Result<(), CoreError> + Send + 'static,
) -> Result<Json<cloud_generation::RuntimeReport>, ApiError> {
    if !confirmation.confirmed {
        return Err(CoreError::InvalidInput(
            "Confirm removal before changing local runtime files.".into(),
        )
        .into());
    }
    let runtime = task::spawn_blocking(move || {
        let root = core.store().root();
        let _runtime_lock = acquire_runtime_write_lock(root)?;
        remove(&core)?;
        let mut runtime = core.runtime_doctor();
        statuses.decorate(&mut runtime);
        Ok::<_, CoreError>(cloud_generation::RuntimeReport::new(runtime, root))
    })
    .await
    .map_err(|_| {
        CoreError::OperationUnavailable("Local runtime file removal worker failed.".into())
    })??;
    Ok(Json(runtime))
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct EnvironmentSetupConfirmation {
    confirmed: bool,
}

pub(crate) async fn api_start_model_environment(
    State(state): State<AppState>,
    Json(confirmation): Json<EnvironmentSetupConfirmation>,
) -> Result<(StatusCode, Json<meshharbor_core::Job>), ApiError> {
    if !confirmation.confirmed {
        return Err(CoreError::InvalidInput(
            "Confirm before setting up the shared environment.".into(),
        )
        .into());
    }
    let job = blocking(move || {
        start_runtime_job(
            state.core,
            state.scheduler,
            RuntimeJobKind::EnvironmentSetup,
        )
    })
    .await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

pub(crate) async fn api_start_catalog_install(
    State(state): State<AppState>,
    Path(backend): Path<String>,
    Json(confirmation): Json<actions::InstallBackend>,
) -> Result<(StatusCode, Json<meshharbor_core::Job>), ApiError> {
    if !confirmation.confirmed {
        return Err(CoreError::InvalidInput(
            "Review the model terms and confirm installation first.".into(),
        )
        .into());
    }
    let job = blocking(move || {
        let kind = match confirmation.package {
            actions::RuntimePackage::Base => state
                .core
                .catalog_install_job(&backend, confirmation.confirm_gated_access)?,
            actions::RuntimePackage::Multiview if backend == "pixal3d-cuda" => {
                RuntimeJobKind::CudaInstallMultiview
            }
            actions::RuntimePackage::Multiview => {
                return Err(CoreError::InvalidInput(
                    "This backend has no multiview package.".into(),
                ));
            }
        };
        start_runtime_job(state.core, state.scheduler, kind)
    })
    .await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

pub(crate) async fn api_operations(
    State(state): State<AppState>,
) -> Result<Json<Vec<meshharbor_core::OperationDescriptor>>, ApiError> {
    let operations = task::spawn_blocking(move || {
        let mut operations = state.core.list_operations();
        if let Some(generation) = operations
            .iter_mut()
            .find(|operation| operation.id == MODEL_GENERATION_OPERATION)
        {
            generation.implemented |=
                cloud_generation::Provider::any_connected(state.core.store().root());
            generation.summary =
                "Generate a GLB with a ready local model or a connected cloud provider.".into();
        }
        operations
    })
    .await
    .map_err(|_| CoreError::OperationUnavailable("Operation discovery worker failed.".into()))?;
    Ok(Json(operations))
}

fn map_runtime_lock_error(error: std::io::Error, message: &str) -> CoreError {
    if error.kind() == std::io::ErrorKind::WouldBlock {
        CoreError::Conflict(message.into())
    } else {
        CoreError::Io(error)
    }
}

pub(crate) fn acquire_runtime_write_lock(
    root: &std::path::Path,
) -> Result<data_dir_lock::DataDirLock, CoreError> {
    data_dir_lock::DataDirLock::try_acquire_for_runtime(root).map_err(|error| {
        map_runtime_lock_error(
            error,
            "Another MeshHarbor operation is using managed runtime files or shared caches in this data directory. Wait for it to finish and retry.",
        )
    })
}

pub(crate) fn acquire_generation_runtime_lock(
    root: &std::path::Path,
) -> Result<data_dir_lock::DataDirLock, CoreError> {
    data_dir_lock::DataDirLock::try_acquire_for_generation(root).map_err(|error| {
        map_runtime_lock_error(
            error,
            "A MeshHarbor runtime setup, download, login, or conversion is changing this data directory. Retry generation after it finishes.",
        )
    })
}
