//! Starts and stops the loopback REST server and lists its routes.
use std::{net::SocketAddr, sync::Arc};

use axum::{
    Extension, Json, Router,
    extract::{DefaultBodyLimit, Request},
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use meshharbor_core::{CoreError, MAX_ASSET_BYTES, OperationCore};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::{net::TcpListener, task};

use crate::{
    access::{self, ApiAccess, ApiToken, authenticate},
    asset_export, blender_bridge, browser_login, cloud_generation, data_dir_lock,
    huggingface_status::HuggingFaceStatuses,
    job_api::{
        api_cancel_job, api_cleanup, api_compress, api_generate_model, api_generation_queue,
        api_get_job, api_job_steps, api_lato2_retopology, api_list_jobs, api_optimize_rendering,
        api_retopology, api_retry_job, api_simplify, api_swap_generation_queue, api_unwrap_uv,
        api_voxel_remesh,
    },
    job_scheduler::JobScheduler,
    library, openapi,
    runtime_api::{
        acquire_runtime_write_lock, api_check_huggingface_connection, api_disconnect_huggingface,
        api_huggingface_connection, api_install_quadriflow_backend, api_model_access,
        api_operations, api_quadriflow_backend_status, api_remove_model_files,
        api_retopology_preflight, api_runtime, api_runtime_jobs, api_start_catalog_install,
        api_start_model_environment,
    },
    studio::api_studio_fallback,
};

#[derive(Clone)]
pub(crate) struct AppState {
    pub(crate) core: OperationCore,
    pub(crate) scheduler: Arc<JobScheduler>,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
pub(crate) struct ApiErrorBody {
    pub(crate) error: String,
}

#[derive(Debug)]
pub(crate) struct ApiError(pub(crate) CoreError);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = match self.0 {
            CoreError::InvalidInput(_) => StatusCode::BAD_REQUEST,
            CoreError::NotFound(_) => StatusCode::NOT_FOUND,
            CoreError::OperationUnavailable(_) => StatusCode::UNPROCESSABLE_ENTITY,
            CoreError::Conflict(_) => StatusCode::CONFLICT,
            CoreError::Cancelled => StatusCode::CONFLICT,
            CoreError::Io(_) | CoreError::Sql(_) | CoreError::Json(_) | CoreError::Clock => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
        };
        (
            status,
            Json(ApiErrorBody {
                error: self.0.to_string(),
            }),
        )
            .into_response()
    }
}

impl From<CoreError> for ApiError {
    fn from(value: CoreError) -> Self {
        Self(value)
    }
}

pub(crate) struct JobService {
    pub(crate) state: AppState,
    _service_lock: data_dir_lock::DataDirLock,
    owner_lock: Option<data_dir_lock::DataDirLock>,
    owner: uuid::Uuid,
}

impl Drop for JobService {
    fn drop(&mut self) {
        drop(self.owner_lock.take());
        data_dir_lock::DataDirLock::remove_job_owner_file(
            self.state.core.store().root(),
            self.owner,
        );
    }
}

pub(crate) async fn open_job_service(
    root: &std::path::Path,
) -> Result<JobService, Box<dyn std::error::Error>> {
    use data_dir_lock::DataDirLock;
    use std::io::ErrorKind::WouldBlock;

    let service_lock = loop {
        match DataDirLock::try_acquire_for_recovery(root) {
            Ok(lock) => {
                let core = OperationCore::open(root)?;
                let recovered = core.store().recover_service_jobs(None)?;
                if !recovered.is_empty() {
                    tracing::info!(count = recovered.len(), "Recovered legacy interrupted jobs");
                }
                drop(lock);
            }
            Err(error) if error.kind() == WouldBlock => {}
            Err(error) => return Err(error.into()),
        }
        match DataDirLock::try_acquire_for_service(root) {
            Ok(lock) => break lock,
            Err(error) if error.kind() == WouldBlock => {
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            }
            Err(error) => return Err(error.into()),
        }
    };
    let core = open_operation_core(root)?;
    for saved in core.store().active_job_owners()? {
        let owner = uuid::Uuid::parse_str(&saved)?;
        match DataDirLock::try_acquire_for_job_owner(root, owner) {
            Ok(lock) => {
                let recovered = core.store().recover_service_jobs(Some(&saved))?;
                if !recovered.is_empty() {
                    tracing::info!(count = recovered.len(), "Recovered interrupted jobs");
                }
                drop(lock);
                DataDirLock::remove_job_owner_file(root, owner);
            }
            Err(error) if error.kind() == WouldBlock => {}
            Err(error) => return Err(error.into()),
        }
    }
    let owner = uuid::Uuid::new_v4();
    let owner_lock = DataDirLock::try_acquire_for_job_owner(root, owner)?;
    let scheduler = Arc::new(JobScheduler::owned(owner.to_string()));
    Ok(JobService {
        state: AppState { core, scheduler },
        _service_lock: service_lock,
        owner_lock: Some(owner_lock),
        owner,
    })
}

/// Only runtime consumers wait for startup discovery, never library or CPU routes.
/// Each server has its own signal and retains its data-directory lease until completion.
#[derive(Clone)]
pub(crate) struct RuntimeDiscovery(tokio::sync::watch::Receiver<bool>);

impl RuntimeDiscovery {
    pub(crate) fn start(detection_core: OperationCore, statuses: HuggingFaceStatuses) -> Self {
        let (pending, subscriber) = tokio::sync::watch::channel(true);
        tokio::spawn(async move {
            let root = detection_core.store().root().to_owned();
            match task::spawn_blocking(move || {
                let _runtime_lock = acquire_runtime_write_lock(detection_core.store().root())?;
                detection_core.detect_model_environment()
            })
            .await
            {
                Ok(Ok(_)) => {}
                Ok(Err(error)) => {
                    tracing::warn!(%error, "Could not detect shared model tools at startup")
                }
                Err(error) => tracing::warn!(%error, "Shared model tool detection worker failed"),
            }

            pending.send_replace(false);
            statuses.start(&root);
        });
        Self(subscriber)
    }

    pub(crate) fn pending(&self) -> bool {
        *self.0.borrow()
    }

    pub(crate) async fn wait(&self) {
        let _ = self.0.clone().wait_for(|pending| !pending).await;
    }
}

async fn wait_for_runtime(
    Extension(discovery): Extension<RuntimeDiscovery>,
    request: Request,
    next: Next,
) -> Response {
    discovery.wait().await;
    next.run(request).await
}

pub(crate) async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut terminate) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = terminate.recv() => {}
                _ = tokio::signal::ctrl_c() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

fn stop_jobs(state: &AppState) {
    if let Err(error) = state.scheduler.stop(state.core.store()) {
        tracing::error!(%error, "Could not request job shutdown");
    }
}

pub(crate) fn open_operation_core(root: &std::path::Path) -> Result<OperationCore, CoreError> {
    let core = OperationCore::open(root)?;
    #[cfg(feature = "bundled-quadriflow")]
    let core = core.with_linked_quadriflow_worker()?;
    Ok(core)
}

pub(crate) async fn serve(
    root: &std::path::Path,
    listen: SocketAddr,
    require_auth: bool,
    shutdown: impl Future<Output = ()> + Send + 'static,
    report_startup: impl FnOnce(String),
) -> Result<(), Box<dyn std::error::Error>> {
    if !listen.ip().is_loopback() {
        return Err(
            "Refusing non-loopback bind; remote listening is not implemented in this build.".into(),
        );
    }
    let configured_token = std::env::var("MESHHARBOR_API_TOKEN");
    let listener = TcpListener::bind(listen).await?;
    let listen = listener.local_addr()?;
    let jobs = open_job_service(root).await?;
    let state = &jobs.state;
    let token = ApiToken::resolve(configured_token, require_auth.then_some(root))?;
    let access = if require_auth {
        ApiAccess::required(token.value().into(), access::blender_key(root)?)
    } else {
        ApiAccess::open(token.value().into())
    };
    let statuses = HuggingFaceStatuses::default();
    let discovery = RuntimeDiscovery::start(state.core.clone(), statuses.clone());
    let app = api_router_with_statuses(state.clone(), access, statuses, discovery.clone(), listen);
    report_startup(format!(
        "MeshHarbor REST API listening at http://{listen}; {}",
        token.startup_log(state.core.store().root())
    ));
    let shutdown_state = state.clone();
    let served = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown.await;
            stop_jobs(&shutdown_state);
        })
        .await;
    stop_jobs(state);
    state.scheduler.drain().await;
    discovery.wait().await;
    served?;
    Ok(())
}

#[cfg(test)]
pub(crate) fn api_router(state: AppState, token: String) -> Router {
    api_router_with_access(state, ApiAccess::open(token))
}

#[cfg(test)]
pub(crate) fn api_router_with_access(state: AppState, access: ApiAccess) -> Router {
    api_router_with_statuses(
        state,
        access,
        HuggingFaceStatuses::default(),
        RuntimeDiscovery(tokio::sync::watch::channel(false).1),
        SocketAddr::from(([127, 0, 0, 1], 7432)),
    )
}

fn api_router_with_statuses(
    state: AppState,
    access: ApiAccess,
    statuses: HuggingFaceStatuses,
    discovery: RuntimeDiscovery,
    listen: SocketAddr,
) -> Router {
    Router::new()
        .route(
            "/api/v1/runtime/environment/setup",
            post(api_start_model_environment).layer(DefaultBodyLimit::max(1024)),
        )
        .route(
            "/api/v1/connections/huggingface/{scope}/sessions",
            post(browser_login::start),
        )
        .route(
            "/api/v1/connections/huggingface/{scope}/sessions/{session}",
            get(browser_login::status).delete(browser_login::cancel),
        )
        .route(
            "/api/v1/connections/huggingface/{scope}",
            post(api_huggingface_connection)
                .delete(api_disconnect_huggingface)
                .layer(DefaultBodyLimit::max(2048)),
        )
        .route(
            "/api/v1/connections/huggingface/{scope}/check",
            post(api_check_huggingface_connection),
        )
        .route(
            "/api/v1/connections/huggingface/{scope}/model-access",
            post(api_model_access),
        )
        .route(
            "/api/v1/runtime/{backend}/model-files",
            delete(api_remove_model_files).layer(DefaultBodyLimit::max(1024)),
        )
        .route(
            "/api/v1/runtime/{backend}/install",
            post(api_start_catalog_install).layer(DefaultBodyLimit::max(1024)),
        )
        .route(
            "/api/v1/assets/{asset_id}/retopology-lato2",
            post(api_lato2_retopology),
        )
        .route_layer(middleware::from_fn(wait_for_runtime))
        .merge(blender_bridge::routes(listen))
        .merge(openapi::routes())
        .route("/api/v1/health", get(api_health))
        .route("/api/v1/runtime", get(api_runtime))
        .route(
            "/api/v1/connections/cloud/{provider}",
            post(cloud_generation::connect)
                .delete(cloud_generation::disconnect)
                .layer(DefaultBodyLimit::max(4096)),
        )
        .route("/api/v1/runtime/{backend}/jobs", get(api_runtime_jobs))
        .route(
            "/api/v1/runtime/quadriflow",
            get(api_quadriflow_backend_status),
        )
        .route(
            "/api/v1/runtime/quadriflow/install",
            post(api_install_quadriflow_backend),
        )
        .route("/api/v1/operations", get(api_operations))
        .route("/api/v1/library", get(library::status))
        .route(
            "/api/v1/library/{asset_id}",
            axum::routing::put(library::organize),
        )
        .route(
            "/api/v1/assets",
            get(library::api_list_asset_page)
                .post(library::api_import_asset)
                .layer(DefaultBodyLimit::max(MAX_ASSET_BYTES)),
        )
        .route("/api/v1/models", get(library::api_list_model_page))
        .route(
            "/api/v1/models/{model_id}/versions",
            get(library::api_model_versions),
        )
        .route(
            "/api/v1/models/{model_id}/current",
            axum::routing::put(library::api_restore_model_version),
        )
        .route("/api/v1/assets/{asset_id}", get(library::api_get_asset))
        .route(
            "/api/v1/assets/{asset_id}/exports",
            post(asset_export::export).layer(DefaultBodyLimit::max(1024)),
        )
        .route("/api/v1/assets/{asset_id}/simplify", post(api_simplify))
        .route("/api/v1/assets/{asset_id}/cleanup", post(api_cleanup))
        .route(
            "/api/v1/assets/{asset_id}/voxel-remesh",
            post(api_voxel_remesh),
        )
        .route("/api/v1/assets/{asset_id}/unwrap-uv", post(api_unwrap_uv))
        .route(
            "/api/v1/assets/{asset_id}/optimize-rendering",
            post(api_optimize_rendering),
        )
        .route("/api/v1/assets/{asset_id}/compress", post(api_compress))
        .route("/api/v1/assets/{asset_id}/retopology", post(api_retopology))
        .route(
            "/api/v1/assets/{asset_id}/retopology-preflight",
            post(api_retopology_preflight).layer(DefaultBodyLimit::max(1024)),
        )
        .route("/api/v1/generation", post(api_generate_model))
        .route("/api/v1/jobs", get(api_list_jobs))
        .route(
            "/api/v1/generation/queue",
            get(api_generation_queue)
                .post(api_swap_generation_queue)
                .layer(DefaultBodyLimit::max(1024)),
        )
        .route("/api/v1/jobs/{job_id}", get(api_get_job))
        .route("/api/v1/jobs/{job_id}/steps", get(api_job_steps))
        .route("/api/v1/jobs/{job_id}/cancel", post(api_cancel_job))
        .route("/api/v1/jobs/{job_id}/retry", post(api_retry_job))
        .route(
            "/api/v1/jobs/{job_id}/recover-cloud",
            post(cloud_generation::recover),
        )
        .route(
            "/api/v1/artifacts/{artifact_id}",
            get(library::api_read_artifact),
        )
        .fallback(api_studio_fallback)
        .layer(axum::Extension(
            browser_login::BrowserLoginSessions::default(),
        ))
        .layer(Extension(discovery))
        .layer(Extension(statuses))
        .layer(Extension(access.clone()))
        .layer(middleware::from_fn_with_state(access, authenticate))
        .with_state(state)
}

async fn api_health(Extension(access): Extension<ApiAccess>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "service": "meshharbor",
        "auth_required": access.is_required(),
    }))
}

/// SQLite can wait for a large write to finish, so keep it off async workers.
/// Once started, the work completes even if the client disconnects. Submit a
/// job and start its worker inside one call, so neither can happen alone.
pub(crate) async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, CoreError> + Send + 'static,
) -> Result<T, CoreError> {
    task::spawn_blocking(work).await.unwrap_or_else(|error| {
        Err(CoreError::OperationUnavailable(format!(
            "Server worker failed: {error}"
        )))
    })
}
