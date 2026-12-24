//! Submits, lists, retries and cancels jobs, and runs their workers.
use std::sync::Arc;

use axum::{
    Extension, Json,
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode, header},
    response::IntoResponse,
};
use meshharbor_core::{
    CoreError, GenerationInput, GenerationOptions, MODEL_GENERATION_OPERATION, OperationCore,
    RuntimeJobKind,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::task;

use crate::{
    actions, cloud_catalog,
    job_scheduler::{JobScheduler, Submission, SubmissionKey},
    runtime_api::{acquire_generation_runtime_lock, acquire_runtime_write_lock},
    server::{ApiError, AppState, RuntimeDiscovery, blocking},
};

pub(crate) async fn api_simplify(
    State(state): State<AppState>,
    Path(asset_id): Path<String>,
    Json(body): Json<actions::SimplifyMesh>,
) -> Result<(StatusCode, Json<meshharbor_core::Job>), ApiError> {
    let job = blocking(move || {
        start_simplify_job(
            state.core,
            state.scheduler,
            &asset_id,
            body.target_triangles,
            body.max_error,
        )
    })
    .await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

macro_rules! mesh_endpoint {
    ($name:ident, $options:ty, $operation:expr) => {
        pub(crate) async fn $name(
            State(state): State<AppState>,
            Path(asset_id): Path<String>,
            Json(body): Json<$options>,
        ) -> Result<(StatusCode, Json<meshharbor_core::Job>), ApiError> {
            let parameters = serde_json::to_value(body).map_err(CoreError::from)?;
            let job = blocking(move || {
                start_mesh_operation_job(
                    state.core,
                    state.scheduler,
                    &asset_id,
                    $operation,
                    parameters,
                )
            })
            .await?;
            Ok((StatusCode::ACCEPTED, Json(job)))
        }
    };
}

mesh_endpoint!(api_cleanup, actions::CleanupMesh, "mesh.cleanup");

mesh_endpoint!(api_voxel_remesh, actions::VoxelRemesh, "mesh.voxel_remesh");

mesh_endpoint!(api_unwrap_uv, actions::UnwrapUv, "uv.unwrap");

mesh_endpoint!(
    api_optimize_rendering,
    actions::OptimizeRendering,
    "render.optimize"
);

mesh_endpoint!(api_compress, actions::CompressMesh, "mesh.compress");

mesh_endpoint!(
    api_retopology,
    meshharbor_core::QuadRetopologyOptions,
    "mesh.retopology"
);

mesh_endpoint!(
    api_lato2_retopology,
    actions::RetopologizeLato2,
    meshharbor_core::LATO2_OPERATION
);

pub(crate) async fn api_generate_model(
    State(state): State<AppState>,
    Extension(discovery): Extension<RuntimeDiscovery>,
    headers: HeaderMap,
    Json(body): Json<actions::GenerateModel>,
) -> Result<(StatusCode, Json<meshharbor_core::Job>), ApiError> {
    let submission = SubmissionKey::from_headers(&headers, &body)?;
    if cloud_catalog::Model::for_backend(&body.parameters.backend_id).is_none() {
        discovery.wait().await;
    }
    let job = blocking(move || {
        start_generation_job(
            state.core,
            state.scheduler,
            body.input,
            body.parameters,
            submission,
        )
    })
    .await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

pub(crate) async fn api_retry_job(
    State(state): State<AppState>,
    Extension(discovery): Extension<RuntimeDiscovery>,
    Path(job_id): Path<String>,
    Json(confirmation): Json<actions::RetryJob>,
) -> Result<(StatusCode, Json<meshharbor_core::Job>), ApiError> {
    let core = state.core.clone();
    let saved = blocking(move || read_job_record(&core, &job_id)).await?;
    if !matches!(
        saved.state,
        meshharbor_core::JobState::Failed | meshharbor_core::JobState::Cancelled
    ) {
        return Err(
            CoreError::Conflict("Only failed or stopped jobs can be retried.".into()).into(),
        );
    }
    if saved.operation == MODEL_GENERATION_OPERATION
        && saved.parameters["backend_id"]
            .as_str()
            .and_then(cloud_catalog::Model::for_backend)
            .is_some()
    {
        return Err(CoreError::Conflict(
            "Cloud jobs are not resubmitted. Check the provider's task before starting a new generation.".into(),
        ).into());
    }
    if saved.operation.starts_with("runtime.")
        || meshharbor_core::is_generation_operation(&saved.operation)
        || saved.operation == meshharbor_core::LATO2_OPERATION
    {
        discovery.wait().await;
    }
    let job = blocking(move || retry_job(state, saved, confirmation.confirm_download)).await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

fn retry_job(
    state: AppState,
    saved: meshharbor_core::Job,
    confirm_download: bool,
) -> Result<meshharbor_core::Job, CoreError> {
    let kind = match saved.operation.as_str() {
        "runtime.environment.setup" => Some(RuntimeJobKind::EnvironmentSetup),
        "runtime.pixal3d.cuda_install_multiview" => Some(RuntimeJobKind::CudaInstallMultiview),
        "runtime.models.install" => {
            let backend = saved.parameters["backend_id"].as_str().ok_or_else(|| {
                CoreError::Conflict("This record has no saved runtime backend.".into())
            })?;
            Some(state.core.catalog_install_job(backend, true)?)
        }
        "runtime.geosam2.install_backend" | "runtime.geosam2.download_weights" => {
            return Err(CoreError::Conflict(
                "GeoSAM2 is now installed in one job. Use Install model in Settings → Models."
                    .into(),
            ));
        }
        _ => None,
    };
    let job = if let Some(kind) = kind {
        if kind.downloads_weights() && !confirm_download {
            return Err(CoreError::InvalidInput(
                "Confirm the model download before retrying this installation.".into(),
            ));
        }
        start_runtime_job(state.core, state.scheduler, kind)?
    } else {
        if saved.parameters["input_mode"] == "text" {
            return Err(CoreError::Conflict(
                "Text prompts are not saved. Enter the prompt again in New model.".into(),
            ));
        }
        let asset_id = saved
            .input_asset_id
            .ok_or_else(|| CoreError::Conflict("This record has no saved input asset.".into()))?;
        let mut parameters = saved.parameters;
        if let Some(parameters) = parameters.as_object_mut() {
            parameters.remove("input_mode");
        }
        match saved.operation.as_str() {
            MODEL_GENERATION_OPERATION => {
                let options = serde_json::from_value(parameters).map_err(CoreError::from)?;
                start_generation_job(
                    state.core,
                    state.scheduler,
                    GenerationInput::Image { asset_id },
                    options,
                    None,
                )?
            }
            "mesh.simplify" => {
                let options: actions::SimplifyMesh =
                    serde_json::from_value(parameters).map_err(CoreError::from)?;
                start_simplify_job(
                    state.core,
                    state.scheduler,
                    &asset_id,
                    options.target_triangles,
                    options.max_error,
                )?
            }
            operation @ ("mesh.cleanup"
            | "mesh.voxel_remesh"
            | "uv.unwrap"
            | "render.optimize"
            | "mesh.compress"
            | "mesh.retopology"
            | meshharbor_core::LATO2_OPERATION) => start_mesh_operation_job(
                state.core,
                state.scheduler,
                &asset_id,
                operation,
                parameters,
            )?,
            _ => {
                return Err(CoreError::OperationUnavailable(
                    "This recorded operation is no longer available for retry.".into(),
                ));
            }
        }
    };
    Ok(job)
}

pub(crate) fn read_job_history(
    core: &OperationCore,
    limit: usize,
) -> Result<Vec<meshharbor_core::Job>, CoreError> {
    core.store().list_jobs(limit.clamp(1, 200))
}

pub(crate) fn read_job_record(
    core: &OperationCore,
    job_id: &str,
) -> Result<meshharbor_core::Job, CoreError> {
    core.store()
        .get_job(job_id)?
        .ok_or_else(|| CoreError::NotFound(format!("Job '{job_id}' was not found.")))
}

#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct JobHistoryQuery {
    limit: Option<usize>,
    include_active: Option<bool>,
    before: Option<String>,
}

pub(crate) async fn api_list_jobs(
    State(state): State<AppState>,
    Query(query): Query<JobHistoryQuery>,
) -> Result<Json<Vec<meshharbor_core::Job>>, ApiError> {
    let limit = query.limit.unwrap_or(50);
    let jobs = blocking(move || {
        if query.include_active.unwrap_or(false) || query.before.is_some() {
            let store = state.core.store();
            store.list_dashboard_jobs(limit, query.before.as_deref())
        } else {
            read_job_history(&state.core, limit)
        }
    })
    .await?;
    Ok(Json(jobs))
}

pub(crate) async fn api_get_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> Result<Json<meshharbor_core::Job>, ApiError> {
    Ok(Json(
        blocking(move || read_job_record(&state.core, &job_id)).await?,
    ))
}

pub(crate) async fn api_job_steps(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    let steps = blocking(move || state.core.store().job_steps(&job_id)).await?;
    Ok(([(header::CACHE_CONTROL, "no-store")], Json(steps)))
}

#[derive(Deserialize, JsonSchema)]
pub(crate) struct CancelJobQuery {
    #[serde(default)]
    queued_only: bool,
}

pub(crate) async fn api_cancel_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    Query(query): Query<CancelJobQuery>,
) -> Result<Json<meshharbor_core::Job>, ApiError> {
    let job =
        blocking(move || cancel_job(&state.core, &state.scheduler, &job_id, query.queued_only))
            .await?;
    Ok(Json(job))
}

pub(crate) fn cancel_job(
    core: &OperationCore,
    scheduler: &JobScheduler,
    job_id: &str,
    queued_only: bool,
) -> Result<meshharbor_core::Job, CoreError> {
    let job = core.store().request_job_cancellation(job_id, queued_only)?;
    if job.state == meshharbor_core::JobState::Cancelled {
        scheduler.remove(job_id);
    }
    Ok(job)
}

#[derive(Deserialize, JsonSchema)]
pub(crate) struct GenerationQueueSwap {
    job_id: String,
    swap_with: String,
}

pub(crate) async fn api_generation_queue(
    State(state): State<AppState>,
) -> Result<Json<Vec<String>>, ApiError> {
    Ok(Json(
        blocking(move || Ok(state.scheduler.generation_queue())).await?,
    ))
}

pub(crate) async fn api_swap_generation_queue(
    State(state): State<AppState>,
    Json(payload): Json<GenerationQueueSwap>,
) -> Result<Json<Vec<String>>, ApiError> {
    let queue = blocking(move || {
        state
            .scheduler
            .swap_generation(&payload.job_id, &payload.swap_with)
    })
    .await?;
    Ok(Json(queue))
}

pub(crate) fn finish_job(
    core: &OperationCore,
    job_id: &str,
    result: Result<Result<Value, CoreError>, task::JoinError>,
) {
    let result = result.unwrap_or_else(|error| {
        Err(CoreError::OperationUnavailable(format!(
            "Job worker failed: {error}"
        )))
    });
    if let Err(error) = core.store().finish_job(job_id, result) {
        eprintln!("Could not finalize job {job_id}: {error}");
    }
}

// A successful local asset worker already committed its job and result with
// the asset. Only errors (including panics) need a separate terminal write.
fn finish_asset_worker(
    core: &OperationCore,
    job_id: &str,
    result: Result<Result<(), CoreError>, task::JoinError>,
) {
    match result {
        Ok(Ok(())) => {}
        Ok(Err(error)) => finish_job(core, job_id, Ok(Err(error))),
        Err(error) => finish_job(core, job_id, Err(error)),
    }
}

pub(crate) fn start_simplify_job(
    core: OperationCore,
    scheduler: Arc<JobScheduler>,
    asset_id: &str,
    target_triangles: u64,
    max_error: f32,
) -> Result<meshharbor_core::Job, CoreError> {
    let source = core.check_simplify_asset(asset_id, target_triangles, max_error)?;
    let (job, reserved) = scheduler.submit_mesh(
        core.store(),
        "mesh.simplify",
        &source,
        &json!({"target_triangles":target_triangles,"max_error":max_error}),
    )?;
    let job_id = job.id.clone();
    let worker_asset_id = asset_id.to_owned();
    tokio::spawn(async move {
        let Some(permit) = scheduler.start(core.store(), &job_id, reserved).await else {
            return;
        };
        let worker_core = core.clone();
        let worker_job_id = job_id.clone();
        let result = task::spawn_blocking(move || {
            worker_core.simplify_asset_for_job(
                &worker_asset_id,
                target_triangles,
                max_error,
                &worker_job_id,
            )?;
            Ok(())
        })
        .await;
        finish_asset_worker(&core, &job_id, result);
        drop(permit);
    });
    Ok(job)
}

pub(crate) fn start_mesh_operation_job(
    core: OperationCore,
    scheduler: Arc<JobScheduler>,
    asset_id: &str,
    operation: &str,
    parameters: Value,
) -> Result<meshharbor_core::Job, CoreError> {
    core.check_mesh_operation(operation, &parameters)?;
    let source = core.mesh_processing_source(asset_id, operation)?;
    let (job, reserved) = scheduler.submit_mesh(core.store(), operation, &source, &parameters)?;
    let job_id = job.id.clone();
    let worker_operation = operation.to_string();
    let worker_asset_id = asset_id.to_owned();
    tokio::spawn(async move {
        let Some(permit) = scheduler.start(core.store(), &job_id, reserved).await else {
            return;
        };
        let worker_core = core.clone();
        let worker_parameters = parameters;
        let worker_job_id = job_id.clone();
        let result = task::spawn_blocking(move || {
            let _runtime_lock = (worker_operation == meshharbor_core::LATO2_OPERATION)
                .then(|| acquire_generation_runtime_lock(worker_core.store().root()))
                .transpose()?;
            worker_core.process_mesh_asset_for_job(
                &worker_asset_id,
                &worker_operation,
                worker_parameters,
                &worker_job_id,
            )?;
            Ok(())
        })
        .await;
        finish_asset_worker(&core, &job_id, result);
        drop(permit);
    });
    Ok(job)
}

fn start_generation_job(
    core: OperationCore,
    scheduler: Arc<JobScheduler>,
    input: GenerationInput,
    options: GenerationOptions,
    submission: Option<SubmissionKey>,
) -> Result<meshharbor_core::Job, CoreError> {
    let cloud = cloud_catalog::Model::for_backend(&options.backend_id)
        .map(|model| {
            model
                .prepare(&core, &input, &options)
                .map(|client| (model, client))
        })
        .transpose()?;
    let mut parameters = if let Some((model, _)) = &cloud {
        let mut parameters = json!({"backend_id": options.backend_id, "provider": model.provider, "model": model.version});
        let recorded = model.recorded_options(input.mode(), &options.tuning);
        if !recorded.is_empty() {
            parameters["tuning"] = json!(recorded);
        }
        parameters
    } else {
        core.check_model_generation(&input, &options)?;
        serde_json::to_value(&options)?
    };
    if meshharbor_core::is_lato2_backend(&options.backend_id)
        && let Some(parameters) = parameters.as_object_mut()
    {
        for field in ["target_faces", "resolution", "texture_size"] {
            parameters.remove(field);
        }
    }
    parameters["input_mode"] = json!(input.mode());
    let (job, reserved) = match scheduler.submit_generation(
        core.store(),
        input.asset_id(),
        &parameters,
        submission,
    )? {
        Submission::Started(job, reserved) => (job, reserved),
        // The first request already started a worker for this job.
        Submission::Repeated(job) => return Ok(job),
    };
    let job_id = job.id.clone();
    tokio::spawn(async move {
        let Some(permit) = scheduler.start(core.store(), &job_id, reserved).await else {
            return;
        };
        if let Some((model, client)) = cloud {
            finish_job(
                &core,
                &job_id,
                Ok(client
                    .run(&core, &job_id, model, &input, &options.tuning)
                    .await),
            );
            return;
        }

        let worker_core = core.clone();
        let worker_data_dir = core.store().root().to_path_buf();
        let worker_job_id = job_id.clone();
        let result = task::spawn_blocking(move || {
            worker_core
                .store()
                .update_running_job_stage(&worker_job_id, "check_runtime")?;
            let _runtime_lock = acquire_generation_runtime_lock(&worker_data_dir)?;
            worker_core.generate_model_for_job(&input, options, &worker_job_id)?;
            Ok(())
        })
        .await;
        finish_asset_worker(&core, &job_id, result);
        drop(permit);
    });
    Ok(job)
}

pub(crate) fn start_runtime_job(
    core: OperationCore,
    scheduler: Arc<JobScheduler>,
    kind: RuntimeJobKind,
) -> Result<meshharbor_core::Job, CoreError> {
    core.validate_runtime_job(kind)?;
    let (job, reserved) = scheduler.submit(
        core.store(),
        kind.operation(),
        None,
        &json!({"backend_id":kind.backend_id()}),
    )?;
    let job_id = job.id.clone();
    tokio::spawn(async move {
        let Some(permit) = scheduler.start(core.store(), &job_id, reserved).await else {
            return;
        };

        let worker_core = core.clone();
        let worker_data_dir = core.store().root().to_path_buf();
        let worker_job_id = job_id.clone();
        let result = task::spawn_blocking(move || {
            worker_core
                .store()
                .update_running_job_stage(&worker_job_id, "check_runtime")?;
            let _runtime_lock = acquire_runtime_write_lock(&worker_data_dir)?;
            worker_core.run_runtime_job(kind, &worker_job_id)
        })
        .await;

        finish_job(&core, &job_id, result);
        drop(permit);
    });
    Ok(job)
}
