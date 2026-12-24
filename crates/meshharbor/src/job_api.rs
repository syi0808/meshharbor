//! Submits, lists, retries and cancels jobs, and runs their workers.
use std::{convert::Infallible, sync::Arc, time::Duration};

use axum::{
    Extension, Json,
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode, header},
    response::{
        IntoResponse,
        sse::{Event, KeepAlive, Sse},
    },
};
use meshharbor_core::{
    CoreError, GenerationInput, GenerationOptions, IMAGE_MATTE_OPERATION,
    MODEL_GENERATION_OPERATION, MeshOperation, OperationCore, OptionalPackage,
    REPART_VIEWS_OPERATION, RuntimeJobKind,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::{
    sync::watch,
    task,
    time::{Instant, sleep, timeout_at},
};

use crate::{
    actions, cloud_catalog,
    job_scheduler::{JobScheduler, Submission, SubmissionKey},
    matte_api::start_matte_job,
    repart_api::start_repart_views_job,
    runtime_api::{acquire_generation_runtime_lock, acquire_runtime_write_lock},
    server::{ApiError, AppState, RuntimeDiscovery, blocking},
};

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
            None,
            submission,
        )
    })
    .await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

/// Wide enough that no two models share noise: a backend can use the seeds
/// right after the given one, for its later stages or for another attempt.
const VARIANT_SEED_STEP: u64 = 100;

pub(crate) async fn api_generate_variants(
    State(state): State<AppState>,
    Extension(discovery): Extension<RuntimeDiscovery>,
    headers: HeaderMap,
    Json(body): Json<actions::GenerateVariants>,
) -> Result<(StatusCode, Json<Vec<meshharbor_core::Job>>), ApiError> {
    let submission = SubmissionKey::from_headers(&headers, &body)?;
    discovery.wait().await;
    let jobs = blocking(move || {
        if !actions::VARIANTS.contains(&body.count) {
            return Err(CoreError::InvalidInput(format!(
                "count must be from {} to {}.",
                actions::VARIANTS.start(),
                actions::VARIANTS.end()
            )));
        }
        if cloud_catalog::Model::for_backend(&body.parameters.backend_id).is_some() {
            return Err(CoreError::InvalidInput(
                "Only a local model can generate variants. Every cloud model is paid for and started on its own.".into(),
            ));
        }
        let options = (0..body.count)
            .map(|index| GenerationOptions {
                seed: body
                    .parameters
                    .seed
                    .saturating_add(index * VARIANT_SEED_STEP),
                ..body.parameters.clone()
            })
            .collect();
        start_generation_jobs(
            state.core,
            state.scheduler,
            body.input,
            options,
            Some(uuid::Uuid::new_v4().to_string()),
            submission,
        )
    })
    .await?;
    Ok((StatusCode::ACCEPTED, Json(jobs)))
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
        || saved.operation == REPART_VIEWS_OPERATION
        || meshharbor_core::is_generation_operation(&saved.operation)
        || MeshOperation::from_id(&saved.operation)
            .is_some_and(MeshOperation::uses_generation_runtime)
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
    let backend = || {
        saved.parameters["backend_id"]
            .as_str()
            .ok_or_else(|| CoreError::Conflict("This record has no saved runtime backend.".into()))
    };
    let package = OptionalPackage::ALL
        .into_iter()
        .find(|package| package.operation() == saved.operation);
    let kind = match saved.operation.as_str() {
        "runtime.environment.setup" => Some(RuntimeJobKind::EnvironmentSetup),
        "runtime.models.install" => Some(state.core.catalog_install_job(backend()?, true)?),
        _ if package.is_some() => package
            .map(|package| state.core.package_install_job(backend()?, package))
            .transpose()?,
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
        let mut batch_id = None;
        if let Some(parameters) = parameters.as_object_mut() {
            parameters.remove("input_mode");
            batch_id = parameters.remove("batch_id");
        }
        if saved.operation == MODEL_GENERATION_OPERATION {
            let options = serde_json::from_value(parameters).map_err(CoreError::from)?;
            start_generation_job(
                state.core,
                state.scheduler,
                GenerationInput::Image { asset_id },
                options,
                batch_id.and_then(|id| id.as_str().map(str::to_owned)),
                None,
            )?
        } else if let Some(operation) = MeshOperation::from_id(&saved.operation) {
            start_mesh_operation_job(
                state.core,
                state.scheduler,
                &asset_id,
                operation,
                parameters,
            )?
        } else if saved.operation == REPART_VIEWS_OPERATION {
            start_repart_views_job(state.core, state.scheduler, asset_id)?
        } else if saved.operation == IMAGE_MATTE_OPERATION {
            let options = serde_json::from_value(parameters)?;
            start_matte_job(state.core, state.scheduler, asset_id, options)?
        } else {
            return Err(CoreError::OperationUnavailable(
                "This recorded operation is no longer available for retry.".into(),
            ));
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

#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct JobQuery {
    /// Answer once the job has finished, or after this many seconds (at most 30).
    wait_seconds: Option<u64>,
}

pub(crate) async fn api_get_job(
    State(state): State<AppState>,
    Path(job_id): Path<String>,
    Query(query): Query<JobQuery>,
) -> Result<Json<meshharbor_core::Job>, ApiError> {
    let wait = Duration::from_secs(query.wait_seconds.unwrap_or(0).min(MAX_WAIT_SECONDS));
    let deadline = Instant::now() + wait;
    let mut changes = JobChanges::follow(&state);
    loop {
        // Subscribed before reading, so no change can be missed in between.
        let core = state.core.clone();
        let id = job_id.clone();
        let job = blocking(move || read_job_record(&core, &id)).await?;
        if job.state.is_terminal() || timeout_at(deadline, changes.next()).await != Ok(true) {
            return Ok(Json(job));
        }
    }
}

/// The longest a job request may wait. Shorter than common HTTP read timeouts.
pub(crate) const MAX_WAIT_SECONDS: u64 = 30;

/// Command output can arrive in many small pieces. Report them together.
const CHANGE_INTERVAL: Duration = Duration::from_millis(200);

struct JobChanges {
    state: AppState,
    jobs: watch::Receiver<()>,
    queue: watch::Receiver<()>,
}

impl JobChanges {
    fn follow(state: &AppState) -> Self {
        Self {
            jobs: state.core.store().job_changes(),
            queue: state.scheduler.queue_changes(),
            state: state.clone(),
        }
    }

    /// Waits for a change. Returns false once the server is stopping, because
    /// open requests would otherwise hold up its shutdown.
    async fn next(&mut self) -> bool {
        if self.state.scheduler.is_closed() {
            return false;
        }
        tokio::select! {
            _ = self.jobs.changed() => {}
            _ = self.queue.changed() => {}
        }
        !self.state.scheduler.is_closed()
    }
}

/// Tells a client when to read jobs, their logs, or the generation queue again.
/// The first event arrives at once, so a client that reconnects catches up.
pub(crate) async fn api_events(State(state): State<AppState>) -> impl IntoResponse {
    let changes = JobChanges::follow(&state);
    let events = futures_util::stream::unfold((changes, true), |(mut changes, first)| async move {
        if !first {
            if !changes.next().await {
                return None;
            }
            sleep(CHANGE_INTERVAL).await;
            changes.jobs.mark_unchanged();
            changes.queue.mark_unchanged();
        }
        Some((
            Ok::<_, Infallible>(Event::default().event("jobs").data("{}")),
            (changes, false),
        ))
    });
    Sse::new(events).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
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
pub(crate) fn finish_asset_worker(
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

pub(crate) fn start_mesh_operation_job(
    core: OperationCore,
    scheduler: Arc<JobScheduler>,
    asset_id: &str,
    operation: MeshOperation,
    parameters: Value,
) -> Result<meshharbor_core::Job, CoreError> {
    let source = core.check_mesh_operation(asset_id, operation, &parameters)?;
    let (job, reserved) = scheduler.submit_mesh(core.store(), operation, &source, &parameters)?;
    let job_id = job.id.clone();
    let worker_asset_id = asset_id.to_owned();
    tokio::spawn(async move {
        let Some(permit) = scheduler.start(core.store(), &job_id, reserved).await else {
            return;
        };
        let worker_core = core.clone();
        let worker_job_id = job_id.clone();
        let result = task::spawn_blocking(move || {
            let _runtime_lock = operation
                .uses_generation_runtime()
                .then(|| acquire_generation_runtime_lock(worker_core.store().root()))
                .transpose()?;
            worker_core.process_mesh_asset_for_job(
                &worker_asset_id,
                operation,
                parameters,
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
    batch_id: Option<String>,
    submission: Option<SubmissionKey>,
) -> Result<meshharbor_core::Job, CoreError> {
    start_generation_jobs(core, scheduler, input, vec![options], batch_id, submission)
        .map(|mut jobs| jobs.remove(0))
}

type CloudGeneration = Option<(
    &'static cloud_catalog::Model,
    crate::cloud_generation::CloudClient,
)>;

/// Check the options and describe them for the job's record.
fn prepare_generation(
    core: &OperationCore,
    input: &GenerationInput,
    options: &GenerationOptions,
    batch_id: Option<&str>,
) -> Result<(CloudGeneration, Value), CoreError> {
    let cloud = cloud_catalog::Model::for_backend(&options.backend_id)
        .map(|model| {
            model
                .prepare(core, input, options)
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
        core.check_model_generation(input, options)?;
        options.used_parameters(input)?
    };
    parameters["input_mode"] = json!(input.mode());
    if let Some(batch_id) = batch_id {
        parameters["batch_id"] = json!(batch_id);
    }
    Ok((cloud, parameters))
}

/// Start one job for each set of options. `batch_id` marks jobs whose results
/// are variants of each other.
fn start_generation_jobs(
    core: OperationCore,
    scheduler: Arc<JobScheduler>,
    input: GenerationInput,
    options: Vec<GenerationOptions>,
    batch_id: Option<String>,
    submission: Option<SubmissionKey>,
) -> Result<Vec<meshharbor_core::Job>, CoreError> {
    let (clouds, parameters): (Vec<_>, Vec<_>) = options
        .iter()
        .map(|options| prepare_generation(&core, &input, options, batch_id.as_deref()))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .unzip();
    let started = match scheduler.submit_generation(
        core.store(),
        input.asset_id(),
        &parameters,
        submission,
    )? {
        Submission::Started(started) => started,
        // The first request already started the workers of these jobs.
        Submission::Repeated(jobs) => return Ok(jobs),
    };
    Ok(started
        .into_iter()
        .zip(clouds.into_iter().zip(options))
        .map(|((job, reserved), (cloud, options))| {
            spawn_generation(
                core.clone(),
                scheduler.clone(),
                job.id.clone(),
                reserved,
                input.clone(),
                options,
                cloud,
            );
            job
        })
        .collect())
}

fn spawn_generation(
    core: OperationCore,
    scheduler: Arc<JobScheduler>,
    job_id: String,
    reserved: Option<crate::job_scheduler::Permit>,
    input: GenerationInput,
    options: GenerationOptions,
    cloud: CloudGeneration,
) {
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
