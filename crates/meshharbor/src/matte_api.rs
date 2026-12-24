//! Queues the removal of an image's background.
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path, State},
    http::StatusCode,
    routing::post,
};
use meshharbor_core::{CoreError, IMAGE_MATTE_OPERATION, Job, MatteOptions, OperationCore};
use tokio::task;

use crate::{
    job_api::finish_asset_worker,
    job_scheduler::JobScheduler,
    server::{ApiError, AppState, blocking},
};

pub(crate) fn routes() -> Router<AppState> {
    Router::new().route(
        "/api/v1/assets/{asset_id}/matte",
        post(start).layer(DefaultBodyLimit::max(1024)),
    )
}

async fn start(
    State(state): State<AppState>,
    Path(asset_id): Path<String>,
    Json(options): Json<MatteOptions>,
) -> Result<(StatusCode, Json<Job>), ApiError> {
    let job =
        blocking(move || start_matte_job(state.core, state.scheduler, asset_id, options)).await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

pub(crate) fn start_matte_job(
    core: OperationCore,
    scheduler: Arc<JobScheduler>,
    asset_id: String,
    options: MatteOptions,
) -> Result<Job, CoreError> {
    core.check_image_matte(&asset_id)?;
    let (job, reserved) = scheduler.submit(
        core.store(),
        IMAGE_MATTE_OPERATION,
        Some(&asset_id),
        &serde_json::to_value(&options)?,
    )?;
    let job_id = job.id.clone();
    tokio::spawn(async move {
        let Some(permit) = scheduler.start(core.store(), &job_id, reserved).await else {
            return;
        };
        let worker_core = core.clone();
        let worker_job_id = job_id.clone();
        let result = task::spawn_blocking(move || {
            worker_core
                .matte_image_for_job(&asset_id, &options, &worker_job_id)
                .map(|_| ())
        })
        .await;
        finish_asset_worker(&core, &job_id, result);
        drop(permit);
    });
    Ok(job)
}
