//! Renders and serves the views in which a part is selected for Repart, and shows
//! what clicks select. The separation itself is a mesh operation like the others,
//! in `mesh_api`.
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderValue, StatusCode, header},
    middleware,
    response::IntoResponse,
    routing::{get, post},
};
use meshharbor_core::{CoreError, Job, OperationCore, REPART_VIEWS_OPERATION, RepartViews};
use serde_json::json;
use tokio::task;

use crate::{
    actions::RepartMesh,
    job_api::finish_job,
    job_scheduler::JobScheduler,
    runtime_api::acquire_generation_runtime_lock,
    server::{ApiError, AppState, blocking, wait_for_runtime},
};

pub(crate) fn routes() -> Router<AppState> {
    let render = post(start_render).route_layer(middleware::from_fn(wait_for_runtime));
    Router::new()
        .route(
            "/api/v1/assets/{asset_id}/repart-views",
            get(views).merge(render),
        )
        .route(
            "/api/v1/assets/{asset_id}/repart-views/{view}",
            get(view_image),
        )
        .route(
            "/api/v1/assets/{asset_id}/repart/preview",
            post(preview)
                .route_layer(middleware::from_fn(wait_for_runtime))
                .layer(DefaultBodyLimit::max(4096)),
        )
}

async fn views(
    State(state): State<AppState>,
    Path(asset_id): Path<String>,
) -> Result<Json<RepartViews>, ApiError> {
    Ok(Json(
        blocking(move || state.core.repart_views(&asset_id)).await?,
    ))
}

async fn view_image(
    State(state): State<AppState>,
    Path((asset_id, view)): Path<(String, u32)>,
) -> Result<impl IntoResponse, ApiError> {
    let bytes = blocking(move || state.core.repart_view(&asset_id, view)).await?;
    Ok((
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("image/webp")),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
        ],
        bytes,
    ))
}

/// Previews are no jobs: they save nothing, and a newer click replaces them.
async fn preview(
    State(state): State<AppState>,
    Path(asset_id): Path<String>,
    Json(selection): Json<RepartMesh>,
) -> Result<impl IntoResponse, ApiError> {
    let parameters = serde_json::to_value(selection).map_err(CoreError::from)?;
    let mask = blocking(move || {
        let _runtime_lock = acquire_generation_runtime_lock(state.core.store().root())?;
        state.core.preview_repart(&asset_id, parameters)
    })
    .await?;
    Ok((
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("image/png")),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
        ],
        mask,
    ))
}

async fn start_render(
    State(state): State<AppState>,
    Path(asset_id): Path<String>,
) -> Result<(StatusCode, Json<Job>), ApiError> {
    let job =
        blocking(move || start_repart_views_job(state.core, state.scheduler, asset_id)).await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

/// Rendering needs the GPU and nearly as much memory as an edit, so it waits its turn.
pub(crate) fn start_repart_views_job(
    core: OperationCore,
    scheduler: Arc<JobScheduler>,
    asset_id: String,
) -> Result<Job, CoreError> {
    core.check_repart_views(&asset_id)?;
    let (job, reserved) = scheduler.submit(
        core.store(),
        REPART_VIEWS_OPERATION,
        Some(&asset_id),
        &json!({}),
    )?;
    let job_id = job.id.clone();
    tokio::spawn(async move {
        let Some(permit) = scheduler.start(core.store(), &job_id, reserved).await else {
            return;
        };
        let worker_core = core.clone();
        let worker_job_id = job_id.clone();
        let result = task::spawn_blocking(move || {
            let _runtime_lock = acquire_generation_runtime_lock(worker_core.store().root())?;
            worker_core.render_repart_views_for_job(&asset_id, &worker_job_id)
        })
        .await;
        finish_job(&core, &job_id, result);
        drop(permit);
    });
    Ok(job)
}
