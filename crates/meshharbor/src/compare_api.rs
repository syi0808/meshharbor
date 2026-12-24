//! Measures how far one stored model is from another. It only reads, so it
//! answers directly and needs no job.
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path, State},
    routing::post,
};
use meshharbor_core::{CoreError, MeshComparison};
use tokio::sync::Semaphore;

use crate::{
    actions::CompareMeshes,
    server::{ApiError, AppState, blocking},
};

/// One comparison uses every core and, for the largest models, about 1 GiB. The
/// next one waits.
static TURN: Semaphore = Semaphore::const_new(1);

pub(crate) fn routes() -> Router<AppState> {
    Router::new().route(
        "/api/v1/assets/{asset_id}/compare",
        post(compare).layer(DefaultBodyLimit::max(1024)),
    )
}

async fn compare(
    State(state): State<AppState>,
    Path(asset_id): Path<String>,
    Json(options): Json<CompareMeshes>,
) -> Result<Json<MeshComparison>, ApiError> {
    let turn = TURN.acquire().await.map_err(|_| {
        CoreError::OperationUnavailable("The comparison worker is not available.".into())
    })?;
    Ok(Json(
        blocking(move || {
            let _turn = turn;
            state
                .core
                .compare_meshes(&asset_id, &options.reference_asset_id, options.samples)
        })
        .await?,
    ))
}
