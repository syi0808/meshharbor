//! The REST route of every mesh operation. The router, the OpenAPI document and
//! the engine client all follow this one table.
use axum::{
    Json, Router,
    extract::{Path, State},
    http::StatusCode,
    middleware,
    routing::post,
};
use meshharbor_core::{CoreError, Job, MeshOperation, QuadRetopologyOptions};
use schemars::JsonSchema;
use serde::{Serialize, de::DeserializeOwned};

use crate::{
    actions,
    job_api::start_mesh_operation_job,
    server::{AppState, blocking, wait_for_runtime},
};

/// The last segment of `/assets/{asset_id}/…` that queues an operation.
pub(crate) const fn segment(operation: MeshOperation) -> &'static str {
    match operation {
        MeshOperation::Simplify => "simplify",
        MeshOperation::Cleanup => "cleanup",
        MeshOperation::VoxelRemesh => "voxel-remesh",
        MeshOperation::Retopology => "retopology",
        MeshOperation::RetopologyLato2 => "retopology-lato2",
        MeshOperation::UnwrapUv => "unwrap-uv",
        MeshOperation::OptimizeRendering => "optimize-rendering",
        MeshOperation::Compress => "compress",
        MeshOperation::OptimizeTextures => "optimize-textures",
        MeshOperation::Prepare => "prepare",
        MeshOperation::Repart => "repart",
    }
}

pub(crate) trait Visitor {
    fn route<Options>(&mut self, operation: MeshOperation, summary: &str)
    where
        Options: DeserializeOwned + Serialize + JsonSchema + Send + 'static;
}

pub(crate) fn visit(visitor: &mut impl Visitor) {
    use MeshOperation::*;
    visitor.route::<actions::SimplifyMesh>(Simplify, "Queue mesh simplification");
    visitor.route::<actions::CleanupMesh>(Cleanup, "Queue mesh cleanup");
    visitor.route::<actions::VoxelRemesh>(VoxelRemesh, "Queue voxel remeshing");
    visitor.route::<actions::UnwrapUv>(UnwrapUv, "Queue UV atlas rebake");
    visitor
        .route::<actions::OptimizeRendering>(OptimizeRendering, "Queue render-order optimization");
    visitor.route::<actions::CompressMesh>(Compress, "Queue mesh compression");
    visitor.route::<actions::OptimizeTextures>(
        OptimizeTextures,
        "Queue texture resizing and conversion",
    );
    visitor.route::<actions::PrepareMesh>(
        Prepare,
        "Queue every delivery edit for the web or a game engine as one job",
    );
    visitor.route::<actions::RepartMesh>(
        Repart,
        "Queue the separation of a part selected in the rendered views",
    );
    visitor.route::<QuadRetopologyOptions>(Retopology, "Queue QuadriFlow retopology");
    visitor.route::<actions::RetopologizeLato2>(RetopologyLato2, "Queue LATO.2 retopology");
}

pub(crate) fn routes() -> Router<AppState> {
    struct Routes(Router<AppState>);

    impl Visitor for Routes {
        fn route<Options>(&mut self, operation: MeshOperation, _summary: &str)
        where
            Options: DeserializeOwned + Serialize + JsonSchema + Send + 'static,
        {
            let mut handler = post(
                move |State(state): State<AppState>,
                      Path(asset_id): Path<String>,
                      Json(body): Json<Options>| async move {
                    let parameters = serde_json::to_value(body).map_err(CoreError::from)?;
                    let job = blocking(move || {
                        start_mesh_operation_job(
                            state.core,
                            state.scheduler,
                            &asset_id,
                            operation,
                            parameters,
                        )
                    })
                    .await?;
                    Ok::<_, crate::server::ApiError>((StatusCode::ACCEPTED, Json::<Job>(job)))
                },
            );
            if operation.uses_generation_runtime() {
                handler = handler.route_layer(middleware::from_fn(wait_for_runtime));
            }
            let router = std::mem::take(&mut self.0);
            self.0 = router.route(
                &format!("/api/v1/assets/{{asset_id}}/{}", segment(operation)),
                handler,
            );
        }
    }

    let mut routes = Routes(Router::new());
    visit(&mut routes);
    routes.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_operation_has_one_route() {
        struct Seen(Vec<MeshOperation>);
        impl Visitor for Seen {
            fn route<Options>(&mut self, operation: MeshOperation, _summary: &str) {
                self.0.push(operation);
            }
        }
        let mut seen = Seen(Vec::new());
        visit(&mut seen);
        for operation in MeshOperation::ALL {
            let routes = seen.0.iter().filter(|seen| **seen == operation).count();
            assert_eq!(routes, 1, "{operation}");
        }
    }
}
