mod runtime_bundle {
    include!(concat!(env!("OUT_DIR"), "/pixal3d_runtime_bundle.rs"));
}

mod blender;
mod bundled_source;
mod command_env;
mod cuda_runtime;
mod external_generation;
mod external_installer;
mod generation;
mod generation_catalog;
mod generation_tuning;
mod generation_views;
mod geosam2_install;
mod glb;
mod hash;
mod huggingface_access;
mod huggingface_browser;
mod huggingface_download;
mod install_marker;
mod job_execution;
mod lato2;
mod model_environment;
mod model_storage;
mod operation;
mod quadriflow;
mod quadriflow_attestation;
mod quadriflow_installer;
mod quadriflow_manifest;
mod repart;
mod retopology;
mod runtime;
mod store;
mod topology;
mod uv_bootstrap;
mod voxel_remesh;

pub use blender::{Blender, blender_command, find_blender};
pub use cuda_runtime::Pixal3dCudaRuntimeManager;
pub use generation::{
    GenerationInput, GenerationInputMode, GenerationOptions, GenerationResult,
    IMAGE_GENERATION_OPERATION, MODEL_GENERATION_OPERATION, Pixal3dMlxRuntime, RuntimeReadiness,
    is_generation_operation,
};
pub use generation_views::{
    GenerationReference, GenerationViewMode, OrbitCamera, PosedGenerationInput,
};
pub use glb::{
    AssetDescriptor, CompressionReport, MAX_ASSET_BYTES, MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS,
    MeshCleanupReport, RenderOptimizationReport, SimplificationReport, TextureFormat, cleanup_glb,
    compress_mesh_glb, export_embedded_gltf, inspect_asset, optimize_render_glb,
    prepare_blender_glb, simplify_glb,
};
pub use huggingface_access::{HuggingFaceAccess, HuggingFaceConnection};
pub use huggingface_browser::HuggingFaceBrowserTool;
pub use lato2::{
    LATO2_IMAGE_BACKEND, LATO2_MLX_BACKEND, LATO2_OPERATION, is_backend as is_lato2_backend,
};
pub use meshharbor_atlas_baker::{AtlasBakeError, AtlasBakeOptions, AtlasBakeReport, bake_glb};
pub use model_environment::ModelEnvironmentStatus;
pub use model_storage::Pixal3dProfile;
pub use operation::{
    DEFAULT_SIMPLIFY_MAX_ERROR, MAX_LODS, MeshOperation, MeshOperationResult, OperationCore,
    OperationDescriptor, RuntimeDoctor,
};
pub use quadriflow::{
    LINKED_QUADRIFLOW_WORKER_ARG, MAX_LINKED_QUADRIFLOW_REQUEST_BYTES,
    MAX_QUAD_TARGET as MAX_QUADRIFLOW_TARGET, QuadMesh, QuadMeshReport, QuadRetopologyOptions,
    QuadRetopologyPreflight, QuadRetopologyReport, parse_quad_obj_output, quad_mesh_preview_glb,
    quadriflow_preflight_glb, quadriflow_retopology_glb, quadriflow_sidecar_available,
};
pub use quadriflow_installer::{
    QuadriFlowBackendStatus, QuadriFlowInstallError, QuadriFlowInstallResult,
    install_bundled_quadriflow_sidecar, installed_quadriflow_sidecar, quadriflow_backend_status,
    rollback_quadriflow_sidecar,
};
pub use quadriflow_manifest::{
    QuadriFlowArchive, QuadriFlowArchiveFormat, QuadriFlowManifestError, QuadriFlowPayload,
    QuadriFlowPayloadFile, QuadriFlowPlatform, QuadriFlowReleaseArtifact,
    QuadriFlowReleaseManifest, QuadriFlowSource, QuadriFlowWorkflowEvidence,
    bundled_quadriflow_release_manifest, parse_quadriflow_release_manifest,
    validate_quadriflow_release_manifest, verify_quadriflow_payload_file,
};
pub use repart::{
    MAX_REPART_CLICKS, REPART_VIEW_COUNT, REPART_VIEW_SIZE, REPART_VIEWS_OPERATION, RepartViews,
};
pub use retopology::{
    REMESH_PROTOCOL_VERSION, RemeshRequest, RemeshResponse, RetopologyOptions, RetopologyReport,
    normalize_remesh_positions, remesh_triangles_in_worker, restore_remesh_positions,
    validate_remesh_request, validate_remesh_response,
};
pub use runtime::{Pixal3dRuntimeManager, RuntimeJobKind, RuntimeSetupReport};
pub use store::{
    Artifact, Asset, AssetKind, AssetPage, CoreError, CoreResult, Job, JobCommand, JobHistoryPrune,
    JobState, JobStep, LibraryAction, LibraryStatus, ModelIdentity, ModelVersion, ModelVersionPage,
    Store, output_filename,
};
pub use voxel_remesh::{MAX_VOXEL_RESOLUTION, MIN_VOXEL_RESOLUTION};

#[cfg(test)]
#[path = "../build_support/runtime_bundle.rs"]
mod runtime_bundle_build_tests;

#[cfg(test)]
mod runtime_bundle_integrity_tests {
    use crate::hash::sha256_hex;
    use std::collections::BTreeMap;

    #[test]
    fn compiled_runtime_assets_match_the_pinned_allowlist() {
        let manifest: serde_json::Value =
            serde_json::from_str(include_str!("../runtime_bundle_manifest.json")).unwrap();
        let files = manifest["files"].as_array().unwrap();
        let mut expected = BTreeMap::new();
        for file in files {
            let backend = file["backend"].as_str().unwrap();
            let path = file["path"].as_str().unwrap();
            let key = format!("{backend}/{path}");
            let hash = file["sha256"].as_str().unwrap().to_owned();
            let size = file["size_bytes"].as_u64().unwrap();
            assert!(
                expected.insert(key.clone(), (hash, size)).is_none(),
                "duplicate {key}"
            );
        }

        let mut compiled = BTreeMap::new();
        for (backend, assets) in [
            ("cuda", crate::runtime_bundle::PIXAL3D_CUDA_FILES),
            ("mlx", crate::runtime_bundle::PIXAL3D_MLX_FILES),
        ] {
            for (path, bytes) in assets {
                let key = format!("{backend}/{path}");
                let actual = (sha256_hex(bytes), bytes.len() as u64);
                assert!(
                    compiled.insert(key.clone(), actual).is_none(),
                    "duplicate {key}"
                );
            }
        }

        assert_eq!(compiled, expected);
    }
}
