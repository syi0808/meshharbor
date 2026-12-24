mod mesh;
mod mesh_operation;
mod prepare;

pub use mesh::DEFAULT_SIMPLIFY_MAX_ERROR;
pub(crate) use mesh::{mesh_source_artifact, parse_options};
pub use mesh_operation::MeshOperation;
pub use prepare::MAX_LODS;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    Asset, AssetKind, AtlasBakeError, CoreError, CoreResult, GenerationInput, GenerationInputMode,
    GenerationOptions, GenerationResult, IMAGE_GENERATION_OPERATION, IMAGE_MATTE_OPERATION,
    MESH_COMPARE_OPERATION, MODEL_GENERATION_OPERATION, ModelCatalogEntry, OptionalPackage,
    RuntimeJobKind, Store,
    backend::{
        BACKENDS, Backend, BackendStatus, Family, ManagedRuntime, account::sign_in_required, status,
    },
    generation::require_ready,
    inspect_asset,
    job_execution::JobExecution,
    model_environment::{ModelEnvironment, ModelEnvironmentStatus},
    repart_session::RepartSession,
};

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OperationDescriptor {
    pub id: String,
    pub title: String,
    pub category: String,
    pub summary: String,
    pub implemented: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RuntimeDoctor {
    pub status: String,
    pub platform: String,
    pub environment: ModelEnvironmentStatus,
    pub operations: Vec<String>,
    pub model_backends: Vec<BackendStatus>,
    pub model_catalog: Vec<ModelCatalogEntry>,
    pub notes: Vec<String>,
}

/// A host executable must run the QuadriFlow solver when it is started with
/// [`QUADRIFLOW_WORKER_ARG`](crate::QUADRIFLOW_WORKER_ARG), as MeshHarbor does.
#[derive(Clone)]
pub struct OperationCore {
    store: Arc<Store>,
    // Found once, so that replacing a running executable does not break retopology.
    quadriflow_worker: PathBuf,
    pub(crate) mlx_samples: Arc<crate::generation::MlxSampleCache>,
    pub(crate) repart_session: Arc<RepartSession>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshOperationResult {
    pub asset: Asset,
    pub report: Value,
}

impl OperationCore {
    pub fn open(root: impl AsRef<Path>) -> CoreResult<Self> {
        Ok(Self {
            store: Arc::new(Store::open(root)?),
            quadriflow_worker: std::env::current_exe()?,
            mlx_samples: Arc::default(),
            repart_session: Arc::default(),
        })
    }

    pub fn store(&self) -> &Arc<Store> {
        &self.store
    }

    pub fn import_asset(&self, name: &str, bytes: &[u8]) -> CoreResult<Asset> {
        self.store.import_asset(name, bytes)
    }

    pub fn inspect_bytes(&self, name: &str, bytes: &[u8]) -> CoreResult<Value> {
        let descriptor = inspect_asset(name, bytes)?;
        Ok(
            json!({ "kind": descriptor.kind, "mime_type": descriptor.mime_type, "metadata": descriptor.metadata }),
        )
    }

    pub fn check_image_generation(&self, options: &GenerationOptions) -> CoreResult<()> {
        let profile = options.validated_profile()?;
        if !profile.input_modes.contains(&GenerationInputMode::Image) {
            return Err(CoreError::OperationUnavailable(format!(
                "{} does not support image-to-3D input.",
                profile.id
            )));
        }
        require_ready(self.store.root(), profile.backend, options).map(drop)
    }

    pub fn check_model_generation(
        &self,
        input: &GenerationInput,
        options: &GenerationOptions,
    ) -> CoreResult<()> {
        let profile = options.validate_input(input)?;
        if let Some(asset_id) = input.asset_id() {
            let references = options
                .view_input
                .iter()
                .flat_map(|views| views.references.iter().skip(1))
                .map(|reference| reference.asset_id.as_str());
            for reference in std::iter::once(asset_id).chain(references) {
                let asset = self.store.get_asset(reference)?.ok_or_else(|| {
                    CoreError::NotFound(format!("Asset '{reference}' was not found."))
                })?;
                if asset.kind != AssetKind::Image {
                    return Err(CoreError::InvalidInput(
                        "Image generation requires imported PNG or JPEG reference assets.".into(),
                    ));
                }
            }
        }
        require_ready(self.store.root(), profile.backend, options).map(drop)
    }

    pub fn generate_model(
        &self,
        input: &GenerationInput,
        options: GenerationOptions,
    ) -> CoreResult<GenerationResult> {
        crate::generation::generate_model(
            self,
            input,
            options,
            JobExecution::default(),
            MODEL_GENERATION_OPERATION,
        )
    }

    pub fn generate_model_for_job(
        &self,
        input: &GenerationInput,
        options: GenerationOptions,
        job_id: &str,
    ) -> CoreResult<GenerationResult> {
        crate::generation::generate_model(
            self,
            input,
            options,
            JobExecution::for_job(&self.store, job_id),
            MODEL_GENERATION_OPERATION,
        )
    }

    /// Reread, verify, and revalidate an imported image before sending it to a generation backend.
    pub fn read_generation_reference(&self, source: &Asset) -> CoreResult<(Vec<u8>, &'static str)> {
        crate::generation::read_generation_reference(self, source)
    }

    /// Validate and save a generation result produced by the engine's hosted backends.
    pub fn commit_cloud_generation_for_job(
        &self,
        job_id: &str,
        name: &str,
        bytes: &[u8],
        source_asset_id: Option<&str>,
        mut metadata: Value,
    ) -> CoreResult<Asset> {
        let execution = JobExecution::for_job(&self.store, job_id);
        execution.stage("validate_output")?;
        let descriptor = if name.ends_with(".fbx") {
            crate::glb::inspect_generated_fbx(bytes)?
        } else {
            crate::glb::validate_generated_glb(bytes)?
        };
        metadata["validation"] = json!(descriptor.metadata);
        execution.stage("save_model")?;
        // This commit checks cancellation inside the write transaction. Keep
        // the job cancellable while optional export retrieval is still running.
        self.store.import_hosted_generation(
            job_id,
            (name, bytes, descriptor),
            source_asset_id,
            metadata,
        )
    }

    pub fn generate_image(
        &self,
        input_asset_id: &str,
        options: GenerationOptions,
    ) -> CoreResult<GenerationResult> {
        crate::generation::generate_model(
            self,
            &GenerationInput::Image {
                asset_id: input_asset_id.to_owned(),
            },
            options,
            JobExecution::default(),
            IMAGE_GENERATION_OPERATION,
        )
    }

    pub fn generate_image_for_job(
        &self,
        input_asset_id: &str,
        options: GenerationOptions,
        job_id: &str,
    ) -> CoreResult<GenerationResult> {
        crate::generation::generate_model(
            self,
            &GenerationInput::Image {
                asset_id: input_asset_id.to_owned(),
            },
            options,
            JobExecution::for_job(&self.store, job_id),
            IMAGE_GENERATION_OPERATION,
        )
    }

    pub fn setup_model_environment(&self) -> CoreResult<ModelEnvironmentStatus> {
        ModelEnvironment::prepare(self.store.root(), JobExecution::default())
    }

    pub fn detect_model_environment(&self) -> CoreResult<ModelEnvironmentStatus> {
        ModelEnvironment::detect(self.store.root())
    }

    pub fn validate_runtime_job(&self, kind: RuntimeJobKind) -> CoreResult<()> {
        if kind == RuntimeJobKind::EnvironmentSetup {
            return Ok(());
        }
        let root = self.store.root();
        ModelEnvironment::require(root)?;
        let backend = Backend::require(kind.backend_id())?;
        if !backend.accelerator.has_token(root) {
            return Err(sign_in_required());
        }
        Ok(())
    }

    pub fn run_runtime_job(&self, kind: RuntimeJobKind, job_id: &str) -> CoreResult<Value> {
        let root = self.store.root();
        let execution = JobExecution::for_job(&self.store, job_id);
        self.validate_runtime_job(kind)?;
        if kind == RuntimeJobKind::EnvironmentSetup {
            let environment = ModelEnvironment::prepare(root, execution)?;
            return Ok(serde_json::to_value(environment)?);
        }
        let backend = Backend::require(kind.backend_id())?;
        execution.stage("check_huggingface_login")?;
        backend.accelerator.require_connection(root)?;
        self.repart_session.stop();
        let runtime = ManagedRuntime::new(root, backend);
        match kind {
            RuntimeJobKind::InstallPackage(_, package) => {
                runtime.install_package(package, execution)?;
            }
            _ => runtime.install(execution)?,
        }
        Ok(json!({
            "backend_id": backend.id,
            "status": "ready",
            "runtime_root": runtime.root(),
        }))
    }

    /// The job that installs a backend, if this computer can run it.
    pub fn catalog_install_job(
        &self,
        backend: &str,
        confirm_gated_access: bool,
    ) -> CoreResult<RuntimeJobKind> {
        let backend = Backend::require(backend)?;
        if backend.family.needs_dinov3() && !confirm_gated_access {
            return Err(CoreError::InvalidInput(format!(
                "Confirm access to DINOv3 before installing {}.",
                backend.id
            )));
        }
        backend.accelerator.require_host()?;
        Ok(RuntimeJobKind::InstallModel(backend.id))
    }

    /// The job that adds optional model files to an installed backend.
    pub fn package_install_job(
        &self,
        backend: &str,
        package: OptionalPackage,
    ) -> CoreResult<RuntimeJobKind> {
        let backend = Backend::require(backend)?;
        if !backend.supports(package) {
            return Err(CoreError::InvalidInput(format!(
                "{} does not have this optional package.",
                backend.id
            )));
        }
        backend.accelerator.require_host()?;
        Ok(RuntimeJobKind::InstallPackage(backend.id, package))
    }

    pub fn remove_model_files(&self, backend: &str) -> CoreResult<()> {
        self.repart_session.stop();
        ManagedRuntime::new(self.store.root(), Backend::require(backend)?).remove_model_files()
    }

    pub fn list_operations(&self) -> Vec<OperationDescriptor> {
        let generation_ready = BACKENDS
            .iter()
            .filter(|backend| backend.family.input_mode().is_some())
            .any(|backend| ManagedRuntime::new(self.store.root(), backend).is_ready());
        self.operation_descriptors(generation_ready)
    }

    fn operation_descriptors(&self, generation_ready: bool) -> Vec<OperationDescriptor> {
        let mut operations = vec![
            OperationDescriptor { id: "asset.import".into(), title: "Import asset".into(), category: "asset".into(), summary: "Import PNG, JPEG, or GLB files while retaining an immutable content-addressed source artifact.".into(), implemented: true },
            OperationDescriptor { id: "asset.inspect".into(), title: "Inspect asset".into(), category: "asset".into(), summary: "Inspect supported GLB metadata and triangle counts.".into(), implemented: true },
            OperationDescriptor { id: MODEL_GENERATION_OPERATION.into(), title: "Generate 3D model".into(), category: "generation".into(), summary: "Generate a local GLB with a ready backend that supports the requested input. Inference does not install packages or download weights.".into(), implemented: generation_ready },
        ];
        operations.extend(self.mesh_operation_descriptors());
        operations.push(OperationDescriptor { id: MESH_COMPARE_OPERATION.into(), title: "Compare models".into(), category: "mesh".into(), summary: "Measure the surface distance, normal agreement and size of a model against another model or version. Changes nothing.".into(), implemented: true });
        operations.push(OperationDescriptor { id: IMAGE_MATTE_OPERATION.into(), title: "Remove background".into(), category: "image".into(), summary: "Save a copy of an image in which everything but its subject is transparent, optionally cropped to it. Runs a small bundled model on the CPU.".into(), implemented: true });
        operations.push(OperationDescriptor { id: "texture.bake".into(), title: "Texture bake".into(), category: "texture".into(), summary: "Generic high-to-low and arbitrary texture baking is not implemented; uv.unwrap only rebakes supported same-mesh embedded base-color and metallic/roughness PNG maps.".into(), implemented: false });
        operations
    }

    pub fn runtime_doctor(&self) -> RuntimeDoctor {
        let environment = ModelEnvironment::status(self.store.root());
        let model_backends = status::all(self.store.root());
        let generation_ready = model_backends
            .iter()
            .any(|backend| backend.ready && backend.generation.is_some());
        let supported = self
            .operation_descriptors(generation_ready)
            .into_iter()
            .filter(|item| item.implemented)
            .map(|item| item.id)
            .collect();
        RuntimeDoctor {
            status: "ready_for_mesh_operations".into(),
            platform: std::env::consts::OS.to_string(),
            environment,
            operations: supported,
            model_backends,
            model_catalog: Family::ALL.map(Family::catalog_entry).into(),
            notes: vec![
                "Managed model installation requires the shared Python and uv environment and a verified Hugging Face login. In Studio, set up Environment, sign in under Connections, then choose Install model. Existing offline generation is not gated on sign-in.".into(),
                "The Rust core includes CPU mesh simplification, conservative cleanup, xatlas UV atlas rebaking, render cache/overdraw optimization, and required KHR_meshopt_compression output; this does not yet constitute a full cross-platform Studio or one-file distribution.".into(),
                "QuadriFlow retopology is built in and runs in a separate process. It accepts one closed static triangle mesh; textured input needs POSITION, TEXCOORD_0, optional NORMAL, and the supported embedded base-color/metallic-roughness PNG maps. Supported maps are projected with distance, facing-normal, coverage, and opposing-shell ambiguity gates into the triangulated GLB preview only; the separate OBJ retains quad topology without UVs or appearance. Other maps/attributes are rejected, and self-intersection freedom or measured surface-error tolerance is not certified.".into(),
                "xatlas UV rebaking is limited to one static mesh/primitive/material with embedded PNG base-color and metallic/roughness maps; it repacks the same mesh's existing appearance and is not high-to-low projection. Unsupported tangents, extensions, external images, and other material maps are rejected.".into(),
                "MLX backends need Apple Silicon with macOS 15 or later. CUDA backends need Linux x86_64 with an NVIDIA GPU. Readiness means that the pinned packages and model files are in place; it does not prove output quality, memory fit, or license compliance.".into(),
                "Repart also needs Blender 4.2 or later to render the views in which a part is selected.".into(),
                "MeshHarbor's Elastic License 2.0 covers its own code. Third-party runtime and model terms, including DINOv3 and NAF, remain separate; gated access is user-controlled. See THIRD-PARTY-NOTICES.md.".into(),
            ],
        }
    }
}

pub(crate) fn map_atlas_bake_error(error: AtlasBakeError) -> CoreError {
    match error {
        AtlasBakeError::InvalidInput(message) => CoreError::InvalidInput(message),
        AtlasBakeError::Unsupported(message) => CoreError::OperationUnavailable(message),
        AtlasBakeError::Native(message) | AtlasBakeError::Output(message) => {
            CoreError::OperationUnavailable(format!("Atlas UV bake failed: {message}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn core_reports_only_implemented_operations_as_available() {
        let root = std::env::temp_dir().join(format!(
            "meshharbor-core-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let core = OperationCore::open(&root).unwrap();
        let doctor = core.runtime_doctor();
        assert!(doctor.operations.contains(&"mesh.simplify".to_string()));
        assert!(doctor.operations.contains(&"mesh.cleanup".to_string()));
        assert!(doctor.operations.contains(&"mesh.voxel_remesh".to_string()));
        assert!(doctor.operations.contains(&"render.optimize".to_string()));
        assert!(doctor.operations.contains(&"mesh.compress".to_string()));
        assert!(doctor.operations.contains(&"mesh.compare".to_string()));
        assert!(doctor.operations.contains(&"image.matte".to_string()));
        assert!(
            !core
                .list_operations()
                .iter()
                .any(|operation| operation.id == "mesh.separate_parts")
        );
        assert!(doctor.operations.contains(&"uv.unwrap".to_string()));
        assert!(doctor.operations.contains(&"mesh.retopology".to_string()));
        std::fs::remove_dir_all(root).unwrap();
    }
}
