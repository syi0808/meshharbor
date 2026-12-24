//! Runs the edits defined in [`MeshOperation`] and saves their results.

use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};

use super::{
    MeshOperation, MeshOperationResult, OperationCore, map_atlas_bake_error,
    prepare::{PrepareOptions, prepare},
};
use crate::{
    Artifact, Asset, AtlasBakeOptions, CoreError, CoreResult, QuadRetopologyOptions, bake_glb,
    compress_mesh_glb,
    glb::{
        self, MeshCleanupOptions, TextureOptions, cleanup_glb_with_options, optimize_textures_glb,
    },
    job_execution::JobExecution,
    lato2::{Lato2Options, Lato2Runtime},
    optimize_render_glb,
    repart::{self, RepartOptions, separate_part},
    simplify_glb,
    voxel_remesh::{VoxelRemeshOptions, voxel_remesh_glb},
};

impl OperationCore {
    /// Shared metadata gate for job submission and offline execution.
    pub fn mesh_processing_source(
        &self,
        asset_id: &str,
        operation: MeshOperation,
    ) -> CoreResult<Asset> {
        let source = self
            .store
            .get_asset(asset_id)?
            .ok_or_else(|| CoreError::NotFound(format!("Asset '{asset_id}' was not found.")))?;
        if source.mime_type != "model/gltf-binary" {
            return Err(CoreError::InvalidInput(
                "Mesh processing requires a GLB mesh asset.".into(),
            ));
        }
        if source.trashed {
            return Err(crate::store::trashed_model_error());
        }
        if source.metadata["compressed"] == true
            || source.metadata["operation"] == MeshOperation::Compress.id()
        {
            return Err(CoreError::InvalidInput(format!(
                "Cannot run {operation} on compressed GLB geometry. {}",
                crate::glb::COMPRESSED_GUIDANCE
            )));
        }
        if operation.edits_geometry() {
            if source.metadata["has_animations"] == true {
                return Err(CoreError::InvalidInput(format!(
                    "Cannot run {operation} on an animated GLB. Import a static GLB to edit this model."
                )));
            }
            if source.metadata["has_skins"] == true || source.metadata["has_morph_targets"] == true
            {
                return Err(CoreError::InvalidInput(format!(
                    "Cannot run {operation} on a GLB with skins or morph targets. Import a static GLB to edit this model."
                )));
            }
        }
        operation.validate_source_size(mesh_source_artifact(&source)?.byte_size)?;
        Ok(source)
    }

    /// Check source eligibility using the same preparation as retopology.
    /// Does not consult or execute a backend, create a job, or store an output.
    pub fn preflight_retopology_asset(
        &self,
        asset_id: &str,
        options: crate::QuadRetopologyOptions,
    ) -> CoreResult<crate::QuadRetopologyPreflight> {
        let source = self.mesh_processing_source(asset_id, MeshOperation::Retopology)?;
        let source_artifact = mesh_source_artifact(&source)?;
        let bytes = self.store.read_artifact(&source_artifact.id)?.bytes;
        crate::quadriflow_preflight_glb(&bytes, options)
    }

    /// Check everything known before the edit runs: the source, the parameters and
    /// the backend. A CPU edit must not wait for generation runtime discovery.
    pub fn check_mesh_operation(
        &self,
        asset_id: &str,
        operation: MeshOperation,
        parameters: &Value,
    ) -> CoreResult<Asset> {
        let request = MeshRequest::parse(operation, parameters.clone())?;
        let source = self.mesh_processing_source(asset_id, operation)?;
        request.check_source(&source)?;
        match &request {
            MeshRequest::Retopology(_) => self.require_quadriflow()?,
            MeshRequest::Lato2(options) => {
                Lato2Runtime::require_mesh(self.store.root(), options)?;
            }
            MeshRequest::Repart(options) => {
                options.require_backend(self.store.root())?;
                options.check_clicks(self.store.root(), &mesh_source_artifact(&source)?.sha256)?;
            }
            _ => {}
        }
        Ok(source)
    }

    /// Run a local mesh operation and persist its output as a separate derived asset.
    /// The immutable source artifact is never overwritten.
    pub fn process_mesh_asset(
        &self,
        asset_id: &str,
        operation: MeshOperation,
        parameters: Value,
    ) -> CoreResult<MeshOperationResult> {
        self.process_mesh_asset_with_execution(
            asset_id,
            operation,
            parameters,
            JobExecution::default(),
        )
    }

    pub fn process_mesh_asset_for_job(
        &self,
        asset_id: &str,
        operation: MeshOperation,
        parameters: Value,
        job_id: &str,
    ) -> CoreResult<MeshOperationResult> {
        self.process_mesh_asset_with_execution(
            asset_id,
            operation,
            parameters,
            JobExecution::for_job(&self.store, job_id),
        )
    }

    fn process_mesh_asset_with_execution(
        &self,
        asset_id: &str,
        operation: MeshOperation,
        parameters: Value,
        execution: JobExecution<'_>,
    ) -> CoreResult<MeshOperationResult> {
        execution.stage("load_mesh")?;
        let request = MeshRequest::parse(operation, parameters)?;
        let source = self.mesh_processing_source(asset_id, operation)?;
        request.check_source(&source)?;
        let model = mesh_source_artifact(&source)?;
        let bytes = self.store.read_artifact(&model.id)?.bytes;
        execution.stage("process_mesh")?;
        let MeshOutput {
            glb,
            report,
            attachments,
        } = self.run_mesh_request(request, model, &bytes, execution)?;
        let mut metadata = json!({"operation": operation.id(), "report": report});
        if attachments.iter().any(|file| file.kind == "quad_topology") {
            metadata["quad_topology_artifact"] = json!(true);
        }
        let asset = self.store.save_mesh_version(
            &source,
            operation.version_suffix(),
            &glb,
            metadata,
            &attachments
                .iter()
                .map(|file| (file.kind.as_str(), file.mime_type, file.bytes.as_slice()))
                .collect::<Vec<_>>(),
            execution.begin_asset_commit(json!({"report": report}))?,
        )?;
        Ok(MeshOperationResult { asset, report })
    }

    fn run_mesh_request(
        &self,
        request: MeshRequest,
        model: &Artifact,
        bytes: &[u8],
        execution: JobExecution<'_>,
    ) -> CoreResult<MeshOutput> {
        match request {
            MeshRequest::Simplify(options) => MeshOutput::new(simplify_glb(
                bytes,
                options.target_triangles,
                options.max_error,
            )?),
            MeshRequest::Retopology(options) => {
                self.require_quadriflow()?;
                let (preview, quad_obj, report) = crate::quadriflow::quadriflow_retopology_glb_at(
                    bytes,
                    options,
                    self.store.data_root(),
                    self.linked_quadriflow_worker.as_deref(),
                    execution,
                )?;
                let mut output = MeshOutput::new((preview, report))?;
                output.attachments.push(Attachment {
                    kind: "quad_topology".into(),
                    mime_type: "model/obj",
                    bytes: quad_obj,
                });
                Ok(output)
            }
            MeshRequest::Lato2(options) => MeshOutput::new(
                Lato2Runtime::require_mesh(self.store.root(), &options)?
                    .retopologize(bytes, options, execution)?,
            ),
            MeshRequest::Voxel(options) => {
                MeshOutput::new(voxel_remesh_glb(bytes, options, execution)?)
            }
            MeshRequest::Cleanup(options) => {
                MeshOutput::new(cleanup_glb_with_options(bytes, options)?)
            }
            MeshRequest::Optimize(options) => {
                MeshOutput::new(optimize_render_glb(bytes, options.overdraw_threshold)?)
            }
            MeshRequest::Compress => MeshOutput::new(compress_mesh_glb(bytes)?),
            MeshRequest::Textures(options) => MeshOutput::new(
                optimize_textures_glb(bytes, options, || execution.checkpoint())?.ok_or_else(
                    || {
                        CoreError::OperationUnavailable(
                            "No embedded texture would get smaller with these settings. No result was saved.".into(),
                        )
                    },
                )?,
            ),
            MeshRequest::Prepare(options) => prepare(bytes, options, execution),
            MeshRequest::Repart(options) => MeshOutput::new(separate_part(
                self.store.root(),
                &model.sha256,
                bytes,
                &options,
                execution,
            )?),
            MeshRequest::Unwrap(options) => {
                MeshOutput::new(bake_glb(bytes, options).map_err(map_atlas_bake_error)?)
            }
        }
    }

    fn require_quadriflow(&self) -> CoreResult<()> {
        let backend = self.quadriflow_backend_status();
        if !backend.available {
            return Err(CoreError::OperationUnavailable(format!(
                "{} {}",
                backend.message, backend.next_step
            )));
        }
        Ok(())
    }
}

/// A file saved with the resulting version, besides its GLB.
pub(super) struct Attachment {
    pub(super) kind: String,
    pub(super) mime_type: &'static str,
    pub(super) bytes: Vec<u8>,
}

pub(super) struct MeshOutput {
    pub(super) glb: Vec<u8>,
    pub(super) report: Value,
    pub(super) attachments: Vec<Attachment>,
}

impl MeshOutput {
    fn new((glb, report): (Vec<u8>, impl serde::Serialize)) -> CoreResult<Self> {
        Ok(Self {
            glb,
            report: serde_json::to_value(report)?,
            attachments: Vec::new(),
        })
    }
}

/// An operation with its validated parameters.
enum MeshRequest {
    Simplify(SimplifyOptions),
    Retopology(QuadRetopologyOptions),
    Lato2(Lato2Options),
    Voxel(VoxelRemeshOptions),
    Cleanup(MeshCleanupOptions),
    Optimize(RenderOptimizationOptions),
    Compress,
    Unwrap(AtlasBakeOptions),
    Textures(TextureOptions),
    Prepare(PrepareOptions),
    Repart(RepartOptions),
}

impl MeshRequest {
    fn parse(operation: MeshOperation, parameters: Value) -> CoreResult<Self> {
        Ok(match operation {
            MeshOperation::Simplify => {
                let options: SimplifyOptions = parse_options(operation, parameters)?;
                glb::validate_simplify_options(options.target_triangles, options.max_error)?;
                Self::Simplify(options)
            }
            MeshOperation::Retopology => {
                let options: QuadRetopologyOptions = parse_options(operation, parameters)?;
                crate::quadriflow::validate_quad_target(options.target_quads)?;
                Self::Retopology(options)
            }
            MeshOperation::RetopologyLato2 => Self::Lato2(parse_options(operation, parameters)?),
            MeshOperation::VoxelRemesh => {
                let options: VoxelRemeshOptions = parse_options(operation, parameters)?;
                crate::voxel_remesh::validate_resolution(options.resolution)?;
                Self::Voxel(options)
            }
            MeshOperation::Cleanup => Self::Cleanup(parse_options(operation, parameters)?),
            MeshOperation::OptimizeRendering => {
                let options: RenderOptimizationOptions = parse_options(operation, parameters)?;
                glb::validate_overdraw_threshold(options.overdraw_threshold)?;
                Self::Optimize(options)
            }
            MeshOperation::Compress => {
                if parameters
                    .as_object()
                    .is_none_or(|fields| !fields.is_empty())
                    && !parameters.is_null()
                {
                    return Err(CoreError::InvalidInput(format!(
                        "{operation} does not accept parameters."
                    )));
                }
                Self::Compress
            }
            MeshOperation::OptimizeTextures => {
                let options: TextureOptions = parse_options(operation, parameters)?;
                options.validate()?;
                Self::Textures(options)
            }
            MeshOperation::Prepare => {
                let options: PrepareOptions = parse_options(operation, parameters)?;
                options.validate()?;
                Self::Prepare(options)
            }
            MeshOperation::Repart => {
                let options: RepartOptions = parse_options(operation, parameters)?;
                options.validate()?;
                Self::Repart(options)
            }
            MeshOperation::UnwrapUv => {
                let options: AtlasBakeOptions = parse_options(operation, parameters)?;
                meshharbor_atlas_baker::validate_options(options).map_err(map_atlas_bake_error)?;
                Self::Unwrap(options)
            }
        })
    }

    /// Refuse what the stored metadata already rules out, before a job is queued.
    fn check_source(&self, source: &Asset) -> CoreResult<()> {
        if let Self::Simplify(options) = self
            && let (Some(triangles), Some(primitives)) = (
                source.metadata["triangles"].as_u64(),
                source.metadata["primitive_count"].as_u64(),
            )
        {
            glb::validate_triangle_budget(options.target_triangles, triangles, primitives)?;
        }
        if let Self::Repart(_) = self {
            repart::check_source(source)?;
        }
        Ok(())
    }
}

/// Missing parameters mean the defaults, as an empty object does.
fn parse_options<T: DeserializeOwned>(
    operation: MeshOperation,
    parameters: Value,
) -> CoreResult<T> {
    let parameters = if parameters.is_null() {
        json!({})
    } else {
        parameters
    };
    serde_json::from_value(parameters).map_err(|error| {
        CoreError::InvalidInput(format!("Invalid {operation} parameters: {error}"))
    })
}

pub const DEFAULT_SIMPLIFY_MAX_ERROR: f32 = 0.02;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SimplifyOptions {
    target_triangles: u64,
    #[serde(default = "default_max_error")]
    max_error: f32,
}

fn default_max_error() -> f32 {
    DEFAULT_SIMPLIFY_MAX_ERROR
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RenderOptimizationOptions {
    #[serde(default = "default_overdraw_threshold")]
    overdraw_threshold: f32,
}

pub(super) const DEFAULT_OVERDRAW_THRESHOLD: f32 = 1.05;

fn default_overdraw_threshold() -> f32 {
    DEFAULT_OVERDRAW_THRESHOLD
}

pub(crate) fn mesh_source_artifact(source: &Asset) -> CoreResult<&crate::Artifact> {
    // The other files of a version, such as its quad OBJ, are not its model.
    ["source", "derived"]
        .into_iter()
        .find_map(|kind| source.artifacts.iter().find(|file| file.kind == kind))
        .ok_or_else(|| {
            CoreError::NotFound(format!("Asset '{}' has no stored artifact.", source.id))
        })
}
