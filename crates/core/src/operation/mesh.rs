use serde::Deserialize;
use serde_json::{Value, json};

use super::{MeshOperationResult, OperationCore, SimplificationResult, map_atlas_bake_error};
use crate::{
    Asset, AtlasBakeOptions, CoreError, CoreResult, QuadRetopologyOptions, bake_glb,
    compress_mesh_glb,
    glb::{self, MeshCleanupOptions, cleanup_glb_with_options},
    job_execution::JobExecution,
    lato2::{self, LATO2_OPERATION, Lato2Options, Lato2Runtime},
    optimize_render_glb, simplify_glb,
    voxel_remesh::{VoxelRemeshOptions, validate_voxel_source_size, voxel_remesh_glb},
};

impl OperationCore {
    pub fn simplify_asset(
        &self,
        asset_id: &str,
        target_triangles: u64,
        max_error: f32,
    ) -> CoreResult<SimplificationResult> {
        self.simplify_asset_with_execution(
            asset_id,
            target_triangles,
            max_error,
            JobExecution::default(),
        )
    }

    pub fn simplify_asset_for_job(
        &self,
        asset_id: &str,
        target_triangles: u64,
        max_error: f32,
        job_id: &str,
    ) -> CoreResult<SimplificationResult> {
        self.simplify_asset_with_execution(
            asset_id,
            target_triangles,
            max_error,
            JobExecution::for_job(&self.store, job_id),
        )
    }

    fn simplify_asset_with_execution(
        &self,
        asset_id: &str,
        target_triangles: u64,
        max_error: f32,
        execution: JobExecution<'_>,
    ) -> CoreResult<SimplificationResult> {
        execution.stage("load_mesh")?;
        let source = self.check_simplify_asset(asset_id, target_triangles, max_error)?;
        let source_artifact = mesh_source_artifact(&source)?;
        let bytes = self.store.read_artifact(&source_artifact.id)?.bytes;
        execution.stage("process_mesh")?;
        let (output, report) = simplify_glb(&bytes, target_triangles, max_error)?;
        let report_value = serde_json::to_value(&report)?;
        let asset = self.store.save_mesh_version(
            &source,
            "simplified",
            &output,
            json!({
                "operation": "mesh.simplify",
                "simplification": report_value,
            }),
            &[],
            execution.begin_asset_commit(json!({"report": report_value}))?,
        )?;
        Ok(SimplificationResult { asset, report })
    }

    pub fn check_simplify_asset(
        &self,
        asset_id: &str,
        target_triangles: u64,
        max_error: f32,
    ) -> CoreResult<Asset> {
        let source = self.mesh_processing_source(asset_id, "mesh.simplify")?;
        glb::validate_simplify_options(target_triangles, max_error)?;
        if let (Some(triangles), Some(primitives)) = (
            source.metadata["triangles"].as_u64(),
            source.metadata["primitive_count"].as_u64(),
        ) {
            glb::validate_triangle_budget(target_triangles, triangles, primitives)?;
        }
        Ok(source)
    }

    /// Shared metadata gate for job submission and offline execution.
    pub fn mesh_processing_source(&self, asset_id: &str, operation: &str) -> CoreResult<Asset> {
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
        if source.metadata["compressed"] == true || source.metadata["operation"] == "mesh.compress"
        {
            return Err(CoreError::InvalidInput(format!(
                "Cannot run {operation} on compressed GLB geometry. {}",
                crate::glb::COMPRESSED_GUIDANCE
            )));
        }
        if source.metadata["has_animations"] == true {
            return Err(CoreError::InvalidInput(format!(
                "Cannot run {operation} on an animated GLB. Import a static GLB to edit this model."
            )));
        }
        if source.metadata["has_skins"] == true || source.metadata["has_morph_targets"] == true {
            return Err(CoreError::InvalidInput(format!(
                "Cannot run {operation} on a GLB with skins or morph targets. Import a static GLB to edit this model."
            )));
        }
        let size = mesh_source_artifact(&source)?.byte_size;
        match operation {
            "mesh.retopology" => validate_retopology_source_size(size)?,
            "mesh.voxel_remesh" => validate_voxel_source_size(size)?,
            LATO2_OPERATION => lato2::validate_source_size(size)?,
            _ => {}
        }
        Ok(source)
    }

    /// Check source eligibility using the same preparation as retopology.
    /// Does not consult or execute a backend, create a job, or store an output.
    pub fn preflight_retopology_asset(
        &self,
        asset_id: &str,
        options: crate::QuadRetopologyOptions,
    ) -> CoreResult<crate::QuadRetopologyPreflight> {
        let source = self.mesh_processing_source(asset_id, "mesh.retopology")?;
        let source_artifact = mesh_source_artifact(&source)?;
        let bytes = self.store.read_artifact(&source_artifact.id)?.bytes;
        crate::quadriflow_preflight_glb(&bytes, options)
    }

    /// Run a local mesh operation and persist its output as a separate derived asset.
    /// The immutable source artifact is never overwritten.
    pub fn process_mesh_asset(
        &self,
        asset_id: &str,
        operation: &str,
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
        operation: &str,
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
        operation: &str,
        parameters: Value,
        execution: JobExecution<'_>,
    ) -> CoreResult<MeshOperationResult> {
        execution.stage("load_mesh")?;
        let source = self.mesh_processing_source(asset_id, operation)?;
        let source_artifact = mesh_source_artifact(&source)?;
        let request = MeshRequest::parse(operation, parameters)?;
        if matches!(request, MeshRequest::Retopology(_)) {
            let backend = self.quadriflow_backend_status();
            if !backend.available {
                return Err(CoreError::OperationUnavailable(format!(
                    "{} {}",
                    backend.message, backend.next_step
                )));
            }
        }
        let bytes = self.store.read_artifact(&source_artifact.id)?.bytes;
        execution.stage("process_mesh")?;
        let (suffix, output, report) = match request {
            MeshRequest::Retopology(options) => {
                let (preview, quad_obj, report) = crate::quadriflow::quadriflow_retopology_glb_at(
                    &bytes,
                    options,
                    self.store.data_root(),
                    self.linked_quadriflow_worker.as_deref(),
                    execution,
                )?;
                let report_value = serde_json::to_value(&report)?;
                let asset = self.store.save_mesh_version(
                    &source,
                    "quad-retopologized",
                    &preview,
                    json!({
                        "operation": operation,
                        "report": report_value.clone(),
                        "quad_topology_artifact": true,
                    }),
                    &[("quad_topology", "model/obj", &quad_obj)],
                    execution.begin_asset_commit(json!({"report": report_value}))?,
                )?;
                return Ok(MeshOperationResult {
                    asset,
                    report: report_value,
                });
            }
            MeshRequest::Lato2(options) => {
                let (output, report) = Lato2Runtime::require_mesh(self.store.root(), &options)?
                    .retopologize(&bytes, options, execution)?;
                ("lato2-retopologized", output, serde_json::to_value(report)?)
            }
            MeshRequest::Voxel(options) => {
                let (output, report) = voxel_remesh_glb(&bytes, options, execution)?;
                ("voxel-remeshed", output, serde_json::to_value(report)?)
            }
            MeshRequest::Cleanup(options) => {
                let (output, report) = cleanup_glb_with_options(&bytes, options)?;
                ("cleaned", output, serde_json::to_value(report)?)
            }
            MeshRequest::Optimize(options) => {
                let (output, report) = optimize_render_glb(&bytes, options.overdraw_threshold)?;
                ("render-optimized", output, serde_json::to_value(report)?)
            }
            MeshRequest::Compress => {
                let (output, report) = compress_mesh_glb(&bytes)?;
                ("compressed", output, serde_json::to_value(report)?)
            }
            MeshRequest::Unwrap(options) => {
                let (output, report) = bake_glb(&bytes, options).map_err(map_atlas_bake_error)?;
                ("atlas-unwrapped", output, serde_json::to_value(report)?)
            }
        };
        let asset = self.store.save_mesh_version(
            &source,
            suffix,
            &output,
            json!({
                "operation": operation,
                "report": report.clone(),
            }),
            &[],
            execution.begin_asset_commit(json!({"report": report}))?,
        )?;
        Ok(MeshOperationResult { asset, report })
    }

    pub fn check_lato2_mesh_backend(&self, parameters: &Value) -> CoreResult<()> {
        self.check_mesh_operation(LATO2_OPERATION, parameters)
    }

    /// A CPU mesh submission must not wait for generation runtime discovery.
    pub fn check_mesh_operation(&self, operation: &str, parameters: &Value) -> CoreResult<()> {
        match MeshRequest::parse(operation, parameters.clone())? {
            MeshRequest::Retopology(_) if !self.quadriflow_ready() => Err(unavailable(operation)),
            MeshRequest::Lato2(options) => {
                Lato2Runtime::require_mesh(self.store.root(), &options).map(|_| ())
            }
            _ => Ok(()),
        }
    }
}

enum MeshRequest {
    Retopology(QuadRetopologyOptions),
    Lato2(Lato2Options),
    Voxel(VoxelRemeshOptions),
    Cleanup(MeshCleanupOptions),
    Optimize(RenderOptimizationOptions),
    Compress,
    Unwrap(AtlasBakeOptions),
}

impl MeshRequest {
    fn parse(operation: &str, parameters: Value) -> CoreResult<Self> {
        let invalid =
            |error| CoreError::InvalidInput(format!("Invalid {operation} parameters: {error}"));
        Ok(match operation {
            "mesh.retopology" => {
                let options: QuadRetopologyOptions =
                    serde_json::from_value(parameters).map_err(invalid)?;
                crate::quadriflow::validate_quad_target(options.target_quads)?;
                Self::Retopology(options)
            }
            LATO2_OPERATION => Self::Lato2(Lato2Options::parse(parameters)?),
            "mesh.voxel_remesh" => {
                let options = serde_json::from_value::<Option<VoxelRemeshOptions>>(parameters)
                    .map_err(invalid)?
                    .unwrap_or_default();
                crate::voxel_remesh::validate_resolution(options.resolution)?;
                Self::Voxel(options)
            }
            "mesh.cleanup" => Self::Cleanup(
                serde_json::from_value::<Option<MeshCleanupOptions>>(parameters)
                    .map_err(invalid)?
                    .unwrap_or_default(),
            ),
            "render.optimize" => {
                let options: RenderOptimizationOptions =
                    serde_json::from_value(parameters).map_err(invalid)?;
                glb::validate_overdraw_threshold(options.overdraw_threshold)?;
                Self::Optimize(options)
            }
            "mesh.compress" => {
                reject_unused_parameters(&parameters, operation)?;
                Self::Compress
            }
            "uv.unwrap" => {
                let options = serde_json::from_value(parameters).map_err(invalid)?;
                meshharbor_atlas_baker::validate_options(options).map_err(map_atlas_bake_error)?;
                Self::Unwrap(options)
            }
            _ => return Err(unavailable(operation)),
        })
    }
}

fn unavailable(operation: &str) -> CoreError {
    CoreError::OperationUnavailable(format!(
        "Mesh operation '{operation}' is not implemented by this build."
    ))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RenderOptimizationOptions {
    #[serde(default = "default_overdraw_threshold")]
    overdraw_threshold: f32,
}

fn default_overdraw_threshold() -> f32 {
    1.05
}

fn reject_unused_parameters(parameters: &Value, operation: &str) -> CoreResult<()> {
    if !parameters.is_null() && !parameters.as_object().is_some_and(|p| p.is_empty()) {
        return Err(CoreError::InvalidInput(format!(
            "{operation} does not accept parameters."
        )));
    }
    Ok(())
}

fn mesh_source_artifact(source: &Asset) -> CoreResult<&crate::Artifact> {
    source
        .artifacts
        .iter()
        .find(|artifact| artifact.kind == "source")
        .or_else(|| {
            source
                .artifacts
                .iter()
                .find(|artifact| artifact.kind != "cloud_export")
        })
        .ok_or_else(|| {
            CoreError::NotFound(format!("Asset '{}' has no stored artifact.", source.id))
        })
}

fn validate_retopology_source_size(byte_size: u64) -> CoreResult<()> {
    if byte_size > crate::quadriflow::MAX_QUADRIFLOW_INPUT_GLB_BYTES as u64 {
        return Err(CoreError::OperationUnavailable(
            "Retopology accepts GLB files up to 64 MiB.".into(),
        ));
    }
    Ok(())
}
