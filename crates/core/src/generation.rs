//! Model generation with the backends that run on this computer.
//!
//! Installing backends and downloading models are separate jobs that someone
//! asks for. Generation itself is offline and never signs in.

mod local;
mod metrics;
mod samples;

pub(crate) use local::require_ready;
pub(crate) use samples::MlxSampleCache;

use std::{
    collections::BTreeMap,
    io::Read,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    Asset, AssetKind, CoreError, CoreResult, MAX_IMAGE_BYTES, OperationCore,
    backend::{Backend, Family},
    generation_views::PosedGenerationInput,
    hash::sha256_hex,
    inspect_asset,
    job_execution::JobExecution,
    lato2::DEFAULT_TARGET_VERTICES,
    model_storage::StagedDirectory,
};

pub(crate) const MAX_GENERATED_GLB_BYTES: u64 = 512 * 1024 * 1024;
const MAX_GENERATION_PROMPT_BYTES: usize = 4096;

pub const MODEL_GENERATION_OPERATION: &str = "model.generate";
pub const IMAGE_GENERATION_OPERATION: &str = "image.generate";

pub fn is_generation_operation(operation: &str) -> bool {
    matches!(
        operation,
        MODEL_GENERATION_OPERATION | IMAGE_GENERATION_OPERATION
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GenerationInputMode {
    Image,
    Text,
}

#[derive(Debug, Clone, Deserialize, Serialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GenerationInput {
    Image { asset_id: String },
    Text { prompt: String },
}

impl GenerationInput {
    pub fn asset_id(&self) -> Option<&str> {
        match self {
            Self::Image { asset_id } => Some(asset_id),
            Self::Text { .. } => None,
        }
    }

    pub fn mode(&self) -> GenerationInputMode {
        match self {
            Self::Image { .. } => GenerationInputMode::Image,
            Self::Text { .. } => GenerationInputMode::Text,
        }
    }

    pub(crate) fn validate(&self) -> CoreResult<()> {
        if let Self::Text { prompt } = self
            && (prompt.trim().is_empty()
                || prompt.contains('\0')
                || prompt.len() > MAX_GENERATION_PROMPT_BYTES)
        {
            return Err(CoreError::InvalidInput(format!(
                "A text prompt must be nonempty, contain no NUL, and use at most {MAX_GENERATION_PROMPT_BYTES} UTF-8 bytes."
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct GenerationOptions {
    /// Backend selector from the runtime catalog, or `auto` for this computer's
    /// Pixal3D backend.
    pub backend_id: String,
    /// Reproducible sampler seed.
    pub seed: u64,
    /// The initial profiles use a fixed geometry resolution of 512.
    pub resolution: u16,
    /// Output PBR texture resolution.
    pub texture_size: u16,
    /// Soft triangle target. The model may return more faces.
    pub target_faces: u32,
    /// Approximate vertex target for profiles that generate a new topology.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_vertices: Option<u32>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub tuning: BTreeMap<String, serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub view_input: Option<PosedGenerationInput>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationResult {
    pub asset: Asset,
    pub backend_id: String,
    pub seed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolution: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub texture_size: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_faces: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_vertices: Option<u32>,
    pub elapsed_ms: u128,
}

fn validate_stored_source_image(
    filename: &str,
    recorded_mime_type: &str,
    recorded_asset_sha256: &str,
    recorded_artifact_sha256: &str,
    bytes: &[u8],
) -> CoreResult<()> {
    let actual_sha256 = sha256_hex(bytes);
    if actual_sha256 != recorded_asset_sha256 || actual_sha256 != recorded_artifact_sha256 {
        return Err(CoreError::Conflict(
            "Stored image content no longer matches its recorded SHA-256; re-import it.".into(),
        ));
    }

    let descriptor = inspect_asset(filename, bytes)?;
    if descriptor.kind != AssetKind::Image || descriptor.mime_type != recorded_mime_type {
        return Err(CoreError::InvalidInput(
            "Stored image no longer matches its recorded PNG/JPEG format; re-import it.".into(),
        ));
    }
    Ok(())
}

fn read_bounded_source_image(path: &Path) -> CoreResult<Vec<u8>> {
    let read_limit = u64::try_from(MAX_IMAGE_BYTES)
        .ok()
        .and_then(|limit| limit.checked_add(1))
        .ok_or_else(|| CoreError::InvalidInput("Image size limit is too large.".into()))?;
    let mut file = std::fs::File::open(path)?.take(read_limit);
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(CoreError::InvalidInput(format!(
            "Stored image exceeds the {} MiB generation limit; re-import a smaller PNG or JPEG.",
            MAX_IMAGE_BYTES / (1024 * 1024)
        )));
    }
    Ok(bytes)
}

fn stage_reference(
    core: &OperationCore,
    source: &Asset,
    work_dir: &Path,
    index: usize,
) -> CoreResult<PathBuf> {
    let (bytes, extension) = read_generation_reference(core, source)?;
    let input_path = work_dir.join(format!("source-{index:02}.{extension}"));
    std::fs::write(&input_path, bytes)?;
    Ok(input_path)
}

pub(crate) fn read_generation_reference(
    core: &OperationCore,
    source: &Asset,
) -> CoreResult<(Vec<u8>, &'static str)> {
    let extension = match (source.kind, source.mime_type.as_str()) {
        (AssetKind::Image, "image/png") => "png",
        (AssetKind::Image, "image/jpeg") => "jpg",
        _ => {
            return Err(CoreError::InvalidInput(
                "Generation references must be imported PNG or JPEG images.".into(),
            ));
        }
    };
    let artifact = source
        .artifacts
        .iter()
        .find(|artifact| artifact.kind == "source")
        .ok_or_else(|| CoreError::NotFound("Image source artifact is missing.".into()))?;
    let bytes = read_bounded_source_image(&core.store().artifact_path(&artifact.id)?)?;
    validate_stored_source_image(
        &source.name,
        &source.mime_type,
        &source.sha256,
        &artifact.sha256,
        &bytes,
    )?;
    Ok((bytes, extension))
}

pub(crate) fn generate_model(
    core: &OperationCore,
    input: &GenerationInput,
    options: GenerationOptions,
    execution: JobExecution<'_>,
    operation: &'static str,
) -> CoreResult<GenerationResult> {
    let profile = options.validate_input(input)?;
    let backend = profile.backend;
    let _accelerator = core.repart_session.make_way();
    let work_dir = StagedDirectory::create(core.store().staging_root(), "generate-")?;
    let output_path = work_dir.0.join("result.glb");
    let (output_name, generated) = match input {
        GenerationInput::Image { asset_id } => {
            execution.stage("prepare_references")?;
            let (name, images) =
                stage_references(core, asset_id, &options, &work_dir.0, execution)?;
            let input = local::Input::Images {
                asset_id,
                files: &images,
            };
            let run = local::Run::new(core, backend, input, &options, &work_dir.0, execution);
            (
                crate::output_filename(&name, "generated", "glb")?,
                run.generate(&output_path)?,
            )
        }
        GenerationInput::Text { prompt } => {
            let input = local::Input::Text(prompt);
            let run = local::Run::new(core, backend, input, &options, &work_dir.0, execution);
            ("text-generated.glb".into(), run.generate(&output_path)?)
        }
    };
    execution.stage("validate_output")?;
    let (output, descriptor) = read_generated_glb(&output_path, backend)?;
    execution.stage("save_model")?;
    let texture_size = profile.has_textures().then_some(options.texture_size);
    let resolution = profile.has_resolution().then_some(options.resolution);
    let target_faces = profile.has_face_target().then_some(options.target_faces);
    let target_vertices = (backend.family == Family::Lato2)
        .then_some(options.target_vertices.unwrap_or(DEFAULT_TARGET_VERTICES));
    let mut metadata = json!({
        "operation": operation,
        "input_mode": input.mode(),
        "backend": backend.id,
        "seed": generated.seed,
        "resolution": resolution,
        "texture_size": texture_size,
        "elapsed_ms": generated.elapsed_ms,
        "validation": descriptor.metadata,
    });
    if let Some(target) = target_faces {
        metadata["target_faces"] = json!(target);
    }
    if let Some(target) = target_vertices {
        metadata["target_vertices"] = json!(target);
    }
    if let Some(metrics) = metrics::read(&work_dir.0, backend.id) {
        metadata["inference"] = metrics;
    }
    let mut result = json!({
        "backend_id": backend.id,
        "seed": generated.seed,
        "elapsed_ms": generated.elapsed_ms,
    });
    for key in [
        "target_faces",
        "target_vertices",
        "resolution",
        "texture_size",
    ] {
        if !metadata[key].is_null() {
            result[key] = metadata[key].clone();
        }
    }
    let asset = core.store().import_generated_asset(
        (&output_name, &output, descriptor),
        input.asset_id(),
        options.view_input.as_ref(),
        metadata,
        execution.begin_asset_commit(result)?,
    )?;
    if backend.id == "pixal3d-mlx"
        && let Some(reference) = input.asset_id()
    {
        core.mlx_samples.remember(
            reference,
            &work_dir.0,
            crate::generation_tuning::mlx_feature_cache_bytes(&options),
        );
    }
    Ok(GenerationResult {
        asset,
        backend_id: backend.id.into(),
        seed: generated.seed,
        resolution,
        texture_size,
        target_faces,
        target_vertices,
        elapsed_ms: generated.elapsed_ms,
    })
}

/// Copy the reference images into the job's directory, the primary one first.
/// Returns its name as well.
fn stage_references(
    core: &OperationCore,
    input_asset_id: &str,
    options: &GenerationOptions,
    work_dir: &Path,
    execution: JobExecution<'_>,
) -> CoreResult<(String, Vec<PathBuf>)> {
    let source = core
        .store()
        .get_asset(input_asset_id)?
        .ok_or_else(|| CoreError::NotFound(format!("Asset '{input_asset_id}' was not found.")))?;
    let mut paths = vec![stage_reference(core, &source, work_dir, 0)?];
    if let Some(input) = &options.view_input {
        for (index, reference) in input.references.iter().enumerate().skip(1) {
            execution.checkpoint()?;
            let image = core
                .store()
                .get_asset(&reference.asset_id)?
                .ok_or_else(|| {
                    CoreError::NotFound(format!("View {} image was not found.", index + 1))
                })?;
            paths.push(stage_reference(core, &image, work_dir, index)?);
        }
    }
    Ok((source.name, paths))
}

fn read_generated_glb(
    output_path: &Path,
    backend: &Backend,
) -> CoreResult<(Vec<u8>, crate::AssetDescriptor)> {
    let metadata = output_path.symlink_metadata().map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            CoreError::InvalidInput(format!("{} did not produce a GLB.", backend.id))
        } else {
            error.into()
        }
    })?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_GENERATED_GLB_BYTES {
        return Err(CoreError::InvalidInput(
            "Generation must produce a regular, nonempty GLB up to 512 MiB.".into(),
        ));
    }
    let mut output = Vec::new();
    std::fs::File::open(output_path)?
        .take(MAX_GENERATED_GLB_BYTES + 1)
        .read_to_end(&mut output)?;
    if output.len() as u64 > MAX_GENERATED_GLB_BYTES {
        return Err(CoreError::InvalidInput(
            "Generated GLB exceeds 512 MiB.".into(),
        ));
    }
    if backend.id == "pixal3d-mlx" {
        output = crate::glb::compact_mlx_output(output)?;
    }
    let descriptor = crate::glb::validate_generated_glb(&output)?;
    Ok((output, descriptor))
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn imported_image_with_source_path(core: &OperationCore) -> (Asset, PathBuf) {
        let png = crate::glb::test_png_with_dimensions(1, 1);
        let asset = core.store().import_asset("legacy.png", &png).unwrap();
        let source = asset
            .artifacts
            .iter()
            .find(|artifact| artifact.kind == "source")
            .unwrap();
        let path = core.store().artifact_path(&source.id).unwrap();
        (asset, path)
    }

    #[test]
    fn generation_rejects_changed_stored_images_before_either_backend() {
        let root = std::env::temp_dir().join(format!(
            "meshharbor-legacy-image-validation-{}",
            Uuid::new_v4()
        ));
        let core = OperationCore::open(&root).unwrap();
        let (asset, path) = imported_image_with_source_path(&core);
        let changed = crate::glb::test_png_with_dimensions(2, 1);
        std::fs::write(path, changed).unwrap();

        for backend_id in ["pixal3d-mlx", "pixal3d-cuda"] {
            let result = core.generate_image(
                &asset.id,
                GenerationOptions {
                    backend_id: backend_id.into(),
                    ..GenerationOptions::default()
                },
            );
            assert!(
                matches!(result, Err(CoreError::Conflict(_))),
                "{backend_id} must reject changed stored image bytes before backend startup"
            );
        }
        assert!(
            std::fs::read_dir(core.store().staging_root())
                .unwrap()
                .next()
                .is_none()
        );
        drop(core);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn recorded_hashes_and_valid_image_format_are_accepted() {
        let png = crate::glb::test_png_with_dimensions(1, 1);
        let sha256 = sha256_hex(&png);
        assert!(
            validate_stored_source_image("source.png", "image/png", &sha256, &sha256, &png).is_ok()
        );
    }

    #[test]
    fn asset_and_artifact_hashes_are_checked_independently() {
        let png = crate::glb::test_png_with_dimensions(1, 1);
        let sha256 = sha256_hex(&png);

        assert!(matches!(
            validate_stored_source_image(
                "source.png",
                "image/png",
                "different-asset-digest",
                &sha256,
                &png
            ),
            Err(CoreError::Conflict(_))
        ));
        assert!(matches!(
            validate_stored_source_image(
                "source.png",
                "image/png",
                &sha256,
                "different-artifact-digest",
                &png
            ),
            Err(CoreError::Conflict(_))
        ));
    }

    #[test]
    fn matching_hash_does_not_make_malformed_legacy_image_valid() {
        let mut corrupt = crate::glb::test_png_with_dimensions(1, 1);
        corrupt[29] ^= 1;
        let sha256 = sha256_hex(&corrupt);
        let error =
            validate_stored_source_image("legacy.png", "image/png", &sha256, &sha256, &corrupt)
                .unwrap_err();
        assert!(matches!(error, CoreError::InvalidInput(_)));
    }

    #[test]
    fn generation_bounds_oversized_stored_images_before_either_backend() {
        let root =
            std::env::temp_dir().join(format!("meshharbor-legacy-image-size-{}", Uuid::new_v4()));
        let core = OperationCore::open(&root).unwrap();
        let (asset, path) = imported_image_with_source_path(&core);
        std::fs::File::create(path)
            .unwrap()
            .set_len((MAX_IMAGE_BYTES + 1) as u64)
            .unwrap();

        for backend_id in ["pixal3d-mlx", "pixal3d-cuda"] {
            let result = core.generate_image(
                &asset.id,
                GenerationOptions {
                    backend_id: backend_id.into(),
                    ..GenerationOptions::default()
                },
            );
            assert!(
                matches!(result, Err(CoreError::InvalidInput(_))),
                "{backend_id} must reject over-limit stored images before backend startup"
            );
        }
        assert!(
            std::fs::read_dir(core.store().staging_root())
                .unwrap()
                .next()
                .is_none()
        );
        assert_eq!(core.store().list_assets(10).unwrap().len(), 1);
        drop(core);
        std::fs::remove_dir_all(root).unwrap();
    }
}
