//! Get a model ready for delivery in one job: several edits run in memory and
//! only the final version is saved.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::MeshOperation;
use super::mesh::{Attachment, DEFAULT_OVERDRAW_THRESHOLD, DEFAULT_SIMPLIFY_MAX_ERROR, MeshOutput};
use crate::{
    CoreError, CoreResult, compress_mesh_glb,
    glb::{
        self, MeshCleanupOptions, TextureFormat, TextureOptions, cleanup_glb_with_options,
        compact_glb, optimize_textures_glb, reduce_triangles_glb,
    },
    inspect_asset,
    job_execution::JobExecution,
    optimize_render_glb, simplify_glb,
};

pub const MAX_LODS: u32 = 4;
/// Coarser levels are seen from farther away, so they may differ more.
const LOD_MAX_ERRORS: [f32; MAX_LODS as usize] = [0.02, 0.05, 0.1, 0.2];
/// A level must save at least this share of the previous one to be worth loading.
const LOD_MIN_REDUCTION: f64 = 0.1;
/// Halving stops here, so distant levels keep recognizable colors.
const LOD_MIN_TEXTURE_SIZE: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Preset {
    /// One small file that a browser downloads and decodes quickly.
    Web,
    /// Files that engine importers read without extensions, with levels of detail.
    Game,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PrepareOptions {
    preset: Preset,
    target_triangles: Option<u64>,
    max_error: Option<f32>,
    texture_size: Option<u32>,
    texture_format: Option<TextureFormat>,
    lods: Option<u32>,
}

struct Plan {
    target_triangles: u64,
    max_error: f32,
    textures: TextureOptions,
    lods: u32,
    compress: bool,
}

impl PrepareOptions {
    pub(super) fn validate(&self) -> CoreResult<()> {
        let plan = self.plan();
        glb::validate_simplify_options(plan.target_triangles, plan.max_error)?;
        plan.textures
            .validate()
            .map_err(|_| CoreError::InvalidInput("texture_size must be from 16 to 8192.".into()))?;
        if plan.lods > MAX_LODS {
            return Err(CoreError::InvalidInput(format!(
                "lods must be from 0 to {MAX_LODS}."
            )));
        }
        Ok(())
    }

    fn plan(&self) -> Plan {
        let (target_triangles, format, lods, compress) = match self.preset {
            Preset::Web => (100_000, TextureFormat::Webp, 0, true),
            Preset::Game => (50_000, TextureFormat::Original, 3, false),
        };
        Plan {
            target_triangles: self.target_triangles.unwrap_or(target_triangles),
            max_error: self.max_error.unwrap_or(DEFAULT_SIMPLIFY_MAX_ERROR),
            textures: TextureOptions {
                max_size: self.texture_size.unwrap_or(2048),
                format: self.texture_format.unwrap_or(format),
                ..TextureOptions::default()
            },
            lods: self.lods.unwrap_or(lods),
            compress,
        }
    }
}

/// The edits applied to one file, for the job report.
#[derive(Default)]
struct Steps(Vec<Value>);

impl Steps {
    fn done(&mut self, step: &str, report: impl Serialize) -> CoreResult<()> {
        self.0
            .push(json!({"step": step, "report": serde_json::to_value(report)?}));
        Ok(())
    }

    fn skipped(&mut self, step: &str, reason: &str) {
        self.0.push(json!({"step": step, "skipped": reason}));
    }

    fn warnings(&self) -> impl Iterator<Item = Value> {
        self.0
            .iter()
            .filter_map(|step| step["report"]["warnings"].as_array())
            .flatten()
            .cloned()
    }
}

pub(super) fn prepare(
    source: &[u8],
    options: PrepareOptions,
    execution: JobExecution<'_>,
) -> CoreResult<MeshOutput> {
    let plan = options.plan();
    let mut steps = Steps::default();

    execution.stage("clean_up_mesh")?;
    let (mut mesh, report) = cleanup_glb_with_options(source, MeshCleanupOptions::default())?;
    let triangles_before = report.triangles_before;
    let mut triangles = report.triangles_after;
    steps.done(MeshOperation::Cleanup.id(), report)?;

    execution.stage("reduce_triangles")?;
    let step = MeshOperation::Simplify.id();
    if triangles <= plan.target_triangles {
        steps.skipped(step, "The mesh is already within the triangle limit.");
    } else {
        // A limit that was asked for must hold. A preset's own is a suggestion.
        let reduced = if options.target_triangles.is_some() {
            Some(simplify_glb(&mesh, plan.target_triangles, plan.max_error)?)
        } else {
            reduce_triangles_glb(&mesh, plan.target_triangles, plan.max_error)?
        };
        if let Some((output, report)) = reduced {
            mesh = output;
            triangles = report.triangles_after;
            steps.done(step, report)?;
        } else {
            steps.skipped(
                step,
                "No triangle could be removed within the error tolerance.",
            );
        }
    }

    let output = finish(&mesh, &plan, plan.textures, &mut steps, execution)?;

    let mut warnings: Vec<Value> = steps.warnings().collect();
    let mut attachments = Vec::new();
    let mut lods = Vec::new();
    let mut previous = triangles;
    for level in 1..=plan.lods {
        execution.stage("build_lods")?;
        let target = (triangles >> level).max(1);
        let reduced = reduce_triangles_glb(&mesh, target, LOD_MAX_ERRORS[level as usize - 1])
            // Too few triangles are left to reduce at all.
            .or_else(|error| match error {
                CoreError::InvalidInput(_) => Ok(None),
                error => Err(error),
            })?
            .filter(|(_, report)| {
                report.triangles_after as f64 <= previous as f64 * (1.0 - LOD_MIN_REDUCTION)
            });
        let Some((reduced, report)) = reduced else {
            warnings.push(json!(format!(
                "Saved {} of {} detail levels. The next one would look almost the same as the last.",
                level - 1,
                plan.lods
            )));
            break;
        };
        previous = report.triangles_after;
        let textures = TextureOptions {
            max_size: (plan.textures.max_size >> level)
                .max(LOD_MIN_TEXTURE_SIZE.min(plan.textures.max_size)),
            ..plan.textures
        };
        let mut steps = Steps::default();
        steps.done(MeshOperation::Simplify.id(), report)?;
        let bytes = finish(&reduced, &plan, textures, &mut steps, execution)?;
        let kind = format!("lod_{level}");
        lods.push(json!({
            "level": level,
            "artifact_kind": kind,
            "triangles": previous,
            "byte_size": bytes.len(),
            "texture_size": textures.max_size,
            "steps": steps.0,
        }));
        attachments.push(Attachment {
            kind,
            mime_type: "model/gltf-binary",
            bytes,
        });
    }

    Ok(MeshOutput {
        report: json!({
            "preset": options.preset,
            "triangles_before": triangles_before,
            "triangles_after": triangles,
            "input_bytes": source.len(),
            "output_bytes": output.len(),
            "steps": steps.0,
            "lods": lods,
            "warnings": warnings,
        }),
        glb: output,
        attachments,
    })
}

/// The edits every file needs once its triangles are final.
fn finish(
    mesh: &[u8],
    plan: &Plan,
    textures: TextureOptions,
    steps: &mut Steps,
    execution: JobExecution<'_>,
) -> CoreResult<Vec<u8>> {
    execution.stage("optimize_textures")?;
    let step = MeshOperation::OptimizeTextures.id();
    let mut mesh = match optimize_textures_glb(mesh, textures, || execution.checkpoint())? {
        Some((output, report)) => {
            steps.done(step, report)?;
            output
        }
        None => {
            steps.skipped(step, "No texture needed a change.");
            mesh.to_vec()
        }
    };

    execution.stage("optimize_mesh")?;
    let (output, report) = optimize_render_glb(&mesh, DEFAULT_OVERDRAW_THRESHOLD)?;
    mesh = output;
    steps.done(MeshOperation::OptimizeRendering.id(), report)?;
    match compact_glb(&mesh)? {
        Some((output, report)) => {
            mesh = output;
            steps.done("mesh.compact", report)?;
        }
        None => steps.skipped("mesh.compact", "No unused data was left."),
    }
    if plan.compress {
        let step = MeshOperation::Compress.id();
        match compress_mesh_glb(&mesh) {
            Ok((output, report)) => {
                mesh = output;
                steps.done(step, report)?;
            }
            // Small meshes do not gain from compression. Deliver them as they are.
            Err(CoreError::OperationUnavailable(reason)) => steps.skipped(step, &reason),
            Err(error) => return Err(error),
        }
    }
    inspect_asset("prepared.glb", &mesh)?;
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OperationCore;

    fn grid(side: usize) -> Vec<u8> {
        // Uneven, so that levels of detail differ from each other.
        let positions: Vec<[f32; 3]> = (0..side * side)
            .map(|vertex| {
                let (x, y) = (vertex % side, vertex / side);
                let height = ((x * 7 + y * 13) % 5) as f32 * 0.02;
                [x as f32, height, y as f32]
            })
            .collect();
        let mut indices = Vec::new();
        for y in 0..side as u32 - 1 {
            for x in 0..side as u32 - 1 {
                let corner = y * side as u32 + x;
                let below = corner + side as u32;
                indices.extend([corner, below, corner + 1, corner + 1, below, below + 1]);
            }
        }
        glb::encode_triangle_geometry_glb(&positions, &indices, "test").unwrap()
    }

    fn run(options: Value) -> CoreResult<MeshOutput> {
        let options: PrepareOptions = serde_json::from_value(options).unwrap();
        options.validate()?;
        prepare(&grid(40), options, JobExecution::default())
    }

    fn triangles(bytes: &[u8]) -> u64 {
        inspect_asset("result.glb", bytes).unwrap().metadata["triangles"]
            .as_u64()
            .unwrap()
    }

    #[test]
    fn the_game_preset_saves_smaller_levels_of_detail() {
        let output = run(json!({"preset": "game", "target_triangles": 1500})).unwrap();
        let base = triangles(&output.glb);
        assert!(base <= 1500);
        assert!(!output.attachments.is_empty(), "{:#}", output.report);
        let mut previous = base;
        for (index, file) in output.attachments.iter().enumerate() {
            assert_eq!(file.kind, format!("lod_{}", index + 1));
            let level = triangles(&file.bytes);
            assert!(level < previous);
            assert_eq!(output.report["lods"][index]["triangles"], level);
            previous = level;
        }
        // Engines read the files without extensions.
        assert_eq!(
            inspect_asset("a.glb", &output.glb).unwrap().metadata["compressed"],
            Value::Null
        );
    }

    #[test]
    fn the_web_preset_compresses_and_reports_every_step() {
        let output = run(json!({"preset": "web", "target_triangles": 1000})).unwrap();
        assert!(output.attachments.is_empty());
        assert_eq!(
            inspect_asset("a.glb", &output.glb).unwrap().metadata["compressed"],
            true
        );
        let steps: Vec<_> = output.report["steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|step| {
                (
                    step["step"].as_str().unwrap(),
                    step.get("skipped").is_some(),
                )
            })
            .collect();
        assert_eq!(
            steps,
            [
                ("mesh.cleanup", false),
                ("mesh.simplify", false),
                ("texture.optimize", true),
                ("render.optimize", false),
                ("mesh.compact", false),
                ("mesh.compress", false),
            ]
        );
        assert_eq!(output.report["output_bytes"], output.glb.len());
    }

    #[test]
    fn only_a_requested_limit_is_hard() {
        let strict = json!({"preset": "web", "target_triangles": 2, "max_error": 0.0});
        assert!(run(strict).is_err());
        for invalid in [
            json!({"preset": "web", "target_triangles": 0}),
            json!({"preset": "web", "lods": MAX_LODS + 1}),
            json!({"preset": "game", "texture_size": 1}),
        ] {
            assert!(matches!(run(invalid), Err(CoreError::InvalidInput(_))));
        }
    }

    #[test]
    fn a_prepared_model_is_one_new_version_with_its_levels() {
        let root =
            std::env::temp_dir().join(format!("meshharbor-prepare-{}", uuid::Uuid::new_v4()));
        let core = OperationCore::open(&root).unwrap();
        let source = core.import_asset("grid.glb", &grid(40)).unwrap();
        let result = core
            .process_mesh_asset(
                &source.id,
                MeshOperation::Prepare,
                json!({"preset": "game", "target_triangles": 1500}),
            )
            .unwrap();
        assert_eq!(core.store().list_assets(10).unwrap().len(), 2);
        let kinds: Vec<_> = result
            .asset
            .artifacts
            .iter()
            .map(|file| &file.kind)
            .collect();
        assert!(kinds.iter().any(|kind| *kind == "derived"));
        assert!(kinds.iter().any(|kind| *kind == "lod_1"));
        // Editing the result continues from the full model, not from a level.
        let edited = core
            .process_mesh_asset(&result.asset.id, MeshOperation::Cleanup, json!({}))
            .unwrap();
        assert_eq!(
            edited.report["triangles_before"],
            result.report["triangles_after"]
        );
        drop(core);
        std::fs::remove_dir_all(root).unwrap();
    }
}
