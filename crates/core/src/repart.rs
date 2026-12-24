//! Guided part separation with GeoSAM2. Blender renders views of a model, someone
//! picks a part by clicking on one of them, and the worker in `runtimes/geosam2`
//! splits the mesh into that part and the rest.

use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    time::Duration,
};

use base64::prelude::{BASE64_STANDARD, Engine as _};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    Artifact, Asset, CoreError, CoreResult, MeshOperation, OperationCore,
    backend::{Family, ManagedRuntime},
    blender_command, find_blender,
    glb::{prepare_blender_glb, read_single_mesh},
    job_execution::{JobExecution, finished},
    model_storage::{StagedDirectory, managed_directory},
    operation::{mesh_source_artifact, parse_options},
    repart_session::RepartSession,
};

pub const REPART_VIEWS_OPERATION: &str = "mesh.repart_views";
pub const REPART_VIEW_COUNT: u32 = 12;
/// The width and height of a view, which clicks refer to.
pub const REPART_VIEW_SIZE: u32 = 1024;
pub const MAX_REPART_CLICKS: usize = 16;

// The limits of the worker's own reader.
const MAX_SOURCE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_TRIANGLES: usize = 500_000;
const MAX_VERTICES: usize = 3 * MAX_TRIANGLES;

const RENDER_SCRIPT: &str = include_str!("../../../runtimes/geosam2/render_views.py");
/// Shared by the backends of GeoSAM2.
const DIRECTORY: &str = "runtimes/geosam2-managed";
/// Rename this when the script renders something else than before.
const VIEWS_DIRECTORY: &str = "views-v1";
/// Views of one model take about 15 MB.
const KEPT_MODELS: usize = 4;
const SEPARATION_LIMIT: Duration = Duration::from_secs(900);

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RepartOptions {
    #[serde(default = "automatic")]
    backend_id: String,
    view: u32,
    include: Vec<[f32; 2]>,
    #[serde(default)]
    exclude: Vec<[f32; 2]>,
}

fn automatic() -> String {
    "auto".into()
}

impl RepartOptions {
    pub(crate) fn validate(&self) -> CoreResult<()> {
        validate_view(self.view)?;
        let clicks = || self.include.iter().chain(&self.exclude);
        if self.include.is_empty() || clicks().count() > MAX_REPART_CLICKS {
            return Err(CoreError::InvalidInput(format!(
                "Select a part with 1 to {MAX_REPART_CLICKS} clicks, at least one of them on the part."
            )));
        }
        if !clicks()
            .flatten()
            .all(|axis| (0.0..REPART_VIEW_SIZE as f32).contains(axis))
        {
            return Err(CoreError::InvalidInput(format!(
                "Clicks must be inside the {REPART_VIEW_SIZE} by {REPART_VIEW_SIZE} pixel view."
            )));
        }
        Ok(())
    }

    pub(crate) fn require_backend(&self, root: &Path) -> CoreResult<ManagedRuntime> {
        ManagedRuntime::select(root, Family::GeoSam2, &self.backend_id)
    }

    /// Refuse a selection of empty space, if the views are there to tell.
    pub(crate) fn check_clicks(&self, root: &Path, sha256: &str) -> CoreResult<()> {
        let Some(views) = rendered_views(root, sha256)? else {
            return Ok(());
        };
        let picture = fs::read(views.join(color_file(self.view)))?;
        let picture = image::load_from_memory_with_format(&picture, image::ImageFormat::WebP)
            .map_err(|_| CoreError::OperationUnavailable("A rendered view cannot be read.".into()))?
            .into_rgba8();
        let on_model = |[x, y]: &[f32; 2]| {
            picture
                .get_pixel_checked(*x as u32, *y as u32)
                .is_some_and(|pixel| pixel[3] > 0)
        };
        if !self.include.iter().all(on_model) {
            return Err(CoreError::InvalidInput(
                "Click on the model to select a part. A click is in the empty space around it."
                    .into(),
            ));
        }
        Ok(())
    }

    /// The selection as a worker that is already running expects it.
    fn request(&self, views: &Path) -> Value {
        json!({
            "views": views.to_string_lossy(),
            "view": self.view,
            "include": self.include,
            "exclude": self.exclude,
        })
    }
}

fn color_file(view: u32) -> String {
    format!("color_{view:04}.webp")
}

fn validate_view(view: u32) -> CoreResult<()> {
    if view >= REPART_VIEW_COUNT {
        return Err(CoreError::InvalidInput(format!(
            "The view must be from 0 to {}.",
            REPART_VIEW_COUNT - 1
        )));
    }
    Ok(())
}

pub(crate) fn validate_source_size(bytes: u64) -> CoreResult<()> {
    if bytes > MAX_SOURCE_BYTES {
        return Err(CoreError::OperationUnavailable(
            "Repart accepts GLB files up to 64 MiB. Optimize the textures first.".into(),
        ));
    }
    Ok(())
}

/// Refuse what the stored metadata already rules out.
pub(crate) fn check_source(source: &Asset) -> CoreResult<()> {
    if ["mesh_count", "primitive_count"]
        .iter()
        .any(|count| source.metadata[count].as_u64().is_some_and(|n| n != 1))
    {
        return Err(CoreError::OperationUnavailable(
            "A part can only be separated from a model with one mesh and one material. This version has several. An earlier version may still have one."
                .into(),
        ));
    }
    if source.metadata["triangles"]
        .as_u64()
        .is_some_and(|count| count > MAX_TRIANGLES as u64)
    {
        return Err(CoreError::OperationUnavailable(format!(
            "A part can only be separated from a model with up to {MAX_TRIANGLES} triangles. Simplify it first."
        )));
    }
    Ok(())
}

#[derive(Serialize, JsonSchema)]
pub struct RepartViews {
    /// Whether the views are rendered. Queue a job to render them otherwise.
    pub ready: bool,
    pub count: u32,
    /// The width and height of every view in pixels.
    pub size: u32,
}

#[derive(Serialize)]
pub(crate) struct RepartReport {
    backend_id: &'static str,
    view: u32,
    clicks: usize,
    part_triangles: u64,
    remainder_triangles: u64,
    /// Triangles that no view shows. They always stay in the remainder.
    unseen_triangles: u64,
    warnings: Vec<&'static str>,
}

/// What the worker prints last.
#[derive(Deserialize)]
#[serde(untagged)]
enum WorkerReport {
    Separated {
        unobserved_triangles: u64,
        triangles_per_part: BTreeMap<String, u64>,
    },
    Failed {
        error: String,
    },
}

impl OperationCore {
    pub fn repart_views(&self, asset_id: &str) -> CoreResult<RepartViews> {
        let model = self.repart_model(asset_id)?;
        Ok(RepartViews {
            ready: rendered_views(self.store().root(), &model.sha256)?.is_some(),
            count: REPART_VIEW_COUNT,
            size: REPART_VIEW_SIZE,
        })
    }

    /// One rendered view as WebP.
    pub fn repart_view(&self, asset_id: &str, view: u32) -> CoreResult<Vec<u8>> {
        validate_view(view)?;
        let model = self.repart_model(asset_id)?;
        let missing =
            || CoreError::NotFound("The views of this model are not rendered yet.".into());
        let views = rendered_views(self.store().root(), &model.sha256)?.ok_or_else(missing)?;
        fs::read(views.join(color_file(view))).map_err(|error| match error.kind() {
            // Another model's views may have just replaced them.
            io::ErrorKind::NotFound => missing(),
            _ => error.into(),
        })
    }

    /// Check everything known before the views are rendered.
    pub fn check_repart_views(&self, asset_id: &str) -> CoreResult<()> {
        self.repart_model(asset_id)?;
        ManagedRuntime::select(self.store().root(), Family::GeoSam2, "auto").map(drop)
    }

    /// The pixels that clicks select in a view, as a PNG file that is white there
    /// and transparent elsewhere. Takes the parameters of the Repart operation.
    pub fn preview_repart(&self, asset_id: &str, parameters: Value) -> CoreResult<Vec<u8>> {
        let options: RepartOptions = parse_options(MeshOperation::Repart, parameters)?;
        options.validate()?;
        let model = self.repart_model(asset_id)?;
        let root = self.store().root();
        let runtime = options.require_backend(root)?;
        let views = rendered_views(root, &model.sha256)?.ok_or_else(|| {
            CoreError::NotFound(
                "The views of this model are not rendered yet. Render them first.".into(),
            )
        })?;
        options.check_clicks(root, &model.sha256)?;
        let answer = self
            .repart_session
            .preview(&runtime, &options.request(&views))?;
        if let Some(error) = answer["error"].as_str() {
            return Err(CoreError::OperationUnavailable(error.into()));
        }
        answer["mask"]
            .as_str()
            .and_then(|mask| BASE64_STANDARD.decode(mask).ok())
            .filter(|mask| mask.starts_with(b"\x89PNG"))
            .ok_or_else(|| {
                CoreError::OperationUnavailable("GeoSAM2 did not answer with a mask.".into())
            })
    }

    /// End the worker that previews keep running, for example at shutdown.
    pub fn stop_repart_session(&self) {
        self.repart_session.stop();
    }

    pub fn render_repart_views_for_job(&self, asset_id: &str, job_id: &str) -> CoreResult<Value> {
        let execution = JobExecution::for_job(self.store(), job_id);
        execution.stage("load_mesh")?;
        self.check_repart_views(asset_id)?;
        let model = self.repart_model(asset_id)?;
        let bytes = self.store().read_artifact(&model.id)?.bytes;
        ensure_views(self.store().root(), &model.sha256, &bytes, execution)?;
        execution.begin_commit()?;
        Ok(json!({"views": REPART_VIEW_COUNT, "size": REPART_VIEW_SIZE}))
    }

    fn repart_model(&self, asset_id: &str) -> CoreResult<Artifact> {
        let source = self.mesh_processing_source(asset_id, MeshOperation::Repart)?;
        check_source(&source)?;
        mesh_source_artifact(&source).cloned()
    }
}

/// Separate the selected part. Renders the views first if they are missing.
pub(crate) fn separate_part(
    root: &Path,
    session: &RepartSession,
    sha256: &str,
    bytes: &[u8],
    options: &RepartOptions,
    execution: JobExecution<'_>,
) -> CoreResult<(Vec<u8>, RepartReport)> {
    let runtime = options.require_backend(root)?;
    let views = ensure_views(root, sha256, bytes, execution)?;
    options.check_clicks(root, sha256)?;
    execution.stage("separate_part")?;
    let work = StagedDirectory::create(&root.join(DIRECTORY), ".work-")?;
    let output = work.0.join("split.glb");
    let failed = |reason: &str| {
        CoreError::OperationUnavailable(format!("GeoSAM2 could not separate this part. {reason}"))
    };
    // The previews may have loaded the model already.
    let mut turn = session.take_over();
    let request = json!({"separate": options.request(&views), "output": output.to_string_lossy()});
    let report = match turn.ask(&runtime, &request, SEPARATION_LIMIT, || {
        execution.checkpoint()
    })? {
        Some(answer) => serde_json::from_value(answer).ok(),
        None => run_worker(&runtime, &work.0, &views, options, &output, execution)?,
    };
    drop(turn);
    let (unobserved_triangles, triangles_per_part) = match report {
        Some(WorkerReport::Separated {
            unobserved_triangles,
            triangles_per_part,
        }) => (unobserved_triangles, triangles_per_part),
        Some(WorkerReport::Failed { error }) => return Err(failed(&error)),
        None => return Err(failed(execution.output_hint())),
    };
    let count = |label: &str| triangles_per_part.get(label).copied().unwrap_or(0);
    let glb = fs::read(&output)?;
    let mut warnings = vec!["The cut is open. Hidden surfaces were not filled."];
    if unobserved_triangles > 0 {
        warnings.push("Triangles that no view shows stayed in the remainder.");
    }
    Ok((
        glb,
        RepartReport {
            backend_id: runtime.backend.id,
            view: options.view,
            clicks: options.include.len() + options.exclude.len(),
            part_triangles: count("1"),
            remainder_triangles: count("0"),
            unseen_triangles: unobserved_triangles,
            warnings,
        },
    ))
}

/// Start a worker for this separation only.
fn run_worker(
    runtime: &ManagedRuntime,
    work: &Path,
    views: &Path,
    options: &RepartOptions,
    output: &Path,
    execution: JobExecution<'_>,
) -> CoreResult<Option<WorkerReport>> {
    let mut command = runtime.worker(work)?;
    command
        .arg(runtime.backend.id)
        .arg("--checkpoint")
        .arg(runtime.geosam2_checkpoint())
        .arg("--views")
        .arg(views)
        .args(["--view", &options.view.to_string()]);
    for (flag, clicks) in [
        ("--point", &options.include),
        ("--exclude", &options.exclude),
    ] {
        for [x, y] in clicks {
            command.args([flag, &x.to_string(), &y.to_string()]);
        }
    }
    command.arg("--output").arg(output);
    let execution = execution.with_timeout(SEPARATION_LIMIT);
    let output = finished(execution.run(&mut command, true, None, &mut |_| Ok(()))?)?;
    Ok(read_report(&output.stdout))
}

fn read_report(stdout: &[u8]) -> Option<WorkerReport> {
    String::from_utf8_lossy(stdout)
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str(line).ok())
}

fn rendered_views(root: &Path, sha256: &str) -> CoreResult<Option<PathBuf>> {
    let relative = format!("{DIRECTORY}/{VIEWS_DIRECTORY}/{sha256}");
    Ok(managed_directory(root, &relative)?.then(|| root.join(relative)))
}

fn ensure_views(
    root: &Path,
    sha256: &str,
    bytes: &[u8],
    execution: JobExecution<'_>,
) -> CoreResult<PathBuf> {
    if let Some(views) = rendered_views(root, sha256)? {
        return Ok(views);
    }
    read_single_mesh(bytes, "Repart", MAX_VERTICES, MAX_TRIANGLES)?;
    // Blender must not open files that the model names.
    prepare_blender_glb(bytes.to_vec())?;
    execution.stage("find_blender")?;
    let blender = find_blender().ok_or_else(|| {
        CoreError::OperationUnavailable(
            "Repart needs Blender 4.2 or later on the computer running MeshHarbor to render views of the model. No Blender add-on is required."
                .into(),
        )
    })?;
    execution.stage("render_views")?;
    ManagedRuntime::claim_family(root, Family::GeoSam2)?;
    managed_directory(root, &format!("{DIRECTORY}/{VIEWS_DIRECTORY}"))?;
    let directory = root.join(DIRECTORY).join(VIEWS_DIRECTORY);
    fs::create_dir_all(&directory)?;
    let staged = StagedDirectory::create(&directory, ".rendering-")?;
    let views = staged.0.join("views");
    fs::create_dir(&views)?;
    let model = views.join("mesh.glb");
    let script = staged.0.join("render_views.py");
    fs::write(&model, bytes)?;
    fs::write(&script, RENDER_SCRIPT)?;
    let mut command = blender_command(&blender.executable);
    command
        .current_dir(&staged.0)
        .arg("--factory-startup")
        .arg("--python")
        .arg(&script)
        .arg("--")
        .arg(&model)
        .arg(&views);
    execution
        .with_timeout(Duration::from_secs(600))
        .capture(&mut command, "Blender could not render the model")?;
    if !views.join("meta.json").is_file() {
        return Err(CoreError::OperationUnavailable(
            "Blender did not finish rendering the model.".into(),
        ));
    }
    let destination = directory.join(sha256);
    match fs::rename(&views, &destination) {
        Err(_) if destination.is_dir() => {}
        result => result?,
    }
    forget_older_views(&directory);
    Ok(destination)
}

/// Views can be rendered again, so a file that cannot be removed does not matter.
fn forget_older_views(directory: &Path) {
    let mut models = fs::read_dir(directory)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| !entry.file_name().to_string_lossy().starts_with('.'))
        .filter_map(|entry| Some((entry.metadata().ok()?.modified().ok()?, entry.path())))
        .collect::<Vec<_>>();
    models.sort_unstable_by(|left, right| right.cmp(left));
    for (_, path) in models.into_iter().skip(KEPT_MODELS) {
        let _ = fs::remove_dir_all(path);
    }
}

/// Remove the views of a model whose file is deleted.
pub(crate) fn forget_views(root: &Path, sha256: &str) {
    if let Ok(Some(views)) = rendered_views(root, sha256) {
        let _ = fs::remove_dir_all(views);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::{
        LibraryAction,
        backend::{Accelerator, Backend, testing::install_fake},
        glb::encode_position_only_glb,
    };

    fn tetrahedron() -> Vec<u8> {
        encode_position_only_glb(
            &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            &[0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3],
        )
        .unwrap()
    }

    struct Library(OperationCore, PathBuf);

    impl Library {
        fn create() -> Self {
            let root =
                std::env::temp_dir().join(format!("meshharbor repart {}", uuid::Uuid::new_v4()));
            Self(OperationCore::open(&root).unwrap(), root)
        }

        fn add_views(&self, sha256: &str) {
            ManagedRuntime::claim_family(&self.1, Family::GeoSam2).unwrap();
            let views = self.1.join(DIRECTORY).join(VIEWS_DIRECTORY).join(sha256);
            fs::create_dir_all(&views).unwrap();
            // A model that fills all but the upper left quarter.
            let picture = image::RgbaImage::from_fn(REPART_VIEW_SIZE, REPART_VIEW_SIZE, |x, y| {
                image::Rgba([9, 9, 9, if x < 512 && y < 512 { 0 } else { 255 }])
            });
            picture.save(views.join(color_file(3))).unwrap();
        }

        /// GeoSAM2 with a shell script instead of Python.
        fn install(&self, python: &str) -> ManagedRuntime {
            let backend = Backend::of(Family::GeoSam2, Accelerator::default_for_host());
            install_fake(&self.1, backend, python)
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.1);
        }
    }

    #[test]
    fn the_selected_part_is_saved_as_a_new_version() {
        let library = Library::create();
        let Library(core, root) = &library;
        let model = core.import_asset("model.glb", &tetrahedron()).unwrap();
        let options = json!({"view": 3, "include": [[512, 400.5]], "exclude": [[7, 8]]});
        let separate =
            || core.process_mesh_asset(&model.id, MeshOperation::Repart, options.clone());
        assert!(matches!(
            separate(),
            Err(CoreError::OperationUnavailable(message)) if message.contains("not installed")
        ));

        library.add_views(&model.sha256);
        // The last argument is the output. Everything the worker needs is passed on.
        let runtime = library.install(
            r#"for output; do :; done
echo "$@" > "$HOME/arguments"
cp "$HOME/result.glb" "$output"
echo "Exported something else"
echo '{"backend": "mlx", "unobserved_triangles": 1, "triangles": 4, "parts": 2, "triangles_per_part": {"0": 3, "1": 1}}'
"#,
        );
        let home = runtime.home();
        let split =
            encode_position_only_glb(&[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], &[0, 2, 1])
                .unwrap();
        fs::write(home.join("result.glb"), &split).unwrap();
        let result = separate().unwrap();
        assert_eq!(
            result.asset.source_asset_id.as_deref(),
            Some(model.id.as_str())
        );
        assert_eq!(result.asset.metadata["operation"], "mesh.repart");
        assert_eq!(result.report["part_triangles"], 1);
        assert_eq!(result.report["remainder_triangles"], 3);
        assert_eq!(result.report["warnings"].as_array().unwrap().len(), 2);
        let arguments = fs::read_to_string(home.join("arguments")).unwrap();
        assert!(arguments.contains("--view 3 --point 512 400.5 --exclude 7 8 --output"));
        // Neither the inputs nor the worker stay behind.
        assert!(
            fs::read_dir(root.join(DIRECTORY))
                .unwrap()
                .flatten()
                .all(|entry| !entry.file_name().to_string_lossy().starts_with(".work-"))
        );

        let missed = json!({"view": 3, "include": [[600, 600], [10, 10]]});
        assert!(matches!(
            core.check_mesh_operation(&model.id, MeshOperation::Repart, &missed),
            Err(CoreError::InvalidInput(message)) if message.contains("empty space")
        ));

        library.install(r#"echo '{"error": "No usable seed mask."}'; exit 1"#);
        assert!(matches!(
            separate(),
            Err(CoreError::OperationUnavailable(message)) if message.ends_with("No usable seed mask.")
        ));
        library.install("exit 1");
        assert!(separate().is_err());
    }

    #[test]
    fn clicks_are_previewed_and_the_loaded_model_separates_the_part() {
        let library = Library::create();
        let Library(core, _) = &library;
        let model = core.import_asset("model.glb", &tetrahedron()).unwrap();
        let selection = json!({"view": 3, "include": [[600, 600]]});
        let preview = |options: &Value| core.preview_repart(&model.id, options.clone());
        assert!(matches!(
            preview(&selection),
            Err(CoreError::OperationUnavailable(message)) if message.contains("not installed")
        ));
        let runtime = library.install(
            r#"echo "$*" >> "$HOME/starts"
while read -r request; do
  output=$(echo "$request" | sed 's/.*"output":"\([^"]*\)".*/\1/')
  case "$request" in
    *'"exclude":[[1.0'*) echo '{"error": "No part was found there."}' ;;
    *preview*) echo '{"mask": "iVBORw0KGgo="}' ;;
    *) cp "$HOME/result.glb" "$output"
       echo '{"unobserved_triangles": 0, "triangles_per_part": {"0": 3, "1": 1}}' ;;
  esac
done
"#,
        );
        assert!(matches!(
            preview(&selection),
            Err(CoreError::NotFound(message)) if message.contains("not rendered")
        ));
        library.add_views(&model.sha256);
        for refused in [
            json!({"view": 3, "include": [[10, 10]]}),
            json!({"view": 12, "include": [[600, 600]]}),
            json!({"view": 3, "clicks": []}),
        ] {
            assert!(matches!(preview(&refused), Err(CoreError::InvalidInput(_))));
        }
        assert_eq!(preview(&selection).unwrap(), b"\x89PNG\r\n\x1a\n");
        let unclear = json!({"view": 3, "include": [[600, 600]], "exclude": [[1, 1]]});
        assert!(matches!(
            preview(&unclear),
            Err(CoreError::OperationUnavailable(message)) if message == "No part was found there."
        ));

        fs::write(runtime.home().join("result.glb"), tetrahedron()).unwrap();
        let result = core
            .process_mesh_asset(&model.id, MeshOperation::Repart, selection.clone())
            .unwrap();
        assert_eq!(result.report["part_triangles"], 1);
        preview(&selection).unwrap();
        let starts = fs::read_to_string(runtime.home().join("starts")).unwrap();
        assert_eq!(starts.lines().count(), 1);
        assert!(starts.trim_end().ends_with("--serve"));
    }

    #[test]
    #[ignore = "needs Blender 4.2 or later"]
    fn blender_renders_every_view() {
        let library = Library::create();
        let model = tetrahedron();
        let views = ensure_views(&library.1, "model", &model, JobExecution::default()).unwrap();
        assert_eq!(fs::read(views.join("mesh.glb")).unwrap(), model);
        let cameras: Value =
            serde_json::from_slice(&fs::read(views.join("meta.json")).unwrap()).unwrap();
        assert_eq!(cameras["transforms"].as_array().unwrap().len(), 12);
        for view in 0..REPART_VIEW_COUNT {
            let color = fs::read(views.join(color_file(view))).unwrap();
            let picture = image::load_from_memory(&color).unwrap().into_rgba8();
            assert_eq!(picture.dimensions(), (REPART_VIEW_SIZE, REPART_VIEW_SIZE));
            assert_eq!(picture.get_pixel(0, 0)[3], 0);
            assert!(picture.pixels().filter(|pixel| pixel[3] == 255).count() > 1000);
            for other in [
                format!("normal_{view:04}.webp"),
                format!("depth_{view:04}.exr"),
            ] {
                assert!(views.join(other).metadata().unwrap().len() > 0);
            }
        }
        // One file per picture, the cameras and the model.
        assert_eq!(fs::read_dir(&views).unwrap().count(), 3 * 12 + 2);
        assert_eq!(fs::read_dir(views.parent().unwrap()).unwrap().count(), 1);
    }

    #[test]
    fn views_are_served_until_the_model_is_deleted() {
        let library = Library::create();
        let Library(core, root) = &library;
        let model = core.import_asset("model.glb", &tetrahedron()).unwrap();
        assert!(!core.repart_views(&model.id).unwrap().ready);
        assert!(matches!(
            core.repart_view(&model.id, 3),
            Err(CoreError::NotFound(_))
        ));
        library.add_views(&model.sha256);
        assert!(core.repart_views(&model.id).unwrap().ready);
        assert!(core.repart_view(&model.id, 3).unwrap().starts_with(b"RIFF"));
        assert!(matches!(
            core.repart_view(&model.id, 4),
            Err(CoreError::NotFound(_))
        ));
        assert!(matches!(
            core.repart_view(&model.id, 12),
            Err(CoreError::InvalidInput(_))
        ));

        core.store()
            .organize(&model.id, LibraryAction::Trash)
            .unwrap();
        core.store().empty_trash(None).unwrap();
        assert!(rendered_views(root, &model.sha256).unwrap().is_none());
    }

    #[test]
    fn only_the_latest_views_are_kept() {
        let library = Library::create();
        for index in 0..KEPT_MODELS + 2 {
            library.add_views(&format!("model{index}"));
            std::thread::sleep(Duration::from_millis(5));
        }
        let directory = library.1.join(DIRECTORY).join(VIEWS_DIRECTORY);
        forget_older_views(&directory);
        let mut left = fs::read_dir(&directory)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        left.sort_unstable();
        assert_eq!(left, ["model2", "model3", "model4", "model5"]);
    }

    #[test]
    fn selections_are_checked_before_anything_runs() {
        let check = |value: Value| {
            serde_json::from_value::<RepartOptions>(value)
                .map_err(CoreError::from)
                .and_then(|options| options.validate())
        };
        check(json!({"view": 11, "include": [[0, 1023.9]]})).unwrap();
        for refused in [
            json!({"view": 12, "include": [[1, 1]]}),
            json!({"view": 0, "include": []}),
            json!({"view": 0, "include": [[1024, 1]]}),
            json!({"view": 0, "include": [[1, 1]], "exclude": [[-1, 1]]}),
            json!({"view": 0, "include": vec![[1, 1]; 10], "exclude": vec![[1, 1]; 7]}),
            json!({"view": 0, "include": [[1, 1, 1]]}),
            json!({"view": 0, "include": [[1, 1]], "points": []}),
        ] {
            assert!(check(refused.clone()).is_err(), "{refused}");
        }
    }
}
