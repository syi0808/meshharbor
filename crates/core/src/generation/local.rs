//! Starts the worker of a backend with the settings of one generation.

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

use super::MAX_GENERATED_GLB_BYTES;
use crate::{
    CoreError, CoreResult, GenerationOptions, OperationCore, OptionalPackage,
    backend::{
        Accelerator, Backend, Family, ManagedRuntime,
        weights::{DINOV3_REPO, PIXAL3D_MULTIVIEW_REPO, PIXAL3D_REPO},
        worker::{generation_time_limit, run_worker},
    },
    generation_tuning,
    job_execution::JobExecution,
    lato2::{self, DEFAULT_TARGET_VERTICES},
};

#[derive(Clone, Copy)]
pub(super) enum Input<'a> {
    /// The staged images of an asset, the primary one first.
    Images {
        asset_id: &'a str,
        files: &'a [PathBuf],
    },
    Text(&'a str),
}

pub(super) struct Generated {
    pub elapsed_ms: u128,
    /// The seed of the result, which can follow the requested one if a backend
    /// had to sample again.
    pub seed: u64,
}

pub(super) struct Run<'a> {
    core: &'a OperationCore,
    runtime: ManagedRuntime,
    input: Input<'a>,
    options: &'a GenerationOptions,
    /// The private directory of the job, which has the images.
    directory: &'a Path,
    execution: JobExecution<'a>,
}

/// Whether everything is installed that a generation with these options needs.
pub(crate) fn require_ready(
    data_root: &Path,
    backend: &'static Backend,
    options: &GenerationOptions,
) -> CoreResult<ManagedRuntime> {
    let runtime = ManagedRuntime::new(data_root, backend);
    runtime.require_ready()?;
    for (needed, package, name) in [
        (
            options.view_input.is_some(),
            OptionalPackage::Multiview,
            "multiview weights",
        ),
        (
            generation_tuning::estimates_camera(options),
            OptionalPackage::Camera,
            "camera estimation model",
        ),
    ] {
        if needed && !runtime.package_ready(package) {
            return Err(CoreError::OperationUnavailable(format!(
                "Install the {name} of {} in Studio → Settings → Models first.",
                backend.id
            )));
        }
    }
    Ok(runtime)
}

impl<'a> Run<'a> {
    pub(super) fn new(
        core: &'a OperationCore,
        backend: &'static Backend,
        input: Input<'a>,
        options: &'a GenerationOptions,
        directory: &'a Path,
        execution: JobExecution<'a>,
    ) -> Self {
        Self {
            core,
            runtime: ManagedRuntime::new(core.store().root(), backend),
            input,
            options,
            directory,
            execution,
        }
    }

    /// Generate a GLB at `output`.
    pub(super) fn generate(&self, output: &Path) -> CoreResult<Generated> {
        let backend = self.runtime.backend;
        self.execution.stage("initialize_model")?;
        require_ready(self.core.store().root(), backend, self.options)?;
        let started = Instant::now();
        if backend.family == Family::Lato2 {
            let prediction = lato2::generate_image(
                &self.runtime,
                self.image()?,
                output,
                self.options
                    .target_vertices
                    .unwrap_or(DEFAULT_TARGET_VERTICES),
                (
                    self.options.seed,
                    generation_tuning::sampling_attempts(self.options),
                ),
                self.execution,
            )?;
            return Ok(Generated {
                elapsed_ms: started.elapsed().as_millis(),
                seed: prediction.seed,
            });
        }

        let mut command = self.runtime.worker(self.directory)?;
        let mut prompt = None;
        match backend.family {
            Family::Pixal3d => self.pixal3d_arguments(&mut command, output)?,
            Family::Trellis2 | Family::TripoSg => {
                command.arg(backend.id);
                command
                    .arg(self.runtime.weights())
                    .arg(self.image()?)
                    .arg(output)
                    .arg(self.options.seed.to_string())
                    .arg(self.options.resolution.to_string());
                if backend.family == Family::Trellis2 {
                    command.arg(self.options.texture_size.to_string());
                }
                command.arg(self.options.target_faces.to_string());
            }
            Family::TrellisText => {
                let Input::Text(text) = self.input else {
                    return Err(wrong_input(backend));
                };
                prompt = Some(text.as_bytes());
                command
                    .arg(backend.id)
                    .arg(self.runtime.weights())
                    // The prompt is private, so it does not appear in the
                    // process list or in the job's log.
                    .arg("-")
                    .arg(output)
                    .arg(self.options.seed.to_string())
                    .arg(self.options.target_faces.to_string());
            }
            Family::Lato2 | Family::GeoSam2 => return Err(wrong_input(backend)),
        }
        let execution = self.execution.with_timeout(generation_time_limit()?);
        let status = run_worker(&mut command, execution, prompt)?.status;
        if !status.success() {
            return Err(CoreError::OperationUnavailable(format!(
                "{} failed ({status}). {}",
                backend.id,
                self.execution.output_hint()
            )));
        }
        let size = fs::metadata(output).map_or(0, |file| file.len());
        if size == 0 || size > MAX_GENERATED_GLB_BYTES {
            return Err(CoreError::InvalidInput(format!(
                "{} did not produce a GLB of a supported size ({size} bytes).",
                backend.id
            )));
        }
        Ok(Generated {
            elapsed_ms: started.elapsed().as_millis(),
            seed: self.options.seed,
        })
    }

    fn image(&self) -> CoreResult<&'a Path> {
        match self.input {
            Input::Images { files: [image], .. } => Ok(image),
            _ => Err(wrong_input(self.runtime.backend)),
        }
    }

    fn pixal3d_arguments(&self, command: &mut Command, output: &Path) -> CoreResult<()> {
        let options = self.options;
        let backend = self.runtime.backend;
        let dinov3 = self.runtime.repo_directory(&DINOV3_REPO);
        match backend.accelerator {
            Accelerator::Mlx => {
                let image = self.image()?;
                // A changed setting often keeps the first sampling stages.
                if let Input::Images { asset_id, .. } = self.input {
                    self.core.mlx_samples.stage(
                        asset_id,
                        self.directory,
                        generation_tuning::mlx_feature_cache_bytes(options),
                    );
                }
                command
                    .arg("--image")
                    .arg(image)
                    .arg("--output")
                    .arg(output)
                    .arg("--runtime-report")
                    .arg(self.directory.join("runtime.json"))
                    .arg("--pixal3d-dir")
                    .arg(self.runtime.repo_directory(&PIXAL3D_REPO))
                    .arg("--dinov3-dir")
                    .arg(dinov3);
            }
            Accelerator::Cuda => {
                let model = match (&options.view_input, self.input) {
                    (Some(views), Input::Images { files, .. })
                        if files.len() == views.references.len() =>
                    {
                        let transforms = self.directory.join("transforms.json");
                        fs::write(&transforms, serde_json::to_vec(&views.camera_metadata())?)?;
                        command
                            .arg("--images")
                            .args(files)
                            .arg("--transforms")
                            .arg(transforms);
                        &PIXAL3D_MULTIVIEW_REPO
                    }
                    (Some(_), _) => return Err(wrong_input(backend)),
                    (None, _) => {
                        command.arg("--image").arg(self.image()?);
                        &PIXAL3D_REPO
                    }
                };
                command
                    .args(["--device", "cuda", "--output-dir"])
                    .arg(self.directory)
                    .arg("--model-dir")
                    .arg(self.runtime.repo_directory(model))
                    .arg("--dinov3")
                    .arg(dinov3);
            }
        }
        command
            .arg("--naf")
            .arg(self.runtime.naf_file())
            .args(["--seed", &options.seed.to_string()])
            .args(["--texture-size", &options.texture_size.to_string()])
            .args(["--target-faces", &options.target_faces.to_string()]);
        if generation_tuning::estimates_camera(options) {
            command.arg("--moge").arg(self.runtime.camera_model());
        }
        generation_tuning::add_arguments(command, options, backend.id);
        Ok(())
    }
}

fn wrong_input(backend: &Backend) -> CoreError {
    CoreError::InvalidInput(format!(
        "{} cannot use the images or text of this request.",
        backend.id
    ))
}

#[cfg(all(test, unix))]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::{
        GenerationInput,
        backend::testing::{install_fake, put_file},
        glb::{encode_position_only_glb, test_png_with_dimensions},
        model_storage::StagedDirectory,
    };

    /// Records how it was started and makes a triangle.
    const WORKER: &str = r#"set -eu
[ "$1 $2 $3 $4" = '-E -s -B -u' ] && [ -s "$5" ]
[ "$HF_HUB_OFFLINE$TRANSFORMERS_OFFLINE${HF_TOKEN-}" = 11 ]
shift 5
printf '%s\n' "$@" > "$HOME/arguments"
cat > "$HOME/stdin"
output="$PWD/result.glb"
[ ! -e "$HOME/fail" ] || { echo "out of memory" >&2; exit 9; }
cp "$HOME/fixture.glb" "$output"
"#;

    struct Fixture {
        root: StagedDirectory,
        core: OperationCore,
        image: String,
    }

    impl Fixture {
        fn new() -> Self {
            let root =
                StagedDirectory::create(&std::env::temp_dir(), "meshharbor generation ").unwrap();
            let core = OperationCore::open(&root.0).unwrap();
            let png = test_png_with_dimensions(1, 1);
            let image = core.store().import_asset("cup.png", &png).unwrap().id;
            Self { root, core, image }
        }

        fn install(&self, family: Family) -> ManagedRuntime {
            let backend = Backend::of(family, Accelerator::default_for_host());
            let runtime = install_fake(&self.root.0, backend, WORKER);
            let glb =
                encode_position_only_glb(&[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], &[0, 1, 2]);
            fs::write(runtime.home().join("fixture.glb"), glb.unwrap()).unwrap();
            runtime
        }

        fn generate(&self, input: &GenerationInput, options: Value) -> CoreResult<Value> {
            let options = serde_json::from_value(options).unwrap();
            let result = self.core.generate_model(input, options)?;
            Ok(serde_json::to_value(result).unwrap())
        }

        fn image_input(&self) -> GenerationInput {
            GenerationInput::Image {
                asset_id: self.image.clone(),
            }
        }
    }

    fn arguments(runtime: &ManagedRuntime) -> Vec<String> {
        fs::read_to_string(runtime.home().join("arguments"))
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect()
    }

    fn supported() -> bool {
        Accelerator::default_for_host().target_supported()
    }

    #[test]
    fn image_backends_get_their_files_and_settings() {
        if !supported() {
            return;
        }
        let fixture = Fixture::new();
        for (family, has_textures) in [(Family::Trellis2, true), (Family::TripoSg, false)] {
            let id = Backend::of(family, Accelerator::default_for_host()).id;
            let options = json!({"backend_id": id, "seed": 7, "target_faces": 5000});
            let error = fixture
                .generate(&fixture.image_input(), options.clone())
                .unwrap_err();
            assert!(error.to_string().contains("Settings → Models"), "{error}");

            let runtime = fixture.install(family);
            let result = fixture.generate(&fixture.image_input(), options).unwrap();
            assert_eq!(result["backend_id"], id);
            assert_eq!(result["asset"]["kind"], "mesh");
            assert_eq!(result.get("texture_size").is_some(), has_textures);
            let arguments = arguments(&runtime);
            assert_eq!(arguments[0], id);
            assert_eq!(arguments[1], runtime.weights().display().to_string());
            let rest = &arguments[2..];
            assert!(rest[0].ends_with("source-00.png") && rest[1].ends_with("result.glb"));
            let settings: &[&str] = if has_textures {
                &["7", "512", "1024", "5000"]
            } else {
                &["7", "512", "5000"]
            };
            assert_eq!(rest[2..], *settings);
        }
        let staging = fs::read_dir(fixture.core.store().staging_root());
        assert!(staging.unwrap().next().is_none());
    }

    #[test]
    fn a_prompt_goes_to_the_worker_but_not_into_its_arguments() {
        if !supported() {
            return;
        }
        let fixture = Fixture::new();
        let runtime = fixture.install(Family::TrellisText);
        let prompt = "도자기 컵, a private draft";
        let input = GenerationInput::Text {
            prompt: prompt.into(),
        };
        let result = fixture.generate(&input, json!({})).unwrap();
        assert_eq!(result["backend_id"], runtime.backend.id);
        assert!(result.get("resolution").is_none() && result.get("texture_size").is_none());
        assert!(!result.to_string().contains("private draft"));
        assert_eq!(
            fs::read_to_string(runtime.home().join("stdin")).unwrap(),
            prompt
        );
        let arguments = arguments(&runtime);
        assert_eq!(arguments[2], "-");
        assert_eq!(arguments[4..], ["42", "100000"]);
        assert!(!arguments.concat().contains("private draft"));
    }

    #[test]
    fn pixal3d_estimates_the_camera_only_with_its_optional_model() {
        if !supported() {
            return;
        }
        let fixture = Fixture::new();
        let runtime = fixture.install(Family::Pixal3d);
        let options = json!({"tuning": {"camera_mode": "auto", "guidance_reuse": 2}});
        let error = fixture
            .generate(&fixture.image_input(), options.clone())
            .unwrap_err();
        assert!(error.to_string().contains("camera estimation"), "{error}");
        put_file(&runtime.camera_model());
        fixture.generate(&fixture.image_input(), options).unwrap();
        let arguments = arguments(&runtime);
        let value = |flag: &str| {
            let index = arguments.iter().position(|argument| argument == flag);
            arguments[index.unwrap_or_else(|| panic!("{flag} in {arguments:?}")) + 1].clone()
        };
        assert_eq!(
            value("--moge"),
            runtime.camera_model().display().to_string()
        );
        assert_eq!(value("--guidance-reuse"), "2");
        assert_eq!(value("--seed"), "42");
        assert_eq!(value("--naf"), runtime.naf_file().display().to_string());

        fixture.generate(&fixture.image_input(), json!({})).unwrap();
        assert!(!super::tests::arguments(&runtime).contains(&"--moge".to_owned()));
    }

    #[test]
    fn a_failed_worker_saves_nothing() {
        if !supported() {
            return;
        }
        let fixture = Fixture::new();
        let runtime = fixture.install(Family::Pixal3d);
        put_file(&runtime.home().join("fail"));
        let error = fixture
            .generate(&fixture.image_input(), json!({}))
            .unwrap_err();
        assert!(error.to_string().contains(runtime.backend.id), "{error}");
        assert_eq!(fixture.core.store().list_assets(10).unwrap().len(), 1);
    }
}
